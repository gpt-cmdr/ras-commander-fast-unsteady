//! Vendored from the ras-commander pure-Rust plan pre-compute prototype, itself derived
//! from the fast-preprocess copy of the HDF5 writer from terrio-clb
//! (`crates/terrio/src/drivers/hdf5_write.rs`, MIT, Copyright (c) 2026 Qiusheng Wu and Terrio
//! contributors). See THIRD_PARTY_NOTICES.md. Replace with a shared crate once one of the
//! sibling repositories publishes this writer.
#![allow(dead_code, clippy::all)]
// Written to match the behavior of:
//   HDF5 1.8 file format:
//     src/H5*
// No code is translated from these sources.

//! A small HDF5 writer: what netCDF-4 files need, laid out as the HDF5 library lays out files
//! compatible with HDF5 1.8 (superblock version 2, version 2 object headers, version 1 B-trees
//! for chunks), so that the netCDF-C library and h5py read them.
//!
//! - groups (the root, and those of datasets named by a path such as `group/sub/var`) holding
//!   datasets and subgroups, with link and attribute creation order tracked;
//! - datasets of fixed-point, floating-point and fixed-length string types, contiguous or
//!   chunked, optionally with the shuffle and deflate filters;
//! - attributes of those types, plus object references for dimension scales: variable-length
//!   lists of references (`DIMENSION_LIST`, in a global heap) and compound lists of references and
//!   indices (`REFERENCE_LIST`).
//!
//! The format is described at <https://docs.hdfgroup.org/hdf5/develop/_f_m_t3.html>.

use crate::limits;
use crate::{Error, Result};

/// The undefined address.
const UNDEF: u64 = u64::MAX;
/// The B-tree "K" of chunk indexes in files without a superblock extension (HDF5's default).
const CHUNK_BTREE_K: usize = 32;
/// The smallest global heap collection the HDF5 library reads.
const GLOBAL_HEAP_SIZE: usize = 4096;

/// An HDF5 datatype.
#[derive(Debug, Clone, PartialEq)]
pub enum H5Type {
    /// A little-endian integer of `size` bytes.
    Int { size: u8, signed: bool },
    /// A little-endian IEEE float of 4 or 8 bytes.
    Float { size: u8 },
    /// A fixed-length, NUL-terminated ASCII string.
    Str { len: u32 },
    /// An object reference.
    Ref,
    /// A variable-length sequence of object references.
    RefVlen,
    /// The dimension scales' `{dataset reference, dimension index}` compound.
    RefList,
    /// Raw HDF5 datatype message and byte width.
    Encoded { message: Vec<u8>, width: u32 },
}

impl H5Type {
    pub fn size(&self) -> u32 {
        match self {
            Self::Int { size, .. } | Self::Float { size } => *size as u32,
            Self::Str { len } => (*len).max(1),
            Self::Ref => 8,
            Self::RefVlen => 16,
            Self::RefList => 12,
            Self::Encoded { width, .. } => *width,
        }
    }

    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        let header = |out: &mut Vec<u8>, class: u8, version: u8, flags: u32, size: u32| {
            out.push(class | (version << 4));
            out.extend_from_slice(&flags.to_le_bytes()[..3]);
            out.extend_from_slice(&size.to_le_bytes());
        };
        match self {
            Self::Int { size, signed } => {
                header(out, 0, 1, if *signed { 0x08 } else { 0 }, *size as u32);
                out.extend_from_slice(&0u16.to_le_bytes());
                out.extend_from_slice(&(*size as u16 * 8).to_le_bytes());
            }
            Self::Float { size } => {
                let (sign, exp_loc, exp_size, man_size, bias) = if *size == 4 {
                    (31, 23, 8, 23, 127u32)
                } else {
                    (63, 52, 11, 52, 1023)
                };
                // Implied leading mantissa bit (normalization 2) and the sign bit's position.
                header(out, 1, 1, 0x20 | (sign << 8), *size as u32);
                out.extend_from_slice(&0u16.to_le_bytes());
                out.extend_from_slice(&(*size as u16 * 8).to_le_bytes());
                out.extend_from_slice(&[exp_loc, exp_size, 0, man_size]);
                out.extend_from_slice(&bias.to_le_bytes());
            }
            Self::Str { .. } => header(out, 3, 1, 0, self.size()),
            Self::Ref => header(out, 7, 1, 0, 8),
            Self::RefVlen => {
                header(out, 9, 1, 0, 16);
                Self::Ref.encode(out);
            }
            Self::Encoded { message, .. } => out.extend_from_slice(message),
            Self::RefList => {
                header(out, 6, 3, 2, 12);
                out.extend_from_slice(b"dataset\0");
                out.push(0);
                Self::Ref.encode(out);
                out.extend_from_slice(b"dimension\0");
                out.push(8);
                Self::Int {
                    size: 4,
                    signed: false,
                }
                .encode(out);
            }
        }
    }
}

/// An attribute's or dataset's values.
#[derive(Debug, Clone)]
pub enum Values {
    /// Little-endian values of the type.
    Bytes(Vec<u8>),
    /// One list of one reference per element: the datasets (by index) of a `DIMENSION_LIST`.
    DimensionList(Vec<usize>),
    /// The `(dataset index, dimension)` pairs of a `REFERENCE_LIST`.
    ReferenceList(Vec<(usize, u32)>),
}

/// An attribute.
#[derive(Debug, Clone)]
pub struct Attr {
    pub name: String,
    pub dtype: H5Type,
    /// `None` for a scalar.
    pub shape: Option<Vec<u64>>,
    pub values: Values,
}

impl Attr {
    /// A scalar string attribute.
    pub fn text(name: &str, s: &str) -> Self {
        Self {
            name: name.into(),
            dtype: H5Type::Str {
                len: narrow(s.len(), "string attribute length"),
            },
            shape: None,
            values: Values::Bytes(s.as_bytes().to_vec()),
        }
    }

    /// A one-dimensional numeric attribute of little-endian values.
    pub fn numbers(name: &str, dtype: H5Type, n: usize, le_bytes: Vec<u8>) -> Self {
        Self {
            name: name.into(),
            dtype,
            shape: Some(vec![n as u64]),
            values: Values::Bytes(le_bytes),
        }
    }
}

/// How a dataset's values are stored.
#[derive(Debug, Clone, Default)]
pub struct Storage {
    /// Chunk dimensions; contiguous when `None`.
    pub chunks: Option<Vec<u64>>,
    /// The deflate level (with the shuffle filter before it), when compressed.
    pub deflate: Option<u32>,
    /// Apply shuffle ahead of deflate.
    pub shuffle: bool,
}

/// A dataset of the root group.
#[derive(Debug, Clone)]
pub struct Dataset {
    pub name: String,
    pub dtype: H5Type,
    /// `None` for a scalar.
    pub shape: Option<Vec<u64>>,
    /// Optional maximum dimensions; u64::MAX marks an unlimited axis.
    pub max_shape: Option<Vec<u64>>,
    /// Little-endian values, row-major; empty for a dataset never written (it reads as its fill
    /// value).
    pub data: Vec<u8>,
    /// Stored chunks copied verbatim from an input file (offsets in elements, filtered bytes),
    /// in place of `data`. Their filters must be exactly `storage`'s; `data` is then empty.
    pub raw_chunks: Option<Vec<Chunk>>,
    /// The fill value, little-endian.
    pub fill: Vec<u8>,
    pub fill_is_explicit: bool,
    pub storage: Storage,
    pub attrs: Vec<Attr>,
}

/// A file: the root group's attributes and the datasets, those of subgroups named by their path
/// (`group/sub/var`), the groups being created as needed.
#[derive(Debug, Clone, Default)]
pub struct File {
    pub attrs: Vec<Attr>,
    pub datasets: Vec<Dataset>,
    /// Attributes of subgroups, by path (`group/sub`).
    pub group_attrs: Vec<(String, Vec<Attr>)>,
    pub hard_links: Vec<(String, String)>,
}

/// Narrows a length the file format stores in a smaller field. [`validate`] rejects every file
/// that would not fit before it is encoded, so a panic here means the encoder was reached
/// without it: a truncated field would write a corrupt file that still looks valid.
fn narrow<T: TryFrom<usize>>(n: usize, what: &str) -> T {
    T::try_from(n).unwrap_or_else(|_| {
        panic!("{what} ({n}) does not fit its HDF5 field; call writer::validate before encode")
    })
}

/// The groups of a file below the root, by path, parents before children, in the order their
/// datasets or attributes first name them.
fn group_paths(f: &File) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut add = |path: &str| {
        let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
        for i in 1..=parts.len() {
            let p = parts[..i].join("/");
            if !out.contains(&p) {
                out.push(p);
            }
        }
    };
    for (path, _) in &f.group_attrs {
        add(path);
    }
    for d in &f.datasets {
        if let Some((parent, _)) = d.name.rsplit_once('/') {
            add(parent);
        }
    }
    out
}

/// The parent group path (empty for the root) and the leaf name of a path.
fn split_path(path: &str) -> (&str, &str) {
    path.rsplit_once('/').unwrap_or(("", path))
}

/// Addresses known once the file is laid out.
struct Addresses {
    /// Each subgroup's object header, in `group_paths` order.
    groups: Vec<u64>,
    /// Each dataset's object header.
    datasets: Vec<u64>,
    /// The global heap collection.
    heap: u64,
    /// Each dataset's data (contiguous) or B-tree root (chunked).
    data: Vec<u64>,
}

/// An object header (version 2) under construction: its messages.
struct Header {
    messages: Vec<(u8, Vec<u8>)>,
}

const MSG_DATASPACE: u8 = 0x01;
const MSG_LINK_INFO: u8 = 0x02;
const MSG_DATATYPE: u8 = 0x03;
const MSG_FILL_VALUE: u8 = 0x05;
const MSG_LINK: u8 = 0x06;
const MSG_LAYOUT: u8 = 0x08;
const MSG_GROUP_INFO: u8 = 0x0A;
const MSG_FILTERS: u8 = 0x0B;
const MSG_ATTRIBUTE: u8 = 0x0C;
const MSG_ATTRIBUTE_INFO: u8 = 0x15;

impl Header {
    /// Encodes the header with attribute (and link) creation order tracked.
    fn encode(&self) -> Vec<u8> {
        let mut body = Vec::new();
        let mut attr_index = 0u16;
        for (kind, data) in &self.messages {
            body.push(*kind);
            body.extend_from_slice(
                &narrow::<u16>(data.len(), "object header message").to_le_bytes(),
            );
            body.push(0);
            let order = if *kind == MSG_ATTRIBUTE {
                attr_index = attr_index
                    .checked_add(1)
                    .expect("more than 65535 attributes; call writer::validate before encode");
                attr_index - 1
            } else {
                0
            };
            body.extend_from_slice(&order.to_le_bytes());
            body.extend_from_slice(data);
        }
        let mut out = b"OHDR".to_vec();
        out.push(2);
        // Chunk 0's size in 4 bytes, attribute creation order tracked, phase change values stored.
        out.push(0x02 | 0x04 | 0x10);
        let n_attrs = attr_index.max(8);
        out.extend_from_slice(&n_attrs.to_le_bytes());
        out.extend_from_slice(&n_attrs.min(6).to_le_bytes());
        out.extend_from_slice(&narrow::<u32>(body.len(), "object header body").to_le_bytes());
        out.extend_from_slice(&body);
        let sum = hdf5_reader::checksum::jenkins_lookup3(&out);
        out.extend_from_slice(&sum.to_le_bytes());
        out
    }
}

fn dataspace(shape: Option<&[u64]>) -> Vec<u8> {
    dataspace_with_max(shape, None)
}

fn dataspace_with_max(shape: Option<&[u64]>, maximum: Option<&[u64]>) -> Vec<u8> {
    match shape {
        None => vec![2, 0, 0, 0],
        Some(dims) => {
            let mut v = vec![
                2,
                narrow(dims.len(), "dataspace rank"),
                u8::from(maximum.is_some()),
                1,
            ];
            for d in dims {
                v.extend_from_slice(&d.to_le_bytes());
            }
            if let Some(maximum) = maximum {
                for d in maximum {
                    v.extend_from_slice(&d.to_le_bytes());
                }
            }
            v
        }
    }
}

fn datatype(t: &H5Type) -> Vec<u8> {
    let mut v = Vec::new();
    t.encode(&mut v);
    v
}

/// The Attribute Info message: creation order tracked, attributes stored in the header.
fn attribute_info(n: usize) -> Vec<u8> {
    let mut v = vec![0, 0x01];
    v.extend_from_slice(&narrow::<u16>(n, "attribute count").to_le_bytes());
    v.extend_from_slice(&UNDEF.to_le_bytes());
    v.extend_from_slice(&UNDEF.to_le_bytes());
    v
}

/// An attribute message (version 3), its references resolved with `addr`.
fn attribute(a: &Attr, addr: &Addresses, heap_ids: &[(usize, u32)]) -> Vec<u8> {
    let dt = datatype(&a.dtype);
    let ds = dataspace(a.shape.as_deref());
    let mut v = vec![3, 0];
    v.extend_from_slice(&narrow::<u16>(a.name.len() + 1, "attribute name").to_le_bytes());
    v.extend_from_slice(&narrow::<u16>(dt.len(), "attribute datatype").to_le_bytes());
    v.extend_from_slice(&narrow::<u16>(ds.len(), "attribute dataspace").to_le_bytes());
    v.push(0);
    v.extend_from_slice(a.name.as_bytes());
    v.push(0);
    v.extend_from_slice(&dt);
    v.extend_from_slice(&ds);
    match &a.values {
        Values::Bytes(b) => {
            let mut b = b.clone();
            // Strings are padded with NULs to their length (at least one byte). The length is
            // computed with checked arithmetic: `validate` refuses a shape whose byte size
            // overflows, or is beyond one header message, before this runs.
            let padded = limits::attr_value_len(a.dtype.size(), a.shape.as_deref())
                .expect("attribute values overflow; call writer::validate before encode");
            b.resize(b.len().max(padded), 0);
            v.extend_from_slice(&b);
        }
        Values::DimensionList(datasets) => {
            // One global heap object per element, each holding one reference.
            for (i, _) in datasets.iter().enumerate() {
                let id = heap_ids.get(i).map_or(0, |h| h.1);
                v.extend_from_slice(&1u32.to_le_bytes());
                v.extend_from_slice(&addr.heap.to_le_bytes());
                v.extend_from_slice(&id.to_le_bytes());
            }
        }
        Values::ReferenceList(refs) => {
            for (ds, dim) in refs {
                v.extend_from_slice(
                    &addr
                        .datasets
                        .get(*ds)
                        .copied()
                        .unwrap_or(UNDEF)
                        .to_le_bytes(),
                );
                v.extend_from_slice(&dim.to_le_bytes());
            }
        }
    }
    v
}

fn deflate(data: &[u8], level: u32) -> Vec<u8> {
    zlib(data, level)
}

use miniz_oxide::deflate::core::CompressorOxide;

thread_local! {
    /// One zlib compressor per thread, reset between chunks. Creating a fresh encoder per chunk
    /// allocated the whole miniz state each time and was 77% of the end-to-end solve time on
    /// JunctionHydraulics p04 (samply on the reference host). The stream is identical: same engine, same
    /// level, a fresh (reset) state per chunk.
    static ZLIB: std::cell::RefCell<Option<(u8, Box<CompressorOxide>)>> =
        const { std::cell::RefCell::new(None) };
    /// The thread's deflate output buffer, zeroed once and grown as needed; each chunk's stream
    /// is copied out at its exact length. A zeroed worst-case buffer per chunk made
    /// encode-and-write 5-10% slower than flate2 on small 1D results (Slurm-node A/B, job 78954).
    static OUT: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Deflates one chunk as a complete zlib stream with miniz_oxide, called directly.
///
/// flate2 inflates with zlib-rs (the HDF reader's chunk decoding), but zlib-rs deflate at
/// HEC-RAS's level 1 wrote 15% larger 2D outputs and was slower than miniz on Chippewa p02, so
/// the writer keeps miniz_oxide. These are the calls flate2's miniz backend makes
/// (`set_format_and_level(Zlib, level)`, `stream::deflate(.., Finish)`, `reset`). The output
/// buffer is sized for the stored-block worst case, so a chunk deflates in one call; through
/// flate2 a chunk that compressed to more than half its size ran out of buffer mid-stream and
/// miniz closed its blocks at different points (same decoded values, a few bytes' difference).
fn zlib(data: &[u8], level: u32) -> Vec<u8> {
    use miniz_oxide::{DataFormat, MZError, MZFlush, MZStatus, deflate::stream::deflate};
    let level = level.min(10) as u8;
    ZLIB.with(|cell| {
        let mut slot = cell.borrow_mut();
        let z = match slot.as_mut() {
            Some((l, z)) if *l == level => {
                z.reset();
                z
            }
            _ => {
                let mut z: Box<CompressorOxide> = Box::default();
                z.set_format_and_level(DataFormat::Zlib, level);
                *slot = Some((level, z));
                &mut slot.as_mut().unwrap().1
            }
        };
        OUT.with(|buffer| {
            let mut out = buffer.borrow_mut();
            // Stored-block worst case plus header and trailer; a longer stream only loops.
            let worst = data.len() + data.len() / 1000 + 64;
            if out.len() < worst {
                out.resize(worst, 0);
            }
            let (mut read, mut written) = (0, 0);
            loop {
                let r = deflate(z, &data[read..], &mut out[written..], MZFlush::Finish);
                read += r.bytes_consumed;
                written += r.bytes_written;
                match r.status {
                    Ok(MZStatus::StreamEnd) => break,
                    Ok(_) | Err(MZError::Buf) => {
                        let grow = out.len().max(64);
                        let len = out.len();
                        out.resize(len + grow, 0);
                    }
                    Err(e) => panic!("zlib compression to memory: {e:?}"),
                }
            }
            out[..written].to_vec()
        })
    })
}

/// Shuffles (by byte position within elements) then deflates a chunk, as HDF5's filters do.
fn compress(chunk: &[u8], element: usize, level: u32) -> Vec<u8> {
    let n = chunk.len() / element.max(1);
    let mut shuffled = vec![0u8; chunk.len()];
    if element > 1 {
        for i in 0..n {
            for k in 0..element {
                shuffled[k * n + i] = chunk[i * element + k];
            }
        }
        shuffled[n * element..].copy_from_slice(&chunk[n * element..]);
    } else {
        shuffled.copy_from_slice(chunk);
    }
    zlib(&shuffled, level.min(9))
}

/// A stored chunk: its offsets (in elements) and its bytes.
pub type Chunk = (Vec<u64>, Vec<u8>);

/// The number of chunks of a dataset of `chunk` dimensions.
fn chunk_count(d: &Dataset, chunk: &[u64]) -> usize {
    let shape = d.shape.as_deref().unwrap_or_default();
    shape
        .iter()
        .zip(chunk)
        .map(|(s, c)| s.div_ceil(*c).max(1))
        .product::<u64>() as usize
}

/// A dataset's chunk at row-major chunk `index`: its origin and its stored (filtered) bytes.
fn chunk_at(d: &Dataset, chunk: &[u64], index: usize) -> Chunk {
    let shape = d.shape.as_deref().unwrap_or_default();
    let esize = d.dtype.size() as usize;
    let rank = shape.len();
    let chunk_len: usize = chunk.iter().product::<u64>() as usize;
    let mut rest = index as u64;
    let mut origin = vec![0u64; rank];
    for i in (0..rank).rev() {
        let count = shape[i].div_ceil(chunk[i]).max(1);
        origin[i] = (rest % count) * chunk[i];
        rest /= count;
    }
    // Fill the chunk, padding beyond the dataset's edges with the fill value.
    let fill: Vec<u8> = (0..esize)
        .map(|i| d.fill.get(i).copied().unwrap_or(0))
        .collect();
    let mut buf = fill.repeat(chunk_len);
    let inner = chunk[rank - 1] as usize;
    let rows = chunk_len / inner.max(1);
    let mut pos = vec![0u64; rank];
    for r in 0..rows {
        // The chunk row's position in the dataset.
        let mut rr = r;
        pos[rank - 1] = origin[rank - 1];
        let mut inside = true;
        for i in (0..rank - 1).rev() {
            pos[i] = origin[i] + (rr as u64 % chunk[i]);
            rr /= chunk[i] as usize;
            inside &= pos[i] < shape[i];
        }
        if !inside {
            continue;
        }
        let n = (shape[rank - 1] - origin[rank - 1]).min(inner as u64) as usize;
        // Row-major offset of the row start, in elements.
        let start = pos
            .iter()
            .zip(shape)
            .fold(0usize, |at, (p, s)| at * *s as usize + *p as usize);
        buf[r * inner * esize..(r * inner + n) * esize]
            .copy_from_slice(&d.data[start * esize..(start + n) * esize]);
    }
    let stored = match d.storage.deflate {
        Some(level) if d.storage.shuffle => compress(&buf, esize, level),
        Some(level) => deflate(&buf, level),
        None => buf,
    };
    (origin, stored)
}

/// Raw bytes to filter at or above which chunks are compressed on the rayon pool. Below it,
/// starting the pool costs more than it saves (small 1D results are about 0.1 MB).
#[cfg(feature = "parallel")]
const PARALLEL_MIN_BYTES: usize = 1 << 20;

/// The stored chunks of every chunked dataset that has no copied chunks, by dataset index.
///
/// Each chunk is an independent zlib stream from a reset compressor, so its bytes do not depend
/// on which thread filters it or on the thread count; chunks are collected in order.
fn encode_chunks(f: &File) -> Vec<Option<Vec<Chunk>>> {
    let mut jobs: Vec<(usize, usize)> = Vec::new();
    let mut raw = 0usize;
    for (i, d) in f.datasets.iter().enumerate() {
        if let Some(c) = d.storage.chunks.as_deref()
            && d.shape.is_some()
            && d.raw_chunks.is_none()
        {
            jobs.extend((0..chunk_count(d, c)).map(|k| (i, k)));
            raw += d.data.len();
        }
    }
    let one = |&(i, k): &(usize, usize)| {
        let d = &f.datasets[i];
        chunk_at(d, d.storage.chunks.as_deref().unwrap(), k)
    };
    #[cfg(feature = "parallel")]
    let done: Vec<Chunk> = if raw >= PARALLEL_MIN_BYTES && jobs.len() > 1 {
        use rayon::prelude::*;
        jobs.par_iter().map(one).collect()
    } else {
        jobs.iter().map(one).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let done: Vec<Chunk> = {
        let _ = raw;
        jobs.iter().map(one).collect()
    };
    let mut out: Vec<Option<Vec<Chunk>>> = vec![None; f.datasets.len()];
    for ((i, _), c) in jobs.into_iter().zip(done) {
        out[i].get_or_insert_with(Vec::new).push(c);
    }
    out
}

/// The size of a version 1 B-tree node of chunk keys for a dataset of `rank` dimensions.
fn btree_node_size(rank: usize) -> usize {
    let key = 4 + 4 + 8 * (rank + 1);
    24 + (2 * CHUNK_BTREE_K + 1) * key + 2 * CHUNK_BTREE_K * 8
}

/// Lays out the version 1 B-tree indexing chunks `(offsets, stored size, address)` of `chunk`
/// dimensions, its nodes starting at `at`. Returns the nodes `(address, bytes)` and the root's
/// address.
fn btree(chunks: &[(Vec<u64>, u32, u64)], chunk: &[u64], at: u64) -> (Vec<(u64, Vec<u8>)>, u64) {
    if chunks.is_empty() {
        return (Vec::new(), UNDEF);
    }
    let rank = chunk.len();
    let node_size = btree_node_size(rank) as u64;
    // An entry: its key (offsets and stored size), its child, and where its last chunk ends (the
    // right key of a node ending with it).
    struct Entry {
        offsets: Vec<u64>,
        size: u32,
        child: u64,
        end: Vec<u64>,
    }
    let mut entries: Vec<Entry> = chunks
        .iter()
        .map(|(o, size, addr)| Entry {
            offsets: o.clone(),
            size: *size,
            child: *addr,
            end: o.iter().zip(chunk).map(|(a, b)| a + b).collect(),
        })
        .collect();
    let key = |b: &mut Vec<u8>, size: u32, offsets: &[u64]| {
        b.extend_from_slice(&size.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        for o in offsets {
            b.extend_from_slice(&o.to_le_bytes());
        }
        // The element dimension's offset.
        b.extend_from_slice(&0u64.to_le_bytes());
    };
    let mut nodes = Vec::new();
    let mut next = at;
    let mut level = 0u8;
    loop {
        let groups: Vec<&[Entry]> = entries.chunks(2 * CHUNK_BTREE_K).collect();
        let n_nodes = groups.len() as u64;
        let mut parents = Vec::new();
        for (i, g) in groups.iter().enumerate() {
            let addr = next + i as u64 * node_size;
            let mut b = b"TREE".to_vec();
            b.extend_from_slice(&[1, level]);
            b.extend_from_slice(&narrow::<u16>(g.len(), "B-tree node entries").to_le_bytes());
            let left = if i == 0 { UNDEF } else { addr - node_size };
            let right = if i as u64 + 1 == n_nodes {
                UNDEF
            } else {
                addr + node_size
            };
            b.extend_from_slice(&left.to_le_bytes());
            b.extend_from_slice(&right.to_le_bytes());
            for e in g.iter() {
                key(&mut b, e.size, &e.offsets);
                b.extend_from_slice(&e.child.to_le_bytes());
            }
            let last = &g[g.len() - 1];
            key(&mut b, 0, &last.end);
            b.resize(node_size as usize, 0);
            nodes.push((addr, b));
            parents.push(Entry {
                offsets: g[0].offsets.clone(),
                size: g[0].size,
                child: addr,
                end: last.end.clone(),
            });
        }
        next += n_nodes * node_size;
        if parents.len() == 1 {
            return (nodes, parents[0].child);
        }
        entries = parents;
        level += 1;
    }
}

/// Header-level limits of the format that [`encode`] narrows lengths into. Returns the first
/// object that does not fit, by name, so that a file is refused before anything is written
/// instead of being truncated or aborting the encoder.
///
/// Only metadata is examined (attributes, names, ranks, chunk shapes), so it can run on an
/// image read without its payload; a stored chunk's size is checked when its bytes are present.
pub fn validate(f: &File) -> Result<()> {
    let placeholder = Addresses {
        groups: Vec::new(),
        datasets: Vec::new(),
        heap: 0,
        data: Vec::new(),
    };
    // `reserve` is the share of the owner's object header body taken by its other messages.
    let attrs = |owner: &str, attrs: &[Attr], reserve: u64| -> Result<()> {
        let mut body = reserve;
        if attrs.len() > usize::from(u16::MAX) {
            return Err(Error::new(format!(
                "{owner}: {} attributes exceed the 65535 an object header counts",
                attrs.len()
            )));
        }
        for a in attrs {
            if a.shape
                .as_ref()
                .is_some_and(|s| s.len() > usize::from(u8::MAX))
            {
                return Err(Error::new(format!(
                    "{owner}@{}: attribute rank exceeds 255",
                    a.name
                )));
            }
            // The name and datatype lengths are narrowed to 16 bits inside the message, so they
            // are checked before the message is built (building it would panic).
            let datatype_len = datatype(&a.dtype).len();
            if a.name.len() >= usize::from(u16::MAX) || datatype_len > usize::from(u16::MAX) {
                return Err(Error::new(format!(
                    "{owner}@{}: attribute name ({} bytes) or datatype ({datatype_len} bytes) \
                     exceeds the 65535 an attribute message field holds",
                    a.name,
                    a.name.len()
                )));
            }
            // The values are padded to `element size * element count` bytes when the message is
            // built. That product is checked here, before anything is allocated: an overflowing
            // or enormous shape would otherwise panic or exhaust memory in `attribute`.
            let values = limits::attr_value_len(a.dtype.size(), a.shape.as_deref());
            if values.is_none_or(|n| n as u64 > limits::MAX_MESSAGE_LEN) {
                return Err(Error::new(format!(
                    "{owner}@{}: attribute shape {:?} of {}-byte elements overflows or exceeds \
                     the 65535 bytes an object header message holds",
                    a.name,
                    a.shape,
                    a.dtype.size()
                )));
            }
            // The message holds the name, datatype, dataspace and values; the whole is narrowed
            // to 16 bits in the header, so its size bounds all of them.
            let size = attribute(a, &placeholder, &[]).len();
            if size > usize::from(u16::MAX) {
                return Err(Error::new(format!(
                    "{owner}@{}: attribute message of {size} bytes exceeds the 65535 an object \
                     header message holds",
                    a.name
                )));
            }
            // Every message is also narrowed into the header body's 32-bit size.
            body = limits::header_body_add(body, size as u64).ok_or_else(|| {
                Error::new(format!(
                    "{owner}: object header body exceeds the {} bytes its 32-bit size field \
                     holds (reached at attribute {})",
                    limits::MAX_HEADER_BODY_LEN,
                    a.name
                ))
            })?;
        }
        Ok(())
    };
    let link = |path: &str| -> Result<()> {
        let name = split_path(path).1;
        if name.len() > usize::from(u8::MAX) {
            return Err(Error::new(format!(
                "{path}: link name of {} bytes exceeds 255",
                name.len()
            )));
        }
        Ok(())
    };
    // Every link of the file bounds the links of any one group.
    let links = f.datasets.len() + f.hard_links.len() + group_paths(f).len();
    let group_reserve = limits::group_reserve(links).ok_or_else(|| {
        Error::new(format!(
            "{links} links overflow the object header size bound"
        ))
    })?;
    attrs("/", &f.attrs, group_reserve)?;
    for (path, a) in &f.group_attrs {
        link(path)?;
        attrs(path, a, group_reserve)?;
    }
    let groups = group_paths(f);
    for g in &groups {
        link(g)?;
    }
    let mut heap_objects = 0usize;
    for d in &f.datasets {
        link(&d.name)?;
        attrs(&d.name, &d.attrs, limits::DATASET_NON_ATTRIBUTE_RESERVE)?;
        for a in &d.attrs {
            if let Values::DimensionList(list) = &a.values {
                heap_objects = limits::heap_objects_add(heap_objects, list.len());
            }
        }
        // The contiguous layout message records `element count * element size` as a u64.
        if d.shape
            .as_deref()
            .is_some_and(|s| limits::shape_byte_len(d.dtype.size(), Some(s)).is_none())
        {
            return Err(Error::new(format!(
                "{}: dataset shape {:?} of {}-byte elements overflows the 64-bit byte size",
                d.name,
                d.shape,
                d.dtype.size()
            )));
        }
        if [d.shape.as_ref(), d.max_shape.as_ref()]
            .into_iter()
            .flatten()
            .any(|s| s.len() > usize::from(u8::MAX))
        {
            return Err(Error::new(format!("{}: dataset rank exceeds 255", d.name)));
        }
        let message = datatype(&d.dtype).len();
        // The encoder writes the fill bytes only for an explicit fill value (a file without
        // one reads back as `width` zero bytes with `fill_is_explicit` unset), so only an
        // explicit fill value counts against the message size.
        let fill = if d.fill_is_explicit { d.fill.len() } else { 0 };
        if message > usize::from(u16::MAX) || fill > usize::from(u16::MAX) - 16 {
            return Err(Error::new(format!(
                "{}: datatype ({message} bytes) or fill value ({fill} bytes) exceeds the 65535 an \
                 object header message holds",
                d.name
            )));
        }
        if let Some(chunks) = &d.storage.chunks {
            if chunks.len() >= usize::from(u8::MAX) {
                return Err(Error::new(format!("{}: chunk rank exceeds 254", d.name)));
            }
            let elements = chunks.iter().try_fold(1u64, |n, &c| n.checked_mul(c));
            let raw = elements.and_then(|n| n.checked_mul(u64::from(d.dtype.size())));
            // A filtered chunk can grow slightly past its raw size.
            let limit = u64::from(u32::MAX) - u64::from(u32::MAX) / 512 - 4096;
            if chunks.iter().any(|&c| c > u64::from(u32::MAX)) || raw.is_none_or(|r| r > limit) {
                return Err(Error::new(format!(
                    "{}: chunk of {chunks:?} elements is too large for a 32-bit stored size",
                    d.name
                )));
            }
        }
        if let Some(stored) = d
            .raw_chunks
            .as_ref()
            .and_then(|c| c.iter().find(|c| u32::try_from(c.1.len()).is_err()))
        {
            return Err(Error::new(format!(
                "{}: stored chunk of {} bytes exceeds 32 bits",
                d.name,
                stored.1.len()
            )));
        }
    }
    if limits::heap_objects_exceed(heap_objects) {
        return Err(Error::new(format!(
            "{heap_objects} dimension-list references exceed the 65534 one global heap holds"
        )));
    }
    for (alias, target) in &f.hard_links {
        link(alias)?;
        if !groups.contains(target) && !f.datasets.iter().any(|d| &d.name == target) {
            return Err(Error::new(format!(
                "hard link {alias} points to {target}, which is not in the file"
            )));
        }
    }
    Ok(())
}

/// [`validate`] then [`encode`]: the bytes of a file, or why it cannot be written faithfully.
pub fn try_encode(f: &File) -> Result<Vec<u8>> {
    validate(f)?;
    Ok(encode(f))
}

/// Encodes a file. Lengths the format stores in narrow fields are checked, not truncated; call
/// [`validate`] first (or use [`try_encode`]) to get an error instead of a panic.
pub fn encode(f: &File) -> Vec<u8> {
    // Global heap objects: one per DIMENSION_LIST element, holding a reference.
    let mut heap_objects: Vec<(usize, usize, usize)> = Vec::new(); // (dataset, attribute, element)
    for (di, d) in f.datasets.iter().enumerate() {
        for (ai, a) in d.attrs.iter().enumerate() {
            if let Values::DimensionList(list) = &a.values {
                for e in 0..list.len() {
                    heap_objects.push((di, ai, e));
                }
            }
        }
    }
    let heap_id = |di: usize, ai: usize| -> Vec<(usize, u32)> {
        heap_objects
            .iter()
            .enumerate()
            .filter(|(_, o)| o.0 == di && o.1 == ai)
            .map(|(i, o)| (o.2, narrow::<u32>(i + 1, "global heap object")))
            .collect()
    };

    // The data of each dataset: contiguous bytes, or its stored chunks (copied chunks of an
    // input file are used as they are, without decompressing and compressing them again).
    let mut encoded = encode_chunks(f);
    let stored: Vec<Option<std::borrow::Cow<[Chunk]>>> = f
        .datasets
        .iter()
        .zip(&mut encoded)
        .map(|(d, e)| {
            d.storage
                .chunks
                .as_ref()
                .filter(|_| d.shape.is_some())
                .map(|_| match &d.raw_chunks {
                    Some(raw) => std::borrow::Cow::Borrowed(raw.as_slice()),
                    None => std::borrow::Cow::Owned(e.take().unwrap_or_default()),
                })
        })
        .collect();

    // Headers depend on addresses only through fixed-size fields: lay them out with placeholder
    // addresses, then encode them again with the real ones.
    let groups = group_paths(f);
    let reference_count = |path: &str, header: &mut Header| {
        let count = f
            .hard_links
            .iter()
            .filter(|(_, target)| target == path)
            .count();
        if count != 0 {
            let mut message = vec![0];
            message.extend_from_slice(&narrow::<u32>(count + 1, "hard link count").to_le_bytes());
            header.messages.push((22, message));
        }
    };
    // A group's header: hard links (with their creation order) to its datasets and subgroups,
    // in the order they appear, then its attributes.
    let group_header = |path: &str, attrs: &[Attr], addr: &Addresses| -> Vec<u8> {
        let mut links: Vec<(&str, u64)> = Vec::new();
        for (gi, g) in groups.iter().enumerate() {
            let (parent, name) = split_path(g);
            if parent == path {
                links.push((name, addr.groups[gi]));
            }
        }
        for (i, d) in f.datasets.iter().enumerate() {
            let (parent, name) = split_path(&d.name);
            if parent == path {
                links.push((name, addr.datasets[i]));
            }
        }
        let mut h = Header {
            messages: Vec::new(),
        };
        for (alias, target) in &f.hard_links {
            let (parent, name) = split_path(alias);
            if parent == path {
                let address = groups
                    .iter()
                    .position(|g| g == target)
                    .map(|i| addr.groups[i])
                    .or_else(|| {
                        f.datasets
                            .iter()
                            .position(|d| &d.name == target)
                            .map(|i| addr.datasets[i])
                    })
                    .expect("validated hard-link target");
                links.push((name, address));
            }
        }
        reference_count(path, &mut h);
        let mut li = vec![0, 0x01];
        li.extend_from_slice(&(links.len() as u64).to_le_bytes());
        li.extend_from_slice(&UNDEF.to_le_bytes());
        li.extend_from_slice(&UNDEF.to_le_bytes());
        h.messages.push((MSG_LINK_INFO, li));
        h.messages.push((MSG_GROUP_INFO, vec![0, 0]));
        for (order, (name, target)) in links.iter().enumerate() {
            let mut l = vec![1, 0x04];
            l.extend_from_slice(&(order as u64).to_le_bytes());
            l.push(narrow(name.len(), "link name"));
            l.extend_from_slice(name.as_bytes());
            l.extend_from_slice(&target.to_le_bytes());
            h.messages.push((MSG_LINK, l));
        }
        h.messages
            .push((MSG_ATTRIBUTE_INFO, attribute_info(attrs.len())));
        for a in attrs {
            h.messages.push((MSG_ATTRIBUTE, attribute(a, addr, &[])));
        }
        h.encode()
    };
    let group_attrs = |path: &str| {
        f.group_attrs
            .iter()
            .find(|(p, _)| p.trim_matches('/') == path)
            .map_or(&[][..], |(_, a)| a.as_slice())
    };
    let build = |addr: &Addresses| -> (Vec<u8>, Vec<Vec<u8>>, Vec<Vec<u8>>) {
        let root = group_header("", &f.attrs, addr);
        let group_headers: Vec<Vec<u8>> = groups
            .iter()
            .map(|g| group_header(g, group_attrs(g), addr))
            .collect();
        let mut headers = Vec::new();
        for (i, d) in f.datasets.iter().enumerate() {
            let mut h = Header {
                messages: Vec::new(),
            };
            reference_count(&d.name, &mut h);
            h.messages.push((
                MSG_DATASPACE,
                dataspace_with_max(d.shape.as_deref(), d.max_shape.as_deref()),
            ));
            h.messages.push((MSG_DATATYPE, datatype(&d.dtype)));
            let chunked = stored[i].is_some();
            // Fill value: allocated late (contiguous) or incrementally (chunked), written if set.
            let mut fv = vec![3, (if chunked { 3 } else { 2 }) | (2 << 2)];
            if d.fill_is_explicit {
                fv[1] |= 0x20;
                fv.extend_from_slice(&narrow::<u32>(d.fill.len(), "fill value").to_le_bytes());
                fv.extend_from_slice(&d.fill);
            }
            h.messages.push((MSG_FILL_VALUE, fv));
            let mut layout = vec![3];
            match (&d.storage.chunks, chunked) {
                (Some(c), true) => {
                    layout.push(2);
                    layout.push(narrow::<u8>(c.len() + 1, "chunk rank"));
                    layout.extend_from_slice(&addr.data[i].to_le_bytes());
                    for x in c {
                        layout.extend_from_slice(
                            &narrow::<u32>(*x as usize, "chunk dimension").to_le_bytes(),
                        );
                    }
                    layout.extend_from_slice(&d.dtype.size().to_le_bytes());
                }
                _ => {
                    layout.push(1);
                    let n: u64 = d.shape.as_ref().map_or(1, |s| s.iter().product());
                    let address = if d.data.is_empty() {
                        UNDEF
                    } else {
                        addr.data[i]
                    };
                    layout.extend_from_slice(&address.to_le_bytes());
                    layout.extend_from_slice(&(n * d.dtype.size() as u64).to_le_bytes());
                }
            }
            h.messages.push((MSG_LAYOUT, layout));
            if chunked && let Some(level) = d.storage.deflate {
                // Shuffle (its parameter: the element size), then deflate; both optional.
                let mut p = vec![2, if d.storage.shuffle { 2 } else { 1 }];
                let filters = [(2u16, d.dtype.size()), (1, level)];
                let start = usize::from(!d.storage.shuffle);
                for &(id, cd) in &filters[start..] {
                    p.extend_from_slice(&id.to_le_bytes());
                    p.extend_from_slice(&1u16.to_le_bytes());
                    p.extend_from_slice(&1u16.to_le_bytes());
                    p.extend_from_slice(&cd.to_le_bytes());
                }
                h.messages.push((MSG_FILTERS, p));
            }
            h.messages
                .push((MSG_ATTRIBUTE_INFO, attribute_info(d.attrs.len())));
            for (ai, a) in d.attrs.iter().enumerate() {
                h.messages
                    .push((MSG_ATTRIBUTE, attribute(a, addr, &heap_id(i, ai))));
            }
            headers.push(h.encode());
        }
        (root, group_headers, headers)
    };

    let n = f.datasets.len();
    let placeholder = Addresses {
        groups: vec![0; groups.len()],
        datasets: vec![0; n],
        heap: 0,
        data: vec![0; n],
    };
    let (root, group_headers, headers) = build(&placeholder);
    let mut at = 48 + root.len() as u64;
    let mut group_addrs = Vec::with_capacity(groups.len());
    for h in &group_headers {
        group_addrs.push(at);
        at += h.len() as u64;
    }
    let mut dataset_addrs = Vec::with_capacity(n);
    for h in &headers {
        dataset_addrs.push(at);
        at += h.len() as u64;
    }
    let heap_addr = if heap_objects.is_empty() { UNDEF } else { at };
    if !heap_objects.is_empty() {
        at += (16 + heap_objects.len() * 24).max(GLOBAL_HEAP_SIZE) as u64;
    }
    // Raw data: contiguous values, or chunks followed by their B-tree.
    let mut data_addrs = vec![UNDEF; n];
    // Borrowed where possible: copying every chunk and contiguous array here was a visible share
    // of the encode time.
    let mut raw: Vec<(u64, std::borrow::Cow<[u8]>)> = Vec::new();
    for (i, d) in f.datasets.iter().enumerate() {
        match &stored[i] {
            Some(chunks) => {
                let mut index = Vec::with_capacity(chunks.len());
                for (offsets, bytes) in chunks.iter() {
                    index.push((
                        offsets.clone(),
                        narrow(bytes.len(), "stored chunk size"),
                        at,
                    ));
                    raw.push((at, std::borrow::Cow::Borrowed(bytes.as_slice())));
                    at += bytes.len() as u64;
                }
                let chunk = d.storage.chunks.clone().unwrap_or_default();
                let (nodes, root_addr) = btree(&index, &chunk, at);
                for (addr, b) in nodes {
                    at = at.max(addr + b.len() as u64);
                    raw.push((addr, std::borrow::Cow::Owned(b)));
                }
                data_addrs[i] = root_addr;
            }
            None if !d.data.is_empty() => {
                data_addrs[i] = at;
                raw.push((at, std::borrow::Cow::Borrowed(d.data.as_slice())));
                at += d.data.len() as u64;
            }
            None => {}
        }
    }
    let addr = Addresses {
        groups: group_addrs,
        datasets: dataset_addrs,
        heap: heap_addr,
        data: data_addrs,
    };
    let (root, group_headers, headers) = build(&addr);
    let eof = at;

    let mut out = Vec::with_capacity(eof as usize);
    out.extend_from_slice(b"\x89HDF\r\n\x1a\n");
    out.extend_from_slice(&[2, 8, 8, 0]);
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&UNDEF.to_le_bytes());
    out.extend_from_slice(&eof.to_le_bytes());
    out.extend_from_slice(&48u64.to_le_bytes());
    let sum = hdf5_reader::checksum::jenkins_lookup3(&out);
    out.extend_from_slice(&sum.to_le_bytes());
    out.extend_from_slice(&root);
    for h in group_headers.iter().chain(&headers) {
        out.extend_from_slice(h);
    }
    if !heap_objects.is_empty() {
        let size = (16 + heap_objects.len() * 24).max(GLOBAL_HEAP_SIZE);
        let start = out.len();
        out.extend_from_slice(b"GCOL");
        out.extend_from_slice(&[1, 0, 0, 0]);
        out.extend_from_slice(&(size as u64).to_le_bytes());
        for (i, (di, ai, e)) in heap_objects.iter().enumerate() {
            let target = match &f.datasets[*di].attrs[*ai].values {
                Values::DimensionList(list) => list[*e],
                _ => 0,
            };
            out.extend_from_slice(&narrow::<u16>(i + 1, "global heap object").to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&[0; 4]);
            out.extend_from_slice(&8u64.to_le_bytes());
            out.extend_from_slice(&addr.datasets[target].to_le_bytes());
        }
        // The free space: an object of index 0 spanning the rest of the collection.
        let free = size - (out.len() - start);
        if free >= 16 {
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&[0; 4]);
            out.extend_from_slice(&(free as u64).to_le_bytes());
        }
        out.resize(start + size, 0);
    }
    raw.sort_by_key(|(a, _)| *a);
    for (a, b) in raw {
        out.resize(a as usize, 0);
        out.extend_from_slice(&b);
    }
    out.resize(eof as usize, 0);
    out
}

#[cfg(test)]
mod limit_tests {
    //! `validate` must refuse, with an error, every file whose metadata would make `encode`
    //! overflow, exhaust memory or panic. Each test builds only metadata (no payload).
    use super::*;

    fn probe(name: &str, dtype: H5Type, shape: Option<Vec<u64>>) -> Attr {
        Attr {
            name: name.into(),
            dtype,
            shape,
            values: Values::Bytes(Vec::new()),
        }
    }

    fn file_with_attr(a: Attr) -> File {
        File {
            attrs: vec![a],
            ..Default::default()
        }
    }

    const U8: H5Type = H5Type::Int {
        size: 1,
        signed: false,
    };
    const U64: H5Type = H5Type::Int {
        size: 8,
        signed: false,
    };

    #[test]
    fn attribute_shape_product_overflow_is_refused() {
        // u64::MAX * 2 overflows the element count itself.
        let f = file_with_attr(probe("a", U64, Some(vec![u64::MAX, 2])));
        let e = validate(&f).expect_err("overflowing shape must be refused, not panic");
        assert!(e.to_string().contains("shape"), "{e}");
    }

    #[test]
    fn attribute_shape_times_element_size_overflow_is_refused() {
        // The element count fits in u64, but times the 8-byte element size it does not.
        let f = file_with_attr(probe("a", U64, Some(vec![u64::MAX / 4 + 1])));
        validate(&f).expect_err("count * size overflow must be refused, not panic");
    }

    #[test]
    fn attribute_shape_too_large_to_allocate_is_refused_before_resize() {
        // 2^40 one-byte elements: no overflow, but `resize` would try to allocate 1 TiB.
        let f = file_with_attr(probe("a", U8, Some(vec![1 << 40])));
        let e = validate(&f).expect_err("an unallocatable attribute must be refused");
        assert!(e.to_string().contains("65535"), "{e}");
    }

    #[test]
    fn dataset_shape_overflow_is_refused() {
        let f = File {
            datasets: vec![Dataset {
                name: "d".into(),
                dtype: U64,
                shape: Some(vec![u64::MAX, 2]),
                max_shape: None,
                data: Vec::new(),
                raw_chunks: None,
                fill: Vec::new(),
                fill_is_explicit: false,
                storage: Storage::default(),
                attrs: Vec::new(),
            }],
            ..Default::default()
        };
        validate(&f).expect_err("a dataset whose byte size overflows u64 must be refused");
    }

    /// 65535 attributes, each as large as one object header message may be: every attribute
    /// passes its own 65535-byte check and the count passes `<= 65535`, yet the header body is
    /// 65535 * (65535 + 6) = 4_295_229_435 bytes, which does not fit `Header::encode`'s u32.
    #[test]
    fn header_body_beyond_u32_is_refused() {
        let name = |i: usize| format!("a{i:05}");
        let sized = |n: u64| probe(&name(0), U8, Some(vec![n]));
        let message = |n: u64| attribute(&sized(n), &placeholder_addresses(), &[]).len();
        let n = 65_535 - (message(0) as u64);
        assert_eq!(
            message(n),
            65_535,
            "the probe attribute is exactly one maximal message"
        );
        let attrs = (0..65_535)
            .map(|i| probe(&name(i), U8, Some(vec![n])))
            .collect();
        let f = File {
            attrs,
            ..Default::default()
        };
        let e = validate(&f).expect_err("the object header body exceeds u32::MAX");
        assert!(e.to_string().contains("object header body"), "{e}");
    }

    fn placeholder_addresses() -> Addresses {
        Addresses {
            groups: Vec::new(),
            datasets: Vec::new(),
            heap: 0,
            data: Vec::new(),
        }
    }
}
