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

    /// Exact encoded byte length of this datatype message without allocating.
    pub(crate) fn encoded_len(&self) -> usize {
        match self {
            Self::Int { .. } => 12,
            Self::Float { .. } => 20,
            Self::Str { .. } | Self::Ref => 8,
            Self::RefVlen => 16,
            Self::RefList => 48,
            Self::Encoded { message, .. } => message.len(),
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

/// The number of chunks of a materialized dataset of `chunk` dimensions.
/// Returns `0` for unwritten payloads or shapes with any zero extent.
fn chunk_count(d: &Dataset, chunk: &[u64]) -> usize {
    if d.data.is_empty() {
        return 0;
    }
    let Some(shape) = d.shape.as_deref() else {
        return 0;
    };
    limits::chunk_grid_count(shape, chunk)
        .and_then(limits::allocatable_len)
        .expect("invalid chunk grid; call writer::validate before encode")
}

/// A dataset's chunk at row-major chunk `index`: its origin and its stored (filtered) bytes.
fn chunk_at(d: &Dataset, chunk: &[u64], index: usize) -> Chunk {
    let shape = d
        .shape
        .as_deref()
        .expect("chunked dataset requires a shape; call writer::validate before encode");
    let esize = d.dtype.size() as usize;
    let rank = shape.len();
    let chunk_len: usize = limits::element_count(chunk)
        .and_then(limits::allocatable_len)
        .expect("chunk element count overflow; call writer::validate before encode");
    let mut rest = index as u64;
    let mut origin = vec![0u64; rank];
    for i in (0..rank).rev() {
        let count = (shape[i] - 1) / chunk[i] + 1;
        origin[i] = (rest % count) * chunk[i];
        rest /= count;
    }
    // Fill the chunk, padding beyond the dataset's edges with the fill value.
    let fill: Vec<u8> = (0..esize)
        .map(|i| d.fill.get(i).copied().unwrap_or(0))
        .collect();
    let mut buf = fill.repeat(chunk_len);
    let inner = chunk[rank - 1] as usize;
    let rows = chunk_len / inner;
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
            && !d.data.is_empty()
        {
            let count = chunk_count(d, c);
            if count > 0 {
                jobs.extend((0..count).map(|k| (i, k)));
                raw = raw.saturating_add(d.data.len());
            }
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
/// address, failing cleanly on any address or key overflow.
fn btree(
    chunks: &[(Vec<u64>, u32, u64)],
    chunk: &[u64],
    at: u64,
) -> Result<(Vec<(u64, Vec<u8>)>, u64)> {
    if chunks.is_empty() {
        return Ok((Vec::new(), UNDEF));
    }
    let rank = chunk.len();
    let node_size = limits::btree_node_size(rank)
        .ok_or_else(|| Error::new("chunk B-tree node size overflows u64"))?;
    let node_size_usize = limits::allocatable_len(node_size)
        .ok_or_else(|| Error::new("chunk B-tree node size exceeds allocatable capacity"))?;
    // An entry: its key (offsets and stored size), its child, and where its last chunk ends (the
    // right key of a node ending with it).
    struct Entry {
        offsets: Vec<u64>,
        size: u32,
        child: u64,
        end: Vec<u64>,
    }
    let mut entries: Vec<Entry> = Vec::with_capacity(chunks.len());
    for (o, size, addr) in chunks {
        if o.len() != rank {
            return Err(Error::new(format!(
                "chunk offset rank ({}) does not match chunk rank ({rank})",
                o.len()
            )));
        }
        let mut end = Vec::with_capacity(rank);
        for (&a, &b) in o.iter().zip(chunk) {
            end.push(
                a.checked_add(b)
                    .ok_or_else(|| Error::new("chunk right-key offset overflows u64"))?,
            );
        }
        entries.push(Entry {
            offsets: o.clone(),
            size: *size,
            child: *addr,
            end,
        });
    }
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
            let offset = (i as u64)
                .checked_mul(node_size)
                .ok_or_else(|| Error::new("chunk B-tree level size overflows u64"))?;
            let addr = limits::file_offset_add(next, offset)
                .ok_or_else(|| Error::new("chunk B-tree node address overflows u64"))?;
            let mut b = b"TREE".to_vec();
            b.extend_from_slice(&[1, level]);
            b.extend_from_slice(&narrow::<u16>(g.len(), "B-tree node entries").to_le_bytes());
            let left = if i == 0 { UNDEF } else { addr - node_size };
            let right = if i as u64 + 1 == n_nodes {
                UNDEF
            } else {
                limits::file_offset_add(addr, node_size)
                    .ok_or_else(|| Error::new("chunk B-tree sibling address overflows u64"))?
            };
            b.extend_from_slice(&left.to_le_bytes());
            b.extend_from_slice(&right.to_le_bytes());
            for e in g.iter() {
                key(&mut b, e.size, &e.offsets);
                b.extend_from_slice(&e.child.to_le_bytes());
            }
            let last = &g[g.len() - 1];
            key(&mut b, 0, &last.end);
            b.resize(node_size_usize, 0);
            nodes.push((addr, b));
            parents.push(Entry {
                offsets: g[0].offsets.clone(),
                size: g[0].size,
                child: addr,
                end: last.end.clone(),
            });
        }
        let level_bytes = n_nodes
            .checked_mul(node_size)
            .ok_or_else(|| Error::new("chunk B-tree total size overflows u64"))?;
        next = limits::file_offset_add(next, level_bytes)
            .ok_or_else(|| Error::new("chunk B-tree end offset overflows u64"))?;
        if parents.len() == 1 {
            return Ok((nodes, parents[0].child));
        }
        entries = parents;
        level = level
            .checked_add(1)
            .ok_or_else(|| Error::new("chunk B-tree depth exceeds 255"))?;
    }
}

/// Fixed message lengths emitted by `group_header` and dataset headers.
const MSG_REF_COUNT_LEN: u64 = 5;
const MSG_LINK_INFO_LEN: u64 = 26;
const MSG_GROUP_INFO_LEN: u64 = 2;
const MSG_ATTRIBUTE_INFO_LEN: u64 = 20;
const MSG_CONTIGUOUS_LAYOUT_LEN: u64 = 18;
const SUPERBLOCK_LEN: u64 = 48;

/// Accumulates fixed group messages (`reference_count`, `MSG_LINK_INFO`, `MSG_GROUP_INFO`,
/// `MSG_ATTRIBUTE_INFO`) and all direct links of one group through [`limits::header_body_add`],
/// returning the header body length before attributes. Fails closed even for link-only groups
/// with zero attributes.
fn group_non_attribute_body(
    owner: &str,
    has_ref_count: bool,
    link_name_lens: impl IntoIterator<Item = usize>,
) -> Result<u64> {
    let mut body = 0u64;
    if has_ref_count {
        body = limits::header_body_add(body, MSG_REF_COUNT_LEN).ok_or_else(|| {
            Error::new(format!(
                "{owner}: object header body exceeds the {} bytes its 32-bit size field holds",
                limits::MAX_HEADER_BODY_LEN
            ))
        })?;
    }
    for fixed in [
        MSG_LINK_INFO_LEN,
        MSG_GROUP_INFO_LEN,
        MSG_ATTRIBUTE_INFO_LEN,
    ] {
        body = limits::header_body_add(body, fixed).ok_or_else(|| {
            Error::new(format!(
                "{owner}: object header body exceeds the {} bytes its 32-bit size field holds",
                limits::MAX_HEADER_BODY_LEN
            ))
        })?;
    }
    for name_len in link_name_lens {
        let link_len = limits::link_message_len(name_len).ok_or_else(|| {
            Error::new(format!(
                "{owner}: link name of {name_len} bytes exceeds 255"
            ))
        })?;
        body = limits::header_body_add(body, link_len).ok_or_else(|| {
            Error::new(format!(
                "{owner}: object header body exceeds the {} bytes its 32-bit size field \
                 holds (links alone overflow u32)",
                limits::MAX_HEADER_BODY_LEN
            ))
        })?;
    }
    Ok(body)
}

fn validate_reference_attr(owner: &str, attr: &Attr, dtype: H5Type, count: usize) -> Result<()> {
    if attr.dtype != dtype
        && !matches!(&attr.dtype, H5Type::Encoded { message, width }
            if *width == dtype.size() && *message == datatype(&dtype))
    {
        return Err(Error::new(format!(
            "{owner}@{}: structured reference values require datatype {dtype:?}",
            attr.name
        )));
    }
    if limits::element_count(attr.shape.as_deref().unwrap_or_default()) != Some(count as u64) {
        return Err(Error::new(format!(
            "{owner}@{}: {count} structured reference values do not match attribute shape {:?}",
            attr.name, attr.shape
        )));
    }
    Ok(())
}

/// Validates an owner's attribute list without allocating candidate messages and accumulates
/// each exact message size onto `starting_body`, returning the final header body length.
fn validate_owner_attrs(
    owner: &str,
    attrs: &[Attr],
    starting_body: u64,
    allow_dimension_list: bool,
    datasets: &[Dataset],
    heap_objects: &mut usize,
) -> Result<u64> {
    if attrs.len() > usize::from(u16::MAX) {
        return Err(Error::new(format!(
            "{owner}: {} attributes exceed the 65535 an object header counts",
            attrs.len()
        )));
    }
    let n_datasets = datasets.len();
    let mut body = starting_body;
    for a in attrs {
        let ds_len = limits::dataspace_message_len(a.shape.as_deref().map(<[u64]>::len), false)
            .ok_or_else(|| Error::new(format!("{owner}@{}: attribute rank exceeds 255", a.name)))?;
        // Borrowed datatype length and name length are checked before any allocation.
        let datatype_len = a.dtype.encoded_len();
        if a.name.len() >= usize::from(u16::MAX) || datatype_len > usize::from(u16::MAX) {
            return Err(Error::new(format!(
                "{owner}@{}: attribute name ({} bytes) or datatype ({datatype_len} bytes) \
                 exceeds the 65535 an attribute message field holds",
                a.name,
                a.name.len()
            )));
        }
        let values_len = match &a.values {
            Values::Bytes(b) => {
                let padded = limits::shape_byte_len(a.dtype.size(), a.shape.as_deref());
                if padded.is_none_or(|n| n > limits::MAX_MESSAGE_LEN) {
                    return Err(Error::new(format!(
                        "{owner}@{}: attribute shape {:?} of {}-byte elements overflows or \
                         exceeds the 65535 bytes an object header message holds",
                        a.name,
                        a.shape,
                        a.dtype.size()
                    )));
                }
                if b.len() as u64 > limits::MAX_MESSAGE_LEN {
                    return Err(Error::new(format!(
                        "{owner}@{}: attribute values of {} bytes exceed the 65535 an object \
                         header message holds",
                        a.name,
                        b.len()
                    )));
                }
                limits::attr_bytes_values_len(b.len(), a.dtype.size(), a.shape.as_deref())
                    .ok_or_else(|| {
                        Error::new(format!(
                            "{owner}@{}: {} attribute value bytes exceed the dataspace size of {} bytes",
                            a.name,
                            b.len(),
                            padded.expect("validated attribute shape")
                        ))
                    })?
            }
            Values::DimensionList(targets) => {
                if !allow_dimension_list {
                    return Err(Error::new(format!(
                        "{owner}@{}: dimension-list attributes are only supported on datasets",
                        a.name
                    )));
                }
                validate_reference_attr(owner, a, H5Type::RefVlen, targets.len())?;
                for &target in targets {
                    if target >= n_datasets {
                        return Err(Error::new(format!(
                            "{owner}@{}: dimension-list target index {target} is out of bounds \
                             for {n_datasets} datasets",
                            a.name
                        )));
                    }
                }
                *heap_objects = limits::heap_objects_add(*heap_objects, targets.len());
                if limits::heap_objects_exceed(*heap_objects) {
                    return Err(Error::new(format!(
                        "{} dimension-list references exceed the 65534 one global heap holds",
                        *heap_objects
                    )));
                }
                let len = limits::record_array_len(targets.len(), limits::REF_VLEN_RECORD_LEN)
                    .ok_or_else(|| {
                        Error::new(format!(
                            "{owner}@{}: dimension-list values overflow 64 bits",
                            a.name
                        ))
                    })?;
                if len > limits::MAX_MESSAGE_LEN {
                    return Err(Error::new(format!(
                        "{owner}@{}: dimension-list of {len} bytes exceeds the 65535 an object \
                         header message holds",
                        a.name
                    )));
                }
                len
            }
            Values::ReferenceList(refs) => {
                validate_reference_attr(owner, a, H5Type::RefList, refs.len())?;
                for &(ds, dim) in refs {
                    let Some(target) = datasets.get(ds) else {
                        return Err(Error::new(format!(
                            "{owner}@{}: reference-list target index {ds} is out of bounds for \
                             {n_datasets} datasets",
                            a.name
                        )));
                    };
                    let rank = target.shape.as_deref().map_or(0, <[u64]>::len);
                    if u64::from(dim) >= rank as u64 {
                        return Err(Error::new(format!(
                            "{owner}@{}: reference-list dimension {dim} is out of bounds for \
                             dataset {} of rank {rank}",
                            a.name, target.name
                        )));
                    }
                }
                let len = limits::record_array_len(refs.len(), limits::REF_LIST_RECORD_LEN)
                    .ok_or_else(|| {
                        Error::new(format!(
                            "{owner}@{}: reference-list values overflow 64 bits",
                            a.name
                        ))
                    })?;
                if len > limits::MAX_MESSAGE_LEN {
                    return Err(Error::new(format!(
                        "{owner}@{}: reference-list of {len} bytes exceeds the 65535 an object \
                         header message holds",
                        a.name
                    )));
                }
                len
            }
        };
        let size = limits::attribute_message_len(a.name.len(), datatype_len, ds_len, values_len)
            .ok_or_else(|| {
                Error::new(format!(
                    "{owner}@{}: attribute message exceeds the 65535 an object header message \
                     holds",
                    a.name
                ))
            })?;
        body = limits::header_body_add(body, size).ok_or_else(|| {
            Error::new(format!(
                "{owner}: object header body exceeds the {} bytes its 32-bit size field \
                 holds (reached at attribute {})",
                limits::MAX_HEADER_BODY_LEN,
                a.name
            ))
        })?;
    }
    let total = limits::header_total_len(body).ok_or_else(|| {
        Error::new(format!(
            "{owner}: object header body exceeds the {} bytes its 32-bit size field holds",
            limits::MAX_HEADER_BODY_LEN
        ))
    })?;
    if limits::allocatable_len(total).is_none() {
        return Err(Error::new(format!(
            "{owner}: object header of {total} bytes exceeds allocatable capacity"
        )));
    }
    Ok(body)
}

/// Header-level and structural limits of the format that [`encode`] relies on. Returns the first
/// object that does not fit, by name, so that a file is refused before anything is written or
/// allocated instead of being truncated or aborting the encoder.
///
/// Only metadata and present payload lengths are examined (attributes, names, ranks, chunk
/// shapes, reference targets, header bodies, cumulative offsets), so it can run on an image read
/// without its payload; materialized payloads and copied chunks are validated when present.
pub fn validate(f: &File) -> Result<()> {
    let eof = validated_file_size(f)?;
    if limits::allocatable_len(eof).is_none() {
        return Err(Error::new(format!(
            "file size of {eof} bytes exceeds allocatable byte vector capacity"
        )));
    }
    Ok(())
}

/// Validates the structure and returns the file size bound, including worst-case filter expansion.
fn validated_file_size(f: &File) -> Result<u64> {
    use std::collections::{HashMap, HashSet};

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

    let groups = group_paths(f);
    for (path, _) in &f.group_attrs {
        link(path)?;
    }
    let mut group_links: HashMap<&str, HashSet<&str>> = HashMap::with_capacity(groups.len() + 1);
    group_links.insert("", HashSet::new());
    for group in &groups {
        group_links.insert(group, HashSet::new());
    }
    for path in groups
        .iter()
        .map(String::as_str)
        .chain(f.datasets.iter().map(|d| d.name.as_str()))
        .chain(f.hard_links.iter().map(|(alias, _)| alias.as_str()))
    {
        link(path)?;
        let (parent, name) = split_path(path);
        let names = group_links.get_mut(parent).ok_or_else(|| {
            Error::new(format!("{path}: parent group {parent} is not in the file"))
        })?;
        if !names.insert(name) {
            return Err(Error::new(format!(
                "{path}: duplicate link name {name:?} in group {parent:?}"
            )));
        }
    }

    // Validate hard-link targets and per-target reference counts.
    let mut ref_counts: HashMap<&str, usize> = HashMap::new();
    for (alias, target) in &f.hard_links {
        if !groups.contains(target) && !f.datasets.iter().any(|d| &d.name == target) {
            return Err(Error::new(format!(
                "hard link {alias} points to {target}, which is not in the file"
            )));
        }
        let count = ref_counts.entry(target.as_str()).or_insert(0);
        *count = count
            .checked_add(1)
            .ok_or_else(|| Error::new(format!("{target}: hard link count overflows usize")))?;
        if count
            .checked_add(1)
            .and_then(|c| u32::try_from(c).ok())
            .is_none()
        {
            return Err(Error::new(format!(
                "{target}: hard link count exceeds 32 bits"
            )));
        }
    }

    let mut heap_objects = 0usize;
    let mut eof = SUPERBLOCK_LEN;

    // Validate root group header (even if it has zero attributes).
    let root_base = group_non_attribute_body(
        "/",
        ref_counts.contains_key(""),
        group_links
            .remove("")
            .unwrap_or_default()
            .into_iter()
            .map(str::len),
    )?;
    let root_body = validate_owner_attrs(
        "/",
        &f.attrs,
        root_base,
        false,
        &f.datasets,
        &mut heap_objects,
    )?;
    let root_total = limits::header_total_len(root_body).expect("validated header body");
    eof = limits::file_offset_add(eof, root_total)
        .ok_or_else(|| Error::new("file size overflows 64 bits"))?;

    // Validate every subgroup header in `groups` (including link-only groups with zero attributes).
    let group_attrs_for = |path: &str| {
        f.group_attrs
            .iter()
            .find(|(p, _)| p.trim_matches('/') == path)
            .map_or(&[][..], |(_, a)| a.as_slice())
    };
    for g in &groups {
        let base = group_non_attribute_body(
            g,
            ref_counts.contains_key(g.as_str()),
            group_links
                .remove(g.as_str())
                .unwrap_or_default()
                .into_iter()
                .map(str::len),
        )?;
        let body = validate_owner_attrs(
            g,
            group_attrs_for(g),
            base,
            false,
            &f.datasets,
            &mut heap_objects,
        )?;
        let total = limits::header_total_len(body).expect("validated header body");
        eof = limits::file_offset_add(eof, total)
            .ok_or_else(|| Error::new("file size overflows 64 bits"))?;
    }
    // Also validate any `f.group_attrs` entries that were shadowed or targeted root (e.g. `""` or
    // duplicate paths) so invalid attributes there are never silently accepted.
    for (idx, (path, attrs)) in f.group_attrs.iter().enumerate() {
        let trimmed = path.trim_matches('/');
        let first = f
            .group_attrs
            .iter()
            .position(|(p, _)| p.trim_matches('/') == trimmed);
        if trimmed.is_empty() || first != Some(idx) {
            let _ = validate_owner_attrs(path, attrs, 0, false, &f.datasets, &mut heap_objects)?;
        }
    }

    // Validate every dataset: metadata, layout/chunking/payload, exact header body, and data size.
    for d in &f.datasets {
        if [d.shape.as_ref(), d.max_shape.as_ref()]
            .into_iter()
            .flatten()
            .any(|s| s.len() > usize::from(u8::MAX))
        {
            return Err(Error::new(format!("{}: dataset rank exceeds 255", d.name)));
        }
        if let (Some(shape), Some(max_shape)) = (&d.shape, &d.max_shape) {
            if shape.len() != max_shape.len() {
                return Err(Error::new(format!(
                    "{}: max_shape rank ({}) does not match dataset rank ({})",
                    d.name,
                    max_shape.len(),
                    shape.len()
                )));
            }
            for (axis, (&extent, &max)) in shape.iter().zip(max_shape).enumerate() {
                if extent > max {
                    return Err(Error::new(format!(
                        "{}: dataset extent {extent} on axis {axis} exceeds max_shape extent {max}",
                        d.name
                    )));
                }
            }
        }
        let datatype_len = d.dtype.encoded_len();
        // The encoder writes the fill bytes only for an explicit fill value (a file without
        // one reads back as `width` zero bytes with `fill_is_explicit` unset), so only an
        // explicit fill value counts against the message size.
        let fill = if d.fill_is_explicit { d.fill.len() } else { 0 };
        if datatype_len > usize::from(u16::MAX) || fill > usize::from(u16::MAX) - 16 {
            return Err(Error::new(format!(
                "{}: datatype ({datatype_len} bytes) or fill value ({fill} bytes) exceeds the \
                 65535 an object header message holds",
                d.name
            )));
        }

        // Exact dataset non-attribute header messages.
        let mut ds_body = 0u64;
        let add_ds_msg = |body: &mut u64, len: u64| -> Result<()> {
            *body = limits::header_body_add(*body, len).ok_or_else(|| {
                Error::new(format!(
                    "{}: object header body exceeds the {} bytes its 32-bit size field holds",
                    d.name,
                    limits::MAX_HEADER_BODY_LEN
                ))
            })?;
            Ok(())
        };
        if ref_counts.contains_key(d.name.as_str()) {
            add_ds_msg(&mut ds_body, MSG_REF_COUNT_LEN)?;
        }
        let dataspace_len = limits::dataspace_message_len(
            d.shape.as_deref().map(<[u64]>::len),
            d.shape.is_some() && d.max_shape.is_some(),
        )
        .ok_or_else(|| Error::new(format!("{}: dataset rank exceeds 255", d.name)))?;
        add_ds_msg(&mut ds_body, dataspace_len)?;
        add_ds_msg(&mut ds_body, datatype_len as u64)?;
        let fill_msg_len = if d.fill_is_explicit {
            6u64 + (d.fill.len() as u64)
        } else {
            2u64
        };
        add_ds_msg(&mut ds_body, fill_msg_len)?;

        if let Some(chunks) = &d.storage.chunks {
            let Some(shape) = d.shape.as_deref() else {
                return Err(Error::new(format!(
                    "{}: chunked dataset must have a non-scalar shape",
                    d.name
                )));
            };
            if chunks.is_empty() {
                return Err(Error::new(format!(
                    "{}: chunked dataset must have rank >= 1",
                    d.name
                )));
            }
            if chunks.len() != shape.len() {
                return Err(Error::new(format!(
                    "{}: chunk rank ({}) does not match dataset rank ({})",
                    d.name,
                    chunks.len(),
                    shape.len()
                )));
            }
            if chunks.len() >= usize::from(u8::MAX) {
                return Err(Error::new(format!("{}: chunk rank exceeds 254", d.name)));
            }
            if chunks.contains(&0) {
                return Err(Error::new(format!(
                    "{}: chunk dimensions {chunks:?} must all be nonzero",
                    d.name
                )));
            }
            let elements = limits::element_count(chunks);
            let raw = limits::shape_byte_len(d.dtype.size(), Some(chunks));
            // A filtered chunk can grow slightly past its raw size.
            let limit = u64::from(u32::MAX) - u64::from(u32::MAX) / 512 - 4096;
            let deflate_fits = d.storage.deflate.is_none()
                || raw
                    .and_then(|r| r.checked_add(r / 1000)?.checked_add(64))
                    .and_then(limits::allocatable_len)
                    .is_some();
            if chunks.iter().any(|&c| c > u64::from(u32::MAX))
                || raw.is_none_or(|r| r > limit || limits::allocatable_len(r).is_none())
                || !deflate_fits
                || elements.is_none_or(|e| limits::allocatable_len(e).is_none())
            {
                return Err(Error::new(format!(
                    "{}: chunk of {chunks:?} elements is too large for a 32-bit stored size",
                    d.name
                )));
            }

            // Chunked layout message: version(1)+class(1)+rank+1(1)+addr(8)+dims(4*rank)+elem(4).
            let layout_len = 15u64 + 4u64 * (chunks.len() as u64);
            add_ds_msg(&mut ds_body, layout_len)?;
            if d.storage.deflate.is_some() {
                let filters_len = if d.storage.shuffle { 22u64 } else { 12u64 };
                add_ds_msg(&mut ds_body, filters_len)?;
            }

            if let Some(raw_chunks) = &d.raw_chunks {
                if !d.data.is_empty() {
                    return Err(Error::new(format!(
                        "{}: chunked dataset provides both copied chunks and materialized data",
                        d.name
                    )));
                }
                if d.shape.as_deref().is_some_and(|s| s.contains(&0)) && !raw_chunks.is_empty() {
                    return Err(Error::new(format!(
                        "{}: zero-extent dataset cannot store copied chunks",
                        d.name
                    )));
                }
                for (offsets, bytes) in raw_chunks {
                    if offsets.len() != chunks.len() {
                        return Err(Error::new(format!(
                            "{}: stored chunk offset rank ({}) does not match chunk rank ({})",
                            d.name,
                            offsets.len(),
                            chunks.len()
                        )));
                    }
                    for (axis, ((&o, &c), &extent)) in
                        offsets.iter().zip(chunks).zip(shape).enumerate()
                    {
                        if o.checked_add(c).is_none() {
                            return Err(Error::new(format!(
                                "{}: stored chunk offset {o} + chunk dimension {c} overflows u64",
                                d.name
                            )));
                        }
                        if !o.is_multiple_of(c) || o >= extent {
                            return Err(Error::new(format!(
                                "{}: stored chunk offset {o} on axis {axis} must be aligned to \
                                 chunk dimension {c} and within dataset extent {extent}",
                                d.name
                            )));
                        }
                    }
                    if u32::try_from(bytes.len()).is_err() {
                        return Err(Error::new(format!(
                            "{}: stored chunk of {} bytes exceeds 32 bits",
                            d.name,
                            bytes.len()
                        )));
                    }
                    eof = limits::file_offset_add(eof, bytes.len() as u64)
                        .ok_or_else(|| Error::new("file size overflows 64 bits"))?;
                }
                let btree_bytes = limits::btree_total_bytes(raw_chunks.len() as u64, chunks.len())
                    .ok_or_else(|| {
                        Error::new(format!("{}: chunk B-tree size overflows 64 bits", d.name))
                    })?;
                eof = limits::file_offset_add(eof, btree_bytes)
                    .ok_or_else(|| Error::new("file size overflows 64 bits"))?;
            } else if !d.data.is_empty() {
                // Materialized chunked payload: validate byte length, chunk grid count, and
                // B-tree right-key offsets before scheduling or indexing `d.data`.
                let expected =
                    limits::shape_byte_len(d.dtype.size(), Some(shape)).ok_or_else(|| {
                        Error::new(format!(
                            "{}: dataset shape {:?} of {}-byte elements overflows the 64-bit \
                             byte size",
                            d.name,
                            d.shape,
                            d.dtype.size()
                        ))
                    })?;
                if d.data.len() as u64 != expected {
                    return Err(Error::new(format!(
                        "{}: chunked payload has {} bytes, expected {expected} for shape {:?}",
                        d.name,
                        d.data.len(),
                        shape
                    )));
                }
                let n_chunks = limits::chunk_grid_count(shape, chunks).ok_or_else(|| {
                    Error::new(format!(
                        "{}: chunk grid count overflows 64 bits for shape {shape:?} and chunks \
                         {chunks:?}",
                        d.name
                    ))
                })?;
                if limits::allocatable_len(n_chunks).is_none() {
                    return Err(Error::new(format!(
                        "{}: chunk count {n_chunks} exceeds allocatable capacity",
                        d.name
                    )));
                }
                if !limits::chunk_ends_fit(shape, chunks) {
                    return Err(Error::new(format!(
                        "{}: chunk end offset overflows 64 bits for shape {shape:?} and chunks \
                         {chunks:?}",
                        d.name
                    )));
                }
                let payload_bytes = limits::materialized_chunk_payload_len(
                    n_chunks,
                    raw.expect("validated chunk byte size"),
                    d.storage.deflate.is_some(),
                )
                .ok_or_else(|| {
                    Error::new(format!(
                        "{}: generated chunk payload size overflows 64 bits",
                        d.name
                    ))
                })?;
                eof = limits::file_offset_add(eof, payload_bytes)
                    .ok_or_else(|| Error::new("file size overflows 64 bits"))?;
                let btree_bytes =
                    limits::btree_total_bytes(n_chunks, chunks.len()).ok_or_else(|| {
                        Error::new(format!("{}: chunk B-tree size overflows 64 bits", d.name))
                    })?;
                eof = limits::file_offset_add(eof, btree_bytes)
                    .ok_or_else(|| Error::new("file size overflows 64 bits"))?;
            }
        } else {
            // Contiguous layout records `element count * element size` as a u64.
            let expected =
                limits::shape_byte_len(d.dtype.size(), d.shape.as_deref()).ok_or_else(|| {
                    Error::new(format!(
                        "{}: dataset shape {:?} of {}-byte elements overflows the 64-bit byte \
                         size",
                        d.name,
                        d.shape,
                        d.dtype.size()
                    ))
                })?;
            if !d.data.is_empty() {
                if d.data.len() as u64 != expected {
                    return Err(Error::new(format!(
                        "{}: contiguous payload has {} bytes, expected {expected} for shape {:?}",
                        d.name,
                        d.data.len(),
                        d.shape
                    )));
                }
                eof = limits::file_offset_add(eof, d.data.len() as u64)
                    .ok_or_else(|| Error::new("file size overflows 64 bits"))?;
            }
            add_ds_msg(&mut ds_body, MSG_CONTIGUOUS_LAYOUT_LEN)?;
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

        add_ds_msg(&mut ds_body, MSG_ATTRIBUTE_INFO_LEN)?;
        let ds_body = validate_owner_attrs(
            &d.name,
            &d.attrs,
            ds_body,
            true,
            &f.datasets,
            &mut heap_objects,
        )?;
        let ds_total = limits::header_total_len(ds_body).expect("validated header body");
        eof = limits::file_offset_add(eof, ds_total)
            .ok_or_else(|| Error::new("file size overflows 64 bits"))?;
    }

    if heap_objects > 0 {
        let heap_bytes = (16u64 + (heap_objects as u64) * 24).max(GLOBAL_HEAP_SIZE as u64);
        eof = limits::file_offset_add(eof, heap_bytes)
            .ok_or_else(|| Error::new("file size overflows 64 bits"))?;
    }
    Ok(eof)
}

/// [`validate`] then [`encode_checked`]: the bytes of a file, or why it cannot be written
/// faithfully.
pub fn try_encode(f: &File) -> Result<Vec<u8>> {
    validate(f)?;
    encode_checked(f)
}

/// Encodes a file. Lengths the format stores in narrow fields are checked, not truncated; call
/// [`validate`] first (or use [`try_encode`]) to get an error instead of a panic.
pub fn encode(f: &File) -> Vec<u8> {
    encode_checked(f).unwrap_or_else(|e| {
        panic!("file cannot be encoded ({e}); call writer::validate before encode")
    })
}

fn encode_checked(f: &File) -> Result<Vec<u8>> {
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
                        let dim = u32::try_from(*x).unwrap_or_else(|_| {
                            panic!(
                                "chunk dimension ({x}) does not fit u32; call writer::validate \
                                 before encode"
                            )
                        });
                        layout.extend_from_slice(&dim.to_le_bytes());
                    }
                    layout.extend_from_slice(&d.dtype.size().to_le_bytes());
                }
                _ => {
                    layout.push(1);
                    let byte_len = limits::shape_byte_len(d.dtype.size(), d.shape.as_deref())
                        .expect(
                            "contiguous dataset byte size overflows u64; call writer::validate \
                             before encode",
                        );
                    let address = if d.data.is_empty() {
                        UNDEF
                    } else {
                        addr.data[i]
                    };
                    layout.extend_from_slice(&address.to_le_bytes());
                    layout.extend_from_slice(&byte_len.to_le_bytes());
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
    let mut at = limits::file_offset_add(SUPERBLOCK_LEN, root.len() as u64)
        .ok_or_else(|| Error::new("file offset overflows 64 bits"))?;
    let mut group_addrs = Vec::with_capacity(groups.len());
    for h in &group_headers {
        group_addrs.push(at);
        at = limits::file_offset_add(at, h.len() as u64)
            .ok_or_else(|| Error::new("file offset overflows 64 bits"))?;
    }
    let mut dataset_addrs = Vec::with_capacity(n);
    for h in &headers {
        dataset_addrs.push(at);
        at = limits::file_offset_add(at, h.len() as u64)
            .ok_or_else(|| Error::new("file offset overflows 64 bits"))?;
    }
    let heap_addr = if heap_objects.is_empty() { UNDEF } else { at };
    if !heap_objects.is_empty() {
        let heap_bytes = (heap_objects.len() as u64)
            .checked_mul(24)
            .and_then(|n| n.checked_add(16))
            .map(|n| n.max(GLOBAL_HEAP_SIZE as u64))
            .ok_or_else(|| Error::new("global heap size overflows 64 bits"))?;
        at = limits::file_offset_add(at, heap_bytes)
            .ok_or_else(|| Error::new("file offset overflows 64 bits"))?;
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
                    let stored_len = u32::try_from(bytes.len()).map_err(|_| {
                        Error::new(format!(
                            "{}: stored chunk of {} bytes exceeds 32 bits",
                            d.name,
                            bytes.len()
                        ))
                    })?;
                    index.push((offsets.clone(), stored_len, at));
                    raw.push((at, std::borrow::Cow::Borrowed(bytes.as_slice())));
                    at = limits::file_offset_add(at, bytes.len() as u64)
                        .ok_or_else(|| Error::new("file offset overflows 64 bits"))?;
                }
                let chunk = d.storage.chunks.clone().unwrap_or_default();
                let (nodes, root_addr) = btree(&index, &chunk, at)?;
                for (addr, b) in nodes {
                    let end = limits::file_offset_add(addr, b.len() as u64)
                        .ok_or_else(|| Error::new("file offset overflows 64 bits"))?;
                    at = at.max(end);
                    raw.push((addr, std::borrow::Cow::Owned(b)));
                }
                data_addrs[i] = root_addr;
            }
            None if !d.data.is_empty() => {
                data_addrs[i] = at;
                raw.push((at, std::borrow::Cow::Borrowed(d.data.as_slice())));
                at = limits::file_offset_add(at, d.data.len() as u64)
                    .ok_or_else(|| Error::new("file offset overflows 64 bits"))?;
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
    let eof_usize = limits::allocatable_len(eof).ok_or_else(|| {
        Error::new(format!(
            "file size of {eof} bytes exceeds allocatable byte vector capacity"
        ))
    })?;

    let mut out = Vec::with_capacity(eof_usize);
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
        let a_usize = limits::allocatable_len(a).ok_or_else(|| {
            Error::new(format!(
                "raw offset {a} exceeds allocatable byte vector capacity"
            ))
        })?;
        out.resize(a_usize, 0);
        out.extend_from_slice(&b);
    }
    out.resize(eof_usize, 0);
    Ok(out)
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

    fn dataset(
        name: &str,
        dtype: H5Type,
        shape: Option<Vec<u64>>,
        chunks: Option<Vec<u64>>,
    ) -> Dataset {
        Dataset {
            name: name.into(),
            dtype,
            shape,
            max_shape: None,
            data: Vec::new(),
            raw_chunks: None,
            fill: Vec::new(),
            fill_is_explicit: false,
            storage: Storage {
                chunks,
                deflate: None,
                shuffle: false,
            },
            attrs: Vec::new(),
        }
    }

    #[test]
    fn dataset_shape_overflow_is_refused() {
        let f = File {
            datasets: vec![dataset("d", U64, Some(vec![u64::MAX, 2]), None)],
            ..Default::default()
        };
        validate(&f)
            .expect_err("a contiguous dataset whose byte size overflows u64 must be refused");
    }

    #[test]
    fn preflight_counts_generated_chunk_bytes_with_edge_padding() {
        let mut d = dataset("edge", U8, Some(vec![3, 3]), Some(vec![2, 2]));
        d.data = vec![0, 1, 2, 3, 4, 5, 6, 7, 8];
        let mut f = File {
            datasets: vec![d],
            ..Default::default()
        };
        let eof = validated_file_size(&f).unwrap();
        assert_eq!(eof, try_encode(&f).unwrap().len() as u64);
        f.datasets[0].data.clear();
        let empty_eof = validated_file_size(&f).unwrap();
        assert_eq!(
            eof - empty_eof,
            4 * 4 + limits::btree_total_bytes(4, 2).unwrap()
        );

        f.datasets[0].data = vec![0, 1, 2, 3, 4, 5, 6, 7, 8];
        f.datasets[0].storage.deflate = Some(1);
        assert!(validated_file_size(&f).unwrap() >= try_encode(&f).unwrap().len() as u64);
    }

    #[test]
    fn copied_chunks_and_materialized_data_are_mutually_exclusive() {
        let mut d = dataset("both", U8, Some(vec![2]), Some(vec![2]));
        d.data = vec![1, 2];
        d.raw_chunks = Some(Vec::new());
        let f = File {
            datasets: vec![d],
            ..Default::default()
        };
        let err = try_encode(&f).unwrap_err();
        assert!(
            err.to_string()
                .contains("both copied chunks and materialized data"),
            "{err}"
        );
    }

    #[test]
    fn copied_chunk_origins_must_be_aligned_and_inside_each_extent() {
        let d = dataset("copied", U8, Some(vec![3, 5]), Some(vec![2, 2]));
        let mut f = File {
            datasets: vec![d],
            ..Default::default()
        };
        for (offsets, axis) in [(vec![1, 2], 0), (vec![2, 6], 1)] {
            f.datasets[0].raw_chunks = Some(vec![(offsets, vec![0; 4])]);
            let err = try_encode(&f).unwrap_err();
            assert!(
                err.to_string()
                    .contains(&format!("on axis {axis} must be aligned")),
                "{err}"
            );
        }
        f.datasets[0].raw_chunks = Some(vec![(vec![2, 4], vec![0; 4])]);
        assert!(try_encode(&f).is_ok());
    }

    #[test]
    fn dataset_extents_must_fit_maximum_shape() {
        let mut d = dataset("extent", U8, Some(vec![2, 4]), None);
        d.max_shape = Some(vec![u64::MAX, 3]);
        let mut f = File {
            datasets: vec![d],
            ..Default::default()
        };
        let err = try_encode(&f).unwrap_err();
        assert!(
            err.to_string()
                .contains("extent 4 on axis 1 exceeds max_shape extent 3"),
            "{err}"
        );
        f.datasets[0].max_shape = Some(vec![u64::MAX, 4]);
        assert!(try_encode(&f).is_ok());
    }

    #[test]
    fn link_basenames_are_unique_within_their_parent_group() {
        let mut f = File {
            datasets: vec![
                dataset("a/item", U8, None, None),
                dataset("b/item", U8, None, None),
            ],
            ..Default::default()
        };
        assert!(try_encode(&f).is_ok());

        f.datasets.push(dataset("a/item", U8, None, None));
        let err = try_encode(&f).unwrap_err();
        assert!(
            err.to_string().contains("a/item: duplicate link name"),
            "{err}"
        );
        f.datasets.pop();

        f.hard_links.push(("a/item".into(), "b/item".into()));
        let err = try_encode(&f).unwrap_err();
        assert!(
            err.to_string().contains("a/item: duplicate link name"),
            "{err}"
        );
        f.hard_links.clear();

        f.hard_links.push(("a".into(), "b/item".into()));
        let err = try_encode(&f).unwrap_err();
        assert!(err.to_string().contains("a: duplicate link name"), "{err}");
    }

    #[test]
    fn a_hard_link_alias_requires_an_existing_parent() {
        let mut f = File {
            datasets: vec![dataset("target", U8, None, None)],
            hard_links: vec![("missing/alias".into(), "target".into())],
            ..Default::default()
        };
        let err = try_encode(&f).unwrap_err();
        assert!(
            err.to_string()
                .contains("parent group missing is not in the file"),
            "{err}"
        );
        f.group_attrs.push(("missing".into(), Vec::new()));
        assert!(try_encode(&f).is_ok());
    }

    #[test]
    fn structured_reference_attributes_require_matching_types_and_element_counts() {
        let mut f = File {
            datasets: vec![dataset("d", U8, Some(vec![2]), None)],
            ..Default::default()
        };
        for (dtype, values) in [
            (H5Type::RefVlen, Values::DimensionList(vec![0])),
            (H5Type::RefList, Values::ReferenceList(vec![(0, 0)])),
        ] {
            f.datasets[0].attrs = vec![Attr {
                name: "refs".into(),
                dtype: H5Type::Str { len: dtype.size() },
                shape: Some(vec![1]),
                values,
            }];
            let err = try_encode(&f).unwrap_err();
            assert!(err.to_string().contains("require datatype"), "{err}");

            f.datasets[0].attrs[0].dtype = H5Type::Encoded {
                width: dtype.size(),
                message: datatype(&dtype),
            };
            assert!(try_encode(&f).is_ok());

            f.datasets[0].attrs[0].dtype = dtype;
            f.datasets[0].attrs[0].shape = Some(vec![2]);
            let err = try_encode(&f).unwrap_err();
            assert!(
                err.to_string().contains("do not match attribute shape"),
                "{err}"
            );

            f.datasets[0].attrs[0].shape = Some(vec![1, 1]);
            assert!(try_encode(&f).is_ok());
        }
    }

    #[test]
    fn reference_list_dimension_is_checked_against_the_referenced_dataset() {
        let mut f = File {
            datasets: vec![
                dataset("scale", U8, Some(vec![2, 2]), None),
                dataset("data", U8, Some(vec![2]), None),
            ],
            ..Default::default()
        };
        f.datasets[0].attrs.push(Attr {
            name: "REFERENCE_LIST".into(),
            dtype: H5Type::RefList,
            shape: Some(vec![1]),
            values: Values::ReferenceList(vec![(1, 1)]),
        });
        let err = try_encode(&f).unwrap_err();
        assert!(
            err.to_string()
                .contains("dimension 1 is out of bounds for dataset data of rank 1"),
            "{err}"
        );
        f.datasets[0].attrs[0].values = Values::ReferenceList(vec![(1, 0)]);
        assert!(try_encode(&f).is_ok());
        f.datasets[1].shape = None;
        let err = try_encode(&f).unwrap_err();
        assert!(
            err.to_string()
                .contains("dimension 0 is out of bounds for dataset data of rank 0"),
            "{err}"
        );
    }

    #[test]
    fn attribute_bytes_cannot_exceed_the_dataspace_size() {
        let mut f = file_with_attr(Attr {
            name: "bytes".into(),
            dtype: U8,
            shape: Some(vec![2]),
            values: Values::Bytes(vec![1, 2, 3]),
        });
        let err = try_encode(&f).unwrap_err();
        assert!(
            err.to_string()
                .contains("3 attribute value bytes exceed the dataspace size of 2 bytes"),
            "{err}"
        );
        f.attrs[0].values = Values::Bytes(vec![1]);
        assert!(try_encode(&f).is_ok());
    }

    /// R1-B1: A chunked fill-only dataset (valid non-empty shape, empty `data`, `raw_chunks: None`)
    /// must validate and encode cleanly with an undefined B-tree root instead of panicking in `chunk_at`.
    #[test]
    fn chunked_fill_only_and_empty_extents_encode_without_panic() {
        let f = File {
            datasets: vec![
                dataset("fill_only", U8, Some(vec![1]), Some(vec![1])),
                dataset("empty_1d", U8, Some(vec![0]), Some(vec![1])),
                // Huge trailing axes with a zero extent must not overflow chunk_grid_count.
                dataset(
                    "empty_huge",
                    U8,
                    Some(vec![0, 1 << 32, 1 << 32]),
                    Some(vec![1, 1, 1]),
                ),
            ],
            ..Default::default()
        };
        validate(&f).expect("chunked fill-only and empty-extent datasets are valid");
        let bytes =
            try_encode(&f).expect("chunked fill-only and empty-extent datasets encode cleanly");
        assert!(bytes.starts_with(b"\x89HDF\r\n\x1a\n"));

        // Verify through the reader that the fill-only dataset preserves chunked layout and empty B-tree.
        let path =
            std::env::temp_dir().join(format!("fu-h5-r1b1-fill-only-{}.hdf", std::process::id()));
        let _ = std::fs::remove_file(&path);
        crate::write_new(&f, &path).expect("write_new succeeds for fill-only chunked dataset");
        let read = crate::image::read_image_passthrough(&path, &[]).expect("reader accepts output");
        let ds = read
            .datasets
            .iter()
            .find(|d| d.name == "fill_only")
            .expect("fill_only dataset present");
        assert_eq!(ds.shape, Some(vec![1]));
        assert_eq!(ds.storage.chunks, Some(vec![1]));
        assert_eq!(ds.raw_chunks, Some(Vec::new()));
        let _ = std::fs::remove_file(&path);
    }

    /// R1-B1: Invalid chunked metadata (zero chunk dim, mismatched rank, rank-0 / scalar chunked,
    /// wrong materialized payload length, bad raw_chunks offset rank or overflow) is refused cleanly.
    #[test]
    fn invalid_chunked_metadata_and_payloads_are_refused() {
        // Zero chunk dimension.
        let zero_chunk = File {
            datasets: vec![dataset("z", U8, Some(vec![4]), Some(vec![0]))],
            ..Default::default()
        };
        assert!(try_encode(&zero_chunk).is_err());

        // Mismatched chunk and shape ranks.
        let bad_rank = File {
            datasets: vec![dataset("r", U8, Some(vec![4]), Some(vec![2, 2]))],
            ..Default::default()
        };
        assert!(try_encode(&bad_rank).is_err());

        // Explicit rank-0 shape with empty chunks.
        let rank_zero = File {
            datasets: vec![dataset("r0", U8, Some(Vec::new()), Some(Vec::new()))],
            ..Default::default()
        };
        assert!(try_encode(&rank_zero).is_err());

        // Scalar dataset (`shape: None`) with chunks.
        let scalar_chunked = File {
            datasets: vec![dataset("sc", U8, None, Some(vec![1]))],
            ..Default::default()
        };
        assert!(try_encode(&scalar_chunked).is_err());

        // Materialized chunked payload shorter or longer than shape_byte_len.
        let mut short_payload = dataset("short", U8, Some(vec![4]), Some(vec![2]));
        short_payload.data = vec![1, 2];
        assert!(
            try_encode(&File {
                datasets: vec![short_payload],
                ..Default::default()
            })
            .is_err()
        );

        let mut empty_with_data = dataset("empty_data", U8, Some(vec![0, 4]), Some(vec![1, 2]));
        empty_with_data.data = vec![1];
        assert!(
            try_encode(&File {
                datasets: vec![empty_with_data],
                ..Default::default()
            })
            .is_err()
        );

        // Copied raw_chunks with wrong offset rank or overflowing right-key offset.
        let mut bad_raw_rank = dataset("raw_rank", U8, Some(vec![4]), Some(vec![2]));
        bad_raw_rank.raw_chunks = Some(vec![(vec![0, 0], vec![1, 2])]);
        assert!(
            try_encode(&File {
                datasets: vec![bad_raw_rank],
                ..Default::default()
            })
            .is_err()
        );

        let mut bad_raw_overflow = dataset("raw_ovf", U8, Some(vec![u64::MAX]), Some(vec![2]));
        bad_raw_overflow.raw_chunks = Some(vec![(vec![u64::MAX], vec![1, 2])]);
        assert!(
            try_encode(&File {
                datasets: vec![bad_raw_overflow],
                ..Default::default()
            })
            .is_err()
        );
    }

    /// R1-M1: Exact borrowed datatype and attribute sizing matches encoded lengths, rejects
    /// oversized `Values::Bytes` / `DimensionList` / `ReferenceList` without allocation, and
    /// rejects invalid dimension-list targets and root/group scope.
    #[test]
    fn attribute_sizing_and_dimension_list_targets_are_validated() {
        // Exact datatype length agreement across every variant.
        let types = [
            U8,
            U64,
            H5Type::Float { size: 4 },
            H5Type::Float { size: 8 },
            H5Type::Str { len: 12 },
            H5Type::Ref,
            H5Type::RefVlen,
            H5Type::RefList,
            H5Type::Encoded {
                message: vec![0x36, 0, 0, 0, 4, 0, 0, 0],
                width: 4,
            },
        ];
        for t in &types {
            assert_eq!(t.encoded_len(), datatype(t).len(), "mismatch for {t:?}");
        }

        // Exact attribute message length agreement across all Values variants.
        let ph = placeholder_addresses();
        let sample_attrs = [
            Attr {
                name: "b".into(),
                dtype: U64,
                shape: Some(vec![2]),
                values: Values::Bytes(vec![1, 2, 3]),
            },
            Attr {
                name: "dl".into(),
                dtype: H5Type::RefVlen,
                shape: Some(vec![2]),
                values: Values::DimensionList(vec![0, 0]),
            },
            Attr {
                name: "rl".into(),
                dtype: H5Type::RefList,
                shape: Some(vec![2]),
                values: Values::ReferenceList(vec![(0, 0), (0, 1)]),
            },
        ];
        for a in &sample_attrs {
            let ds_len =
                limits::dataspace_message_len(a.shape.as_deref().map(<[u64]>::len), false).unwrap();
            let val_len = match &a.values {
                Values::Bytes(b) => {
                    limits::attr_bytes_values_len(b.len(), a.dtype.size(), a.shape.as_deref())
                        .unwrap()
                }
                Values::DimensionList(v) => {
                    limits::record_array_len(v.len(), limits::REF_VLEN_RECORD_LEN).unwrap()
                }
                Values::ReferenceList(v) => {
                    limits::record_array_len(v.len(), limits::REF_LIST_RECORD_LEN).unwrap()
                }
            };
            let computed =
                limits::attribute_message_len(a.name.len(), a.dtype.encoded_len(), ds_len, val_len)
                    .unwrap();
            assert_eq!(computed as usize, attribute(a, &ph, &[]).len());
        }

        // Small declared shape (`None`, U8) with >65535 raw bytes must be refused without building.
        let oversized_bytes = file_with_attr(Attr {
            name: "big".into(),
            dtype: U8,
            shape: None,
            values: Values::Bytes(vec![0u8; 70_000]),
        });
        let e = validate(&oversized_bytes).expect_err("oversized Values::Bytes must be refused");
        assert!(e.to_string().contains("65535"), "{e}");

        // Out-of-bounds DimensionList target on a one-dataset file must be refused before heap encode.
        let mut d = dataset("d0", U8, Some(vec![1]), None);
        d.attrs.push(Attr {
            name: "DIMENSION_LIST".into(),
            dtype: H5Type::RefVlen,
            shape: Some(vec![1]),
            values: Values::DimensionList(vec![1]),
        });
        let e = try_encode(&File {
            datasets: vec![d],
            ..Default::default()
        })
        .expect_err("out-of-bounds DimensionList target must be refused");
        assert!(e.to_string().contains("out of bounds"), "{e}");

        // DimensionList on root or group must be refused (encoder only allocates heap IDs for datasets).
        let root_dl = File {
            attrs: vec![Attr {
                name: "DIMENSION_LIST".into(),
                dtype: H5Type::RefVlen,
                shape: Some(vec![1]),
                values: Values::DimensionList(vec![0]),
            }],
            datasets: vec![dataset("d0", U8, Some(vec![1]), None)],
            ..Default::default()
        };
        assert!(try_encode(&root_dl).is_err());

        let group_dl = File {
            group_attrs: vec![(
                "g".into(),
                vec![Attr {
                    name: "DIMENSION_LIST".into(),
                    dtype: H5Type::RefVlen,
                    shape: Some(vec![1]),
                    values: Values::DimensionList(vec![0]),
                }],
            )],
            datasets: vec![dataset("g/d0", U8, Some(vec![1]), None)],
            ..Default::default()
        };
        assert!(try_encode(&group_dl).is_err());

        // Out-of-bounds ReferenceList target must also be refused.
        let mut d_ref = dataset("d0", U8, Some(vec![1]), None);
        d_ref.attrs.push(Attr {
            name: "REFERENCE_LIST".into(),
            dtype: H5Type::RefList,
            shape: Some(vec![1]),
            values: Values::ReferenceList(vec![(1, 0)]),
        });
        assert!(
            try_encode(&File {
                datasets: vec![d_ref],
                ..Default::default()
            })
            .is_err()
        );
    }

    /// R1-M2: A sparse copied chunked U64 dataset whose logical contiguous byte size is 2^65
    /// (> u64::MAX) is valid and encodes cleanly; order-independent zero extents also succeed.
    #[test]
    fn sparse_chunked_dataset_beyond_u64_logical_bytes_and_zero_extents_succeed() {
        let mut sparse = dataset("sparse", U64, Some(vec![1u64 << 62]), Some(vec![1]));
        sparse.raw_chunks = Some(vec![(vec![0], vec![0u8; 8])]);
        let f = File {
            datasets: vec![
                sparse,
                // Contiguous dataset with zero extent after large axes: product is 0 (order-independent).
                dataset("zero_contig", U64, Some(vec![1 << 32, 1 << 32, 0]), None),
            ],
            ..Default::default()
        };
        validate(&f).expect("sparse chunked and zero-extent contiguous datasets must be accepted");
        let encoded = try_encode(&f).expect("encoding must succeed without overflow");
        assert!(encoded.starts_with(b"\x89HDF\r\n\x1a\n"));

        // Contiguous U64 with extent 2^62 (logical byte size 2^65) is still refused.
        let dense_overflow = File {
            datasets: vec![dataset("dense", U64, Some(vec![1u64 << 62]), None)],
            ..Default::default()
        };
        validate(&dense_overflow).expect_err("contiguous 2^65 byte dataset must be refused");
    }

    /// R1-M3: Link-only groups (0 attributes) obey the u32 body limit, and links in a subgroup do
    /// not falsely consume the root group's header budget.
    #[test]
    fn link_only_group_body_limit_and_per_owner_isolation() {
        // Metadata-only boundary test: a link-only group (0 attributes) overflowing u32::MAX.
        // 15,339,168 links of 255 bytes each fit u32::MAX (66 + 15,339,168 * 280 = 4,294,967,106);
        // one more link (15,339,169) overflows u32::MAX.
        let max_links =
            ((limits::MAX_HEADER_BODY_LEN - 66) / limits::MAX_LINK_MESSAGE_LEN) as usize;
        let ok_body =
            group_non_attribute_body("g", false, std::iter::repeat_n(255usize, max_links))
                .expect("exact max_links fits u32::MAX");
        assert!(ok_body <= limits::MAX_HEADER_BODY_LEN);
        let err =
            group_non_attribute_body("g", false, std::iter::repeat_n(255usize, max_links + 1))
                .expect_err("one extra link in a link-only group must overflow u32::MAX");
        assert!(err.to_string().contains("object header body"), "{err}");

        // Distributed links: root has 65,530 maximal attributes (leaving ~65 KiB), while subgroup
        // `sub` holds 1,000 datasets. Per-owner sizing charges root only for its single link `sub`,
        // instead of over-rejecting with a file-wide worst-case reserve.
        let name = |i: usize| format!("a{i:05}");
        let sized = |n: u64| probe(&name(0), U8, Some(vec![n]));
        let msg0 = attribute(&sized(0), &placeholder_addresses(), &[]).len();
        let n = 65_535 - (msg0 as u64);
        let attrs = (0..65_530)
            .map(|i| probe(&name(i), U8, Some(vec![n])))
            .collect();
        let datasets = (0..1_000)
            .map(|i| dataset(&format!("sub/d{i}"), U8, Some(vec![1]), None))
            .collect();
        let f = File {
            attrs,
            datasets,
            ..Default::default()
        };
        validate(&f).expect("subgroup links must not falsely over-reject root header");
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

    #[test]
    fn zero_extent_dataset_with_copied_chunk_is_refused() {
        let mut zero_copied = dataset("zero_copied", U8, Some(vec![0, 4]), Some(vec![1, 4]));
        zero_copied.raw_chunks = Some(vec![(vec![0, 0], vec![0u8; 4])]);
        let e = validate(&File {
            datasets: vec![zero_copied],
            ..Default::default()
        })
        .expect_err("zero-extent dataset cannot store copied chunks");
        assert!(e.to_string().contains("zero-extent"), "{e}");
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
