//! Vendored from the ras-commander pure-Rust plan pre-compute prototype
//! (`feature_dev_notes/pure_rust_plan_precompute/rust-writer/src/h5write.rs`), itself derived
//! from the fast-preprocess copy of the HDF5 writer from terrio-clb
//! (`crates/terrio/src/drivers/hdf5_write.rs`, MIT, Copyright (c) 2026 Qiusheng Wu and Terrio
//! contributors). See THIRD_PARTY_NOTICES.md. Replace with a shared crate once one of the
//! sibling repositories publishes this writer.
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
                len: s.len() as u32,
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
#[derive(Debug, Clone, Default, PartialEq, Eq)]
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
    /// Copies of the dataset hold the same chunks.
    pub raw_chunks: Option<std::sync::Arc<Vec<Chunk>>>,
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
    /// HDF5 external links: `(link_path, target_filename, target_object_path)`.
    pub external_links: Vec<(String, String, String)>,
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
    for (link_path, _, _) in &f.external_links {
        if let Some((parent, _)) = link_path.rsplit_once('/') {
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
            body.extend_from_slice(&(data.len() as u16).to_le_bytes());
            body.push(0);
            let order = if *kind == MSG_ATTRIBUTE {
                attr_index += 1;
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
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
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
            let mut v = vec![2, dims.len() as u8, u8::from(maximum.is_some()), 1];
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
    v.extend_from_slice(&(n as u16).to_le_bytes());
    v.extend_from_slice(&UNDEF.to_le_bytes());
    v.extend_from_slice(&UNDEF.to_le_bytes());
    v
}

/// An attribute message (version 3), its references resolved with `addr`.
fn attribute(a: &Attr, addr: &Addresses, heap_ids: &[(usize, u32)]) -> Vec<u8> {
    let dt = datatype(&a.dtype);
    let ds = dataspace(a.shape.as_deref());
    let mut v = vec![3, 0];
    v.extend_from_slice(&(a.name.len() as u16 + 1).to_le_bytes());
    v.extend_from_slice(&(dt.len() as u16).to_le_bytes());
    v.extend_from_slice(&(ds.len() as u16).to_le_bytes());
    v.push(0);
    v.extend_from_slice(a.name.as_bytes());
    v.push(0);
    v.extend_from_slice(&dt);
    v.extend_from_slice(&ds);
    match &a.values {
        Values::Bytes(b) => {
            let mut b = b.clone();
            // Strings are padded with NULs to their length (at least one byte).
            b.resize(
                b.len().max(
                    a.dtype.size() as usize
                        * a.shape
                            .as_ref()
                            .map_or(1, |s| s.iter().product::<u64>() as usize),
                ),
                0,
            );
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
    /// JunctionHydraulics p04 (samply profile). The stream is identical: same engine, same
    /// level, a fresh (reset) state per chunk.
    static ZLIB: std::cell::RefCell<Option<(u8, Box<CompressorOxide>)>> =
        const { std::cell::RefCell::new(None) };
    /// The thread's deflate output buffer, zeroed once and grown as needed; each chunk's stream
    /// is copied out at its exact length. A zeroed worst-case buffer per chunk made
    /// encode-and-write 5-10% slower than flate2 on small 1D results (Linux node A/B run).
    static OUT: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Reusable per-thread tile scratch buffers for shuffled 2D chunks (eliminates per-chunk
    /// heap allocations when tiling large 2D series into 16 x 16384 shuffled tiles).
    static TILE_BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    static SHUFFLE_BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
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
pub(crate) fn zlib(data: &[u8], level: u32) -> Vec<u8> {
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

/// Give LLVM a constant stride and independent, contiguous output lanes.
fn shuffle_fixed<const N: usize>(src: &[u8], dst: &mut [u8]) {
    let (elements, tail) = src.as_chunks::<N>();
    let (body, rest) = dst.split_at_mut(elements.len() * N);
    rest.copy_from_slice(tail);
    for (k, lane) in body.chunks_mut(elements.len().max(1)).enumerate() {
        for (out, value) in lane.iter_mut().zip(elements) {
            *out = value[k];
        }
    }
}

/// Deflates one chunk as a complete RFC-1950 zlib stream using SIMD `libdeflater` when the
/// `simd-deflate` feature is enabled (default), falling back to `miniz_oxide` otherwise.
///
/// Used on shuffled HDF5 datasets (`fim-slim`, `fim-slim-full-geom`, `envelope-only`,
/// `campaign-pack`) where `libdeflate` delivers 1.5–3× faster compression AND smaller files
/// with 0 FMA instructions and 100% RFC-1950 compatibility. Non-shuffled `--output-profile full`
/// datasets keep [`zlib`] (`miniz_oxide`) so default `full` output stays 100% SHA-256 bitwise
/// identical across releases.
#[cfg(feature = "simd-deflate")]
pub(crate) fn zlib_simd(data: &[u8], level: u32) -> Vec<u8> {
    use libdeflater::{CompressionLvl, Compressor};
    thread_local! {
        static LIBDEFLATE: std::cell::RefCell<Option<(i32, Compressor)>> =
            const { std::cell::RefCell::new(None) };
    }
    let lvl = (level as i32).clamp(1, 12);
    LIBDEFLATE.with(|cell| {
        let mut slot = cell.borrow_mut();
        let z = match slot.as_mut() {
            Some((l, z)) if *l == lvl => z,
            _ => {
                let z = Compressor::new(
                    CompressionLvl::new(lvl).expect("clamped libdeflate level is valid"),
                );
                *slot = Some((lvl, z));
                &mut slot.as_mut().unwrap().1
            }
        };
        let bound = z.zlib_compress_bound(data.len());
        OUT.with(|buffer| {
            let mut out = buffer.borrow_mut();
            if out.len() < bound {
                out.resize(bound, 0);
            }
            let written = z
                .zlib_compress(data, &mut out[..bound])
                .expect("libdeflate zlib compression to worst-case bound");
            out[..written].to_vec()
        })
    })
}

#[cfg(not(feature = "simd-deflate"))]
pub(crate) fn zlib_simd(data: &[u8], level: u32) -> Vec<u8> {
    zlib(data, level)
}

/// Shuffles (by byte position within elements) then deflates a chunk, as HDF5's filters do,
/// reusing a thread-local scratch buffer to avoid per-chunk allocations.
fn compress(chunk: &[u8], element: usize, level: u32) -> Vec<u8> {
    if element <= 1 {
        return zlib_simd(chunk, level.min(9));
    }
    SHUFFLE_BUF.with(|cell| {
        let mut shuffled = cell.borrow_mut();
        if shuffled.len() < chunk.len() {
            shuffled.resize(chunk.len(), 0);
        }
        let dst = &mut shuffled[..chunk.len()];
        match element {
            4 => shuffle_fixed::<4>(chunk, dst),
            8 => shuffle_fixed::<8>(chunk, dst),
            _ => {
                let n = chunk.len() / element;
                for i in 0..n {
                    for k in 0..element {
                        dst[k * n + i] = chunk[i * element + k];
                    }
                }
                dst[n * element..].copy_from_slice(&chunk[n * element..]);
            }
        }
        zlib_simd(dst, level.min(9))
    })
}

/// A chunk's stored (filtered) bytes: encoded here, or a view of the open input file they came
/// from, which stays in memory as long as a view of it does.
#[derive(Clone)]
pub enum ChunkBytes {
    Encoded(Vec<u8>),
    Input(hdf5_reader::storage::StorageBuffer),
}

impl std::ops::Deref for ChunkBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Encoded(bytes) => bytes,
            Self::Input(view) => view,
        }
    }
}

impl std::fmt::Debug for ChunkBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} stored bytes", self.len())
    }
}

impl PartialEq for ChunkBytes {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

/// A stored chunk: its offsets (in elements) and its bytes.
pub type Chunk = (Vec<u64>, ChunkBytes);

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
pub(crate) fn chunk_at(d: &Dataset, chunk: &[u64], index: usize) -> Chunk {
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
    // Whole rows need no fill buffer or strided copy.
    if rank == 2
        && chunk[1] == shape[1]
        && origin[0] + chunk[0] <= shape[0]
        && !d.storage.shuffle
        && let Some(level) = d.storage.deflate
    {
        let start = origin[0] as usize * shape[1] as usize * esize;
        return (
            origin,
            ChunkBytes::Encoded(zlib(&d.data[start..start + chunk_len * esize], level)),
        );
    }
    // Fast zero-allocation path for 2D shuffled+deflated tiles (FIM-slim / campaign packs).
    if rank == 2
        && d.storage.shuffle
        && let Some(level) = d.storage.deflate
    {
        let tc = chunk[0] as usize;
        let ec = chunk[1] as usize;
        let total_bytes = tc * ec * esize;
        let stored = TILE_BUF.with(|cell| {
            let mut tile = cell.borrow_mut();
            if tile.len() < total_bytes {
                tile.resize(total_bytes, 0);
            }
            let buf = &mut tile[..total_bytes];
            let r0 = origin[0] as usize;
            let c0 = origin[1] as usize;
            let nrows = (shape[0] as usize - r0).min(tc);
            let ncols = (shape[1] as usize - c0).min(ec);
            let full_tile = nrows == tc && ncols == ec;
            if !full_tile {
                if d.fill.iter().all(|&b| b == 0) {
                    buf.fill(0);
                } else {
                    for elem in buf.chunks_exact_mut(esize) {
                        for (dst, i) in elem.iter_mut().zip(0..esize) {
                            *dst = d.fill.get(i).copied().unwrap_or(0);
                        }
                    }
                }
            }
            let stride = shape[1] as usize * esize;
            let copy_bytes = ncols * esize;
            let tile_stride = ec * esize;
            let base_col = c0 * esize;
            for r in 0..nrows {
                let src_off = (r0 + r) * stride + base_col;
                let dst_off = r * tile_stride;
                buf[dst_off..dst_off + copy_bytes]
                    .copy_from_slice(&d.data[src_off..src_off + copy_bytes]);
            }
            compress(buf, esize, level)
        });
        return (origin, ChunkBytes::Encoded(stored));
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
    (origin, ChunkBytes::Encoded(stored))
}

/// Raw bytes to filter at or above which chunks are compressed on the codec pool
/// ([`crate::IO_THREADS_ENV`]). Below it, handing work to the pool costs more than it saves
/// (small 1D results are about 0.1 MB).
#[cfg(feature = "parallel")]
const PARALLEL_MIN_BYTES: usize = 1 << 20;

/// The stored chunks of every chunked dataset that has no copied chunks, by dataset index.
///
/// Each chunk is an independent zlib stream from a reset compressor, so its bytes do not depend
/// on which thread filters it or on the thread count; chunks are collected in order.
fn encode_remaining(
    f: &File,
    pool: Option<&crate::CodecPool>,
    placed: &[Option<Index>],
    progress: Option<&crate::WriteProgress>,
) -> Vec<Option<Vec<Chunk>>> {
    let mut jobs: Vec<(usize, usize)> = Vec::new();
    let mut raw = 0usize;
    for (i, d) in f.datasets.iter().enumerate() {
        if let Some(c) = d.storage.chunks.as_deref()
            && d.shape.is_some()
            && d.raw_chunks.is_none()
            && !placed.get(i).is_some_and(Option::is_some)
        {
            jobs.extend((0..chunk_count(d, c)).map(|k| (i, k)));
            raw += d.data.len();
        }
    }
    let one = |&(i, k): &(usize, usize)| {
        let d = &f.datasets[i];
        let chunk = chunk_at(d, d.storage.chunks.as_deref().unwrap(), k);
        if let Some(p) = progress {
            p.advance(1);
        }
        chunk
    };
    #[cfg(feature = "parallel")]
    let done: Vec<Chunk> = match pool {
        Some(pool) if raw >= PARALLEL_MIN_BYTES && jobs.len() > 1 => {
            use rayon::prelude::*;
            pool.install(|| jobs.par_iter().map(one).collect())
        }
        _ => jobs.iter().map(one).collect(),
    };
    #[cfg(not(feature = "parallel"))]
    let done: Vec<Chunk> = {
        let _ = (raw, pool);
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
            b.extend_from_slice(&(g.len() as u16).to_le_bytes());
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

/// Encodes a file in memory.
pub fn encode(f: &File) -> Vec<u8> {
    let mut out = Vec::new();
    encode_to(f, &mut out).expect("writing to memory");
    out
}

/// Encodes a file to `w`, front to back. The stored chunks and contiguous values go straight
/// from the image to `w`; no copy of the whole file is made.
pub fn encode_to(f: &File, w: &mut impl std::io::Write) -> std::io::Result<()> {
    encode_to_with_progress(f, w, None)
}

/// As [`encode_to`], updating `progress` atomically as chunks are compressed and datasets/chunks
/// are written. Produces byte-identical output with or without `progress`.
pub fn encode_to_with_progress(
    f: &File,
    w: &mut impl std::io::Write,
    progress: Option<&crate::WriteProgress>,
) -> std::io::Result<()> {
    encode_body(f, w, &[], 48, None, progress)
}

pub(crate) type Index = Vec<(Vec<u64>, u32, u64)>;

/// Exact count of chunk-compression and chunk/contiguous-dataset write work units in `encode_body`.
fn write_progress_units(f: &File, placed: &[Option<Index>]) -> u64 {
    let mut encode_jobs = 0u64;
    let mut write_items = 0u64;
    for (i, d) in f.datasets.iter().enumerate() {
        if let Some(c) = d.storage.chunks.as_deref()
            && d.shape.is_some()
        {
            if !placed.get(i).is_some_and(Option::is_some) {
                match &d.raw_chunks {
                    Some(raw) => write_items += raw.len() as u64,
                    None => {
                        let count = chunk_count(d, c) as u64;
                        encode_jobs += count;
                        write_items += count;
                    }
                }
            }
        } else if !d.data.is_empty() {
            write_items += 1;
        }
    }
    (encode_jobs + write_items).max(1)
}

/// With a staged prefix, raw data starts at 48 and the root follows the prefix.
/// Write the body sequentially and return the superblock for the single backpatch.
pub(crate) fn encode_body(
    f: &File,
    w: &mut impl std::io::Write,
    placed: &[Option<Index>],
    root_at: u64,
    superblock: Option<&mut [u8; 48]>,
    progress: Option<&crate::WriteProgress>,
) -> std::io::Result<()> {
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
            .map(|(i, o)| (o.2, i as u32 + 1))
            .collect()
    };

    // A chunked dataset encoded here needs every value. One without them (a series streamed to
    // a stage that did not place it) is refused rather than written short.
    for (i, d) in f.datasets.iter().enumerate() {
        if let (Some(_), Some(shape)) = (&d.storage.chunks, &d.shape)
            && d.raw_chunks.is_none()
            && !placed.get(i).is_some_and(Option::is_some)
            && d.data.is_empty()
            && shape.iter().product::<u64>() > 0
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("{}: no values to write and no staged chunks", d.name),
            ));
        }
    }

    if let Some(p) = progress {
        p.reset(write_progress_units(f, placed));
    }

    // The data of each dataset: contiguous bytes, or its stored chunks (copied chunks of an
    // input file are used as they are, without decompressing and compressing them again).
    let mut encoded = encode_remaining(f, crate::codec_pool().as_deref(), placed, progress);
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
            message.extend_from_slice(&(count as u32 + 1).to_le_bytes());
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
        let mut ext_links: Vec<(&str, &str, &str)> = Vec::new();
        for (link_path, filename, obj_path) in &f.external_links {
            let (parent, name) = split_path(link_path);
            if parent == path {
                ext_links.push((name, filename.as_str(), obj_path.as_str()));
            }
        }
        reference_count(path, &mut h);
        let total_links = links.len() + ext_links.len();
        let mut li = vec![0, 0x01];
        li.extend_from_slice(&(total_links as u64).to_le_bytes());
        li.extend_from_slice(&UNDEF.to_le_bytes());
        li.extend_from_slice(&UNDEF.to_le_bytes());
        h.messages.push((MSG_LINK_INFO, li));
        h.messages.push((MSG_GROUP_INFO, vec![0, 0]));
        for (order, (name, target)) in links.iter().enumerate() {
            let mut l = vec![1, 0x04];
            l.extend_from_slice(&(order as u64).to_le_bytes());
            l.push(name.len() as u8);
            l.extend_from_slice(name.as_bytes());
            l.extend_from_slice(&target.to_le_bytes());
            h.messages.push((MSG_LINK, l));
        }
        for (idx, (name, filename, obj_path)) in ext_links.iter().enumerate() {
            let order = (links.len() + idx) as u64;
            // Version 1, flags = creation order (0x04) | link type present (0x08), type = 64 (external).
            let mut l = vec![1, 0x04 | 0x08, 64];
            l.extend_from_slice(&order.to_le_bytes());
            l.push(name.len() as u8);
            l.extend_from_slice(name.as_bytes());
            let mut ext_val = Vec::with_capacity(1 + filename.len() + 1 + obj_path.len() + 1);
            ext_val.push(0u8); // external link version 0, flags 0
            ext_val.extend_from_slice(filename.as_bytes());
            ext_val.push(0u8);
            ext_val.extend_from_slice(obj_path.as_bytes());
            ext_val.push(0u8);
            l.extend_from_slice(&(ext_val.len() as u16).to_le_bytes());
            l.extend_from_slice(&ext_val);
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
                fv.extend_from_slice(&(d.fill.len() as u32).to_le_bytes());
                fv.extend_from_slice(&d.fill);
            }
            h.messages.push((MSG_FILL_VALUE, fv));
            let mut layout = vec![3];
            match (&d.storage.chunks, chunked) {
                (Some(c), true) => {
                    layout.push(2);
                    layout.push(c.len() as u8 + 1);
                    layout.extend_from_slice(&addr.data[i].to_le_bytes());
                    for x in c {
                        layout.extend_from_slice(&(*x as u32).to_le_bytes());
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
    let mut at = root_at + root.len() as u64;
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
                let mut fresh = Vec::new();
                let index = if let Some(Some(index)) = placed.get(i) {
                    index
                } else {
                    fresh.reserve(chunks.len());
                    for (offsets, bytes) in chunks.iter() {
                        fresh.push((offsets.clone(), bytes.len() as u32, at));
                        raw.push((at, std::borrow::Cow::Borrowed(&**bytes)));
                        at += bytes.len() as u64;
                    }
                    &fresh
                };
                let chunk = d.storage.chunks.clone().unwrap_or_default();
                let (nodes, root_addr) = btree(index, &chunk, at);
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

    // Everything ahead of the raw data.
    let mut out = Vec::new();
    out.extend_from_slice(b"\x89HDF\r\n\x1a\n");
    out.extend_from_slice(&[2, 8, 8, 0]);
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&UNDEF.to_le_bytes());
    out.extend_from_slice(&eof.to_le_bytes());
    out.extend_from_slice(&root_at.to_le_bytes());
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
            out.extend_from_slice(&(i as u16 + 1).to_le_bytes());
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
    if let Some(block) = superblock {
        block.copy_from_slice(&out[..48]);
        w.write_all(&out[48..])?;
    } else {
        w.write_all(&out)?;
    }
    let mut at = root_at + out.len() as u64 - 48;
    let pad_to = |w: &mut dyn std::io::Write, at: &mut u64, address: u64| {
        let zeros = vec![0; address.checked_sub(*at).expect("pieces do not overlap") as usize];
        *at = address;
        w.write_all(&zeros)
    };
    raw.sort_by_key(|(a, _)| *a);
    for (a, b) in raw {
        let is_data = matches!(b, std::borrow::Cow::Borrowed(_));
        pad_to(w, &mut at, a)?;
        w.write_all(&b)?;
        at += b.len() as u64;
        if is_data && let Some(p) = progress {
            p.advance(1);
        }
    }
    pad_to(w, &mut at, eof)?;
    if let Some(p) = progress {
        p.finish();
    }
    Ok(())
}

#[cfg(all(test, feature = "parallel"))]
mod codec_pool_tests {
    use super::*;

    /// The stored chunks of a 2 MiB shuffled, deflated dataset are the same on one thread and on
    /// pools of 2, 3 and 8.
    #[test]
    fn stored_chunks_do_not_depend_on_the_thread_count() {
        let values: Vec<f32> = (0u64..512 * 1024)
            .map(|i| ((i * 7919) % 10007) as f32 * 0.25)
            .collect();
        let mut d =
            crate::build::f32_dataset("Results/Synthetic", &[512, 1024], &values, Vec::new());
        d.storage = Storage {
            chunks: Some(vec![16, 1024]),
            deflate: Some(1),
            shuffle: true,
        };
        let f = File {
            datasets: vec![d],
            ..Default::default()
        };
        let serial = encode_remaining(&f, None, &[], None);
        assert_eq!(serial[0].as_ref().map(Vec::len), Some(32));
        for threads in [2, 3, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            assert_eq!(
                encode_remaining(&f, Some(&pool), &[], None),
                serial,
                "{threads} threads"
            );
        }
    }
}

#[cfg(test)]
mod shuffle_tests {
    #[test]
    fn fixed_lanes_match_scalar_including_partial_elements() {
        for width in [4, 8] {
            for length in [0, 1, 4, 7, 8, 9, 127, 128, 129, 50003] {
                let src: Vec<_> = (0..length).map(|n| (n * 23) as u8).collect();
                let mut dst = vec![0; length];
                if width == 4 {
                    super::shuffle_fixed::<4>(&src, &mut dst)
                } else {
                    super::shuffle_fixed::<8>(&src, &mut dst)
                }
                let n = length / width;
                for i in 0..n * width {
                    assert_eq!(dst[i], src[(i % n) * width + i / n])
                }
                assert_eq!(&dst[n * width..], &src[n * width..]);
            }
        }
    }

    #[test]
    fn encode_with_progress_matches_bytes_and_reaches_one() {
        let values: Vec<f32> = (0..1024).map(|i| i as f32 * 0.5).collect();
        let mut chunked =
            crate::build::f32_dataset("Results/Chunked", &[16, 64], &values, Vec::new());
        chunked.storage = super::Storage {
            chunks: Some(vec![4, 64]),
            deflate: Some(1),
            shuffle: true,
        };
        let contig =
            crate::build::f32_dataset("Results/Contig", &[4], &[1.0, 2.0, 3.0, 4.0], vec![]);
        let file = super::File {
            datasets: vec![chunked, contig],
            ..Default::default()
        };
        let progress = crate::WriteProgress::new();
        assert_eq!(progress.fraction(), None);
        let mut with_progress = Vec::new();
        super::encode_to_with_progress(&file, &mut with_progress, Some(&progress)).unwrap();
        let without_progress = super::encode(&file);
        assert_eq!(with_progress, without_progress);
        assert_eq!(progress.fraction(), Some(1.0));
    }
}
