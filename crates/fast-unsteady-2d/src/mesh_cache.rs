//! Content-addressed binary mesh cache (`.fumesh`, v1) with page-aligned SoA layout and
//! zero-copy `mmap` backing for preprocessed hydraulic property tables.
//!
//! Opt-in via `--mesh-cache <DIR>` or `FAST_UNSTEADY_MESH_CACHE=<DIR>`.
//!
//! ### File Layout (`<cache_dir>/<source_hdf_sha256>.fumesh`)
//! - 4096-byte page-aligned header (`magic = "FUMESH\0\x01"`, `schema_version = 1`,
//!   `endian_marker = 0x01020304`, `source_hdf_size`, `source_hdf_sha256`, `area_count`,
//!   `payload_offset`, `payload_len`, `payload_crc32`, `header_crc32`).
//! - Area directory describing each 2D flow area (name, `physical_cell_count`, `legacy_swe`,
//!   counts, and 4096-byte page-aligned section `(offset, byte_len)` pairs).
//! - Page-aligned native little-endian SoA arrays:
//!   - `cell_centers` (`[[f64; 2]]`), `cell_min_elev` (`[f32]`), `cell_surface_area` (`[f32]`),
//!     `cell_face_offsets` (`[u32]`, len `n_cells + 1`)
//!   - `face_cells` (`[[u32; 2]]`), `face_points_idx` (`[[u32; 2]]`), `face_normals` (`[[f32; 2]]`),
//!     `face_lengths` (`[f32]`), `face_min_elev` (`[f32]`)
//!   - `face_points` (`[[f64; 2]]`), `cell_faces_face` (`[u32]`), `cell_faces_orient` (`[i8]`),
//!     `cell_edge_vectors` (`[[f64; 2]]`)
//!   - `cv_offsets` (`[u32]`), `cv_values` (`[[f32; 2]]`, repaired!) — **zero-copy `mmap`**!
//!   - `fa_offsets` (`[u32]`), `fa_values` (`[[f32; 4]]`) — **zero-copy `mmap`**!
//!
//! ### Concurrency & Integrity
//! - Every `.fumesh` write goes to a unique temporary sibling file and is published via atomic
//!   rename so concurrent processes never observe a partial cache.
//! - Hash every byte of the open plan snapshot on every lookup. No path, timestamp, file
//!   length or sample of the plan is sufficient to prove the mesh is unchanged.

use crate::geometry::{FlowArea, Geometry};
use crate::htab::{FaceMemo, HydraulicTables, MmapArray, Tables};
use crate::mesh::{Cell, Face, Mesh, OrientedFace};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Environment variable selecting the `.fumesh` cache directory (overridden by `--mesh-cache`).
pub const MESH_CACHE_ENV: &str = "FAST_UNSTEADY_MESH_CACHE";

const MAGIC: [u8; 8] = *b"FUMESH\x00\x01";
const SCHEMA_VERSION: u32 = 1;
const ENDIAN_MARKER: u32 = 0x0102_0304;
const PAGE_SIZE: usize = 4096;
/// Fixed header size (bytes) before the variable-length area directory.
const FIXED_HEADER_LEN: usize = 88;
/// Number of page-aligned SoA sections stored per 2D flow area.
const SECTIONS_PER_AREA: usize = 17;

static CONFIGURED_CACHE_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);
static LAST_STATS: Mutex<Option<CacheLoadStats>> = Mutex::new(None);

/// Summary recorded on every `Geometry` load when mesh caching is active.
#[derive(Debug, Clone)]
pub struct CacheLoadStats {
    pub cache_hit: bool,
    pub cache_path: PathBuf,
    pub source_sha256: String,
    pub cache_bytes: u64,
    pub digest_ms: f64,
    pub load_ms: f64,
    pub write_ms: f64,
}

/// Set the process-wide mesh cache directory (called from CLI `--mesh-cache`).
pub fn set_cache_dir(dir: Option<PathBuf>) {
    let mut guard = CONFIGURED_CACHE_DIR
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *guard = dir;
}

/// Effective mesh cache directory: explicit CLI setting takes precedence over
/// `FAST_UNSTEADY_MESH_CACHE`. Returns `None` when disabled (default).
pub fn cache_dir() -> Option<PathBuf> {
    if let Some(dir) = CONFIGURED_CACHE_DIR
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
    {
        return Some(dir);
    }
    std::env::var_os(MESH_CACHE_ENV)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Retrieve and clear the most recent cache load stats (for JSON solve receipts).
pub fn take_last_stats() -> Option<CacheLoadStats> {
    LAST_STATS.lock().unwrap_or_else(|e| e.into_inner()).take()
}

fn record_stats(stats: CacheLoadStats) {
    *LAST_STATS.lock().unwrap_or_else(|e| e.into_inner()) = Some(stats);
}

#[inline]
fn align_up(offset: u64, align: u64) -> u64 {
    offset.div_ceil(align) * align
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

/// The solver hashes the same storage used by the HDF reader. Reopening the
/// path could attach a newer file's key to an older in-memory snapshot.
fn snapshot_digest(h5: &fast_unsteady_bundle::hdf::H5) -> Result<(u64, [u8; 32]), String> {
    h5.verify_source()?;
    let storage = h5.source_storage();
    let mut hasher = Sha256::new();
    let mut offset = 0;
    while offset < storage.len() {
        let count = (storage.len() - offset).min(4 << 20) as usize;
        let chunk = storage
            .read_range(offset, count)
            .map_err(|e| format!("mesh cache digest: {e}"))?;
        hasher.update(chunk.as_ref());
        offset += count as u64;
    }
    h5.verify_source()?;
    Ok((offset, hasher.finalize().into()))
}

/// Parallel SIMD CRC32 over a byte slice (splits across CPU cores when >= 4 MiB).
fn parallel_crc32(data: &[u8]) -> u32 {
    const CHUNK: usize = 4 << 20;
    if data.len() < CHUNK * 2 {
        return crc32fast::hash(data);
    }
    let parts: Vec<(u32, u64)> = data
        .par_chunks(CHUNK)
        .map(|chunk| (crc32fast::hash(chunk), chunk.len() as u64))
        .collect();
    let mut combined = crc32fast::Hasher::new();
    for (crc, len) in parts {
        combined.combine(&crc32fast::Hasher::new_with_initial_len(crc, len));
    }
    combined.finalize()
}

/// Metadata descriptor for one 2D flow area in the `.fumesh` directory.
struct AreaDirEntry {
    name: String,
    physical_cell_count: u64,
    legacy_swe: bool,
    cell_count: u64,
    face_count: u64,
    face_point_count: u64,
    cell_face_count: u64,
    cv_value_count: u64,
    fa_value_count: u64,
    /// `(file_offset, byte_len)` for each of the [`SECTIONS_PER_AREA`] page-aligned SoA arrays.
    sections: [(u64, u64); SECTIONS_PER_AREA],
}

impl AreaDirEntry {
    fn encode(&self, out: &mut Vec<u8>) {
        let name_bytes = self.name.as_bytes();
        out.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(&self.physical_cell_count.to_le_bytes());
        out.push(u8::from(self.legacy_swe));
        out.extend_from_slice(&[0u8; 7]);
        out.extend_from_slice(&self.cell_count.to_le_bytes());
        out.extend_from_slice(&self.face_count.to_le_bytes());
        out.extend_from_slice(&self.face_point_count.to_le_bytes());
        out.extend_from_slice(&self.cell_face_count.to_le_bytes());
        out.extend_from_slice(&self.cv_value_count.to_le_bytes());
        out.extend_from_slice(&self.fa_value_count.to_le_bytes());
        for (off, len) in &self.sections {
            out.extend_from_slice(&off.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
        }
    }

    fn decode(buf: &[u8], cursor: &mut usize) -> Result<Self, String> {
        let take = |c: &mut usize, n: usize| -> Result<&[u8], String> {
            let end = c.checked_add(n).ok_or("directory overflow")?;
            if end > buf.len() {
                return Err("truncated .fumesh area directory".into());
            }
            let s = &buf[*c..end];
            *c = end;
            Ok(s)
        };
        let u32_le = |c: &mut usize| -> Result<u32, String> {
            Ok(u32::from_le_bytes(take(c, 4)?.try_into().unwrap()))
        };
        let u64_le = |c: &mut usize| -> Result<u64, String> {
            Ok(u64::from_le_bytes(take(c, 8)?.try_into().unwrap()))
        };

        let name_len = u32_le(cursor)? as usize;
        let name = std::str::from_utf8(take(cursor, name_len)?)
            .map_err(|_| "invalid UTF-8 area name in .fumesh")?
            .to_owned();
        let physical_cell_count = u64_le(cursor)?;
        let flags = take(cursor, 8)?;
        let legacy_swe = flags[0] != 0;
        let cell_count = u64_le(cursor)?;
        let face_count = u64_le(cursor)?;
        let face_point_count = u64_le(cursor)?;
        let cell_face_count = u64_le(cursor)?;
        let cv_value_count = u64_le(cursor)?;
        let fa_value_count = u64_le(cursor)?;
        let mut sections = [(0u64, 0u64); SECTIONS_PER_AREA];
        for s in &mut sections {
            s.0 = u64_le(cursor)?;
            s.1 = u64_le(cursor)?;
        }
        Ok(Self {
            name,
            physical_cell_count,
            legacy_swe,
            cell_count,
            face_count,
            face_point_count,
            cell_face_count,
            cv_value_count,
            fa_value_count,
            sections,
        })
    }
}

/// Helper: interpret a POD slice as raw little-endian bytes (zero-copy on little-endian hosts).
#[inline]
fn pod_as_bytes<T: Copy>(slice: &[T]) -> &[u8] {
    let byte_len = std::mem::size_of_val(slice);
    if byte_len == 0 {
        return &[];
    }
    // SAFETY: Caller only passes tightly-packed POD numeric slices (`f32`, `f64`, `u32`, `i8`,
    // fixed arrays thereof) with no padding bytes.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), byte_len) }
}

/// Write `geometry` to `<cache_path>` atomically (temp sibling + atomic replace) in page-aligned
/// `.fumesh` v1 format.
pub fn write_fumesh(
    geometry: &Geometry,
    source_hdf_size: u64,
    source_hdf_sha256: [u8; 32],
    cache_path: &Path,
) -> Result<u64, String> {
    if !cfg!(target_endian = "little") {
        return Err(".fumesh binary cache requires a little-endian host".into());
    }
    if let Some(parent) = cache_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("create cache dir: {e}"))?;
    }

    // Materialize SoA buffers per area so we can compute exact page-aligned offsets and payload CRC32.
    struct AreaBuffers<'a> {
        area: &'a FlowArea,
        cell_centers: Vec<[f64; 2]>,
        cell_min_elev: Vec<f32>,
        cell_surface_area: Vec<f32>,
        cell_face_offsets: Vec<u32>,
        face_cells: Vec<[u32; 2]>,
        face_points_idx: Vec<[u32; 2]>,
        face_normals: Vec<[f32; 2]>,
        face_lengths: Vec<f32>,
        face_min_elev: Vec<f32>,
        cell_faces_face: Vec<u32>,
        cell_faces_orient: Vec<i8>,
        cv_offsets: Vec<u32>,
        fa_offsets: Vec<u32>,
    }

    let mut bufs = Vec::with_capacity(geometry.areas.len());
    for area in &geometry.areas {
        let m = &area.mesh;
        if !m.own_beds.is_empty() {
            return Err("cannot cache a mesh with post-load bed edits".into());
        }
        let n_cells = m.cells.len();
        let n_faces = m.faces.len();
        let n_cf = m.cell_faces.len();
        if n_cells > u32::MAX as usize
            || n_faces > u32::MAX as usize
            || m.face_points.len() > u32::MAX as usize
            || n_cf > u32::MAX as usize
            || area.tables.cell_volume.values.len() > u32::MAX as usize
            || area.tables.face_area.values.len() > u32::MAX as usize
        {
            return Err("mesh exceeds u32 index range for .fumesh v1".into());
        }

        let mut cell_centers = Vec::with_capacity(n_cells);
        let mut cell_min_elev = Vec::with_capacity(n_cells);
        let mut cell_surface_area = Vec::with_capacity(n_cells);
        let mut cell_face_offsets = Vec::with_capacity(n_cells + 1);
        for c in &m.cells {
            cell_centers.push(c.center);
            cell_min_elev.push(c.minimum_elevation);
            cell_surface_area.push(c.surface_area);
            cell_face_offsets.push(c.faces.start as u32);
        }
        cell_face_offsets.push(n_cf as u32);

        let mut face_cells = Vec::with_capacity(n_faces);
        let mut face_points_idx = Vec::with_capacity(n_faces);
        let mut face_normals = Vec::with_capacity(n_faces);
        let mut face_lengths = Vec::with_capacity(n_faces);
        let mut face_min_elev = Vec::with_capacity(n_faces);
        for f in &m.faces {
            face_cells.push([f.cells[0] as u32, f.cells[1] as u32]);
            face_points_idx.push([f.points[0] as u32, f.points[1] as u32]);
            face_normals.push(f.unit_normal);
            face_lengths.push(f.length);
            face_min_elev.push(f.minimum_elevation);
        }

        let mut cell_faces_face = Vec::with_capacity(n_cf);
        let mut cell_faces_orient = Vec::with_capacity(n_cf);
        for cf in &m.cell_faces {
            cell_faces_face.push(cf.face as u32);
            cell_faces_orient.push(cf.orientation as i8);
        }

        let mut cv_offsets = Vec::with_capacity(area.tables.cell_volume.ranges.len() + 1);
        for r in area.tables.cell_volume.ranges.iter() {
            cv_offsets.push(r.start as u32);
        }
        cv_offsets.push(area.tables.cell_volume.values.len() as u32);

        let mut fa_offsets = Vec::with_capacity(area.tables.face_area.ranges.len() + 1);
        for r in area.tables.face_area.ranges.iter() {
            fa_offsets.push(r.start as u32);
        }
        fa_offsets.push(area.tables.face_area.values.len() as u32);

        bufs.push(AreaBuffers {
            area,
            cell_centers,
            cell_min_elev,
            cell_surface_area,
            cell_face_offsets,
            face_cells,
            face_points_idx,
            face_normals,
            face_lengths,
            face_min_elev,
            cell_faces_face,
            cell_faces_orient,
            cv_offsets,
            fa_offsets,
        });
    }

    // First compute directory size so payload starts on the next 4096-byte page boundary.
    let mut dir_bytes_probe = Vec::new();
    for b in &bufs {
        AreaDirEntry {
            name: b.area.name.clone(),
            physical_cell_count: b.area.mesh.physical_cell_count as u64,
            legacy_swe: b.area.mesh.legacy_swe,
            cell_count: b.area.mesh.cells.len() as u64,
            face_count: b.area.mesh.faces.len() as u64,
            face_point_count: b.area.mesh.face_points.len() as u64,
            cell_face_count: b.area.mesh.cell_faces.len() as u64,
            cv_value_count: b.area.tables.cell_volume.values.len() as u64,
            fa_value_count: b.area.tables.face_area.values.len() as u64,
            sections: [(0, 0); SECTIONS_PER_AREA],
        }
        .encode(&mut dir_bytes_probe);
    }
    let header_and_dir_len = FIXED_HEADER_LEN + dir_bytes_probe.len();
    let payload_offset = align_up(header_and_dir_len as u64, PAGE_SIZE as u64);

    // Assign exact page-aligned offsets to every SoA section across all areas.
    let mut cursor = payload_offset;
    let mut entries = Vec::with_capacity(bufs.len());
    let mut section_slices: Vec<(u64, &[u8])> = Vec::with_capacity(bufs.len() * SECTIONS_PER_AREA);
    for b in &bufs {
        let slices: [&[u8]; SECTIONS_PER_AREA] = [
            pod_as_bytes(&b.cell_centers),
            pod_as_bytes(&b.cell_min_elev),
            pod_as_bytes(&b.cell_surface_area),
            pod_as_bytes(&b.cell_face_offsets),
            pod_as_bytes(&b.face_cells),
            pod_as_bytes(&b.face_points_idx),
            pod_as_bytes(&b.face_normals),
            pod_as_bytes(&b.face_lengths),
            pod_as_bytes(&b.face_min_elev),
            pod_as_bytes(&b.area.mesh.face_points),
            pod_as_bytes(&b.cell_faces_face),
            pod_as_bytes(&b.cell_faces_orient),
            pod_as_bytes(&b.area.mesh.cell_edge_vectors),
            pod_as_bytes(&b.cv_offsets),
            pod_as_bytes(b.area.tables.cell_volume.values.as_slice()),
            pod_as_bytes(&b.fa_offsets),
            pod_as_bytes(b.area.tables.face_area.values.as_slice()),
        ];
        let mut sections = [(0u64, 0u64); SECTIONS_PER_AREA];
        for (i, s) in slices.iter().enumerate() {
            cursor = align_up(cursor, PAGE_SIZE as u64);
            sections[i] = (cursor, s.len() as u64);
            section_slices.push((cursor, *s));
            cursor += s.len() as u64;
        }
        entries.push(AreaDirEntry {
            name: b.area.name.clone(),
            physical_cell_count: b.area.mesh.physical_cell_count as u64,
            legacy_swe: b.area.mesh.legacy_swe,
            cell_count: b.area.mesh.cells.len() as u64,
            face_count: b.area.mesh.faces.len() as u64,
            face_point_count: b.area.mesh.face_points.len() as u64,
            cell_face_count: b.area.mesh.cell_faces.len() as u64,
            cv_value_count: b.area.tables.cell_volume.values.len() as u64,
            fa_value_count: b.area.tables.face_area.values.len() as u64,
            sections,
        });
    }
    let total_len = align_up(cursor, PAGE_SIZE as u64);
    let payload_len = total_len - payload_offset;

    // Stream payload to temp sibling file while computing exact payload CRC32!
    static WRITE_SEQ: AtomicU64 = AtomicU64::new(1);
    let seq = WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
    let leaf = cache_path
        .file_name()
        .ok_or("cache path has no filename")?
        .to_string_lossy();
    let tmp = cache_path.with_file_name(format!(".{leaf}.tmp-{}-{seq}", std::process::id()));

    let mut dir_bytes = Vec::with_capacity(dir_bytes_probe.len());
    for e in &entries {
        e.encode(&mut dir_bytes);
    }

    // Compute payload CRC32 across exact page-aligned bytes (data + zero padding).
    let zero_page = [0u8; PAGE_SIZE];
    let mut payload_crc = crc32fast::Hasher::new();
    let mut pos = payload_offset;
    for &(off, data) in &section_slices {
        if off > pos {
            let mut rem = (off - pos) as usize;
            while rem > 0 {
                let take = rem.min(PAGE_SIZE);
                payload_crc.update(&zero_page[..take]);
                rem -= take;
            }
            pos = off;
        }
        let sec_crc = parallel_crc32(data);
        payload_crc.combine(&crc32fast::Hasher::new_with_initial_len(
            sec_crc,
            data.len() as u64,
        ));
        pos += data.len() as u64;
    }
    if total_len > pos {
        let mut rem = (total_len - pos) as usize;
        while rem > 0 {
            let take = rem.min(PAGE_SIZE);
            payload_crc.update(&zero_page[..take]);
            rem -= take;
        }
    }
    let payload_crc32 = payload_crc.finalize();

    // Build fixed header + directory and compute header_crc32.
    let mut header = Vec::with_capacity(payload_offset as usize);
    header.extend_from_slice(&MAGIC);
    header.extend_from_slice(&SCHEMA_VERSION.to_le_bytes());
    header.extend_from_slice(&ENDIAN_MARKER.to_le_bytes());
    header.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    header.extend_from_slice(&0u32.to_le_bytes()); // flags
    header.extend_from_slice(&source_hdf_size.to_le_bytes());
    header.extend_from_slice(&source_hdf_sha256);
    header.extend_from_slice(&payload_offset.to_le_bytes());
    header.extend_from_slice(&payload_len.to_le_bytes());
    header.extend_from_slice(&payload_crc32.to_le_bytes());
    let crc_pos = header.len();
    header.extend_from_slice(&0u32.to_le_bytes()); // placeholder for header_crc32
    assert_eq!(header.len(), FIXED_HEADER_LEN);
    header.extend_from_slice(&dir_bytes);
    let mut h_crc = crc32fast::Hasher::new();
    h_crc.update(&header[..crc_pos]);
    h_crc.update(&header[FIXED_HEADER_LEN..]);
    let header_crc32 = h_crc.finalize();
    header[crc_pos..crc_pos + 4].copy_from_slice(&header_crc32.to_le_bytes());
    header.resize(payload_offset as usize, 0);

    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| format!("create {}: {e}", tmp.display()))?;
    let mut w = BufWriter::with_capacity(16 << 20, file);
    let write_res = (|| -> std::io::Result<()> {
        w.write_all(&header)?;
        let mut at = payload_offset;
        for &(off, data) in &section_slices {
            if off > at {
                let mut rem = (off - at) as usize;
                while rem > 0 {
                    let take = rem.min(PAGE_SIZE);
                    w.write_all(&zero_page[..take])?;
                    rem -= take;
                }
                at = off;
            }
            w.write_all(data)?;
            at += data.len() as u64;
        }
        if total_len > at {
            let mut rem = (total_len - at) as usize;
            while rem > 0 {
                let take = rem.min(PAGE_SIZE);
                w.write_all(&zero_page[..take])?;
                rem -= take;
            }
        }
        w.flush()
    })();
    drop(w);
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("write {}: {e}", tmp.display()));
    }
    fast_unsteady_h5::clone::publish_file(&tmp, cache_path, true)
        .inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })
        .map_err(|e| format!("publish {}: {e}", cache_path.display()))?;
    Ok(total_len)
}

/// Memory-map, verify, and load a `.fumesh` v1 file.
///
/// Hydraulic property tables (`cell_volume` and `face_area`) are mapped **zero-copy** directly
/// from the page-aligned `mmap`; mesh topology structs are materialized in parallel across cores.
pub fn read_fumesh(
    cache_path: &Path,
    expected_source_size: u64,
    expected_source_sha256: [u8; 32],
) -> Result<Geometry, String> {
    let mut f = std::fs::File::open(cache_path)
        .map_err(|e| format!("open {}: {e}", cache_path.display()))?;
    let mmap = if fast_unsteady_bundle::hdf::can_map_file(cache_path, &f) {
        // SAFETY: local cache files are immutable once atomically published.
        unsafe { memmap2::Mmap::map(&f) }
    } else {
        // Keep alignment for the typed arrays without mapping a network file.
        (|| -> std::io::Result<_> {
            let len = usize::try_from(f.metadata()?.len()).map_err(std::io::Error::other)?;
            let mut owned = memmap2::MmapMut::map_anon(len)?;
            f.read_exact(&mut owned)?;
            owned.make_read_only()
        })()
    };
    let mmap = Arc::new(mmap.map_err(|e| format!("load {}: {e}", cache_path.display()))?);
    if mmap.len() < PAGE_SIZE {
        return Err("truncated .fumesh header".into());
    }
    if mmap[0..8] != MAGIC {
        return Err("invalid .fumesh magic".into());
    }
    let version = u32::from_le_bytes(mmap[8..12].try_into().unwrap());
    if version != SCHEMA_VERSION {
        return Err(format!("unsupported .fumesh schema version {version}"));
    }
    let endian = u32::from_le_bytes(mmap[12..16].try_into().unwrap());
    if endian != ENDIAN_MARKER {
        return Err("endianness mismatch in .fumesh".into());
    }
    let area_count = u32::from_le_bytes(mmap[16..20].try_into().unwrap()) as usize;
    let source_size = u64::from_le_bytes(mmap[24..32].try_into().unwrap());
    let mut source_sha = [0u8; 32];
    source_sha.copy_from_slice(&mmap[32..64]);
    if source_size != expected_source_size || source_sha != expected_source_sha256 {
        return Err(".fumesh source HDF digest mismatch".into());
    }
    let payload_offset = u64::from_le_bytes(mmap[64..72].try_into().unwrap()) as usize;
    let payload_len = u64::from_le_bytes(mmap[72..80].try_into().unwrap()) as usize;
    let expected_payload_crc = u32::from_le_bytes(mmap[80..84].try_into().unwrap());
    let expected_header_crc = u32::from_le_bytes(mmap[84..88].try_into().unwrap());

    if payload_offset < FIXED_HEADER_LEN
        || payload_offset.checked_add(payload_len) != Some(mmap.len())
    {
        return Err("corrupt .fumesh payload bounds".into());
    }

    // v1 excludes header padding from the CRC. Locate the end with a bounded
    // length-only scan. Never reserve a vector or copy a name before both CRCs pass.
    const ENTRY_BYTES: usize = 4 + 8 + 8 + 6 * 8 + SECTIONS_PER_AREA * 16;
    if area_count > (payload_offset - FIXED_HEADER_LEN) / ENTRY_BYTES {
        return Err("invalid .fumesh area count".into());
    }
    let header = &mmap[..payload_offset];
    let mut cursor = FIXED_HEADER_LEN;
    for _ in 0..area_count {
        let name = header
            .get(cursor..)
            .and_then(|rest| rest.first_chunk::<4>())
            .ok_or("truncated .fumesh area name")?;
        cursor = cursor
            .checked_add(ENTRY_BYTES)
            .and_then(|p| p.checked_add(u32::from_le_bytes(*name) as usize))
            .filter(|&p| p <= payload_offset)
            .ok_or("invalid .fumesh directory length")?;
    }
    let mut h_crc = crc32fast::Hasher::new();
    h_crc.update(&mmap[..84]);
    h_crc.update(&mmap[FIXED_HEADER_LEN..cursor]);
    if h_crc.finalize() != expected_header_crc {
        return Err(".fumesh header checksum mismatch".into());
    }

    // Verify full payload CRC32 in parallel (SIMD crc32fast across CPU cores).
    let actual_payload_crc = parallel_crc32(&mmap[payload_offset..]);
    if actual_payload_crc != expected_payload_crc {
        return Err(".fumesh payload checksum mismatch".into());
    }

    let mut areas = Vec::with_capacity(area_count);
    let mut cursor = FIXED_HEADER_LEN;
    for _ in 0..area_count {
        let e = AreaDirEntry::decode(header, &mut cursor)?;
        let arr = |idx: usize, count: usize, elem_size: usize| -> Result<(usize, usize), String> {
            let (off, len) = e.sections[idx];
            let want = count
                .checked_mul(elem_size)
                .ok_or("section byte size overflow")?;
            if len as usize != want {
                return Err(format!("section {idx}: byte len {len} != expected {want}"));
            }
            Ok((off as usize, count))
        };

        let n_cells = e.cell_count as usize;
        let n_faces = e.face_count as usize;
        let n_fp = e.face_point_count as usize;
        let n_cf = e.cell_face_count as usize;
        let n_cv = e.cv_value_count as usize;
        let n_fa = e.fa_value_count as usize;

        let (o0, l0) = arr(0, n_cells, 16)?;
        let cell_centers: MmapArray<[f64; 2]> = MmapArray::new(mmap.clone(), o0, l0)?;
        let (o1, l1) = arr(1, n_cells, 4)?;
        let cell_min_elev: MmapArray<f32> = MmapArray::new(mmap.clone(), o1, l1)?;
        let (o2, l2) = arr(2, n_cells, 4)?;
        let cell_surface_area: MmapArray<f32> = MmapArray::new(mmap.clone(), o2, l2)?;
        let (o3, l3) = arr(3, n_cells + 1, 4)?;
        let cell_face_offsets: MmapArray<u32> = MmapArray::new(mmap.clone(), o3, l3)?;

        let (o4, l4) = arr(4, n_faces, 8)?;
        let face_cells: MmapArray<[u32; 2]> = MmapArray::new(mmap.clone(), o4, l4)?;
        let (o5, l5) = arr(5, n_faces, 8)?;
        let face_points_idx: MmapArray<[u32; 2]> = MmapArray::new(mmap.clone(), o5, l5)?;
        let (o6, l6) = arr(6, n_faces, 8)?;
        let face_normals: MmapArray<[f32; 2]> = MmapArray::new(mmap.clone(), o6, l6)?;
        let (o7, l7) = arr(7, n_faces, 4)?;
        let face_lengths: MmapArray<f32> = MmapArray::new(mmap.clone(), o7, l7)?;
        let (o8, l8) = arr(8, n_faces, 4)?;
        let face_min_elev: MmapArray<f32> = MmapArray::new(mmap.clone(), o8, l8)?;

        let (o9, l9) = arr(9, n_fp, 16)?;
        let fp_arr: MmapArray<[f64; 2]> = MmapArray::new(mmap.clone(), o9, l9)?;
        let (o10, l10) = arr(10, n_cf, 4)?;
        let cf_face: MmapArray<u32> = MmapArray::new(mmap.clone(), o10, l10)?;
        let (o11, l11) = arr(11, n_cf, 1)?;
        let cf_orient: MmapArray<i8> = MmapArray::new(mmap.clone(), o11, l11)?;
        let (o12, l12) = arr(12, n_cf, 16)?;
        let edge_arr: MmapArray<[f64; 2]> = MmapArray::new(mmap.clone(), o12, l12)?;

        // Zero-copy mmap hydraulic tables (largest portion of the cache!).
        let (o13, l13) = arr(13, n_cells + 1, 4)?;
        let cv_offsets: MmapArray<u32> = MmapArray::new(mmap.clone(), o13, l13)?;
        let (o14, l14) = arr(14, n_cv, 8)?;
        let cv_values: MmapArray<[f32; 2]> = MmapArray::new(mmap.clone(), o14, l14)?;
        let (o15, l15) = arr(15, n_faces + 1, 4)?;
        let fa_offsets: MmapArray<u32> = MmapArray::new(mmap.clone(), o15, l15)?;
        let (o16, l16) = arr(16, n_fa, 16)?;
        let fa_values: MmapArray<[f32; 4]> = MmapArray::new(mmap.clone(), o16, l16)?;

        // Materialize Mesh AoS vectors in parallel from page-aligned SoA mmap slices.
        let cc = cell_centers.as_slice();
        let cz = cell_min_elev.as_slice();
        let ca = cell_surface_area.as_slice();
        let cfo = cell_face_offsets.as_slice();
        let cells: Vec<Cell> = (0..n_cells)
            .into_par_iter()
            .map(|i| Cell {
                center: cc[i],
                minimum_elevation: cz[i],
                surface_area: ca[i],
                faces: (cfo[i] as usize)..(cfo[i + 1] as usize),
            })
            .collect();

        let fc = face_cells.as_slice();
        let fpi = face_points_idx.as_slice();
        let fnm = face_normals.as_slice();
        let fl = face_lengths.as_slice();
        let fz = face_min_elev.as_slice();
        let faces: Vec<Face> = (0..n_faces)
            .into_par_iter()
            .map(|i| Face {
                cells: [fc[i][0] as usize, fc[i][1] as usize],
                points: [fpi[i][0] as usize, fpi[i][1] as usize],
                unit_normal: fnm[i],
                length: fl[i],
                minimum_elevation: fz[i],
            })
            .collect();

        let cff = cf_face.as_slice();
        let cfo_i8 = cf_orient.as_slice();
        let cell_faces: Vec<OrientedFace> = (0..n_cf)
            .into_par_iter()
            .map(|i| OrientedFace {
                face: cff[i] as usize,
                orientation: i32::from(cfo_i8[i]),
            })
            .collect();

        let face_points = fp_arr.as_slice().to_vec();
        let cell_edge_vectors = edge_arr.as_slice().to_vec();

        let mesh = Mesh {
            cells,
            faces,
            face_points,
            physical_cell_count: e.physical_cell_count as usize,
            legacy_swe: e.legacy_swe,
            own_beds: Vec::new(),
            cell_faces,
            cell_edge_vectors,
        };
        let cell_volume = Tables::from_mapped(cv_offsets, cv_values);
        let face_area = Tables::from_mapped(fa_offsets, fa_values);
        let tables = HydraulicTables {
            face_memo: FaceMemo::new(face_area.ranges.len()),
            cell_volume: Arc::new(cell_volume),
            face_area: Arc::new(face_area),
        };
        areas.push(FlowArea::new(e.name, mesh, tables));
    }

    Ok(Geometry { areas })
}

/// Load `Geometry` via the opt-in `.fumesh` cache when `cache_dir` is configured and `source_hdf`
/// is known; on a miss (or corrupt entry), falls back to `build_from_hdf()` and writes the
/// `.fumesh` snapshot atomically for future runs.
pub fn load_or_build(
    cache_dir: &Path,
    source_hdf: &Path,
    build_from_hdf: impl FnOnce() -> Result<Geometry, String>,
) -> Result<(Geometry, CacheLoadStats), String> {
    load_with_digest(
        cache_dir,
        || {
            let mut source = std::fs::File::open(source_hdf)
                .map_err(|e| format!("open {}: {e}", source_hdf.display()))?;
            let mut sha = Sha256::new();
            let size = std::io::copy(&mut source, &mut sha)
                .map_err(|e| format!("mesh cache digest {}: {e}", source_hdf.display()))?;
            Ok((size, sha.finalize().into()))
        },
        build_from_hdf,
    )
}

pub(crate) fn load_snapshot(
    cache_dir: &Path,
    h5: &fast_unsteady_bundle::hdf::H5,
) -> Result<(Geometry, CacheLoadStats), String> {
    load_with_digest(cache_dir, || snapshot_digest(h5), || Geometry::read(h5))
}

fn load_with_digest(
    cache_dir: &Path,
    digest_source: impl FnOnce() -> Result<(u64, [u8; 32]), String>,
    build_from_hdf: impl FnOnce() -> Result<Geometry, String>,
) -> Result<(Geometry, CacheLoadStats), String> {
    let t_dig = Instant::now();
    let (source_size, digest) = digest_source()?;
    let digest_ms = t_dig.elapsed().as_secs_f64() * 1000.0;
    let hex = hex_encode(&digest);
    let cache_path = cache_dir.join(format!("{hex}.fumesh"));

    if cache_path.is_file() {
        let t_load = Instant::now();
        match read_fumesh(&cache_path, source_size, digest) {
            Ok(geom) => {
                // A certification failure is a solve refusal, not a cache miss.
                for area in &geom.areas {
                    crate::htab::certify::audit_or_enforce_from_env(area)?;
                }
                let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
                let cache_bytes = std::fs::metadata(&cache_path).map(|m| m.len()).unwrap_or(0);
                let stats = CacheLoadStats {
                    cache_hit: true,
                    cache_path,
                    source_sha256: hex,
                    cache_bytes,
                    digest_ms,
                    load_ms,
                    write_ms: 0.0,
                };
                record_stats(stats.clone());
                return Ok((geom, stats));
            }
            Err(err) => {
                eprintln!(
                    "fast-unsteady: warning: ignoring stale/corrupt mesh cache {}: {err}",
                    cache_path.display()
                );
            }
        }
    }

    let t_build = Instant::now();
    let geom = build_from_hdf()?;
    let load_ms = t_build.elapsed().as_secs_f64() * 1000.0;

    let t_write = Instant::now();
    let cache_bytes = match write_fumesh(&geom, source_size, digest, &cache_path) {
        Ok(n) => n,
        Err(e) => {
            eprintln!(
                "fast-unsteady: warning: failed to write mesh cache {}: {e}",
                cache_path.display()
            );
            0
        }
    };
    let write_ms = t_write.elapsed().as_secs_f64() * 1000.0;
    let stats = CacheLoadStats {
        cache_hit: false,
        cache_path,
        source_sha256: hex,
        cache_bytes,
        digest_ms,
        load_ms,
        write_ms,
    };
    record_stats(stats.clone());
    Ok((geom, stats))
}

/// Strictly compare two loaded [`Geometry`] values bit-for-bit across every cell, face,
/// face-point, oriented ring entry, edge vector, and repaired hydraulic property curve.
pub fn verify_bit_exact(a: &Geometry, b: &Geometry) -> Result<(), String> {
    if a.areas.len() != b.areas.len() {
        return Err(format!(
            "area count mismatch: {} vs {}",
            a.areas.len(),
            b.areas.len()
        ));
    }
    for (aa, bb) in a.areas.iter().zip(&b.areas) {
        if aa.name != bb.name
            || aa.mesh.physical_cell_count != bb.mesh.physical_cell_count
            || aa.mesh.legacy_swe != bb.mesh.legacy_swe
            || aa.mesh.cells.len() != bb.mesh.cells.len()
            || aa.mesh.faces.len() != bb.mesh.faces.len()
            || aa.mesh.face_points.len() != bb.mesh.face_points.len()
            || aa.mesh.cell_faces.len() != bb.mesh.cell_faces.len()
            || aa.mesh.cell_edge_vectors.len() != bb.mesh.cell_edge_vectors.len()
        {
            return Err(format!("area {}: topology count mismatch", aa.name));
        }
        for (i, (c1, c2)) in aa.mesh.cells.iter().zip(&bb.mesh.cells).enumerate() {
            if c1.center[0].to_bits() != c2.center[0].to_bits()
                || c1.center[1].to_bits() != c2.center[1].to_bits()
                || c1.minimum_elevation.to_bits() != c2.minimum_elevation.to_bits()
                || c1.surface_area.to_bits() != c2.surface_area.to_bits()
                || c1.faces != c2.faces
            {
                return Err(format!("area {}: cell {i} bit mismatch", aa.name));
            }
        }
        for (i, (f1, f2)) in aa.mesh.faces.iter().zip(&bb.mesh.faces).enumerate() {
            if f1.cells != f2.cells
                || f1.points != f2.points
                || f1.unit_normal[0].to_bits() != f2.unit_normal[0].to_bits()
                || f1.unit_normal[1].to_bits() != f2.unit_normal[1].to_bits()
                || f1.length.to_bits() != f2.length.to_bits()
                || f1.minimum_elevation.to_bits() != f2.minimum_elevation.to_bits()
            {
                return Err(format!("area {}: face {i} bit mismatch", aa.name));
            }
        }
        for (i, (p1, p2)) in aa
            .mesh
            .face_points
            .iter()
            .zip(&bb.mesh.face_points)
            .enumerate()
        {
            if p1[0].to_bits() != p2[0].to_bits() || p1[1].to_bits() != p2[1].to_bits() {
                return Err(format!("area {}: face_point {i} bit mismatch", aa.name));
            }
        }
        if aa.mesh.cell_faces != bb.mesh.cell_faces {
            return Err(format!("area {}: cell_faces mismatch", aa.name));
        }
        for (i, (e1, e2)) in aa
            .mesh
            .cell_edge_vectors
            .iter()
            .zip(&bb.mesh.cell_edge_vectors)
            .enumerate()
        {
            if e1[0].to_bits() != e2[0].to_bits() || e1[1].to_bits() != e2[1].to_bits() {
                return Err(format!(
                    "area {}: cell_edge_vector {i} bit mismatch",
                    aa.name
                ));
            }
        }
        for c in 0..aa.mesh.cells.len() {
            let k1 = aa.tables.cell_volume.curve(c);
            let k2 = bb.tables.cell_volume.curve(c);
            if k1.len() != k2.len()
                || k1.iter().zip(k2).any(|(x, y)| {
                    x[0].to_bits() != y[0].to_bits() || x[1].to_bits() != y[1].to_bits()
                })
            {
                return Err(format!("area {}: cell_volume curve {c} mismatch", aa.name));
            }
        }
        for f in 0..aa.mesh.faces.len() {
            let k1 = aa.tables.face_area.curve(f);
            let k2 = bb.tables.face_area.curve(f);
            if k1.len() != k2.len()
                || k1.iter().zip(k2).any(|(x, y)| {
                    x[0].to_bits() != y[0].to_bits()
                        || x[1].to_bits() != y[1].to_bits()
                        || x[2].to_bits() != y[2].to_bits()
                        || x[3].to_bits() != y[3].to_bits()
                })
            {
                return Err(format!("area {}: face_area curve {f} mismatch", aa.name));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_geometry() -> Geometry {
        let face_points = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let faces = vec![
            Face {
                cells: [0, 1],
                points: [0, 1],
                unit_normal: [0.0, -1.0],
                length: 10.0,
                minimum_elevation: 100.0,
            },
            Face {
                cells: [0, 1],
                points: [1, 2],
                unit_normal: [1.0, 0.0],
                length: 10.0,
                minimum_elevation: 100.5,
            },
            Face {
                cells: [0, 1],
                points: [2, 3],
                unit_normal: [0.0, 1.0],
                length: 10.0,
                minimum_elevation: 101.0,
            },
            Face {
                cells: [0, 1],
                points: [3, 0],
                unit_normal: [-1.0, 0.0],
                length: 10.0,
                minimum_elevation: 100.25,
            },
        ];
        let cells = vec![
            Cell {
                center: [5.0, 5.0],
                minimum_elevation: 100.0,
                surface_area: 100.0,
                faces: 0..4,
            },
            Cell {
                center: [5.0, -5.0],
                minimum_elevation: 0.0,
                surface_area: 0.0,
                faces: 4..4,
            },
        ];
        let cell_faces = (0..4)
            .map(|face| OrientedFace {
                face,
                orientation: 1,
            })
            .collect();
        let mesh = Mesh::with_edge_vectors(cells, faces, face_points, 1, cell_faces);
        let cv = Tables::from_owned(
            vec![0..3, 3..3],
            vec![[100.0, 0.0], [101.0, 100.0], [102.0, 200.0]],
        );
        let fa = Tables::from_owned(
            vec![0..2, 2..4, 4..6, 6..8],
            vec![
                [100.0, 0.0, 0.0, 0.03],
                [102.0, 20.0, 14.0, 0.03],
                [100.5, 0.0, 0.0, 0.03],
                [102.5, 20.0, 14.0, 0.03],
                [101.0, 0.0, 0.0, 0.03],
                [103.0, 20.0, 14.0, 0.03],
                [100.25, 0.0, 0.0, 0.03],
                [102.25, 20.0, 14.0, 0.03],
            ],
        );
        let tables = HydraulicTables {
            face_memo: FaceMemo::new(4),
            cell_volume: Arc::new(cv),
            face_area: Arc::new(fa),
        };
        Geometry {
            areas: vec![FlowArea::new("TestArea".into(), mesh, tables)],
        }
    }

    #[test]
    fn interior_edit_with_preserved_length_and_mtime_misses_cache() {
        use fast_unsteady_bundle::hdf::H5;
        use std::io::{Seek, SeekFrom};
        let dir = std::env::temp_dir().join(format!("fu-mesh-digest-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let plan = dir.join("plan.hdf");
        fast_unsteady_h5::write_new(&Default::default(), &plan).unwrap();
        let writer = std::fs::File::options().write(true).open(&plan).unwrap();
        writer.set_len(256 * 1024).unwrap();
        drop(writer);
        let modified = std::fs::metadata(&plan).unwrap().modified().unwrap();
        let before = H5::open_in_memory(&plan).unwrap();
        let (_, first) = load_or_build(&dir, &plan, || Ok(sample_geometry())).unwrap();
        let mut writer = std::fs::File::options().write(true).open(&plan).unwrap();
        writer.seek(SeekFrom::Start(128 * 1024)).unwrap();
        writer.write_all(&0.04f32.to_le_bytes()).unwrap();
        writer.set_modified(modified).unwrap();
        drop(writer);
        assert_eq!(
            std::fs::metadata(&plan).unwrap().modified().unwrap(),
            modified
        );
        let (_, second) = load_or_build(&dir, &plan, || Ok(sample_geometry())).unwrap();
        assert!(!second.cache_hit);
        assert_ne!(first.source_sha256, second.source_sha256);
        let (_, old_hit) = load_snapshot(&dir, &before).unwrap();
        let (_, new_hit) = load_snapshot(&dir, &H5::open_in_memory(&plan).unwrap()).unwrap();
        assert_eq!(old_hit.source_sha256, first.source_sha256);
        assert_eq!(new_hit.source_sha256, second.source_sha256);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn cache_hit_enforces_strict_htab_like_a_cold_load() {
        // Use a subprocess to avoid mutating the environment of parallel tests.
        const CHILD: &str = "FU_TEST_CACHE_HTAB_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "mesh_cache::tests::cache_hit_enforces_strict_htab_like_a_cold_load",
                ])
                .env(CHILD, "1")
                .env("FAST_UNSTEADY_HTAB_STRICT", "1")
                .env("FAST_UNSTEADY_STRICT_VOLUME", "1")
                .output()
                .unwrap();
            assert!(child.status.success(), "{child:?}");
            return;
        }
        let dir = std::env::temp_dir().join(format!("fu-mesh-htab-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let plan = dir.join("source");
        std::fs::write(&plan, b"plan").unwrap();
        let mut invalid = sample_geometry();
        Arc::make_mut(&mut invalid.areas[0].tables.cell_volume).curve_mut(0)[1][1] = 150.0;
        let cold = crate::htab::certify::audit_or_enforce_from_env(&invalid.areas[0]).unwrap_err();
        assert!(cold.contains("strict certification failed"));
        let digest: [u8; 32] = Sha256::digest(b"plan").into();
        write_fumesh(
            &invalid,
            4,
            digest,
            &dir.join(format!("{}.fumesh", hex_encode(&digest))),
        )
        .unwrap();
        let warm = load_or_build(&dir, &plan, || {
            panic!("certification failure must propagate")
        })
        .unwrap_err();
        assert_eq!(warm, cold);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn failed_cache_publish_removes_temporary_file() {
        let dir = std::env::temp_dir().join(format!("fu-mesh-publish-{}", std::process::id()));
        let target = dir.join("occupied");
        std::fs::create_dir_all(&target).unwrap();
        assert!(write_fumesh(&sample_geometry(), 1, [0; 32], &target).is_err());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fumesh_roundtrip_is_bit_exact_and_rejects_corruption() {
        let dir = std::env::temp_dir().join(format!("fu-mesh-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fake_hdf = dir.join("fake.p01.tmp.hdf");
        std::fs::write(&fake_hdf, b"synthetic-hdf-payload-1234567890").unwrap();
        let cache_dir = dir.join("cache");

        // Miss -> builds & writes .fumesh
        let (g1, s1) = load_or_build(&cache_dir, &fake_hdf, || Ok(sample_geometry())).unwrap();
        assert!(!s1.cache_hit);
        assert!(s1.cache_path.is_file());
        assert_eq!(s1.cache_bytes % PAGE_SIZE as u64, 0);

        // Hit -> loads zero-copy mmap .fumesh without calling builder
        let (g2, s2) = load_or_build(&cache_dir, &fake_hdf, || {
            panic!("builder must not run on cache hit")
        })
        .unwrap();
        assert!(s2.cache_hit);
        assert_eq!(s1.source_sha256, s2.source_sha256);

        let a1 = &g1.areas[0];
        let a2 = &g2.areas[0];
        assert_eq!(a1.name, a2.name);
        assert_eq!(a1.mesh.physical_cell_count, a2.mesh.physical_cell_count);
        assert_eq!(a1.mesh.face_points, a2.mesh.face_points);
        assert_eq!(a1.mesh.cell_edge_vectors, a2.mesh.cell_edge_vectors);
        assert_eq!(a1.mesh.cell_faces, a2.mesh.cell_faces);
        assert_eq!(
            a1.tables.cell_volume.curve(0),
            a2.tables.cell_volume.curve(0)
        );
        assert_eq!(
            a1.tables.cell_volume.curve(1),
            a2.tables.cell_volume.curve(1)
        );
        for f in 0..4 {
            assert_eq!(a1.tables.face_area.curve(f), a2.tables.face_area.curve(f));
        }

        // Windows prevents writes while the read-only mapping is live.
        drop((g1, g2));
        // Flip a byte in the payload -> checksum catches corruption & falls back cleanly
        let mut raw = std::fs::read(&s1.cache_path).unwrap();
        let digest: [u8; 32] = Sha256::digest(std::fs::read(&fake_hdf).unwrap()).into();
        let size = std::fs::metadata(&fake_hdf).unwrap().len();
        for (offset, expected) in [
            (16, "area count"),
            (FIXED_HEADER_LEN, "directory length"),
            (20, "header checksum"),
        ] {
            let mut corrupt = raw.clone();
            corrupt[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            std::fs::write(&s1.cache_path, &corrupt).unwrap();
            assert!(
                read_fumesh(&s1.cache_path, size, digest)
                    .unwrap_err()
                    .contains(expected)
            );
        }
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        std::fs::write(&s1.cache_path, &raw).unwrap();
        let mut rebuilt = false;
        let (_g3, s3) = load_or_build(&cache_dir, &fake_hdf, || {
            rebuilt = true;
            Ok(sample_geometry())
        })
        .unwrap();
        assert!(rebuilt);
        assert!(!s3.cache_hit);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
