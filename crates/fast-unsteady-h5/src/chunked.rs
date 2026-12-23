//! Fast full reads of chunked datasets stored the way HEC-RAS stores them: a version 1 B-tree
//! chunk index, no filter or deflate only, and every chunk present.
//!
//! Native geometry preprocessing writes some large tables one row per chunk
//! (`Property Tables/XSEC Value` is 78,980 chunks of 92 bytes on Canal p01). `hdf5-reader`
//! decodes such a dataset at about 4.7 µs a chunk, mostly setting up a new inflate state per
//! chunk. This path walks the B-tree once and inflates every chunk with one reset decompressor
//! per thread, on the codec pool ([`crate::IO_THREADS_ENV`]) when the dataset is large.
//!
//! Anything else (other filters, a filter skipped on a chunk, missing chunks, other chunk
//! indexes) returns `None`, and the caller reads through `hdf5-reader`. The result
//! is the logical bytes `Dataset::read_raw_bytes` returns; `tests/chunked.rs` checks that on
//! every dataset of real plan files.

use hdf5_reader::{
    Dataset as RDataset, Hdf5File,
    btree_v1::{BTreeV1Key, collect_btree_v1_leaves_storage},
    messages::{HdfMessage, layout::DataLayout},
    object_header::ObjectHeader,
};

/// Decoded bytes at or above which chunks are inflated on the codec pool.
#[cfg(feature = "parallel")]
const PARALLEL_MIN_BYTES: usize = 1 << 20;

thread_local! {
    static INFLATE: std::cell::RefCell<Option<flate2::Decompress>> =
        const { std::cell::RefCell::new(None) };
}

/// Inflates one zlib stream into `out`, which must be filled exactly.
fn inflate_into(stored: &[u8], out: &mut [u8]) -> Option<()> {
    INFLATE.with(|cell| {
        let mut slot = cell.borrow_mut();
        let z = slot.get_or_insert_with(|| flate2::Decompress::new(true));
        z.reset(true);
        let status = z
            .decompress(stored, out, flate2::FlushDecompress::Finish)
            .ok()?;
        (status == flate2::Status::StreamEnd && z.total_out() as usize == out.len()).then_some(())
    })
}

struct Layout {
    btree: u64,
    /// The layout message's dimensions, as the B-tree keys are sized by them.
    dims: Vec<u32>,
    chunk: Vec<u64>,
    element: usize,
    deflate: bool,
}

fn layout(file: &Hdf5File, dataset: &RDataset) -> Option<Layout> {
    let sb = file.superblock();
    let header = ObjectHeader::parse_at_storage(
        file.storage(),
        dataset.address(),
        sb.offset_size,
        sb.length_size,
    )
    .ok()?;
    let mut found = None;
    let mut deflate = false;
    let mut pipelines = 0;
    for message in header.messages {
        match message {
            HdfMessage::DataLayout(l) => match l.layout {
                DataLayout::Chunked {
                    address,
                    dims,
                    element_size,
                    chunk_indexing: None,
                } => found = Some((address, dims, element_size)),
                _ => return None,
            },
            HdfMessage::FilterPipeline(p) => {
                pipelines += 1;
                for f in &p.filters {
                    match (f.id, f.client_data.as_slice()) {
                        (1, [_]) => deflate = true,
                        _ => return None,
                    }
                }
                if p.filters.len() > 1 || pipelines > 1 {
                    return None;
                }
            }
            HdfMessage::ExternalFiles(_) => return None,
            _ => {}
        }
    }
    let (btree, dims, element) = found?;
    let rank = dataset.shape().len();
    let chunk: Vec<u64> = dims.iter().take(rank).map(|&d| u64::from(d)).collect();
    if rank == 0 || chunk.len() != rank || chunk.contains(&0) || element == 0 {
        return None;
    }
    Some(Layout {
        btree,
        dims,
        chunk,
        element: element as usize,
        deflate,
    })
}

/// The dataset's logical bytes (row-major, in the stored byte order), or `None` when its storage
/// is not the plain v1-B-tree deflate layout with every chunk present.
pub fn read_v1_deflate(file: &Hdf5File, dataset: &RDataset) -> Option<Vec<u8>> {
    let layout = layout(file, dataset)?;
    let shape: Vec<u64> = dataset.shape().to_vec();
    let rank = shape.len();
    let elem = layout.element;
    if shape.contains(&0) {
        return None;
    }
    let total = usize::try_from(shape.iter().product::<u64>()).ok()? * elem;
    let counts: Vec<u64> = shape
        .iter()
        .zip(&layout.chunk)
        .map(|(s, c)| s.div_ceil(*c))
        .collect();
    let expected = usize::try_from(counts.iter().product::<u64>()).ok()?;
    let sb = file.superblock();
    let leaves = collect_btree_v1_leaves_storage(
        file.storage(),
        layout.btree,
        sb.offset_size,
        sb.length_size,
        Some(layout.dims.len() as u32),
        &layout.dims,
        None,
    )
    .ok()?;
    if leaves.len() != expected {
        return None;
    }
    // Each chunk's row-major index, its stored address and size; every index exactly once.
    let mut chunks = Vec::with_capacity(leaves.len());
    let mut seen = vec![false; expected];
    for (key, address) in leaves {
        let BTreeV1Key::RawData {
            chunk_size,
            filter_mask,
            offsets,
        } = key
        else {
            return None;
        };
        if filter_mask != 0 || offsets.len() < rank {
            return None;
        }
        let mut index = 0usize;
        for i in 0..rank {
            let o = offsets[i];
            if o % layout.chunk[i] != 0 || o >= shape[i] {
                return None;
            }
            index = index * counts[i] as usize + (o / layout.chunk[i]) as usize;
        }
        if std::mem::replace(&mut seen[index], true) {
            return None;
        }
        chunks.push((offsets[..rank].to_vec(), address, chunk_size as usize));
    }
    let chunk_elems = usize::try_from(layout.chunk.iter().product::<u64>()).ok()?;
    let chunk_bytes = chunk_elems * elem;
    let storage = file.storage();
    let decode = |&(_, address, size): &(Vec<u64>, u64, usize)| -> Option<Vec<u8>> {
        let stored = storage.read_range(address, size).ok()?;
        let mut out = vec![0u8; chunk_bytes];
        if layout.deflate {
            inflate_into(&stored, &mut out)?;
        } else if stored.len() == chunk_bytes {
            out.copy_from_slice(&stored);
        } else {
            return None;
        }
        Some(out)
    };
    #[cfg(feature = "parallel")]
    let decoded: Option<Vec<Vec<u8>>> = match crate::codec_pool() {
        Some(pool) if total >= PARALLEL_MIN_BYTES && chunks.len() > 1 => {
            use rayon::prelude::*;
            pool.install(|| chunks.par_iter().map(decode).collect())
        }
        _ => chunks.iter().map(decode).collect(),
    };
    #[cfg(not(feature = "parallel"))]
    let decoded: Option<Vec<Vec<u8>>> = chunks.iter().map(decode).collect();
    let decoded = decoded?;
    // Copy each chunk's rows (innermost runs) into place, clipping at the dataset's edges.
    let mut out = vec![0u8; total];
    let inner = layout.chunk[rank - 1] as usize;
    let rows = chunk_elems / inner;
    let mut pos = vec![0u64; rank];
    for ((origin, _, _), bytes) in chunks.iter().zip(&decoded) {
        let n = (shape[rank - 1] - origin[rank - 1]).min(inner as u64) as usize;
        for r in 0..rows {
            let mut rr = r;
            let mut inside = true;
            pos[rank - 1] = origin[rank - 1];
            for i in (0..rank - 1).rev() {
                pos[i] = origin[i] + (rr as u64 % layout.chunk[i]);
                rr /= layout.chunk[i] as usize;
                inside &= pos[i] < shape[i];
            }
            if !inside {
                continue;
            }
            let start = pos
                .iter()
                .zip(&shape)
                .fold(0usize, |at, (p, s)| at * *s as usize + *p as usize);
            out[start * elem..(start + n) * elem]
                .copy_from_slice(&bytes[r * inner * elem..(r * inner + n) * elem]);
        }
    }
    Some(out)
}
