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
    #[cfg(feature = "simd-deflate")]
    static LIBDEFLATE_INFLATE: std::cell::RefCell<Option<libdeflater::Decompressor>> =
        const { std::cell::RefCell::new(None) };
    static BAND_BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    static UNSHUFFLE_BUF: std::cell::RefCell<Vec<u8>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Inflates one zlib stream into `out`, which must be filled exactly.
fn inflate_into(stored: &[u8], out: &mut [u8]) -> Option<()> {
    #[cfg(feature = "simd-deflate")]
    {
        let ok = LIBDEFLATE_INFLATE.with(|cell| {
            let mut slot = cell.borrow_mut();
            let z = slot.get_or_insert_with(libdeflater::Decompressor::new);
            matches!(z.zlib_decompress(stored, out), Ok(n) if n == out.len())
        });
        if ok {
            return Some(());
        }
    }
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

fn unshuffle_fixed<const N: usize>(src: &[u8], dst: &mut [u8]) {
    let count = src.len() / N;
    let body_len = count * N;
    let (dst_elems, dst_tail) = dst.as_chunks_mut::<N>();
    dst_tail.copy_from_slice(&src[body_len..]);
    for k in 0..N {
        let lane = &src[k * count..(k + 1) * count];
        for (out, &byte) in dst_elems.iter_mut().zip(lane) {
            out[k] = byte;
        }
    }
}

fn unshuffle_into(src: &[u8], dst: &mut [u8], width: usize) {
    if width <= 1 {
        dst.copy_from_slice(src);
        return;
    }
    match width {
        4 => unshuffle_fixed::<4>(src, dst),
        8 => unshuffle_fixed::<8>(src, dst),
        _ => {
            let count = src.len() / width;
            for i in 0..count {
                for k in 0..width {
                    dst[i * width + k] = src[k * count + i];
                }
            }
            dst[count * width..].copy_from_slice(&src[count * width..]);
        }
    }
}

/// Copies the rows of a decoded chunk, `width` bytes each, to byte `from` of each row of `band`.
/// The chunk's rows below the band and its columns past the row are padding.
fn scatter(chunk: &[u8], width: usize, band: &mut [u8], row_bytes: usize, from: usize) {
    fn fixed<const N: usize>(chunk: &[u8], band: &mut [u8], row_bytes: usize, from: usize) {
        let values = chunk.as_chunks::<N>().0;
        for (row, value) in band.chunks_exact_mut(row_bytes).zip(values) {
            row[from..from + N].copy_from_slice(value);
        }
    }
    let kept = width.min(row_bytes - from);
    match width {
        4 if kept == width => fixed::<4>(chunk, band, row_bytes, from),
        8 if kept == width => fixed::<8>(chunk, band, row_bytes, from),
        _ => {
            for (row, value) in band
                .chunks_exact_mut(row_bytes)
                .zip(chunk.chunks_exact(width))
            {
                row[from..from + kept].copy_from_slice(&value[..kept]);
            }
        }
    }
}

struct Layout {
    btree: u64,
    /// The layout message's dimensions, as the B-tree keys are sized by them.
    dims: Vec<u32>,
    chunk: Vec<u64>,
    element: usize,
    deflate: bool,
    shuffle: Option<usize>,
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
    let mut shuffle = None;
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
                if pipelines > 1 || p.filters.len() > 2 {
                    return None;
                }
                for f in &p.filters {
                    match (f.id, f.client_data.as_slice()) {
                        (2, [w]) if shuffle.is_none() && !deflate && *w > 0 => {
                            shuffle = Some(*w as usize);
                        }
                        (1, [_]) if !deflate => deflate = true,
                        _ => return None,
                    }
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
        shuffle,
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
    let mut chunks = vec![(0u64, 0usize); expected];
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
        chunks[index] = (address, chunk_size as usize);
    }
    let chunk_elems = usize::try_from(layout.chunk.iter().product::<u64>()).ok()?;
    let chunk_bytes = chunk_elems.checked_mul(elem)?;
    let storage = file.storage();
    let decode = |&(address, size): &(u64, usize), dst: &mut [u8]| -> Option<()> {
        let stored = storage.read_range(address, size).ok()?;
        match (layout.deflate, layout.shuffle) {
            (true, Some(w)) => {
                UNSHUFFLE_BUF.with(|cell| {
                    let mut tmp = cell.borrow_mut();
                    if tmp.len() < chunk_bytes {
                        tmp.resize(chunk_bytes, 0);
                    }
                    inflate_into(&stored, &mut tmp[..chunk_bytes])?;
                    unshuffle_into(&tmp[..chunk_bytes], dst, w);
                    Some(())
                })?;
            }
            (true, None) => {
                inflate_into(&stored, dst)?;
            }
            (false, Some(w)) if stored.len() == chunk_bytes => {
                unshuffle_into(&stored, dst, w);
            }
            (false, None) if stored.len() == chunk_bytes => {
                dst.copy_from_slice(&stored);
            }
            _ => return None,
        }
        Some(())
    };
    #[cfg(feature = "parallel")]
    let pool = crate::codec_pool().filter(|_| total >= PARALLEL_MIN_BYTES && chunks.len() > 1);
    let decode_batch = |batch: &[(u64, usize)], dst: &mut [u8]| -> Option<()> {
        #[cfg(feature = "parallel")]
        if let Some(pool) = &pool {
            use rayon::prelude::*;
            return pool.install(|| {
                batch
                    .par_iter()
                    .zip(dst.par_chunks_exact_mut(chunk_bytes))
                    .try_for_each(|(chunk, dst)| decode(chunk, dst))
            });
        }
        batch
            .iter()
            .zip(dst.chunks_exact_mut(chunk_bytes))
            .try_for_each(|(chunk, dst)| decode(chunk, dst))
    };

    let mut out = vec![0u8; total];
    if layout.chunk[1..] == shape[1..] {
        // Full-width slabs have disjoint, contiguous destinations. Only the
        // last slab may have trailing padding outside the logical dataset.
        let full = total / chunk_bytes;
        let (body, tail) = out.split_at_mut(full * chunk_bytes);
        decode_batch(&chunks[..full], body)?;
        if !tail.is_empty() {
            let mut scratch = vec![0; chunk_bytes];
            decode(&chunks[full], &mut scratch)?;
            tail.copy_from_slice(&scratch[..tail.len()]);
        }
        return Some(out);
    }

    // The tables of a large mesh store one column per chunk. Chunks at one row offset fill one
    // band of rows, and bands do not overlap, so each is decoded and scattered on its own.
    if rank == 2 {
        let across = counts[1] as usize;
        let row_bytes = shape[1] as usize * elem;
        let band_bytes = layout.chunk[0] as usize * row_bytes;
        let fill = |(chunks, band): (&[(u64, usize)], &mut [u8])| -> Option<()> {
            BAND_BUF.with(|cell| {
                let mut bytes = cell.borrow_mut();
                bytes.resize(chunk_bytes, 0);
                for (column, chunk) in chunks.iter().enumerate() {
                    decode(chunk, &mut bytes)?;
                    let from = column * layout.chunk[1] as usize * elem;
                    scatter(
                        &bytes,
                        layout.chunk[1] as usize * elem,
                        band,
                        row_bytes,
                        from,
                    );
                }
                Some(())
            })
        };
        #[cfg(feature = "parallel")]
        let alone = if let Some(pool) = &pool {
            // With fewer bands than threads, the path below shares out the chunks instead.
            if counts[0] as usize >= pool.current_num_threads() {
                use rayon::prelude::*;
                pool.install(|| {
                    chunks
                        .par_chunks(across)
                        .zip(out.par_chunks_mut(band_bytes))
                        .try_for_each(fill)
                })?;
                return Some(out);
            }
            false
        } else {
            true
        };
        #[cfg(not(feature = "parallel"))]
        let alone = true;
        if alone {
            chunks
                .chunks(across)
                .zip(out.chunks_mut(band_bytes))
                .try_for_each(fill)?;
            return Some(out);
        }
    }

    // Tiles can interleave in the destination. Reuse a bounded batch of
    // decoded bytes and scatter clipped inner runs in row-major order.
    let batch_len = ((4 << 20) / chunk_bytes).max(1).min(expected);
    let mut scratch = vec![0; batch_len * chunk_bytes];
    let inner = layout.chunk[rank - 1] as usize;
    let rows = chunk_elems / inner;
    let mut pos = vec![0u64; rank];
    let mut origin = vec![0u64; rank];
    for (batch_no, batch) in chunks.chunks(batch_len).enumerate() {
        let decoded = &mut scratch[..batch.len() * chunk_bytes];
        decode_batch(batch, decoded)?;
        for (local, bytes) in decoded.chunks_exact(chunk_bytes).enumerate() {
            let mut index = batch_no * batch_len + local;
            for i in (0..rank).rev() {
                origin[i] = (index as u64 % counts[i]) * layout.chunk[i];
                index /= counts[i] as usize;
            }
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
    }
    Some(out)
}
