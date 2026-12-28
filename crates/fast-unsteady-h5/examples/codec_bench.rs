//! Head-to-head RFC-1950 zlib codec benchmark on real `(16, 16384)` shuffled HDF5 tiles
//! from real HEC-RAS 2D meshes (`Kalamazoo`, `MIDG02`, `EastGalvBay`, `Cummins`).
//!
//! Benchmarks BOTH compression (levels 1, 4, 6) AND decompression across:
//! 1. `miniz_oxide` (current scalar writer)
//! 2. `flate2` w/ `zlib-rs` (workspace `flate2 1.1.11` + `zlib-rs 0.6.9`)
//! 3. `libdeflater` (`libdeflate` C/SIMD block codec, when `simd-deflate` feature is enabled)
//!
//! Also verifies 100% bit-exact cross-codec RFC-1950 roundtrip on every single tile!

use fast_unsteady_h5::slim::FIM_SLIM_SERIES_ROOT;
use hdf5_reader::Hdf5File;
use rayon::prelude::*;
use std::path::PathBuf;
use std::time::Instant;

fn shuffle_f32(src: &[u8]) -> Vec<u8> {
    let n = src.len() / 4;
    let mut dst = vec![0u8; src.len()];
    let (elems, tail) = src.as_chunks::<4>();
    let (body, rest) = dst.split_at_mut(elems.len() * 4);
    rest.copy_from_slice(tail);
    for (k, lane) in body.chunks_mut(n.max(1)).enumerate() {
        for (out, val) in lane.iter_mut().zip(elems) {
            *out = val[k];
        }
    }
    dst
}

/// Extract real `(min(16, nt), min(16384, ne))` shuffled f32 tiles from all kept 2D series.
fn extract_shuffled_tiles(h5: &Hdf5File) -> (String, Vec<Vec<u8>>) {
    let areas_grp = h5.group(FIM_SLIM_SERIES_ROOT).expect("2D Flow Areas TS");
    let (subgroups, _) = areas_grp.members().expect("members");
    let mesh = subgroups[0].name().to_owned();
    let ts_root = format!("{FIM_SLIM_SERIES_ROOT}/{mesh}");
    let (_, ts_ds) = h5.group(&ts_root).unwrap().members().unwrap();

    let mut tiles = Vec::new();
    for d in ts_ds {
        let name = d.name();
        if !matches!(
            name,
            "Water Surface"
                | "Face Flow"
                | "Face Velocity"
                | "Cell Cumulative Precipitation Depth"
                | "Cell Cumulative Excess Depth"
        ) {
            continue;
        }
        let shape = d.shape().to_vec();
        if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
            continue;
        }
        let raw = d.read_raw_bytes().expect("read series");
        let nt = shape[0] as usize;
        let ne = shape[1] as usize;
        let tc = nt.min(16);
        let ec = ne.min(16_384);
        let tile_bytes = tc * ec * 4;
        let stride = ne * 4;
        for r0 in (0..nt).step_by(tc) {
            let nrows = (nt - r0).min(tc);
            for c0 in (0..ne).step_by(ec) {
                let ncols = (ne - c0).min(ec);
                let mut buf = vec![0u8; tile_bytes];
                let copy_bytes = ncols * 4;
                let tile_stride = ec * 4;
                let base_col = c0 * 4;
                for r in 0..nrows {
                    let src_off = (r0 + r) * stride + base_col;
                    let dst_off = r * tile_stride;
                    buf[dst_off..dst_off + copy_bytes]
                        .copy_from_slice(&raw[src_off..src_off + copy_bytes]);
                }
                tiles.push(shuffle_f32(&buf));
            }
        }
    }
    (mesh, tiles)
}

fn miniz_compress(data: &[u8], level: u32) -> Vec<u8> {
    use miniz_oxide::deflate::core::CompressorOxide;
    use miniz_oxide::{DataFormat, MZError, MZFlush, MZStatus, deflate::stream::deflate};
    thread_local! {
        static Z: std::cell::RefCell<Option<(u8, Box<CompressorOxide>)>> = const { std::cell::RefCell::new(None) };
        static OUT: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let lvl = level.min(10) as u8;
    Z.with(|cell| {
        let mut slot = cell.borrow_mut();
        let z = match slot.as_mut() {
            Some((l, z)) if *l == lvl => {
                z.reset();
                z
            }
            _ => {
                let mut z: Box<CompressorOxide> = Box::default();
                z.set_format_and_level(DataFormat::Zlib, lvl);
                *slot = Some((lvl, z));
                &mut slot.as_mut().unwrap().1
            }
        };
        OUT.with(|buf| {
            let mut out = buf.borrow_mut();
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
                        let len = out.len();
                        out.resize(len + len.max(64), 0);
                    }
                    Err(e) => panic!("miniz deflate error: {e:?}"),
                }
            }
            out[..written].to_vec()
        })
    })
}

fn miniz_decompress(data: &[u8], expected_len: usize) -> Vec<u8> {
    let out = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(data, expected_len)
        .expect("miniz inflate");
    assert_eq!(out.len(), expected_len);
    out
}

fn zlibrs_compress(data: &[u8], level: u32) -> Vec<u8> {
    use flate2::{Compress, Compression, FlushCompress, Status};
    thread_local! {
        static Z: std::cell::RefCell<Option<(u32, Compress)>> = const { std::cell::RefCell::new(None) };
        static OUT: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let lvl = level.min(9);
    Z.with(|cell| {
        let mut slot = cell.borrow_mut();
        let z = match slot.as_mut() {
            Some((l, z)) if *l == lvl => {
                z.reset();
                z
            }
            _ => {
                let z = Compress::new(Compression::new(lvl), true);
                *slot = Some((lvl, z));
                &mut slot.as_mut().unwrap().1
            }
        };
        OUT.with(|buf| {
            let mut out = buf.borrow_mut();
            let worst = data.len() + data.len() / 1000 + 64;
            if out.len() < worst {
                out.resize(worst, 0);
            }
            let (mut read, mut written) = (0, 0);
            loop {
                let before_in = z.total_in();
                let before_out = z.total_out();
                let status = z
                    .compress(&data[read..], &mut out[written..], FlushCompress::Finish)
                    .expect("zlib-rs compress");
                read += (z.total_in() - before_in) as usize;
                written += (z.total_out() - before_out) as usize;
                match status {
                    Status::StreamEnd => break,
                    Status::Ok | Status::BufError => {
                        let len = out.len();
                        out.resize(len + len.max(64), 0);
                    }
                }
            }
            out[..written].to_vec()
        })
    })
}

fn zlibrs_decompress(data: &[u8], expected_len: usize) -> Vec<u8> {
    use flate2::{Decompress, FlushDecompress, Status};
    thread_local! {
        static Z: std::cell::RefCell<Option<Decompress>> = const { std::cell::RefCell::new(None) };
    }
    let mut out = vec![0u8; expected_len];
    Z.with(|cell| {
        let mut slot = cell.borrow_mut();
        let z = slot.get_or_insert_with(|| Decompress::new(true));
        z.reset(true);
        let status = z
            .decompress(data, &mut out, FlushDecompress::Finish)
            .expect("zlib-rs decompress");
        assert_eq!(status, Status::StreamEnd);
        assert_eq!(z.total_out() as usize, expected_len);
    });
    out
}

#[cfg(feature = "simd-deflate")]
fn libdeflate_compress(data: &[u8], level: u32) -> Vec<u8> {
    use libdeflater::{CompressionLvl, Compressor};
    thread_local! {
        static Z: std::cell::RefCell<Option<(i32, Compressor)>> = const { std::cell::RefCell::new(None) };
        static OUT: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let lvl = (level as i32).clamp(1, 12);
    Z.with(|cell| {
        let mut slot = cell.borrow_mut();
        let z = match slot.as_mut() {
            Some((l, z)) if *l == lvl => z,
            _ => {
                let z = Compressor::new(CompressionLvl::new(lvl).unwrap());
                *slot = Some((lvl, z));
                &mut slot.as_mut().unwrap().1
            }
        };
        let bound = z.zlib_compress_bound(data.len());
        OUT.with(|buf| {
            let mut out = buf.borrow_mut();
            if out.len() < bound {
                out.resize(bound, 0);
            }
            let written = z
                .zlib_compress(data, &mut out[..bound])
                .expect("libdeflate zlib_compress");
            out[..written].to_vec()
        })
    })
}

#[cfg(feature = "simd-deflate")]
fn libdeflate_decompress(data: &[u8], expected_len: usize) -> Vec<u8> {
    use libdeflater::Decompressor;
    thread_local! {
        static Z: std::cell::RefCell<Option<Decompressor>> = const { std::cell::RefCell::new(None) };
    }
    let mut out = vec![0u8; expected_len];
    Z.with(|cell| {
        let mut slot = cell.borrow_mut();
        let z = slot.get_or_insert_with(Decompressor::new);
        let written = z
            .zlib_decompress(data, &mut out)
            .expect("libdeflate zlib_decompress");
        assert_eq!(written, expected_len);
    });
    out
}

#[allow(clippy::too_many_arguments)]
fn bench_codec(
    model: &str,
    codec: &str,
    level: u32,
    tiles: &[Vec<u8>],
    raw_bytes: usize,
    comp_fn: fn(&[u8], u32) -> Vec<u8>,
    decomp_fn: fn(&[u8], usize) -> Vec<u8>,
    cross_check_fn: fn(&[u8], usize) -> Vec<u8>,
) {
    // Warmup + verify every tile roundtrip (own decoder + cross decoder!)
    let compressed: Vec<Vec<u8>> = tiles.par_iter().map(|t| comp_fn(t, level)).collect();
    let comp_bytes: usize = compressed.iter().map(Vec::len).sum();

    // Strict bit-exactness check on EVERY tile (both self-decode and cross-codec decode!)
    tiles
        .par_iter()
        .zip(&compressed)
        .enumerate()
        .for_each(|(i, (orig, c))| {
            let d1 = decomp_fn(c, orig.len());
            assert_eq!(
                d1, *orig,
                "{model} {codec} L{level} tile {i} self-decode mismatch"
            );
            let d2 = cross_check_fn(c, orig.len());
            assert_eq!(
                d2, *orig,
                "{model} {codec} L{level} tile {i} cross-decode mismatch"
            );
        });

    // Timed parallel compression (best of 3)
    let mut best_c_ms = f64::INFINITY;
    for _ in 0..3 {
        let t0 = Instant::now();
        let out: Vec<Vec<u8>> = tiles.par_iter().map(|t| comp_fn(t, level)).collect();
        std::hint::black_box(&out);
        best_c_ms = best_c_ms.min(t0.elapsed().as_secs_f64() * 1000.0);
    }

    // Timed parallel decompression (best of 3)
    let mut best_d_ms = f64::INFINITY;
    for _ in 0..3 {
        let t0 = Instant::now();
        let out: Vec<Vec<u8>> = compressed
            .par_iter()
            .zip(tiles)
            .map(|(c, orig)| decomp_fn(c, orig.len()))
            .collect();
        std::hint::black_box(&out);
        best_d_ms = best_d_ms.min(t0.elapsed().as_secs_f64() * 1000.0);
    }

    let ratio = raw_bytes as f64 / comp_bytes.max(1) as f64;
    let c_mbs = (raw_bytes as f64 / (1024.0 * 1024.0)) / (best_c_ms / 1000.0);
    let d_mbs = (raw_bytes as f64 / (1024.0 * 1024.0)) / (best_d_ms / 1000.0);
    println!(
        "{{\"model\":{:?},\"codec\":{:?},\"level\":{},\"tiles\":{},\"raw_bytes\":{},\"comp_bytes\":{},\"ratio\":{:.3},\"comp_ms\":{:.2},\"comp_mbs\":{:.1},\"decomp_ms\":{:.2},\"decomp_mbs\":{:.1},\"verified\":true}}",
        model,
        codec,
        level,
        tiles.len(),
        raw_bytes,
        comp_bytes,
        ratio,
        best_c_ms,
        c_mbs,
        best_d_ms,
        d_mbs
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: codec_bench <LABEL> <NATIVE_HDF>");
        std::process::exit(2);
    }
    let label = &args[0];
    let path = PathBuf::from(&args[1]);
    let bytes = std::fs::read(&path).expect("read hdf");
    let h5 = Hdf5File::from_vec(bytes).expect("parse hdf");
    let (mesh, tiles) = extract_shuffled_tiles(&h5);
    let raw_bytes: usize = tiles.iter().map(Vec::len).sum();
    eprintln!(
        "[{label}] mesh={mesh} tiles={} raw={:.2} MiB",
        tiles.len(),
        raw_bytes as f64 / (1024.0 * 1024.0)
    );

    for level in [1u32, 4, 6] {
        bench_codec(
            label,
            "miniz_oxide",
            level,
            &tiles,
            raw_bytes,
            miniz_compress,
            miniz_decompress,
            zlibrs_decompress,
        );
        bench_codec(
            label,
            "zlib-rs",
            level,
            &tiles,
            raw_bytes,
            zlibrs_compress,
            zlibrs_decompress,
            miniz_decompress,
        );
        #[cfg(feature = "simd-deflate")]
        bench_codec(
            label,
            "libdeflater",
            level,
            &tiles,
            raw_bytes,
            libdeflate_compress,
            libdeflate_decompress,
            zlibrs_decompress,
        );
    }
}
