//! Typed constructors for attributes and datasets.
//!
//! Strings are fixed-width ASCII (the representation HEC-RAS uses), numbers are little-endian.
//! Result arrays are written the way native HEC-RAS writes them: one chunk covering the array,
//! deflate level 1, and an unlimited first (time) axis.

use crate::writer::{Attr, Dataset, H5Type, Storage, Values};

/// Marks an unlimited axis in `Dataset::max_shape`.
pub const UNLIMITED: u64 = u64::MAX;

pub const F32: H5Type = H5Type::Float { size: 4 };
pub const F64: H5Type = H5Type::Float { size: 8 };
pub const I32: H5Type = H5Type::Int {
    size: 4,
    signed: true,
};

fn fixed(s: &str, width: usize) -> Vec<u8> {
    let mut b = s.as_bytes().to_vec();
    b.truncate(width);
    b.resize(width, 0);
    b
}

fn fixed_space(s: &str, width: usize) -> Vec<u8> {
    let mut b = s.as_bytes().to_vec();
    b.truncate(width);
    b.resize(width, b' ');
    b
}

/// A fixed-width, space-padded ASCII string datatype (`H5T_STR_SPACEPAD`), matching HEC-RAS
/// native `Reference Lines/Name` and `Reference Points/Name` datasets.
pub fn space_padded_str(width: u32) -> H5Type {
    let width = width.max(1);
    let mut message = Vec::with_capacity(8);
    // Class 3 (string), version 1, padding = 2 (H5T_STR_SPACEPAD), cset = 0 (ASCII).
    message.push(3 | (1 << 4));
    message.extend_from_slice(&[2, 0, 0]);
    message.extend_from_slice(&width.to_le_bytes());
    H5Type::Encoded { message, width }
}

/// A scalar fixed-width string attribute exactly as long as `s`.
pub fn attr_str(name: &str, s: &str) -> Attr {
    Attr::text(name, s)
}

pub fn attr_f32(name: &str, v: f32) -> Attr {
    Attr {
        name: name.into(),
        dtype: F32,
        shape: None,
        values: Values::Bytes(v.to_le_bytes().to_vec()),
    }
}

pub fn attr_i32(name: &str, v: i32) -> Attr {
    Attr {
        name: name.into(),
        dtype: I32,
        shape: None,
        values: Values::Bytes(v.to_le_bytes().to_vec()),
    }
}

pub fn attr_i32_array(name: &str, v: &[i32]) -> Attr {
    Attr::numbers(
        name,
        I32,
        v.len(),
        v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    )
}

/// A string-array attribute of `width`-byte elements and the given shape (row-major).
pub fn attr_str_array(name: &str, width: u32, shape: &[u64], values: &[&str]) -> Attr {
    Attr {
        name: name.into(),
        dtype: H5Type::Str { len: width },
        shape: Some(shape.to_vec()),
        values: Values::Bytes(
            values
                .iter()
                .flat_map(|s| fixed(s, width as usize))
                .collect(),
        ),
    }
}

/// Native's chunk size bound for result series of rank 2 and more, in bytes.
const NATIVE_CHUNK_BYTES: u64 = 200_000;

/// Native result storage: deflate 1, unlimited first axis. A series of rank 2 or more larger
/// than 200,000 bytes is chunked by whole rows, `floor(200000 / row bytes)` rows per chunk (at
/// least one), as native writes 2D cell and face series (Face Velocity (6, 7461) and Water
/// Surface (12, 4026) on BaldEagle p19; (61, 814) and (115, 433) on Chippewa p02; boundary
/// series (3846, 13)). Anything smaller, and every rank-1 series, is one chunk. The chunks
/// change storage only, not values; they let the writer compress a large series in parallel
/// and readers decompress one time step without the whole series.
/// The chunk dimensions of a result series of `shape` with elements of `width` bytes (see
/// [`result_storage`]).
pub fn result_chunks(shape: &[u64], width: usize) -> Vec<u64> {
    let mut chunks: Vec<u64> = shape.iter().map(|&n| n.max(1)).collect();
    let row_bytes = shape[1.min(shape.len())..].iter().product::<u64>() * width as u64;
    if shape.len() >= 2 && row_bytes > 0 && shape[0] * row_bytes > NATIVE_CHUNK_BYTES {
        chunks[0] = (NATIVE_CHUNK_BYTES / row_bytes).clamp(1, shape[0].max(1));
    }
    chunks
}

fn result_storage(shape: &[u64], width: usize) -> (Option<Vec<u64>>, Storage) {
    let mut max = shape.to_vec();
    if let Some(first) = max.first_mut() {
        *first = UNLIMITED;
    }
    (
        Some(max),
        Storage {
            chunks: Some(result_chunks(shape, width)),
            deflate: Some(1),
            shuffle: false,
        },
    )
}

fn result_dataset(
    path: &str,
    dtype: H5Type,
    shape: &[u64],
    data: Vec<u8>,
    attrs: Vec<Attr>,
) -> Dataset {
    let width = match &dtype {
        H5Type::Int { size, .. } | H5Type::Float { size } => *size as usize,
        H5Type::Str { len } => (*len).max(1) as usize,
        H5Type::Encoded { width, .. } => *width as usize,
        _ => 8,
    };
    let (max_shape, storage) = result_storage(shape, width);
    Dataset {
        name: path.into(),
        dtype,
        shape: Some(shape.to_vec()),
        max_shape,
        data,
        raw_chunks: None,
        fill: vec![0; width],
        fill_is_explicit: false,
        storage,
        attrs,
    }
}

/// Little-endian bytes of `values` in one pre-sized buffer (no regrowth on large datasets).
fn le_bytes<T: Copy, const N: usize>(values: &[T], bytes: fn(T) -> [u8; N]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * N);
    for &value in values {
        out.extend_from_slice(&bytes(value));
    }
    out
}

pub fn f32_dataset(path: &str, shape: &[u64], values: &[f32], attrs: Vec<Attr>) -> Dataset {
    assert_eq!(values.len() as u64, shape.iter().product::<u64>());
    result_dataset(path, F32, shape, le_bytes(values, f32::to_le_bytes), attrs)
}

/// A result series of `shape` whose values are not in memory: its rows were streamed to the
/// staging file ([`crate::stage`]), and the stage places them under it. Same storage as
/// [`f32_dataset`].
pub fn f32_streamed_dataset(path: &str, shape: &[u64], attrs: Vec<Attr>) -> Dataset {
    result_dataset(path, F32, shape, Vec::new(), attrs)
}

pub fn f64_dataset(path: &str, shape: &[u64], values: &[f64], attrs: Vec<Attr>) -> Dataset {
    assert_eq!(values.len() as u64, shape.iter().product::<u64>());
    result_dataset(path, F64, shape, le_bytes(values, f64::to_le_bytes), attrs)
}

pub fn i32_dataset(path: &str, shape: &[u64], values: &[i32], attrs: Vec<Attr>) -> Dataset {
    assert_eq!(values.len() as u64, shape.iter().product::<u64>());
    result_dataset(path, I32, shape, le_bytes(values, i32::to_le_bytes), attrs)
}

/// A one-dimensional dataset of fixed-width strings.
pub fn string_dataset(path: &str, width: u32, values: &[String], chunked: bool) -> Dataset {
    let data: Vec<u8> = values
        .iter()
        .flat_map(|s| fixed(s, width as usize))
        .collect();
    let shape = [values.len() as u64];
    if chunked {
        result_dataset(path, H5Type::Str { len: width }, &shape, data, Vec::new())
    } else {
        contiguous(path, H5Type::Str { len: width }, &shape, data)
    }
}

/// A one-dimensional dataset of fixed-width, space-padded ASCII strings (`H5T_STR_SPACEPAD`).
pub fn space_string_dataset(path: &str, width: u32, values: &[String], chunked: bool) -> Dataset {
    let width = width.max(1);
    let data: Vec<u8> = values
        .iter()
        .flat_map(|s| fixed_space(s, width as usize))
        .collect();
    let shape = [values.len() as u64];
    let dtype = space_padded_str(width);
    if chunked {
        result_dataset(path, dtype, &shape, data, Vec::new())
    } else {
        contiguous(path, dtype, &shape, data)
    }
}

/// A contiguous, fixed-size dataset (the layout native uses for geometry-info tables).
pub fn contiguous(path: &str, dtype: H5Type, shape: &[u64], data: Vec<u8>) -> Dataset {
    let width = match &dtype {
        H5Type::Int { size, .. } | H5Type::Float { size } => *size as usize,
        H5Type::Str { len } => (*len).max(1) as usize,
        H5Type::Encoded { width, .. } => *width as usize,
        _ => 8,
    };
    Dataset {
        name: path.into(),
        dtype,
        shape: Some(shape.to_vec()),
        max_shape: None,
        data,
        raw_chunks: None,
        fill: vec![0; width],
        fill_is_explicit: false,
        storage: Storage::default(),
        attrs: Vec::new(),
    }
}

/// A compound datatype whose members are all fixed-width, NUL-padded ASCII strings, in order.
pub fn compound_of_strings(fields: &[(&str, u32)]) -> H5Type {
    let size: u32 = fields.iter().map(|(_, w)| *w).sum();
    let offset_bytes = match size {
        0..=0xff => 1,
        0x100..=0xffff => 2,
        0x1_0000..=0xff_ffff => 3,
        _ => 4,
    };
    let mut m = Vec::new();
    // Class 6 (compound), version 3; the class bits hold the member count.
    m.push(6 | (3 << 4));
    m.extend_from_slice(&(fields.len() as u32).to_le_bytes()[..3]);
    m.extend_from_slice(&size.to_le_bytes());
    let mut offset = 0u32;
    for (name, width) in fields {
        m.extend_from_slice(name.as_bytes());
        m.push(0);
        m.extend_from_slice(&offset.to_le_bytes()[..offset_bytes]);
        // Member: class 3 (string), version 1, NUL-padded ASCII.
        m.push(3 | (1 << 4));
        m.extend_from_slice(&[1, 0, 0]);
        m.extend_from_slice(&width.to_le_bytes());
        offset += width;
    }
    H5Type::Encoded {
        message: m,
        width: size,
    }
}

/// A contiguous one-dimensional compound dataset of string members, one row per record.
pub fn compound_strings_dataset(
    path: &str,
    fields: &[(&str, u32)],
    rows: &[Vec<String>],
) -> Dataset {
    let mut data = Vec::new();
    for row in rows {
        assert_eq!(row.len(), fields.len());
        for ((_, w), v) in fields.iter().zip(row) {
            data.extend(fixed(v, *w as usize));
        }
    }
    contiguous(
        path,
        compound_of_strings(fields),
        &[rows.len() as u64],
        data,
    )
}

/// A packed compound datatype made of fixed-width primitive members.
pub fn compound_type(fields: &[(&str, H5Type)]) -> H5Type {
    let width = fields.iter().map(|(_, ty)| ty.size()).sum::<u32>();
    let offset_bytes = match width {
        0..=0xff => 1,
        0x100..=0xffff => 2,
        0x1_0000..=0xff_ffff => 3,
        _ => 4,
    };
    let mut message = vec![0x36];
    message.extend_from_slice(&(fields.len() as u32).to_le_bytes()[..3]);
    message.extend_from_slice(&width.to_le_bytes());
    let mut offset = 0u32;
    for (name, ty) in fields {
        message.extend_from_slice(name.as_bytes());
        message.push(0);
        message.extend_from_slice(&offset.to_le_bytes()[..offset_bytes]);
        ty.encode(&mut message);
        offset += ty.size();
    }
    H5Type::Encoded { message, width }
}
