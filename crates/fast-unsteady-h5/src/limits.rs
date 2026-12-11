//! Pure integer limit checks of the HDF5 writer.
//!
//! Everything here is total, allocation-free and panic-free safe Rust over `u64`/`usize`/`u32`
//! scalars and slices: no floats, no `unsafe`, no closures, no iterator adaptors, no traits
//! beyond `core`'s checked arithmetic. That keeps the module inside the subset that a
//! `Charon -> Aeneas` (or `hax`) extraction to Lean 4 handles, so the theorems below can be
//! stated and proved over the extracted functions rather than re-modelled by hand:
//!
//! 1. `element_count s = Some n  <->  n = prod s <= u64::MAX` (order-independent, including any
//!    zero extent at any position).
//! 2. `shape_byte_len w s = Some n  <->  n = w * prod s <= u64::MAX` (with `w = 0` yielding
//!    `Some(0)`), and `allocatable_len` bounds `Vec<u8>` allocations by `isize::MAX` on the
//!    compiled target pointer width (32-bit or 64-bit).
//! 3. `header_body_add acc len = Some t  ->  t = acc + len + MESSAGE_PREFIX_LEN <= u32::MAX`,
//!    so a header body accumulated only through this step always fits the `u32` size field of
//!    `Header::encode`.
//! 4. `heap_objects_add` is monotone and saturating, so the `>= 65535` global-heap check can
//!    never be defeated by a wrapped count.
//!
//! [`crate::writer::validate`] is the primary caller on the checking side; the encoder re-uses
//! these helpers on the fallible path and keeps its `expect` as the last line of defence.

/// Bytes an object header adds in front of each message: type (1), size (2), flags (1) and
/// creation order (2).
pub const MESSAGE_PREFIX_LEN: u64 = 6;

/// Outer bytes of a version 2 object header outside its body: signature (4), version (1),
/// flags (1), compact/dense phase-change counts (4), body size (4) and checksum (4).
pub const HEADER_OVERHEAD_LEN: u64 = 18;

/// The largest message an object header holds: its size is stored in 16 bits.
pub const MAX_MESSAGE_LEN: u64 = u16::MAX as u64;

/// The largest object header body: its size is stored in 32 bits (`Header::encode`).
pub const MAX_HEADER_BODY_LEN: u64 = u32::MAX as u64;

/// A global heap holds fewer than this many objects (16-bit object indexes, 0 reserved).
pub const MAX_HEAP_OBJECTS: usize = u16::MAX as usize;

/// Maximum byte capacity of a `Vec<u8>` on the current target pointer width (`isize::MAX`).
pub const MAX_ALLOC_LEN: usize = isize::MAX as usize;

/// Fixed bytes in a version 3 attribute message before its NUL-terminated name, datatype,
/// dataspace and values: version (1), flags (1), three 16-bit sizes (6) and encoding (1).
pub const ATTR_MSG_FIXED_LEN: u64 = 9;

/// Fixed bytes in a hard-link message before the link name: version (1), flags (1), creation
/// order (8), name length (1) and target address (8).
pub const LINK_MSG_FIXED_LEN: u64 = 19;

/// Encoded byte length of one `DIMENSION_LIST` global-heap reference record (`u32 + u64 + u32`).
pub const REF_VLEN_RECORD_LEN: u64 = 16;

/// Encoded byte length of one `REFERENCE_LIST` compound record (`u64 + u32`).
pub const REF_LIST_RECORD_LEN: u64 = 12;

/// The B-tree "K" of chunk indexes in files without a superblock extension (HDF5's default).
pub const CHUNK_BTREE_K: u64 = 32;

/// Object header messages of a dataset other than its attributes: reference count, dataspace,
/// datatype, fill value, layout, filters and attribute info. Each is bounded by
/// [`MAX_MESSAGE_LEN`], so this is an upper bound on their share of the header body.
pub const DATASET_NON_ATTRIBUTE_RESERVE: u64 = 7 * (MAX_MESSAGE_LEN + MESSAGE_PREFIX_LEN);

/// Largest hard-link message of a group: [`LINK_MSG_FIXED_LEN`], name (at most 255) and the
/// message prefix.
pub const MAX_LINK_MESSAGE_LEN: u64 = LINK_MSG_FIXED_LEN + 255 + MESSAGE_PREFIX_LEN;

/// Object header messages of a group other than its links and attributes: reference count,
/// link info, group info and attribute info.
pub const GROUP_FIXED_RESERVE: u64 = 4 * (MAX_MESSAGE_LEN + MESSAGE_PREFIX_LEN);

/// The exact mathematical product of a shape's extents, or `None` iff it exceeds `u64::MAX`.
/// The empty shape (a scalar) has one element. Any zero extent yields `Some(0)` regardless of
/// its position in `shape`.
pub fn element_count(shape: &[u64]) -> Option<u64> {
    let mut has_zero = false;
    let mut i = 0;
    while i < shape.len() {
        if shape[i] == 0 {
            has_zero = true;
        }
        i += 1;
    }
    if has_zero {
        return Some(0);
    }
    let mut n: Option<u64> = Some(1);
    let mut j = 0;
    while j < shape.len() {
        n = match n {
            Some(a) => a.checked_mul(shape[j]),
            None => None,
        };
        j += 1;
    }
    n
}

/// The exact byte size of `element_size`-byte elements laid out over `shape` (one element for a
/// scalar `None` shape), or `None` iff the exact product exceeds `u64::MAX`. A zero
/// `element_size` yields `Some(0)` for any shape. This is the `u64` a contiguous layout message
/// records.
pub fn shape_byte_len(element_size: u32, shape: Option<&[u64]>) -> Option<u64> {
    if element_size == 0 {
        return Some(0);
    }
    let count = match shape {
        None => 1,
        Some(s) => element_count(s)?,
    };
    count.checked_mul(element_size as u64)
}

/// Converts a 64-bit byte length to a `usize` that fits a `Vec<u8>` allocation (`<= isize::MAX`
/// on the target pointer width), or `None` if it cannot be allocated.
pub fn allocatable_len(bytes: u64) -> Option<usize> {
    let n = usize::try_from(bytes).ok()?;
    if n <= MAX_ALLOC_LEN { Some(n) } else { None }
}

/// The byte length of an attribute's padded values: [`shape_byte_len`] checked to fit a
/// `Vec<u8>` allocation (`<= isize::MAX`).
pub fn attr_value_len(element_size: u32, shape: Option<&[u64]>) -> Option<usize> {
    let bytes = shape_byte_len(element_size, shape)?;
    allocatable_len(bytes)
}

/// Exact byte length of a version 2 dataspace message, or `None` if `rank` exceeds 255.
/// A scalar dataspace (`None`) ignores `has_max` and is always 4 bytes.
pub fn dataspace_message_len(rank: Option<usize>, has_max: bool) -> Option<u64> {
    match rank {
        None => Some(4),
        Some(r) => {
            if r > u8::MAX as usize {
                return None;
            }
            let dims = (r as u64) * 8;
            if has_max {
                Some(4 + dims * 2)
            } else {
                Some(4 + dims)
            }
        }
    }
}

/// Padded length of a byte attribute, or `None` if its shape overflows or its payload is too long.
pub fn attr_bytes_values_len(
    bytes_len: usize,
    element_size: u32,
    shape: Option<&[u64]>,
) -> Option<u64> {
    let padded = shape_byte_len(element_size, shape)?;
    let raw = u64::try_from(bytes_len).ok()?;
    if raw <= padded { Some(padded) } else { None }
}

/// Exact byte length of `count` fixed-size records of `record_bytes` bytes each, or `None` on
/// `u64` overflow.
pub fn record_array_len(count: usize, record_bytes: u64) -> Option<u64> {
    let n = u64::try_from(count).ok()?;
    n.checked_mul(record_bytes)
}

/// Exact byte length of a version 3 attribute message, or `None` if any 16-bit sub-field
/// (NUL-terminated name, datatype, dataspace) or the total message exceeds [`MAX_MESSAGE_LEN`].
pub fn attribute_message_len(
    name_len: usize,
    dtype_len: usize,
    dataspace_len: u64,
    values_len: u64,
) -> Option<u64> {
    let name_len_u64 = u64::try_from(name_len).ok()?;
    let name_with_nul = name_len_u64.checked_add(1)?;
    if name_with_nul > MAX_MESSAGE_LEN {
        return None;
    }
    let dtype_len_u64 = u64::try_from(dtype_len).ok()?;
    if dtype_len_u64 > MAX_MESSAGE_LEN || dataspace_len > MAX_MESSAGE_LEN {
        return None;
    }
    let total = ATTR_MSG_FIXED_LEN
        .checked_add(name_with_nul)?
        .checked_add(dtype_len_u64)?
        .checked_add(dataspace_len)?
        .checked_add(values_len)?;
    if total <= MAX_MESSAGE_LEN {
        Some(total)
    } else {
        None
    }
}

/// Exact byte length of a hard-link message for a link name of `name_len` bytes, or `None` if
/// `name_len` exceeds 255.
pub fn link_message_len(name_len: usize) -> Option<u64> {
    if name_len > u8::MAX as usize {
        return None;
    }
    Some(LINK_MSG_FIXED_LEN + (name_len as u64))
}

/// One step of accumulating an object header body: `acc` bytes so far plus a message of
/// `message_len` bytes and its [`MESSAGE_PREFIX_LEN`]-byte prefix. `None` if the result would
/// exceed [`MAX_HEADER_BODY_LEN`] (or overflow `u64`), so that the body length always fits the
/// encoder's `u32` field.
pub fn header_body_add(acc: u64, message_len: u64) -> Option<u64> {
    let with_message = acc.checked_add(message_len)?;
    let total = with_message.checked_add(MESSAGE_PREFIX_LEN)?;
    if total <= MAX_HEADER_BODY_LEN {
        Some(total)
    } else {
        None
    }
}

/// Total encoded byte length of an object header whose body is `body_len` bytes, or `None` if
/// `body_len` exceeds [`MAX_HEADER_BODY_LEN`].
pub fn header_total_len(body_len: u64) -> Option<u64> {
    if body_len > MAX_HEADER_BODY_LEN {
        return None;
    }
    body_len.checked_add(HEADER_OVERHEAD_LEN)
}

/// Worst-case share of a group's object header body that `n_links` maximal links plus its fixed
/// messages can take; `None` if that exceeds [`MAX_HEADER_BODY_LEN`] (or overflows `u64`).
/// Target-width independent: `usize::MAX` exceeds [`MAX_HEADER_BODY_LEN`] on both 32-bit and
/// 64-bit targets.
pub fn group_reserve(n_links: usize) -> Option<u64> {
    let links = u64::try_from(n_links)
        .ok()?
        .checked_mul(MAX_LINK_MESSAGE_LEN)?;
    let total = links.checked_add(GROUP_FIXED_RESERVE)?;
    if total <= MAX_HEADER_BODY_LEN {
        Some(total)
    } else {
        None
    }
}

/// Number of chunks covering `shape` with chunk dimensions `chunk`, or `None` if the rank is
/// zero, the ranks differ, any chunk dimension is zero, or the chunk count exceeds `u64::MAX`.
/// Any zero extent in `shape` (with valid nonzero `chunk`) yields `Some(0)` without overflow.
pub fn chunk_grid_count(shape: &[u64], chunk: &[u64]) -> Option<u64> {
    if shape.is_empty() || shape.len() != chunk.len() {
        return None;
    }
    let mut chunk_has_zero = false;
    let mut i = 0;
    while i < chunk.len() {
        if chunk[i] == 0 {
            chunk_has_zero = true;
        }
        i += 1;
    }
    if chunk_has_zero {
        return None;
    }
    let mut shape_has_zero = false;
    let mut z = 0;
    while z < shape.len() {
        if shape[z] == 0 {
            shape_has_zero = true;
        }
        z += 1;
    }
    if shape_has_zero {
        return Some(0);
    }
    let mut total: Option<u64> = Some(1);
    let mut j = 0;
    while j < shape.len() {
        let axis = (shape[j] - 1) / chunk[j] + 1;
        total = match total {
            Some(a) => a.checked_mul(axis),
            None => None,
        };
        j += 1;
    }
    total
}

/// Whether the right-key end offset `ceil(shape[i] / chunk[i]) * chunk[i]` of every axis fits
/// in `u64` (so version 1 B-tree right-key computation `origin[i] + chunk[i]` never overflows).
pub fn chunk_ends_fit(shape: &[u64], chunk: &[u64]) -> bool {
    if shape.is_empty() || shape.len() != chunk.len() {
        return false;
    }
    let mut i = 0;
    while i < shape.len() {
        if chunk[i] == 0 {
            return false;
        }
        if shape[i] > 0 {
            let axis = (shape[i] - 1) / chunk[i] + 1;
            if axis.checked_mul(chunk[i]).is_none() {
                return false;
            }
        }
        i += 1;
    }
    true
}

/// Byte size of one version 1 chunk B-tree node for `rank` dimensions, or `None` on overflow.
pub fn btree_node_size(rank: usize) -> Option<u64> {
    let r1 = u64::try_from(rank).ok()?.checked_add(1)?;
    let key = r1.checked_mul(8)?.checked_add(8)?;
    let entries = (2 * CHUNK_BTREE_K + 1).checked_mul(key)?;
    let children = (2 * CHUNK_BTREE_K).checked_mul(8)?;
    24u64.checked_add(entries)?.checked_add(children)
}

/// Total bytes occupied by a version 1 chunk B-tree indexing `chunk_count` chunks of `rank`
/// dimensions, or `None` on `u64` overflow.
pub fn btree_total_bytes(chunk_count: u64, rank: usize) -> Option<u64> {
    if chunk_count == 0 {
        return Some(0);
    }
    let node_size = btree_node_size(rank)?;
    let fanout = 2 * CHUNK_BTREE_K;
    let mut level_entries = chunk_count;
    let mut total_nodes: u64 = 0;
    loop {
        let n_nodes = (level_entries - 1) / fanout + 1;
        total_nodes = total_nodes.checked_add(n_nodes)?;
        if n_nodes == 1 {
            break;
        }
        level_entries = n_nodes;
    }
    total_nodes.checked_mul(node_size)
}

/// Upper bound for the stored bytes of generated chunks, including edge padding and filter
/// expansion. This uses the same conservative expansion allowance as the per-chunk size check.
pub fn materialized_chunk_payload_len(
    chunk_count: u64,
    raw_chunk_len: u64,
    deflated: bool,
) -> Option<u64> {
    let stored_len = if deflated {
        raw_chunk_len
            .checked_add(raw_chunk_len / 512)?
            .checked_add(4096)?
    } else {
        raw_chunk_len
    };
    chunk_count.checked_mul(stored_len)
}

/// Checked addition of a file offset and a length.
pub fn file_offset_add(offset: u64, len: u64) -> Option<u64> {
    offset.checked_add(len)
}

/// The running count of global heap objects after adding `added` more. Saturates instead of
/// wrapping, so a count that overflowed still compares as too many.
pub fn heap_objects_add(total: usize, added: usize) -> usize {
    total.saturating_add(added)
}

/// Whether `total` global heap objects are more than one collection holds.
pub fn heap_objects_exceed(total: usize) -> bool {
    total >= MAX_HEAP_OBJECTS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_chunk_payload_guards_capacity_and_integer_overflow() {
        assert_eq!(materialized_chunk_payload_len(3, 100, false), Some(300));
        assert_eq!(materialized_chunk_payload_len(3, 100, true), Some(12_588));
        let over_capacity = materialized_chunk_payload_len(2, MAX_ALLOC_LEN as u64, false).unwrap();
        assert_eq!(allocatable_len(over_capacity), None);
        assert_eq!(materialized_chunk_payload_len(3, u64::MAX / 2, false), None);
        assert_eq!(materialized_chunk_payload_len(1, u64::MAX, true), None);
    }

    #[test]
    fn element_count_is_order_independent_product_or_none() {
        assert_eq!(element_count(&[]), Some(1));
        assert_eq!(element_count(&[0, u64::MAX]), Some(0));
        assert_eq!(element_count(&[u64::MAX, 0]), Some(0));
        assert_eq!(element_count(&[u64::MAX, 2, 0]), Some(0));
        assert_eq!(element_count(&[1 << 32, 1 << 32, 0]), Some(0));
        assert_eq!(element_count(&[3, 4, 5]), Some(60));
        assert_eq!(element_count(&[u64::MAX]), Some(u64::MAX));
        assert_eq!(element_count(&[u64::MAX, 2]), None);
        assert_eq!(element_count(&[1 << 32, 1 << 32]), None);
        assert_eq!(
            element_count(&[1 << 32, (1 << 32) - 1]),
            Some(u64::MAX - (u32::MAX as u64))
        );
    }

    #[test]
    fn shape_byte_len_and_allocatable_len_boundaries() {
        assert_eq!(shape_byte_len(0, None), Some(0));
        assert_eq!(shape_byte_len(0, Some(&[u64::MAX, 2])), Some(0));
        assert_eq!(shape_byte_len(8, Some(&[u64::MAX, 2, 0])), Some(0));
        assert_eq!(shape_byte_len(8, Some(&[u64::MAX / 8])), Some(u64::MAX - 7));
        assert_eq!(shape_byte_len(8, Some(&[u64::MAX / 8 + 1])), None);
        assert_eq!(shape_byte_len(8, None), Some(8));

        // `allocatable_len` enforces `isize::MAX` (Vec<u8> capacity limit), not just `usize::MAX`.
        let max_alloc = MAX_ALLOC_LEN as u64;
        assert_eq!(allocatable_len(max_alloc), Some(MAX_ALLOC_LEN));
        assert_eq!(allocatable_len(max_alloc + 1), None);
        assert_eq!(allocatable_len(u64::MAX), None);

        assert_eq!(attr_value_len(4, None), Some(4));
        assert_eq!(attr_value_len(8, Some(&[3, 2])), Some(48));
        assert_eq!(attr_value_len(8, Some(&[u64::MAX, 2])), None);
        assert_eq!(attr_value_len(8, Some(&[u64::MAX / 4 + 1])), None);
        assert_eq!(attr_value_len(8, Some(&[u64::MAX / 8])), None);
        assert_eq!(
            attr_value_len(8, Some(&[max_alloc / 8])),
            Some((max_alloc / 8 * 8) as usize)
        );
        assert_eq!(attr_value_len(8, Some(&[max_alloc / 8 + 1])), None);
        assert_eq!(attr_value_len(0, Some(&[u64::MAX, 2])), Some(0));
    }

    #[test]
    fn attribute_and_dataspace_sizing_bounds() {
        assert_eq!(dataspace_message_len(None, false), Some(4));
        assert_eq!(dataspace_message_len(None, true), Some(4));
        assert_eq!(dataspace_message_len(Some(0), false), Some(4));
        assert_eq!(dataspace_message_len(Some(255), false), Some(4 + 255 * 8));
        assert_eq!(dataspace_message_len(Some(255), true), Some(4 + 255 * 16));
        assert_eq!(dataspace_message_len(Some(256), false), None);

        // Values::Bytes cannot exceed the dataspace-derived length.
        assert_eq!(attr_bytes_values_len(70_000, 1, None), None);
        assert_eq!(attr_bytes_values_len(4, 8, Some(&[10])), Some(80));
        assert_eq!(attr_bytes_values_len(0, 8, Some(&[u64::MAX, 2])), None);

        // Exact 65535-byte attribute message boundary.
        let overhead = ATTR_MSG_FIXED_LEN + 2 + 12 + 4; // name "a\0" (2), u8 dtype (12), scalar ds (4)
        let room = MAX_MESSAGE_LEN - overhead;
        assert_eq!(attribute_message_len(1, 12, 4, room), Some(MAX_MESSAGE_LEN));
        assert_eq!(attribute_message_len(1, 12, 4, room + 1), None);
        // Name + NUL must fit u16 (<= 65535).
        assert_eq!(attribute_message_len(65_535, 8, 4, 0), None);
        assert_eq!(attribute_message_len(1, 65_536, 4, 0), None);
    }

    #[test]
    fn header_body_add_accepts_exactly_up_to_u32_max() {
        assert_eq!(header_body_add(0, 0), Some(6));
        assert_eq!(header_body_add(0, 65_535), Some(65_541));
        let room = MAX_HEADER_BODY_LEN - MESSAGE_PREFIX_LEN;
        assert_eq!(header_body_add(0, room), Some(MAX_HEADER_BODY_LEN));
        assert_eq!(header_body_add(0, room + 1), None);
        assert_eq!(header_body_add(MAX_HEADER_BODY_LEN, 0), None);
        assert_eq!(header_body_add(u64::MAX, 1), None);
        assert_eq!(header_body_add(1, u64::MAX), None);
        assert_eq!(header_body_add(u64::MAX - 3, 0), None);
        assert_eq!(
            header_total_len(MAX_HEADER_BODY_LEN),
            Some(MAX_HEADER_BODY_LEN + HEADER_OVERHEAD_LEN)
        );
        assert_eq!(header_total_len(MAX_HEADER_BODY_LEN + 1), None);
    }

    /// The live PR #32 gap: 65535 attributes of the largest message size pass the count check
    /// and the per-message check, but their body is 65535 * (65535 + 6) = 4_295_229_435 bytes.
    #[test]
    fn maximal_attribute_count_does_not_fit_a_header() {
        let mut acc = 0u64;
        let mut accepted = 0u32;
        while accepted < 65_535 {
            match header_body_add(acc, MAX_MESSAGE_LEN) {
                Some(t) => acc = t,
                None => break,
            }
            accepted += 1;
        }
        assert!(
            accepted < 65_535,
            "all 65535 maximal attributes were accepted"
        );
        assert_eq!(accepted, 65_531);
        assert_eq!(acc, 65_531 * (MAX_MESSAGE_LEN + MESSAGE_PREFIX_LEN));
        assert!(acc <= MAX_HEADER_BODY_LEN);
        assert_eq!(header_body_add(acc, MAX_MESSAGE_LEN), None);
        assert_eq!(
            65_535u64 * (MAX_MESSAGE_LEN + MESSAGE_PREFIX_LEN),
            4_295_229_435
        );
    }

    /// A link-only group (0 attributes) with maximal 255-byte link names hits the u32 body limit
    /// independently of attributes.
    #[test]
    fn link_only_group_header_body_hits_u32_limit() {
        let max_link = link_message_len(255).unwrap();
        assert_eq!(max_link + MESSAGE_PREFIX_LEN, MAX_LINK_MESSAGE_LEN);
        assert_eq!(link_message_len(256), None);
        // Fixed group messages: MSG_LINK_INFO (26) + MSG_GROUP_INFO (2) + MSG_ATTRIBUTE_INFO (20)
        // plus three 6-byte prefixes = 66 bytes.
        let mut body = 0u64;
        body = header_body_add(body, 26).unwrap();
        body = header_body_add(body, 2).unwrap();
        body = header_body_add(body, 20).unwrap();
        assert_eq!(body, 66);
        let max_links = (MAX_HEADER_BODY_LEN - body) / MAX_LINK_MESSAGE_LEN;
        let at_limit = body + max_links * MAX_LINK_MESSAGE_LEN;
        assert!(at_limit <= MAX_HEADER_BODY_LEN);
        assert_eq!(header_body_add(at_limit, max_link), None);
    }

    #[test]
    fn reserves_are_bounded_and_overflow_checked() {
        assert_eq!(DATASET_NON_ATTRIBUTE_RESERVE, 7 * 65_541);
        assert_eq!(group_reserve(0), Some(4 * 65_541));
        assert_eq!(group_reserve(10), Some(10 * 280 + 4 * 65_541));
        // Exceeds MAX_HEADER_BODY_LEN on both 32-bit and 64-bit targets.
        assert_eq!(group_reserve(usize::MAX), None);
        let max_links =
            ((MAX_HEADER_BODY_LEN - GROUP_FIXED_RESERVE) / MAX_LINK_MESSAGE_LEN) as usize;
        assert!(group_reserve(max_links).is_some());
        assert_eq!(group_reserve(max_links + 1), None);
    }

    #[test]
    fn chunk_grid_and_btree_bounds() {
        assert_eq!(chunk_grid_count(&[], &[]), None);
        assert_eq!(chunk_grid_count(&[4], &[2, 2]), None);
        assert_eq!(chunk_grid_count(&[4], &[0]), None);
        assert_eq!(chunk_grid_count(&[0, 4], &[1, 0]), None);
        // Empty shape with valid nonzero chunks returns 0 even if other axes are huge.
        assert_eq!(
            chunk_grid_count(&[0, 1 << 32, 1 << 32], &[1, 1, 1]),
            Some(0)
        );
        assert_eq!(
            chunk_grid_count(&[1 << 32, 1 << 32, 0], &[1, 1, 1]),
            Some(0)
        );
        assert_eq!(chunk_grid_count(&[5, 3], &[2, 2]), Some(6));
        assert_eq!(chunk_grid_count(&[1 << 32, 1 << 32], &[1, 1]), None);

        assert!(chunk_ends_fit(&[u64::MAX], &[1]));
        assert!(!chunk_ends_fit(&[u64::MAX], &[2]));
        assert!(chunk_ends_fit(&[0, u64::MAX], &[1, 1]));

        assert_eq!(btree_total_bytes(0, 1), Some(0));
        let node1 = btree_node_size(1).unwrap();
        assert_eq!(btree_total_bytes(1, 1), Some(node1));
        assert_eq!(btree_total_bytes(64, 1), Some(node1));
        assert_eq!(btree_total_bytes(65, 1), Some(3 * node1));
    }

    #[test]
    fn heap_object_count_saturates() {
        assert_eq!(heap_objects_add(3, 4), 7);
        assert_eq!(heap_objects_add(usize::MAX, 1), usize::MAX);
        assert_eq!(heap_objects_add(usize::MAX - 1, usize::MAX), usize::MAX);
        assert!(!heap_objects_exceed(65_534));
        assert!(heap_objects_exceed(65_535));
        assert!(heap_objects_exceed(heap_objects_add(
            usize::MAX,
            usize::MAX
        )));
    }
}
