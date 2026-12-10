//! Pure integer limit checks of the HDF5 writer.
//!
//! Everything here is total, allocation-free and panic-free safe Rust over `u64`/`usize`
//! scalars and slices: no floats, no `unsafe`, no closures, no iterator adaptors, no traits
//! beyond `core`'s checked arithmetic. That keeps the module inside the subset that a
//! `Charon -> Aeneas` (or `hax`) extraction to Lean 4 handles, so the three theorems below can
//! be stated and proved over the extracted functions rather than re-modelled by hand:
//!
//! 1. `element_count s = Some n  ->  n = prod s` and `None` exactly when the product exceeds
//!    `u64::MAX` (so `attr_value_len` never wraps and never asks the allocator for more than
//!    `usize::MAX` bytes).
//! 2. `header_body_add acc len = Some t  ->  t = acc + len + MESSAGE_PREFIX_LEN <= u32::MAX`,
//!    so a header body accumulated only through this step always fits the `u32` size field of
//!    `Header::encode`.
//! 3. `heap_objects_add` is monotone and saturating, so the `>= 65535` global-heap check can
//!    never be defeated by a wrapped count.
//!
//! [`crate::writer::validate`] is the only caller on the checking side; the encoder re-uses
//! [`attr_value_len`] and keeps its `expect` as the last line of defence.

/// Bytes an object header adds in front of each message: type (1), size (2), flags (1) and
/// creation order (2).
pub const MESSAGE_PREFIX_LEN: u64 = 6;

/// The largest message an object header holds: its size is stored in 16 bits.
pub const MAX_MESSAGE_LEN: u64 = u16::MAX as u64;

/// The largest object header body: its size is stored in 32 bits (`Header::encode`).
pub const MAX_HEADER_BODY_LEN: u64 = u32::MAX as u64;

/// A global heap holds fewer than this many objects (16-bit object indexes, 0 reserved).
pub const MAX_HEAP_OBJECTS: usize = u16::MAX as usize;

/// Object header messages of a dataset other than its attributes: reference count, dataspace,
/// datatype, fill value, layout, filters and attribute info. Each is bounded by
/// [`MAX_MESSAGE_LEN`], so this is an upper bound on their share of the header body.
pub const DATASET_NON_ATTRIBUTE_RESERVE: u64 = 7 * (MAX_MESSAGE_LEN + MESSAGE_PREFIX_LEN);

/// Largest hard-link message of a group: version and flags (2), creation order (8), name length
/// (1), name (at most 255) and target address (8), plus the message prefix.
pub const MAX_LINK_MESSAGE_LEN: u64 = 2 + 8 + 1 + 255 + 8 + MESSAGE_PREFIX_LEN;

/// Object header messages of a group other than its links and attributes: reference count,
/// link info, group info and attribute info.
pub const GROUP_FIXED_RESERVE: u64 = 4 * (MAX_MESSAGE_LEN + MESSAGE_PREFIX_LEN);

/// The product of a shape's extents, or `None` if it exceeds `u64::MAX`. The empty shape
/// (a scalar) has one element.
pub fn element_count(shape: &[u64]) -> Option<u64> {
    let mut n: u64 = 1;
    let mut i = 0;
    while i < shape.len() {
        n = n.checked_mul(shape[i])?;
        i += 1;
    }
    Some(n)
}

/// The byte size of `element_size`-byte elements laid out over `shape` (one element for a scalar
/// `None` shape), or `None` if it exceeds `u64::MAX`. This is the `u64` the contiguous layout
/// message records.
pub fn shape_byte_len(element_size: u32, shape: Option<&[u64]>) -> Option<u64> {
    let count = match shape {
        None => 1,
        Some(s) => element_count(s)?,
    };
    count.checked_mul(element_size as u64)
}

/// The byte length of an attribute's values: [`shape_byte_len`] as a `usize`. `None` if it does
/// not fit in `u64` or in `usize`, i.e. if no allocation of that size could exist.
pub fn attr_value_len(element_size: u32, shape: Option<&[u64]>) -> Option<usize> {
    let bytes = shape_byte_len(element_size, shape)?;
    usize::try_from(bytes).ok()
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

/// The share of a group's object header body that links can take: every link of the file is
/// bounded by [`MAX_LINK_MESSAGE_LEN`] and a group holds at most `n_links` of them. Starting
/// value for [`header_body_add`] over the group's attributes; `None` on overflow.
pub fn group_reserve(n_links: usize) -> Option<u64> {
    let links = (n_links as u64).checked_mul(MAX_LINK_MESSAGE_LEN)?;
    links.checked_add(GROUP_FIXED_RESERVE)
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
    fn element_count_is_the_product_or_none() {
        assert_eq!(element_count(&[]), Some(1));
        assert_eq!(element_count(&[0, u64::MAX]), Some(0));
        assert_eq!(element_count(&[3, 4, 5]), Some(60));
        assert_eq!(element_count(&[u64::MAX]), Some(u64::MAX));
        assert_eq!(element_count(&[u64::MAX, 2]), None);
        assert_eq!(element_count(&[1 << 32, 1 << 32]), None);
        assert_eq!(
            element_count(&[1 << 32, (1 << 32) - 1]),
            Some(u64::MAX - (u32::MAX as u64))
        );
        // The product is taken left to right and refused at the first overflow, even if a
        // later zero extent would have made the true product 0.
        assert_eq!(element_count(&[u64::MAX, 2, 0]), None);
    }

    #[test]
    fn attr_value_len_refuses_wrapping_products() {
        assert_eq!(attr_value_len(4, None), Some(4));
        assert_eq!(attr_value_len(8, Some(&[3, 2])), Some(48));
        assert_eq!(attr_value_len(8, Some(&[u64::MAX, 2])), None);
        assert_eq!(attr_value_len(8, Some(&[u64::MAX / 4 + 1])), None);
        assert_eq!(
            attr_value_len(8, Some(&[u64::MAX / 8])),
            usize::try_from(u64::MAX / 8 * 8).ok()
        );
        assert_eq!(attr_value_len(0, Some(&[u64::MAX])), Some(0));
        assert_eq!(shape_byte_len(8, Some(&[u64::MAX / 8])), Some(u64::MAX - 7));
        assert_eq!(shape_byte_len(8, Some(&[u64::MAX / 8 + 1])), None);
        assert_eq!(shape_byte_len(8, None), Some(8));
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

    #[test]
    fn reserves_are_bounded_and_overflow_checked() {
        assert_eq!(DATASET_NON_ATTRIBUTE_RESERVE, 7 * 65_541);
        assert_eq!(group_reserve(0), Some(4 * 65_541));
        assert_eq!(group_reserve(10), Some(10 * 280 + 4 * 65_541));
        assert_eq!(group_reserve(usize::MAX), None);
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
