//! Differential equivalence test for the loop refactor of `element_count` and `chunk_grid_count`
//! in `src/limits.rs`.
//!
//! The refactor replaces an early `return` / `?` inside a `while` loop by a flag read after the
//! loop and an `Option<u64>` accumulator, so that a `Charon -> Aeneas` extraction to Lean 4
//! accepts the shipping source. This test keeps the pre-refactor bodies verbatim (`original`)
//! and an independent exact-integer model (`model`, `u128` products) and checks that the
//! shipping functions agree with both on every edge case: rank 0 to 6, a zero extent at every
//! position, `u64::MAX`, `2^32`, `2^32 - 1`, products that overflow `u64`, and invalid chunks.
//! It is evidence for the refactor on a corpus, not a proof.

use fast_unsteady_h5::limits::{chunk_grid_count, element_count, shape_byte_len};

/// The pre-refactor bodies, byte-for-byte as they shipped before the refactor.
mod original {
    pub fn element_count(shape: &[u64]) -> Option<u64> {
        let mut i = 0;
        while i < shape.len() {
            if shape[i] == 0 {
                return Some(0);
            }
            i += 1;
        }
        let mut n: u64 = 1;
        let mut j = 0;
        while j < shape.len() {
            n = n.checked_mul(shape[j])?;
            j += 1;
        }
        Some(n)
    }

    pub fn chunk_grid_count(shape: &[u64], chunk: &[u64]) -> Option<u64> {
        if shape.is_empty() || shape.len() != chunk.len() {
            return None;
        }
        let mut i = 0;
        while i < chunk.len() {
            if chunk[i] == 0 {
                return None;
            }
            i += 1;
        }
        let mut z = 0;
        while z < shape.len() {
            if shape[z] == 0 {
                return Some(0);
            }
            z += 1;
        }
        let mut total: u64 = 1;
        let mut j = 0;
        while j < shape.len() {
            let axis = (shape[j] - 1) / chunk[j] + 1;
            total = total.checked_mul(axis)?;
            j += 1;
        }
        Some(total)
    }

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
}

/// An independent exact-integer model: the mathematical product, then a range check.
mod model {
    /// `prod` of the factors in exact arithmetic, saturated at `u128::MAX` (only compared
    /// against `u64::MAX`, so saturation cannot change a verdict).
    fn exact_product(factors: impl Iterator<Item = u64>) -> u128 {
        let mut p: u128 = 1;
        for f in factors {
            p = p.saturating_mul(f as u128);
        }
        p
    }

    fn fit(p: u128) -> Option<u64> {
        u64::try_from(p).ok()
    }

    pub fn element_count(shape: &[u64]) -> Option<u64> {
        fit(exact_product(shape.iter().copied()))
    }

    pub fn chunk_grid_count(shape: &[u64], chunk: &[u64]) -> Option<u64> {
        if shape.is_empty() || shape.len() != chunk.len() || chunk.contains(&0) {
            return None;
        }
        fit(exact_product(
            shape.iter().zip(chunk).map(|(&s, &c)| s.div_ceil(c)),
        ))
    }
}

const ALPHABET: [u64; 7] = [0, 1, 2, 3, u64::MAX, 1 << 32, (1 << 32) - 1];

fn decode(mut code: usize, rank: usize) -> Vec<u64> {
    let mut v = Vec::with_capacity(rank);
    for _ in 0..rank {
        v.push(ALPHABET[code % ALPHABET.len()]);
        code /= ALPHABET.len();
    }
    v
}

fn check_shape(shape: &[u64]) {
    let got = element_count(shape);
    assert_eq!(
        got,
        original::element_count(shape),
        "element_count {shape:?}"
    );
    assert_eq!(
        got,
        model::element_count(shape),
        "element_count model {shape:?}"
    );
    for w in [0u32, 1, 2, 4, 8, 16, u32::MAX] {
        assert_eq!(
            shape_byte_len(w, Some(shape)),
            original::shape_byte_len(w, Some(shape)),
            "shape_byte_len {w} {shape:?}"
        );
    }
}

fn check_pair(shape: &[u64], chunk: &[u64]) {
    let got = chunk_grid_count(shape, chunk);
    assert_eq!(
        got,
        original::chunk_grid_count(shape, chunk),
        "chunk_grid_count {shape:?} {chunk:?}"
    );
    assert_eq!(
        got,
        model::chunk_grid_count(shape, chunk),
        "chunk_grid_count model {shape:?} {chunk:?}"
    );
}

#[test]
fn exhaustive_rank_0_to_4_over_edge_alphabet() {
    for rank in 0..=4usize {
        let total = ALPHABET.len().pow(rank as u32);
        for code in 0..total {
            let shape = decode(code, rank);
            check_shape(&shape);
            // Every chunk of the same rank for rank <= 3, a 343-chunk prefix for rank 4.
            for code2 in 0..total.min(343) {
                check_pair(&shape, &decode(code2, rank));
            }
            // Rank mismatch is always `None`.
            check_pair(&shape, &decode(code, rank + 1));
        }
    }
}

#[test]
fn zero_extent_at_every_position_rank_1_to_6() {
    for rank in 1..=6usize {
        for zero_at in 0..rank {
            for &fill in &[1u64, 2, u64::MAX, 1 << 32, (1 << 32) - 1] {
                let mut shape = vec![fill; rank];
                shape[zero_at] = 0;
                // A zero extent is `Some(0)` even when the other extents overflow together.
                assert_eq!(element_count(&shape), Some(0), "{shape:?}");
                check_shape(&shape);
                let chunk = vec![1u64; rank];
                assert_eq!(chunk_grid_count(&shape, &chunk), Some(0), "{shape:?}");
                check_pair(&shape, &chunk);
                // A zero chunk dimension wins over a zero shape extent.
                let mut bad = vec![7u64; rank];
                bad[(zero_at + 1) % rank] = 0;
                assert_eq!(chunk_grid_count(&shape, &bad), None, "{shape:?} {bad:?}");
                check_pair(&shape, &bad);
            }
        }
    }
}

#[test]
fn overflow_boundaries() {
    // 2^32 * 2^32 = 2^64 overflows; (2^32 - 1) * (2^32 + 1) = 2^64 - 1 fits exactly.
    assert_eq!(element_count(&[1 << 32, 1 << 32]), None);
    assert_eq!(
        element_count(&[(1 << 32) - 1, (1 << 32) + 1]),
        Some(u64::MAX)
    );
    assert_eq!(element_count(&[u64::MAX]), Some(u64::MAX));
    assert_eq!(element_count(&[u64::MAX, 1, 1, 1, 1, 1]), Some(u64::MAX));
    assert_eq!(element_count(&[u64::MAX, 2]), None);
    assert_eq!(element_count(&[]), Some(1));
    assert_eq!(shape_byte_len(2, Some(&[u64::MAX / 2])), Some(u64::MAX - 1));
    assert_eq!(shape_byte_len(2, Some(&[u64::MAX / 2 + 1])), None);
    assert_eq!(shape_byte_len(0, Some(&[1 << 32, 1 << 32])), Some(0));
    assert_eq!(chunk_grid_count(&[u64::MAX, u64::MAX], &[1, 1]), None);
    // ceil((2^64 - 1) / 2^32) = 2^32 per axis, so two axes overflow ...
    assert_eq!(
        chunk_grid_count(&[u64::MAX, u64::MAX], &[1 << 32, 1 << 32]),
        None
    );
    // ... while ceil((2^64 - 1) / (2^32 + 1)) = 2^32 - 1 brings the product back in range.
    assert_eq!(
        chunk_grid_count(&[u64::MAX, u64::MAX], &[1 << 32, (1 << 32) + 1]),
        Some((1u64 << 32) * ((1 << 32) - 1))
    );
    for shape in [
        vec![1u64 << 32, 1 << 32],
        vec![(1 << 32) - 1, (1 << 32) + 1],
        vec![u64::MAX, 2],
        vec![u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX],
        vec![3, 5, 7, 11, 13, 17],
    ] {
        check_shape(&shape);
        for chunk in [
            vec![1u64; shape.len()],
            vec![2; shape.len()],
            vec![u64::MAX; shape.len()],
        ] {
            check_pair(&shape, &chunk);
        }
    }
}

#[test]
fn random_rank_0_to_6() {
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn extent(&mut self) -> u64 {
            match self.next() % 8 {
                0 => 0,
                1 => 1,
                2 => u64::MAX,
                3 => 1 << 32,
                4 => (1 << 32) - 1,
                5 => u64::MAX / 2 + 1,
                _ => self.next() % 1000,
            }
        }
    }
    let mut g = Rng(0x9E37_79B9_7F4A_7C15);
    for _ in 0..50_000 {
        let rank = (g.next() % 7) as usize;
        let shape: Vec<u64> = (0..rank).map(|_| g.extent()).collect();
        let rank2 = if g.next().is_multiple_of(4) {
            (g.next() % 7) as usize
        } else {
            rank
        };
        let chunk: Vec<u64> = (0..rank2).map(|_| g.extent()).collect();
        check_shape(&shape);
        check_pair(&shape, &chunk);
    }
}
