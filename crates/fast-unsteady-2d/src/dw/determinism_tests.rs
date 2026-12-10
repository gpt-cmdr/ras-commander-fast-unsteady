//! Bitwise equality of the serial and parallel symmetric pressure products (Wave 1 T2).
//!
//! The Lean theorem `pressureProductParallel_eq` equates two *models*: the same stored-row tree
//! (groups of four plus a reversed tail) followed by the reflected entries in ascending row order.
//! These tests tie the two Rust functions to that tree, bit for bit, on rows long enough to run the
//! group-of-four loop. A rectangular grid never does: its stored rows hold at most three entries.

use super::*;
use rayon::ThreadPoolBuilder;
use std::collections::BTreeSet;

const THREADS: [usize; 8] = [1, 2, 3, 4, 5, 7, 8, 16];
/// Sizes on both sides of `DW_PAR_GRAIN` and of its multiples.
const SIZES: [usize; 13] = [1, 2, 3, 4, 5, 7, 2047, 2048, 2049, 4095, 4097, 6145, 10007];
/// Longest stored row, including the diagonal: three groups of four plus a tail of one.
const MAX_ROW: usize = 13;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    /// Mixed sign, magnitudes from 1e-12 to 1e12, with some signed zeros and subnormals.
    fn value(&mut self) -> f64 {
        let sign = if self.next() & 1 == 0 { 1.0 } else { -1.0 };
        match self.below(64) {
            0 => -0.0,
            1 => sign * f64::from_bits(1 + self.next() % 1000),
            _ => {
                let mantissa = 1.0 + (self.next() >> 11) as f64 / (1u64 << 53) as f64;
                sign * mantissa * 10f64.powi(self.below(25) as i32 - 12)
            }
        }
    }
}

struct Case {
    matrix: CsrMatrix,
    diagonal: Vec<f64>,
    stage: Vec<f64>,
    rhs: Vec<f64>,
}

/// Upper-triangular pattern with stored row lengths cycling through `1..=MAX_ROW` (cut short near
/// the last row) and, on large cases, one hub column shared by every other row.
fn case(n: usize) -> Case {
    let mut rng = Rng(0x5EED ^ n as u64);
    let mut row_ptr = vec![0];
    let mut col_idx = Vec::new();
    for row in 0..n {
        let hub = (n >= 2048 && row % 2 == 0 && row + 1 < n).then_some(n - 1);
        // Candidate columns stay near the row; the hub column is added on its own.
        let window = (n - 1 - row - usize::from(hub.is_some())).min(64);
        let wanted = (row % MAX_ROW).min(window + usize::from(hub.is_some()));
        let mut columns: BTreeSet<usize> = hub.filter(|_| wanted > 0).into_iter().collect();
        while columns.len() < wanted {
            columns.insert(row + 1 + rng.below(window));
        }
        col_idx.push(row);
        col_idx.extend(columns);
        row_ptr.push(col_idx.len());
    }
    let mut values: Vec<f64> = (0..col_idx.len()).map(|_| rng.value()).collect();
    // Both products take the diagonal from `diagonal`, never from the stored slot.
    for &slot in &row_ptr[..n] {
        values[slot] = f64::NAN;
    }
    Case {
        matrix: CsrMatrix {
            pattern: CsrPattern {
                n,
                row_ptr,
                col_idx,
            },
            values,
        },
        diagonal: (0..n).map(|_| rng.value()).collect(),
        stage: (0..n).map(|_| rng.value()).collect(),
        rhs: (0..n).map(|_| rng.value()).collect(),
    }
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The serial path exactly as `step_weighted` runs it: product, then `rhs -= product`.
fn serial(case: &Case) -> (Vec<f64>, Vec<f64>) {
    let mut out = vec![0.0; case.stage.len()];
    pressure_product(&case.matrix, &case.diagonal, &case.stage, &mut out);
    let mut rhs = case.rhs.clone();
    for (b, p) in rhs.iter_mut().zip(&out) {
        *b -= p;
    }
    (out, rhs)
}

fn parallel(case: &Case, lower: &LowerOffDiagIndex, threads: usize) -> (Vec<f64>, Vec<f64>) {
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    // Poisoned output: every slot must be written.
    let mut out = vec![f64::NAN; case.stage.len()];
    let mut rhs = case.rhs.clone();
    pressure_product_parallel(
        &pool,
        &case.matrix,
        lower,
        &case.diagonal,
        &case.stage,
        &mut out,
        &mut rhs,
    );
    (out, rhs)
}

/// Independent statement of the summation tree. `grouped = false` sums stored rows left to right.
fn model(case: &Case, grouped: bool) -> Vec<f64> {
    let pattern = &case.matrix.pattern;
    let coefficient = |row: usize, slot: usize| {
        if slot == pattern.row_ptr[row] {
            case.diagonal[row]
        } else {
            case.matrix.values[slot]
        }
    };
    let mut out: Vec<f64> = (0..pattern.n)
        .map(|row| {
            let terms: Vec<f64> = (pattern.row_ptr[row]..pattern.row_ptr[row + 1])
                .map(|slot| coefficient(row, slot) * case.stage[pattern.col_idx[slot]])
                .collect();
            if !grouped {
                return terms.iter().fold(0.0, |sum, term| sum + term);
            }
            let (groups, tail) = terms.as_chunks::<4>();
            let sum = groups
                .iter()
                .fold(0.0, |sum, g| sum + ((g[0] + g[2]) + (g[1] + g[3])));
            tail.iter().rev().fold(sum, |sum, term| sum + term)
        })
        .collect();
    for row in 0..pattern.n {
        for slot in pattern.row_ptr[row] + 1..pattern.row_ptr[row + 1] {
            out[pattern.col_idx[slot]] += case.matrix.values[slot] * case.stage[row];
        }
    }
    out
}

#[test]
fn pressure_product_parallel_is_bitwise_equal_to_serial() {
    let mut row_lengths = BTreeSet::new();
    let mut bucket_lengths = BTreeSet::new();
    for n in SIZES {
        let case = case(n);
        let pattern = &case.matrix.pattern;
        let lower = LowerOffDiagIndex::from_upper(pattern).unwrap();
        row_lengths.extend(pattern.row_ptr.windows(2).map(|w| w[1] - w[0]));
        bucket_lengths.extend(lower.row_ptr.windows(2).map(|w| (w[1] - w[0]) as usize));
        let (out, rhs) = serial(&case);
        assert!(out.iter().all(|v| v.is_finite()), "n={n}: non-finite input");
        assert_eq!(bits(&out), bits(&model(&case, true)), "n={n}: serial tree");
        for threads in THREADS {
            let (p_out, p_rhs) = parallel(&case, &lower, threads);
            assert_eq!(bits(&p_out), bits(&out), "n={n} threads={threads}: product");
            assert_eq!(bits(&p_rhs), bits(&rhs), "n={n} threads={threads}: rhs");
        }
    }
    // The group-of-four loop runs for every stored row of four or more entries; require every
    // group count and tail length, and uneven (non-power-of-two) reflected buckets.
    for length in 1..=MAX_ROW {
        assert!(row_lengths.contains(&length), "no stored row of {length}");
    }
    for length in [0, 1, 3, 5, 7, 13] {
        assert!(bucket_lengths.contains(&length), "no bucket of {length}");
    }
    assert!(*bucket_lengths.last().unwrap() >= 1000, "no hub column");
}

/// Negative controls: these inputs do detect a change of summation order, so the equality above
/// is not satisfied by data too tame to tell trees apart.
#[test]
fn pressure_product_inputs_are_order_sensitive() {
    let case = case(4097);
    let mut lower = LowerOffDiagIndex::from_upper(&case.matrix.pattern).unwrap();
    let (out, _) = serial(&case);
    assert_ne!(
        bits(&model(&case, false)),
        bits(&out),
        "left-to-right stored-row sums must differ from the group-of-four tree"
    );
    for row in 0..case.matrix.pattern.n {
        let range = lower.row_ptr[row] as usize..lower.row_ptr[row + 1] as usize;
        lower.col_idx[range.clone()].reverse();
        lower.val_slot[range].reverse();
    }
    let (reversed, _) = parallel(&case, &lower, 4);
    assert_ne!(
        bits(&reversed),
        bits(&out),
        "reversed reflected buckets must change at least one bit"
    );
}
