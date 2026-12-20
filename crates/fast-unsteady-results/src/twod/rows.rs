//! Which saved samples each output block writes (S3-B, INTEGRATION 2b).
//!
//! The connection writers keep one sample per saved step and write a subset of them into each
//! output block. `BlockRows` names the blocks and that subset. A fixed-step run writes three
//! blocks, `Base Output`, the DSS hydrograph block and the DSS profile block, each taking every
//! n-th sample. A Courant-stepping run writes four, the DSS adaptive hydrograph block among
//! them, each taking the samples of the computation rows the block's own clock wrote.

use super::{DSS_ADAPTIVE_HYDROGRAPH, DSS_HYDROGRAPH, DSS_PROFILE};

/// The output blocks of a fixed-step run, in write order.
const FIXED_STEP_BLOCKS: [&str; 3] = ["Base Output", DSS_HYDROGRAPH, DSS_PROFILE];

/// The output blocks of a Courant-stepping run, in write order.
const COURANT_BLOCKS: [&str; 4] = [
    "Base Output",
    DSS_HYDROGRAPH,
    DSS_ADAPTIVE_HYDROGRAPH,
    DSS_PROFILE,
];

/// The output blocks a writer fills and the samples each takes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockRows {
    /// A fixed-step run: per block (`Base Output`, DSS hydrograph, DSS profile), every
    /// `stride`-th sample, starting with the first. A stride is the block's output interval in
    /// computation steps.
    Stride([usize; 3]),
    /// A Courant-stepping run, one sample per computation row (row 0 the start): per block
    /// (`Base Output`, DSS hydrograph, DSS adaptive hydrograph, DSS profile), the rows it
    /// writes, in order. A fixed DSS hydrograph row between two computation rows takes the row
    /// the run names for its diagnostics (the nearer one).
    Rows([Vec<usize>; 4]),
}

impl BlockRows {
    /// The output blocks, in write order. `select` takes a position in this list.
    pub fn blocks(&self) -> &'static [&'static str] {
        match self {
            Self::Stride(_) => &FIXED_STEP_BLOCKS,
            Self::Rows(_) => &COURANT_BLOCKS,
        }
    }

    /// Whether every block selects rows: a stride of zero, or an empty row list, selects none.
    pub fn is_valid(&self) -> bool {
        match self {
            Self::Stride(strides) => !strides.contains(&0),
            Self::Rows(rows) => rows.iter().all(|rows| !rows.is_empty()),
        }
    }

    /// Whether every row a block selects exists among `samples` samples.
    pub fn fits(&self, samples: usize) -> bool {
        match self {
            Self::Stride(_) => true,
            Self::Rows(rows) => rows.iter().flatten().all(|&row| row < samples),
        }
    }

    /// The samples the block at position `block` of [`Self::blocks`] writes, in order. Call it
    /// only on rows for which `is_valid` and `fits` hold.
    pub fn select<'a, T>(&self, block: usize, samples: &'a [T]) -> Vec<&'a T> {
        match self {
            Self::Stride(strides) => samples.iter().step_by(strides[block]).collect(),
            Self::Rows(rows) => rows[block].iter().map(|&row| &samples[row]).collect(),
        }
    }

    /// Whether the block at position `block` writes a connection's segment series (`HW TW
    /// Segments` flow and water surfaces) as one row of zeros. HEC-RAS 7.0.2 writes them so in
    /// the fixed DSS hydrograph block of a Courant-stepping run (stock BaldEagle p06), while the
    /// other datasets of that block keep one row per instant.
    pub fn zero_segment_row(&self, block: usize) -> bool {
        matches!(self, Self::Rows(_)) && self.blocks().get(block) == Some(&DSS_HYDROGRAPH)
    }
}

#[cfg(test)]
mod block_rows_tests {
    use super::BlockRows;
    use crate::twod::{DSS_ADAPTIVE_HYDROGRAPH, DSS_HYDROGRAPH, DSS_PROFILE};

    #[test]
    fn stride_selects_every_nth_sample_from_the_first() {
        let samples: Vec<u32> = (0..10).collect();
        let all: Vec<&u32> = samples.iter().collect();
        let rows = BlockRows::Stride([1, 3, 4]);
        assert!(rows.is_valid());
        assert!(rows.fits(0));
        assert_eq!(rows.blocks(), ["Base Output", DSS_HYDROGRAPH, DSS_PROFILE]);
        assert_eq!(rows.select(0, &samples), all);
        assert_eq!(rows.select(1, &samples), [&0, &3, &6, &9]);
        assert_eq!(rows.select(2, &samples), [&0, &4, &8]);
        assert!((0..3).all(|block| !rows.zero_segment_row(block)));
    }

    #[test]
    fn a_zero_stride_is_invalid() {
        for strides in [[0, 1, 1], [1, 0, 1], [1, 1, 0]] {
            assert!(!BlockRows::Stride(strides).is_valid());
        }
    }

    #[test]
    fn courant_rows_select_the_named_rows_of_four_blocks() {
        let samples: Vec<u32> = (0..10).collect();
        let rows = BlockRows::Rows([vec![0, 4, 9], vec![0, 1, 1, 2], vec![0, 2, 3], vec![0, 9]]);
        assert!(rows.is_valid());
        assert!(rows.fits(10) && !rows.fits(9));
        assert_eq!(
            rows.blocks(),
            [
                "Base Output",
                DSS_HYDROGRAPH,
                DSS_ADAPTIVE_HYDROGRAPH,
                DSS_PROFILE
            ]
        );
        assert_eq!(rows.select(0, &samples), [&0, &4, &9]);
        assert_eq!(rows.select(1, &samples), [&0, &1, &1, &2]);
        assert_eq!(rows.select(3, &samples), [&0, &9]);
        assert_eq!(
            (0..4).map(|b| rows.zero_segment_row(b)).collect::<Vec<_>>(),
            [false, true, false, false]
        );
        let empty = BlockRows::Rows([vec![0], vec![], vec![0], vec![0]]);
        assert!(!empty.is_valid());
    }
}
