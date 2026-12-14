//! Which saved samples each output block writes (S3-B, INTEGRATION 2b).
//!
//! The connection writers keep one sample per saved step and write a subset of them into each
//! output block. `BlockRows` names the blocks and that subset. A fixed-step run writes three
//! blocks, `Base Output`, the DSS hydrograph block and the DSS profile block, each taking every
//! n-th sample.

use super::{DSS_HYDROGRAPH, DSS_PROFILE};

/// The output blocks of a fixed-step run, in write order.
const FIXED_STEP_BLOCKS: [&str; 3] = ["Base Output", DSS_HYDROGRAPH, DSS_PROFILE];

/// The output blocks a writer fills and the samples each takes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockRows {
    /// A fixed-step run: per block (`Base Output`, DSS hydrograph, DSS profile), every
    /// `stride`-th sample, starting with the first. A stride is the block's output interval in
    /// computation steps.
    Stride([usize; 3]),
}

impl BlockRows {
    /// The output blocks, in write order. `select` takes a position in this list.
    pub fn blocks(&self) -> &'static [&'static str] {
        match self {
            Self::Stride(_) => &FIXED_STEP_BLOCKS,
        }
    }

    /// Whether every block selects rows: a stride of zero selects none.
    pub fn is_valid(&self) -> bool {
        match self {
            Self::Stride(strides) => !strides.contains(&0),
        }
    }

    /// The samples the block at position `block` of [`Self::blocks`] writes, in order. Call it
    /// only on rows for which `is_valid` holds.
    pub fn select<'a, T>(&self, block: usize, samples: &'a [T]) -> Vec<&'a T> {
        match self {
            Self::Stride(strides) => samples.iter().step_by(strides[block]).collect(),
        }
    }
}

#[cfg(test)]
mod block_rows_tests {
    use super::BlockRows;
    use crate::twod::{DSS_HYDROGRAPH, DSS_PROFILE};

    #[test]
    fn stride_selects_every_nth_sample_from_the_first() {
        let samples: Vec<u32> = (0..10).collect();
        let all: Vec<&u32> = samples.iter().collect();
        let rows = BlockRows::Stride([1, 3, 4]);
        assert!(rows.is_valid());
        assert_eq!(rows.blocks(), ["Base Output", DSS_HYDROGRAPH, DSS_PROFILE]);
        assert_eq!(rows.select(0, &samples), all);
        assert_eq!(rows.select(1, &samples), [&0, &3, &6, &9]);
        assert_eq!(rows.select(2, &samples), [&0, &4, &8]);
    }

    #[test]
    fn a_zero_stride_is_invalid() {
        for strides in [[0, 1, 1], [1, 0, 1], [1, 1, 0]] {
            assert!(!BlockRows::Stride(strides).is_valid());
        }
    }
}
