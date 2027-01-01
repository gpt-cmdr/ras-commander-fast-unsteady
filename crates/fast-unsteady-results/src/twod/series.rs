//! Base-output series held in memory or streamed to the HDF stage.
//!
//! A large 2D series can be streamed while the solve runs
//! ([`fast_unsteady_h5::stage`]): its rows are written to the staging file as they finish and
//! dropped from memory. The results tree then names the dataset without its values, and the
//! stage places the streamed chunks under it. The `Maximum Value of Data Set` and
//! `Minimum Value of Data Set` attributes are folded row by row ([`Extremes`]), in the order and
//! with the operations the in-memory path uses, so both paths give the same bits.

use crate::ResultsTree;
use fast_unsteady_h5::build::{f32_dataset, f32_streamed_dataset};
use fast_unsteady_h5::{Attr, stage::Streamed};

/// The finite maximum and minimum of a series' values, folded left in row-major order as
/// `iter().filter(is_finite).reduce(f32::max)` (and `f32::min`) fold them.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Extremes {
    pub max: Option<f32>,
    pub min: Option<f32>,
}

impl Extremes {
    /// The extremes of `values` alone.
    pub fn of(values: &[f32]) -> Self {
        let mut extremes = Self::default();
        extremes.update(values);
        extremes
    }

    /// Fold the next values of the series, in order.
    pub fn update(&mut self, values: &[f32]) {
        for &x in values.iter().filter(|x| x.is_finite()) {
            self.max = Some(self.max.map_or(x, |m| m.max(x)));
            self.min = Some(self.min.map_or(x, |m| m.min(x)));
        }
    }

    /// Bitwise equality, NaN-safe (the folds never produce NaN, but the bits are what is
    /// written).
    pub fn same_bits(&self, other: &Self) -> bool {
        let bits = |v: Option<f32>| v.map(f32::to_bits);
        bits(self.max) == bits(other.max) && bits(self.min) == bits(other.min)
    }
}

/// The rows of a series that were streamed to the stage and are no longer in memory.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamedRows {
    /// The generation of the stage sink that took them ([`fast_unsteady_h5::stage::Sink`]).
    pub generation: u64,
    pub rows: usize,
    pub width: usize,
    pub extremes: Extremes,
}

/// A base-output series of `rows` by `width` `f32` values.
#[derive(Debug, Clone, Copy)]
pub enum SeriesValues<'a> {
    /// Every value, row-major.
    Values(&'a [f32]),
    /// Rows written to the staging file during the solve.
    Streamed(StreamedRows),
    /// Shape only. The slim policy drops this dataset before encoding, retaining its
    /// position in the profile receipt without collecting values during the solve.
    Dropped,
}

impl<'a> From<&'a [f32]> for SeriesValues<'a> {
    fn from(values: &'a [f32]) -> Self {
        Self::Values(values)
    }
}

impl<'a, const N: usize> From<&'a [f32; N]> for SeriesValues<'a> {
    fn from(values: &'a [f32; N]) -> Self {
        Self::Values(values)
    }
}

impl<'a> From<&'a Vec<f32>> for SeriesValues<'a> {
    fn from(values: &'a Vec<f32>) -> Self {
        Self::Values(values)
    }
}

impl SeriesValues<'_> {
    /// No rows recorded (the series is not written).
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Values(v) => v.is_empty(),
            Self::Streamed(s) => s.rows == 0,
            Self::Dropped => false,
        }
    }

    /// Whether the series holds exactly `rows` rows of `width` values.
    pub fn has_shape(&self, rows: usize, width: usize) -> bool {
        match self {
            Self::Values(v) => rows.checked_mul(width) == Some(v.len()),
            Self::Streamed(s) => s.rows == rows && s.width == width,
            Self::Dropped => true,
        }
    }

    pub fn extremes(&self) -> Extremes {
        match self {
            Self::Values(v) => Extremes::of(v),
            Self::Streamed(s) => s.extremes,
            Self::Dropped => Extremes::default(),
        }
    }

    /// Add the dataset at `path` of `rows` by `width` (checked by the caller) to `tree`. A
    /// streamed series gets a valueless dataset and an entry in [`ResultsTree::streamed`].
    pub(crate) fn push(
        &self,
        tree: &mut ResultsTree,
        path: String,
        rows: usize,
        width: usize,
        attrs: Vec<Attr>,
    ) {
        let shape = [rows as u64, width as u64];
        match self {
            Self::Values(v) => tree.datasets.push(f32_dataset(&path, &shape, v, attrs)),
            Self::Dropped => tree
                .datasets
                .push(f32_streamed_dataset(&path, &shape, attrs)),
            Self::Streamed(s) => {
                tree.datasets
                    .push(f32_streamed_dataset(&path, &shape, attrs));
                tree.streamed.push(Streamed {
                    path,
                    generation: s.generation,
                    rows,
                    width,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The row-by-row fold gives the same bits as the whole-series reduction, signed zeros and
    /// non-finite values included, for any split into rows.
    #[test]
    fn row_folds_match_the_whole_series_reduction() {
        let values = [
            f32::NAN,
            -0.0,
            0.0,
            f32::INFINITY,
            -3.5,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            7.25,
            f32::from_bits(0x7fc0_1234),
            -3.5,
            1.0e-40,
        ];
        let finite = || values.iter().copied().filter(|x| x.is_finite());
        let max = finite().reduce(f32::max).map(f32::to_bits);
        let min = finite().reduce(f32::min).map(f32::to_bits);
        for width in 1..=values.len() {
            let mut folded = Extremes::default();
            for row in values.chunks(width) {
                folded.update(row);
            }
            assert_eq!(folded.max.map(f32::to_bits), max, "width {width}");
            assert_eq!(folded.min.map(f32::to_bits), min, "width {width}");
        }
        assert_eq!(
            Extremes::of(&[f32::NAN, f32::INFINITY]),
            Extremes::default()
        );
    }
}
