//! One parallel pass per Newton iteration over the matrix rows: the right-hand side, the
//! diagonal, the residual area, the pressure product and the residual scan of each row
//! together. (On one thread the separate loops are as fast, and they stay.)
//!
//! Each row computes exactly the values of the separate loops it replaces, with every
//! floating-point operation in the same order: the row's stored products in the native
//! groups of four, then the reflected entries of its column in ascending row order (the
//! order in which the serial scatter adds them), gathered from a column-order copy of the
//! values. The residual scan joins its parts in cell order, which equals the serial scan at
//! any split. The results are therefore bit for bit those of the separate loops at any
//! thread count.

use super::{
    MaxPick, RESIDUAL_AREA_FRACTION, ResidualScan, add_late_source, parallel::split_rows,
    row_product_at,
};
use crate::mesh::Mesh;
use crate::par::{run_length, run_parts};
use fast_unsteady_linalg::CsrPattern;
use rayon::ThreadPool;

/// The stored off-diagonal entries of an upper-triangle pattern in column order: the
/// entries of column `j` are `start[j]..start[j + 1]`, rows ascending.
pub(super) struct Columns {
    start: Vec<usize>,
    rows: Vec<u32>,
    /// The entry's index in the matrix values.
    index: Vec<u32>,
    /// The entries' values, copied from the matrix after each assembly (parallel pass only).
    values: Vec<f64>,
}

impl Columns {
    pub(super) fn new(pattern: &CsrPattern) -> Result<Self, String> {
        let n = pattern.n;
        if u32::try_from(pattern.nnz()).is_err() || u32::try_from(n).is_err() {
            return Err("DW pattern too large for the column index".into());
        }
        let mut start = vec![0; n + 1];
        for row in 0..n {
            for index in pattern.row_ptr[row] + 1..pattern.row_ptr[row + 1] {
                start[pattern.col_idx[index] + 1] += 1;
            }
        }
        for j in 0..n {
            start[j + 1] += start[j];
        }
        let mut next = start.clone();
        let mut rows = vec![0; start[n]];
        let mut indices = vec![0; start[n]];
        for row in 0..n {
            for index in pattern.row_ptr[row] + 1..pattern.row_ptr[row + 1] {
                let column = pattern.col_idx[index];
                rows[next[column]] = row as u32;
                indices[next[column]] = index as u32;
                next[column] += 1;
            }
        }
        Ok(Self {
            start,
            rows,
            index: indices,
            values: Vec::new(),
        })
    }

    /// Copy the stored off-diagonal values into column order.
    #[inline(never)]
    pub(super) fn refresh(&mut self, pool: &ThreadPool, values: &[f64]) {
        self.values.resize(self.index.len(), 0.0);
        let run = run_length(pool, self.index.len());
        let parts: Vec<_> = self
            .values
            .chunks_mut(run)
            .zip(self.index.chunks(run))
            .collect();
        run_parts(pool, parts, |(out, index)| {
            for (out, &index) in out.iter_mut().zip(index) {
                *out = values[index as usize];
            }
        });
    }
}

/// The cell properties the row pass reads, widened once. The beds are not among them: a breach
/// inside the mesh lowers them during the run ([`RowInputs::beds`]).
pub(super) struct CellArrays {
    pub surface: Vec<f64>,
}

impl CellArrays {
    pub(super) fn new(mesh: &Mesh) -> Self {
        let cells = &mesh.cells[..mesh.physical_cell_count];
        Self {
            surface: cells.iter().map(|c| f64::from(c.surface_area)).collect(),
        }
    }
}

/// The read-only inputs of the row pass.
pub(super) struct RowInputs<'a> {
    pub pattern: &'a CsrPattern,
    pub cells: &'a CellArrays,
    /// The bed of each cell as this step reads it (the wet test).
    pub beds: &'a [f64],
    pub storage: &'a [(f64, f64)],
    pub target_with_stage: &'a [f64],
    pub pressure_diag: &'a [f64],
    pub late_sources: Option<&'a [f64]>,
    pub dt: f64,
    pub stage: &'a [f64],
    pub outer_stage: &'a [f64],
}

impl ResidualScan {
    pub(super) const EMPTY: Self = Self {
        volume: 0.0,
        unmasked: 0.0,
        depth: MaxPick::NONE,
        correction: MaxPick::NONE,
    };

    /// The serial scan's step at cell `i`.
    #[inline(always)]
    pub(super) fn offer(
        &mut self,
        i: usize,
        rhs: f64,
        residual_area: f64,
        stage: f64,
        floor: f64,
        outer: f64,
    ) {
        let abs_r = rhs.abs();
        if abs_r > self.volume {
            self.volume = abs_r;
        }
        let depth_res = abs_r / residual_area;
        if depth_res > self.unmasked {
            self.unmasked = depth_res;
        }
        if stage > floor {
            self.depth.offer(depth_res, i);
            self.correction.offer((stage - outer).abs(), i);
        }
    }

    pub(super) fn totals(self) -> (f64, f64, (f64, i32), (f64, i32)) {
        (
            self.volume,
            self.unmasked,
            self.depth.result(),
            self.correction.result(),
        )
    }
}

/// Row `i` without its pressure product: the right-hand side, the residual area and the
/// diagonal.
#[inline]
fn row_terms(input: &RowInputs<'_>, i: usize) -> (f64, f64, f64) {
    let (volume, area) = input.storage[i];
    let surface = input.cells.surface[i];
    let rhs = add_late_source(input.target_with_stage[i], input.late_sources, i, input.dt) - volume;
    let mut diagonal = area + input.pressure_diag[i];
    let residual_area = area.max(RESIDUAL_AREA_FRACTION * surface);
    // A zero-area, isolated dry cell has a zero residual. Keep its row positive.
    if diagonal == 0.0 {
        diagonal = surface;
    }
    (rhs, residual_area, diagonal)
}

/// Row `i`: its right-hand side (pressure product subtracted), residual area and diagonal.
/// `values` holds the rows from `base` on; `reflected[k]` is the value of column entry `k`.
#[inline]
fn row(
    input: &RowInputs<'_>,
    columns: &Columns,
    values: &[f64],
    base: usize,
    i: usize,
    reflected: &[f64],
) -> (f64, f64, f64) {
    let mut product = row_product_at(
        input.pattern,
        values,
        base,
        input.pressure_diag,
        input.stage,
        i,
    );
    let entries = columns.start[i]..columns.start[i + 1];
    for (&value, &row) in reflected[entries.clone()]
        .iter()
        .zip(&columns.rows[entries])
    {
        product += value * input.stage[row as usize];
    }
    let (rhs, residual_area, diagonal) = row_terms(input, i);
    (rhs - product, residual_area, diagonal)
}

/// The row pass on `pool` and the calling thread; `columns` is refreshed for this assembly.
/// Out of line, so the serial step keeps its own code layout.
#[inline(never)]
pub(super) fn rows_parallel(
    pool: &ThreadPool,
    input: &RowInputs<'_>,
    columns: &Columns,
    values: &mut [f64],
    rhs: &mut [f64],
    residual_area: &mut [f64],
) -> ResidualScan {
    let row_ptr = &input.pattern.row_ptr;
    let run = run_length(pool, rhs.len());
    let mut scans = vec![ResidualScan::EMPTY; rhs.len().div_ceil(run)];
    let parts: Vec<_> = rhs
        .chunks_mut(run)
        .zip(residual_area.chunks_mut(run))
        .zip(split_rows(values, row_ptr, run))
        .zip(scans.iter_mut())
        .enumerate()
        .collect();
    run_parts(
        pool,
        parts,
        |(part, (((rhs, residual_area), values), scan))| {
            let first = part * run;
            let base = row_ptr[first];
            for (offset, (rhs, residual_area)) in rhs.iter_mut().zip(residual_area).enumerate() {
                let i = first + offset;
                let (r, area, diagonal) = row(input, columns, values, base, i, &columns.values);
                values[row_ptr[i] - base] = diagonal;
                *rhs = r;
                *residual_area = area;
                scan.offer(
                    i,
                    r,
                    area,
                    input.stage[i],
                    input.beds[i],
                    input.outer_stage[i],
                );
            }
        },
    );
    let mut scans = scans.into_iter();
    let first = scans.next().unwrap_or(ResidualScan::EMPTY);
    scans.fold(first, ResidualScan::join)
}
