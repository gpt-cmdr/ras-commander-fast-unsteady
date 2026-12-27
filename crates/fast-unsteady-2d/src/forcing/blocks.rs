//! Which blocks of faces a forcing update may leave as they are.
//!
//! An interior face takes its term, flow area and normal gradient from the stages of its two
//! cells alone, and a closed face has no pressure terms. A block of closed faces whose cells
//! kept their stages bit for bit since the last update therefore holds what the update would
//! write. Before the rain or the flood arrives, and around it afterwards, that is most of a mesh.

use super::FaceTerm;
use crate::mesh::Mesh;

type Outputs<'a, T> = (
    &'a mut [FaceTerm],
    &'a mut [T],
    &'a mut [f64],
    &'a mut [f64],
);

fn take_prefix<'a, T>(rest: &mut &'a mut [T], len: usize) -> &'a mut [T] {
    let (part, tail) = std::mem::take(rest).split_at_mut(len);
    *rest = tail;
    part
}

/// Faces per block. The unit tests have meshes of a few cells.
pub(super) const FACES: usize = if cfg!(test) { 2 } else { 1024 };
/// Cells per block of the stage comparison.
const CELLS: usize = if cfg!(test) { 1 } else { 256 };

pub(super) struct FaceBlocks {
    /// The boundary faces in ascending order. A boundary line can write these in any step, so
    /// they are updated in every block.
    pub boundary: Vec<u32>,
    /// Per block, whether its interior faces came out of the last update closed.
    closed: Vec<bool>,
    /// The cell blocks each face block reads: `cells[start[b]..start[b + 1]]`.
    start: Vec<u32>,
    cells: Vec<u32>,
    /// Per cell block, whether a stage changed since the last update.
    changed: Vec<bool>,
    /// Per block, whether this update leaves its interior faces as they are.
    pub skip: Vec<bool>,
}

impl FaceBlocks {
    pub fn new(mesh: &Mesh) -> Self {
        let n = mesh.physical_cell_count;
        let count = mesh.faces.len().div_ceil(FACES);
        let mut boundary = Vec::new();
        let (mut start, mut cells) = (vec![0], Vec::new());
        for (block, faces) in mesh.faces.chunks(FACES).enumerate() {
            let first = cells.len();
            for (offset, face) in faces.iter().enumerate() {
                let index = block * FACES + offset;
                if mesh.boundary_cell(index).is_some() {
                    boundary.push(index as u32);
                }
                cells.extend(
                    (face.cells.iter())
                        .filter(|&&cell| cell < n)
                        .map(|cell| (cell / CELLS) as u32),
                );
            }
            cells[first..].sort_unstable();
            let mut kept = first;
            for k in first..cells.len() {
                if k == first || cells[k] != cells[kept - 1] {
                    cells[kept] = cells[k];
                    kept += 1;
                }
            }
            cells.truncate(kept);
            start.push(cells.len() as u32);
        }
        Self {
            boundary,
            closed: vec![false; count],
            start,
            cells,
            changed: vec![false; n.div_ceil(CELLS)],
            skip: vec![false; count],
        }
    }

    /// Update every block in the next update.
    pub fn reset(&mut self) {
        self.closed.fill(false);
    }

    /// The block of `face` no longer holds what an update writes.
    pub fn touch(&mut self, face: usize) {
        self.closed[face / FACES] = false;
    }

    /// Take the stages of an update into `previous`, those of the last one, and choose the
    /// blocks it skips.
    pub fn begin(&mut self, stage: &[f64], previous: &mut [f64]) {
        let blocks = stage.chunks(CELLS).zip(previous.chunks_mut(CELLS));
        for ((stage, previous), changed) in blocks.zip(&mut self.changed) {
            let differs = |(a, b): (&f64, &f64)| a.to_bits() != b.to_bits();
            *changed = stage.iter().zip(previous.iter()).any(differs);
            if *changed {
                previous.copy_from_slice(stage);
            }
        }
        for (block, skip) in self.skip.iter_mut().enumerate() {
            let cells = self.start[block] as usize..self.start[block + 1] as usize;
            *skip = self.closed[block]
                && !(self.cells[cells].iter()).any(|&cells| self.changed[cells as usize]);
            // Until the update has finished the block.
            self.closed[block] = *skip;
        }
    }

    pub fn skipped(&self, face: usize) -> bool {
        self.skip[face / FACES]
    }

    /// Balance by updated blocks, even when skipped blocks form long runs.
    /// Give each task a contiguous slice of each output and its own closed
    /// flags, so the driver never has to collect references to every block.
    pub fn for_each_updated<T: Send>(
        &mut self,
        workers: Option<&rayon::ThreadPool>,
        (mut terms, mut field, mut weights, mut corrected): Outputs<'_, T>,
        body: impl Fn(usize, Outputs<'_, T>, &mut bool) + Sync,
    ) {
        let skip = &self.skip;
        let count = skip.iter().filter(|&&s| !s).count();
        if count == 0 {
            return;
        }
        let run = count.div_ceil(workers.map_or(1, |pool| pool.current_num_threads() + 1));
        let mut active = (0..skip.len()).filter(|&i| !skip[i]);
        let mut closed = self.closed.as_mut_slice();
        let mut start = 0;
        let parts = std::iter::from_fn(move || {
            let first = start;
            start = active.by_ref().take(run).last()? + 1;
            let blocks = start - first;
            let len = (blocks * FACES).min(terms.len());
            Some((
                first,
                take_prefix(&mut closed, blocks),
                (
                    take_prefix(&mut terms, len),
                    take_prefix(&mut field, len),
                    take_prefix(&mut weights, len),
                    take_prefix(&mut corrected, len),
                ),
            ))
        });
        let apply = |(first, closed, (terms, field, weights, corrected)): (
            usize,
            &mut [bool],
            Outputs<'_, T>,
        )| {
            for (offset, flag) in closed.iter_mut().enumerate() {
                let block = first + offset;
                if skip[block] {
                    continue;
                }
                let range = offset * FACES..((offset + 1) * FACES).min(terms.len());
                body(
                    block,
                    (
                        &mut terms[range.clone()],
                        &mut field[range.clone()],
                        &mut weights[range.clone()],
                        &mut corrected[range],
                    ),
                    flag,
                );
            }
        };
        match workers {
            Some(pool) if count > 1 => crate::par::run_parts(pool, parts, apply),
            _ => parts.for_each(apply),
        }
    }
}
