//! Two backends driven as one, to find where two engines part.
//!
//! Every call goes to both backends and what they return is compared bit for bit. After each
//! half of a step everything a backend can show is compared too: after the first half the flags,
//! every face and every cell; after the second the whole state. The first difference ends the
//! run with an error that names the step and the half, the array, the elements and their values
//! on both sides. The engine above sees the first backend's answers, so a run that ends without
//! that error is the first backend's run.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::backend::{Backend, BeginOut, FinishOut};
use crate::config::State;
use crate::quarantine::Mode2Error;

/// What a backend's `gather_faces` gives of a face, in its order.
const FACE_PARTS: [&str; 4] = [
    "face velocity before the limiter",
    "face area",
    "face drag factor",
    "face flux",
];
/// What a backend's `gather_cells` gives of a cell, in its order.
const CELL_PARTS: [&str; 4] = [
    "cell volume",
    "cell stage",
    "cell stage one step back",
    "cell source",
];

/// What lockstep runs have compared, shared with whoever launched them.
#[derive(Debug, Default)]
pub struct Tally {
    /// Steps of which both halves agreed.
    pub steps: AtomicU64,
    /// Numbers compared (doubles and flags).
    pub values: AtomicU64,
}

/// The elements at which two arrays differ in any bit: how many, and the first few with both
/// values. `id` names element `i` of the arrays in the mesh.
fn differ(
    n: usize,
    at: impl Fn(usize) -> (f64, f64),
    id: impl Fn(usize) -> usize,
) -> Option<String> {
    let mut count = 0usize;
    let mut shown = String::new();
    for i in 0..n {
        let (x, y) = at(i);
        if x.to_bits() != y.to_bits() {
            if count < 4 {
                shown.push_str(&format!(
                    " [{}] {x:e} ({:#018x}) against {y:e} ({:#018x});",
                    id(i),
                    x.to_bits(),
                    y.to_bits()
                ));
            }
            count += 1;
        }
    }
    (count > 0).then(|| format!("{count} of {n} elements differ:{shown}"))
}

fn differ_bytes(x: &[u8], y: &[u8]) -> Option<String> {
    if x.len() != y.len() {
        return Some(format!("{} elements against {}", x.len(), y.len()));
    }
    let places: Vec<usize> = (0..x.len()).filter(|&i| x[i] != y[i]).collect();
    let first = *places.first()?;
    Some(format!(
        "{} of {} elements differ, the first [{first}] {} against {}",
        places.len(),
        x.len(),
        x[first],
        y[first]
    ))
}

/// See the module.
pub struct Lockstep<A: Backend, B: Backend> {
    a: A,
    b: B,
    tally: Arc<Tally>,
    step: u64,
    faces: Vec<u32>,
    cells: Vec<u32>,
    wa: Vec<[f64; 4]>,
    wb: Vec<[f64; 4]>,
    fa: Vec<u8>,
    fb: Vec<u8>,
    sa: State,
    sb: State,
}

impl<A: Backend, B: Backend> Lockstep<A, B> {
    /// `a` leads: the engine sees its answers. Both must hold the same state of a mesh of
    /// `cells` cells and `faces` faces; if they do not, this already says where they differ.
    pub fn new(
        a: A,
        b: B,
        cells: usize,
        faces: usize,
        tally: Arc<Tally>,
    ) -> Result<Self, Mode2Error> {
        let mut pair = Self {
            a,
            b,
            tally,
            step: 0,
            faces: (0..faces as u32).collect(),
            cells: (0..cells as u32).collect(),
            wa: Vec::new(),
            wb: Vec::new(),
            fa: vec![0; cells],
            fb: vec![0; cells],
            sa: State::default(),
            sb: State::default(),
        };
        pair.same_state("the state they start from")?;
        Ok(pair)
    }

    fn parted(&self, place: &str, what: String) -> Mode2Error {
        Mode2Error::Gpu(format!(
            "lockstep: {} and {} part in step {}, {place}: {what}",
            self.a.name(),
            self.b.name(),
            self.step + 1
        ))
    }

    fn count(&self, values: usize) {
        self.tally
            .values
            .fetch_add(values as u64, Ordering::Relaxed);
    }

    /// Gathers the named faces (or cells) from both and compares the four numbers of each.
    fn same_gather(&mut self, of_faces: bool, idx: &[u32], place: &str) -> Result<(), Mode2Error> {
        let n = idx.len();
        self.wa.clear();
        self.wa.resize(n, [0.0; 4]);
        self.wb.clear();
        self.wb.resize(n, [0.0; 4]);
        if of_faces {
            self.a.gather_faces(idx, &mut self.wa)?;
            self.b.gather_faces(idx, &mut self.wb)?;
        } else {
            self.a.gather_cells(idx, &mut self.wa)?;
            self.b.gather_cells(idx, &mut self.wb)?;
        }
        let names = if of_faces { FACE_PARTS } else { CELL_PARTS };
        for (k, name) in names.iter().enumerate() {
            let found = differ(n, |i| (self.wa[i][k], self.wb[i][k]), |i| idx[i] as usize);
            if let Some(d) = found {
                return Err(self.parted(place, format!("{name}: {d}")));
            }
        }
        self.count(4 * n);
        Ok(())
    }

    /// Reads the state of both and compares every array of it.
    fn same_state(&mut self, place: &str) -> Result<(), Mode2Error> {
        self.a.read_state(&mut self.sa)?;
        self.b.read_state(&mut self.sb)?;
        let (sa, sb) = (&self.sa, &self.sb);
        let arrays: [(&str, &[f64], &[f64]); 6] = [
            ("cell volume", &sa.vol, &sb.vol),
            ("cell stage", &sa.eta, &sb.eta),
            ("cell stage one step back", &sa.eta_prev, &sb.eta_prev),
            ("cell storage slope", &sa.s_area, &sb.s_area),
            ("face velocity", &sa.u, &sb.u),
            ("face flux of the step", &sa.qlag, &sb.qlag),
        ];
        let mut values = sa.flags.len();
        for (name, p, q) in arrays {
            if p.len() != q.len() {
                return Err(self.parted(
                    place,
                    format!("{name}: {} elements against {}", p.len(), q.len()),
                ));
            }
            if let Some(d) = differ(p.len(), |i| (p[i], q[i]), |i| i) {
                return Err(self.parted(place, format!("{name}: {d}")));
            }
            values += p.len();
        }
        if let Some(d) = differ_bytes(&sa.flags, &sb.flags) {
            return Err(self.parted(place, format!("cell flags of the state: {d}")));
        }
        self.count(values);
        Ok(())
    }
}

impl<A: Backend, B: Backend> Backend for Lockstep<A, B> {
    fn name(&self) -> &'static str {
        "lockstep"
    }

    fn begin(&mut self, dt: f64) -> Result<BeginOut, Mode2Error> {
        let x = self.a.begin(dt)?;
        let y = self.b.begin(dt)?;
        if x != y {
            return Err(self.parted("first half", format!("counts {x:?} against {y:?}")));
        }
        self.a.read_flags(&mut self.fa)?;
        self.b.read_flags(&mut self.fb)?;
        if let Some(d) = differ_bytes(&self.fa, &self.fb) {
            return Err(self.parted("first half", format!("cell flags: {d}")));
        }
        self.count(self.fa.len());
        let faces = std::mem::take(&mut self.faces);
        let found = self.same_gather(true, &faces, "first half");
        self.faces = faces;
        found?;
        let cells = std::mem::take(&mut self.cells);
        let found = self.same_gather(false, &cells, "first half");
        self.cells = cells;
        found?;
        Ok(x)
    }

    fn read_flags(&mut self, out: &mut [u8]) -> Result<(), Mode2Error> {
        self.a.read_flags(out)?;
        self.fb.resize(out.len(), 0);
        self.b.read_flags(&mut self.fb)?;
        match differ_bytes(out, &self.fb) {
            Some(d) => Err(self.parted("flags read", format!("cell flags: {d}"))),
            None => Ok(()),
        }
    }

    fn gather_faces(&mut self, idx: &[u32], out: &mut [[f64; 4]]) -> Result<(), Mode2Error> {
        self.same_gather(true, idx, "faces gathered for the islands")?;
        out.copy_from_slice(&self.wa[..idx.len()]);
        Ok(())
    }

    fn gather_cells(&mut self, idx: &[u32], out: &mut [[f64; 4]]) -> Result<(), Mode2Error> {
        self.same_gather(false, idx, "cells gathered for the islands")?;
        out.copy_from_slice(&self.wa[..idx.len()]);
        Ok(())
    }

    fn scatter_faces(&mut self, idx: &[u32], val: &[[f64; 2]]) -> Result<(), Mode2Error> {
        self.a.scatter_faces(idx, val)?;
        self.b.scatter_faces(idx, val)?;
        self.same_gather(true, idx, "faces after the islands wrote them back")
    }

    fn finish(&mut self, dt: f64) -> Result<FinishOut, Mode2Error> {
        let x = self.a.finish(dt)?;
        let y = self.b.finish(dt)?;
        if x.rate_max.to_bits() != y.rate_max.to_bits()
            || x.boundary_in.to_bits() != y.boundary_in.to_bits()
            || x.limited != y.limited
        {
            return Err(self.parted("second half", format!("results {x:?} against {y:?}")));
        }
        self.same_state("second half")?;
        self.step += 1;
        self.tally.steps.fetch_add(1, Ordering::Relaxed);
        Ok(x)
    }

    fn probe_rate(&mut self) -> Result<f64, Mode2Error> {
        let x = self.a.probe_rate()?;
        let y = self.b.probe_rate()?;
        if x.to_bits() != y.to_bits() {
            return Err(self.parted("wave rate", format!("{x:e} against {y:e}")));
        }
        Ok(x)
    }

    fn set_source(&mut self, src: &[f64]) -> Result<(), Mode2Error> {
        self.a.set_source(src)?;
        self.b.set_source(src)
    }

    fn set_imposed(&mut self, vals: &[[f64; 3]]) -> Result<(), Mode2Error> {
        self.a.set_imposed(vals)?;
        self.b.set_imposed(vals)
    }

    fn read_state(&mut self, st: &mut State) -> Result<(), Mode2Error> {
        self.same_state("state read")?;
        st.clone_from(&self.sa);
        Ok(())
    }

    fn write_state(&mut self, st: &State) -> Result<(), Mode2Error> {
        self.a.write_state(st)?;
        self.b.write_state(st)
    }

    fn sync(&mut self) -> Result<(), Mode2Error> {
        self.a.sync()?;
        self.b.sync()
    }

    fn device_memory(&mut self) -> Result<[u64; 3], Mode2Error> {
        self.b.device_memory()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analytic::{GridSpec, grid};
    use crate::backend::CpuBackend;
    use crate::config::Config;
    use crate::engine::Engine;
    use crate::quarantine::{PhysicsMode, UnqualifiedMode2Token};

    /// A backend that is its inner one, except that after `at_step` steps it spoils one number:
    /// a face velocity of the state it shows (`in_state`), or a face area of the next first half.
    struct Spoiled {
        inner: CpuBackend,
        at_step: u64,
        in_state: bool,
        step: u64,
    }

    impl Backend for Spoiled {
        fn name(&self) -> &'static str {
            "spoiled"
        }
        fn begin(&mut self, dt: f64) -> Result<BeginOut, Mode2Error> {
            self.inner.begin(dt)
        }
        fn read_flags(&mut self, out: &mut [u8]) -> Result<(), Mode2Error> {
            self.inner.read_flags(out)
        }
        fn gather_faces(&mut self, idx: &[u32], out: &mut [[f64; 4]]) -> Result<(), Mode2Error> {
            self.inner.gather_faces(idx, out)?;
            if !self.in_state && self.step == self.at_step {
                for (k, &f) in idx.iter().enumerate() {
                    if f == 7 {
                        out[k][1] = f64::from_bits(out[k][1].to_bits() ^ 1);
                    }
                }
            }
            Ok(())
        }
        fn gather_cells(&mut self, idx: &[u32], out: &mut [[f64; 4]]) -> Result<(), Mode2Error> {
            self.inner.gather_cells(idx, out)
        }
        fn scatter_faces(&mut self, idx: &[u32], val: &[[f64; 2]]) -> Result<(), Mode2Error> {
            self.inner.scatter_faces(idx, val)
        }
        fn finish(&mut self, dt: f64) -> Result<FinishOut, Mode2Error> {
            let out = self.inner.finish(dt)?;
            self.step += 1;
            Ok(out)
        }
        fn probe_rate(&mut self) -> Result<f64, Mode2Error> {
            self.inner.probe_rate()
        }
        fn set_source(&mut self, src: &[f64]) -> Result<(), Mode2Error> {
            self.inner.set_source(src)
        }
        fn set_imposed(&mut self, vals: &[[f64; 3]]) -> Result<(), Mode2Error> {
            self.inner.set_imposed(vals)
        }
        fn read_state(&mut self, st: &mut State) -> Result<(), Mode2Error> {
            self.inner.read_state(st)?;
            if self.in_state && self.step == self.at_step {
                st.u[5] = f64::from_bits(st.u[5].to_bits() ^ 1);
            }
            Ok(())
        }
        fn write_state(&mut self, st: &State) -> Result<(), Mode2Error> {
            self.inner.write_state(st)
        }
    }

    /// A dam break on a strip of 40 cells, with two engines' backends in lockstep.
    fn strip(
        spoil: Option<(u64, bool)>,
        tally: &Arc<Tally>,
    ) -> Result<Engine<Lockstep<CpuBackend, Spoiled>>, Mode2Error> {
        let n = 40usize;
        let spec = GridSpec {
            xs: (0..=n).map(|i| i as f64 * 5.0).collect(),
            ys: vec![0.0, 5.0],
            node_z: None,
            cell_z: Some(vec![0.0; n]),
            manning: 0.0,
            gravity: 9.81,
            table_rows: 2,
        };
        let mesh = Arc::new(grid(&spec)?);
        let token =
            UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(PhysicsMode::SweSx);
        let cfg = Config::new(&token, 9.81);
        let eta: Vec<f64> = (0..n).map(|i| if i < n / 2 { 2.0 } else { 1.0 }).collect();
        let st = State::from_stage(&mesh, &eta, &vec![0.0; mesh.nf], None)?;
        let a = CpuBackend::new(mesh.clone(), cfg.clone(), st.clone())?;
        let (at_step, in_state) = spoil.unwrap_or((u64::MAX, true));
        let b = Spoiled {
            inner: CpuBackend::new(mesh.clone(), cfg.clone(), st)?,
            at_step,
            in_state,
            step: 0,
        };
        let pair = Lockstep::new(a, b, mesh.nc, mesh.nf, tally.clone())?;
        Engine::with_backend(&token, mesh, cfg, pair)
    }

    #[test]
    fn two_equal_backends_stay_in_step_and_everything_is_compared() {
        let tally = Arc::new(Tally::default());
        let mut engine = strip(None, &tally).unwrap();
        let (nc, nf) = (engine.mesh().nc, engine.mesh().nf);
        for _ in 0..25 {
            engine.step(0.05).unwrap();
        }
        assert_eq!(tally.steps.load(Ordering::Relaxed), 25);
        // each step: the flags, four numbers of every face and cell, then the state
        let per_step = nc + 4 * nf + 4 * nc + 4 * nc + 2 * nf + nc;
        assert!(tally.values.load(Ordering::Relaxed) >= 25 * per_step as u64);
        let state = engine.state().unwrap();
        assert!(state.u.iter().any(|v| *v != 0.0), "the dam break moved");
    }

    #[test]
    fn a_spoiled_bit_is_found_in_its_step_half_and_array() {
        let tally = Arc::new(Tally::default());
        let mut engine = strip(Some((4, true)), &tally).unwrap();
        for _ in 0..3 {
            engine.step(0.05).unwrap();
        }
        let text = engine.step(0.05).unwrap_err().to_string();
        assert!(
            text.contains("cpu and spoiled part in step 4, second half: face velocity: 1 of"),
            "{text}"
        );
        assert!(text.contains(" [5] "), "{text}");
        assert_eq!(tally.steps.load(Ordering::Relaxed), 3);

        let mut engine = strip(Some((2, false)), &tally).unwrap();
        for _ in 0..2 {
            engine.step(0.05).unwrap();
        }
        let text = engine.step(0.05).unwrap_err().to_string();
        assert!(
            text.contains("part in step 3, first half: face area: 1 of") && text.contains(" [7] "),
            "{text}"
        );
    }
}
