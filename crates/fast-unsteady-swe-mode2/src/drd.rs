//! Delta redistribution (DRD) on the few cells that hold the base step of a period down.
//!
//! After Berger and Giuliani (2026): the *update* of a cell with little storage is spread over a
//! neighbourhood. With `M_j` the neighbourhood of cell `j`, `N_i` the number of neighbourhoods cell
//! `i` is in, `P_ij = 1 / N_i` for `i` in `M_j`, `S_i` the storage slope of a cell and `dV_i` the volume
//! the fluxes brought it,
//!
//! ```text
//!   S^_j = sum over i in M_j of S_i / N_i        d eta = P S^-1 P^T dV        V_i <- V_i + S_i d eta_i
//! ```
//!
//! `sum S_i d eta_i = sum dV_i` because the shares `1 / N_i` of a cell add up to one: volume is
//! conserved. A state at rest has `dV = 0` and stays at rest. Every cell has a neighbourhood of its
//! own; only the lifted cells' neighbourhoods have more members than the cell itself.
//!
//! The redistributed volume can be negative although the volume the fluxes left is not (the donor
//! limiter sees to that one). The two are then blended with one share per cluster, a cluster being
//! neighbourhoods that touch: both conserve the cluster's volume, so the blend does.

use crate::kernels::cell_inverse;
use crate::lts::{DRY_FILM_FRACTION, NO_LIMIT};
use crate::mesh::Mesh;
use crate::proved::donor::SHAVE;
use crate::quarantine::Mode2Error;

/// How many cells to redistribute.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrdConfig {
    /// At most this many cells are lifted in a period.
    pub cells: usize,
}

/// Neighbourhoods that touch, solved together. Everything is index lists, as the device takes them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Clusters {
    /// Members of each cluster (`clusters + 1` offsets), the cell of each member and `1 / N`.
    pub member_ptr: Vec<u32>,
    pub cell: Vec<u32>,
    pub share: Vec<f64>,
    /// Neighbourhoods of each cluster (`clusters + 1` offsets), the entries of each
    /// (`neighbourhoods + 1` offsets), and the member (counted over all clusters) of each entry.
    pub hood_ptr: Vec<u32>,
    pub entry_ptr: Vec<u32>,
    pub entry: Vec<u32>,
}

/// The mesh as the choice sees it.
pub struct Topology<'a> {
    pub ptr: &'a [u32],
    pub list: &'a [u32],
    pub ca: &'a [u32],
    pub cb: &'a [u32],
    pub updated: &'a [bool],
}

impl Topology<'_> {
    fn faces(&self, c: u32) -> &[u32] {
        &self.list[self.ptr[c as usize] as usize..self.ptr[c as usize + 1] as usize]
    }

    fn other(&self, e: u32) -> u32 {
        let f = (e >> 1) as usize;
        if e & 1 == 0 { self.cb[f] } else { self.ca[f] }
    }
}

/// What [`Clusters::choose`] decided.
pub struct Choice {
    pub clusters: Clusters,
    /// New step limits of the members.
    pub limits: Vec<(u32, f64)>,
    /// The smallest limit of the mesh with the new ones in place.
    pub least: f64,
    pub lifted: usize,
}

/// `[volume, storage slope]` of cells and `[A/d, A u]` of faces.
type Peek = (Vec<[f64; 2]>, Vec<[f64; 2]>);

impl Clusters {
    pub fn len(&self) -> usize {
        self.member_ptr.len().saturating_sub(1)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Takes the `drd.cells` cells with the smallest limits and grows a neighbourhood around each
    /// from its wet neighbours, largest storage first, until the neighbourhood as a whole could
    /// step as far as the first cell left alone.
    pub fn choose(
        topo: &Topology,
        (g, film): (f64, f64),
        drd: DrdConfig,
        limits: &[f64],
        mut peek: impl FnMut(&[u32], &[u32]) -> Result<Peek, Mode2Error>,
    ) -> Result<Choice, Mode2Error> {
        let mut order: Vec<u32> = Vec::new();
        let mut least = NO_LIMIT;
        for &l in limits {
            if l < least {
                least = l;
            }
        }
        let nothing = |least| Choice {
            clusters: Clusters::default(),
            limits: Vec::new(),
            least,
            lifted: 0,
        };
        if drd.cells == 0 || !(least < NO_LIMIT) {
            return Ok(nothing(least));
        }
        // The smallest limits, in order: widen the net until it holds enough.
        let mut net = 2.0 * least;
        loop {
            order.clear();
            order.extend((0..limits.len() as u32).filter(|&c| limits[c as usize] <= net));
            if order.len() > drd.cells || net >= 1024.0 * least {
                break;
            }
            net *= 2.0;
        }
        order.sort_by(|&a, &b| {
            limits[a as usize]
                .total_cmp(&limits[b as usize])
                .then(a.cmp(&b))
        });
        let target = match order.get(drd.cells) {
            Some(&c) => limits[c as usize],
            None => net,
        };
        order.truncate(drd.cells);
        order.retain(|&c| limits[c as usize] < target);
        if order.is_empty() {
            return Ok(nothing(least));
        }
        // What the choice reads: the lifted cells, their neighbours, and all faces of both.
        let mut cells = order.clone();
        for &c in &order {
            cells.extend(topo.faces(c).iter().map(|&e| topo.other(e)));
        }
        cells.sort_unstable();
        cells.dedup();
        let mut faces: Vec<u32> = cells
            .iter()
            .flat_map(|&c| topo.faces(c).iter().map(|&e| e >> 1))
            .collect();
        faces.sort_unstable();
        faces.dedup();
        let (cv, fv) = peek(&cells, &faces)?;
        let cell = |c: u32| cv[cells.binary_search(&c).expect("a peeked cell")];
        let face = |f: u32| fv[faces.binary_search(&f).expect("a peeked face")];
        // Limit of a set of cells stepped as one: open area and outflow over its edge only.
        let limit_of = |set: &[u32]| -> f64 {
            let (mut area, mut out, mut vol, mut slope) = (0.0, 0.0, 0.0, 0.0);
            for &c in set {
                let [v, s] = cell(c);
                vol += v;
                slope += s;
                for &e in topo.faces(c) {
                    if set.contains(&topo.other(e)) {
                        continue;
                    }
                    let [k, q] = face(e >> 1);
                    area += k;
                    let o = if e & 1 == 0 { q } else { -q };
                    if o > 0.0 {
                        out += o;
                    }
                }
            }
            let mut rate = (g * area / (slope + slope)).sqrt();
            if vol > DRY_FILM_FRACTION * slope * film {
                rate += out / (vol + slope * film);
            }
            if rate > 0.0 { 1.0 / rate } else { NO_LIMIT }
        };
        let mut hoods: Vec<(Vec<u32>, f64)> = Vec::new();
        for &c in &order {
            let mut around: Vec<u32> = topo
                .faces(c)
                .iter()
                .map(|&e| topo.other(e))
                .filter(|&n| topo.updated[n as usize] && cell(n)[0] > 0.0)
                .collect();
            around.sort_unstable();
            around.dedup();
            around.sort_by(|&a, &b| cell(b)[1].total_cmp(&cell(a)[1]).then(a.cmp(&b)));
            let mut set = vec![c];
            let mut limit = limits[c as usize];
            for n in around {
                if limit >= target {
                    break;
                }
                set.push(n);
                limit = limit_of(&set);
            }
            if set.len() > 1 && limit > limits[c as usize] {
                hoods.push((set, limit));
            }
        }
        if hoods.is_empty() {
            return Ok(nothing(least));
        }
        let lifted = hoods.len();
        // Neighbourhoods that share a cell go together.
        let mut group: Vec<usize> = (0..lifted).collect();
        fn root(group: &mut [usize], mut k: usize) -> usize {
            while group[k] != k {
                group[k] = group[group[k]];
                k = group[k];
            }
            k
        }
        for a in 0..lifted {
            for b in 0..a {
                if hoods[a].0.iter().any(|c| hoods[b].0.contains(c)) {
                    let (x, y) = (root(&mut group, a), root(&mut group, b));
                    group[x.max(y)] = x.min(y);
                }
            }
        }
        let mut out = Clusters {
            member_ptr: vec![0],
            hood_ptr: vec![0],
            entry_ptr: vec![0],
            ..Clusters::default()
        };
        let mut new_limits = Vec::new();
        for r in 0..lifted {
            if root(&mut group, r) != r {
                continue;
            }
            let mine: Vec<usize> = (0..lifted).filter(|&k| root(&mut group, k) == r).collect();
            let mut members: Vec<u32> = mine.iter().flat_map(|&k| hoods[k].0.clone()).collect();
            members.sort_unstable();
            members.dedup();
            let first = out.cell.len() as u32;
            let limit = mine.iter().fold(NO_LIMIT, |m, &k| m.min(hoods[k].1));
            for &c in &members {
                // its own neighbourhood, and every other one it was taken into
                let n = 1 + mine
                    .iter()
                    .filter(|&&k| hoods[k].0[0] != c && hoods[k].0.contains(&c))
                    .count();
                out.cell.push(c);
                out.share.push(1.0 / n as f64);
                let own = mine.iter().find(|&&k| hoods[k].0[0] == c);
                let set: &[u32] = match own {
                    Some(&k) => &hoods[k].0,
                    None => std::slice::from_ref(&c),
                };
                for m in set {
                    let at = members.binary_search(m).expect("a member") as u32;
                    out.entry.push(first + at);
                }
                out.entry_ptr.push(out.entry.len() as u32);
                let was = limits[c as usize];
                let new = if own.is_some() || limit < was {
                    limit
                } else {
                    was
                };
                new_limits.push((c, new));
            }
            out.member_ptr.push(out.cell.len() as u32);
            out.hood_ptr.push(out.entry_ptr.len() as u32 - 1);
        }
        let changed: std::collections::HashMap<u32, f64> = new_limits.iter().copied().collect();
        let mut least = NO_LIMIT;
        for (c, &l) in limits.iter().enumerate() {
            let l = if l < target {
                changed.get(&(c as u32)).copied().unwrap_or(l)
            } else {
                l
            };
            if l < least {
                least = l;
            }
        }
        for &(_, l) in &new_limits {
            if l < least {
                least = l;
            }
        }
        Ok(Choice {
            clusters: out,
            limits: new_limits,
            least,
            lifted,
        })
    }

    /// Redistributes the update of cluster `k`. `start` holds `[volume, slope]` of every member at
    /// the start of its step and is set for the next one. Returns true if the blend was cut.
    pub fn spread(
        &self,
        k: usize,
        mesh: &Mesh,
        start: &mut [[f64; 2]],
        vol: &mut [f64],
        eta: &mut [f64],
        slope: &mut [f64],
    ) -> bool {
        let members = self.member_ptr[k] as usize..self.member_ptr[k + 1] as usize;
        let mut lift = vec![0.0f64; members.len()];
        for h in self.hood_ptr[k] as usize..self.hood_ptr[k + 1] as usize {
            let entries = &self.entry[self.entry_ptr[h] as usize..self.entry_ptr[h + 1] as usize];
            let (mut store, mut dv) = (0.0, 0.0);
            for &i in entries {
                let i = i as usize;
                store += start[i][1] * self.share[i];
                dv += self.share[i] * (vol[self.cell[i] as usize] - start[i][0]);
            }
            let rise = dv / store;
            for &i in entries {
                lift[i as usize - members.start] += rise;
            }
        }
        let new = |i: usize| start[i][0] + start[i][1] * (self.share[i] * lift[i - members.start]);
        let mut part = 1.0;
        for i in members.clone() {
            let (n, raw) = (new(i), vol[self.cell[i] as usize]);
            if n < 0.0 {
                let p = raw / (raw - n) * SHAVE;
                if p < part {
                    part = p;
                }
            }
        }
        let cut = part < 1.0;
        if cut {
            // Rounding must not undo it: if the blend still dips below zero, leave the update alone.
            for i in members.clone() {
                let raw = vol[self.cell[i] as usize];
                if raw + part * (new(i) - raw) < 0.0 {
                    part = 0.0;
                }
            }
        }
        for i in members.clone() {
            let c = self.cell[i] as usize;
            let raw = vol[c];
            let v = if cut {
                raw + part * (new(i) - raw)
            } else {
                new(i)
            };
            if v != raw {
                let (z, tv) = mesh.cell_table(c);
                let (e, s) = cell_inverse(z, tv, mesh.surf[c], v);
                vol[c] = v;
                eta[c] = e;
                slope[c] = s;
            }
        }
        for i in members {
            let c = self.cell[i] as usize;
            start[i] = [vol[c], slope[c]];
        }
        cut
    }
}

#[cfg(test)]
mod tests {
    use super::{Clusters, DrdConfig, Topology};

    #[test]
    fn dry_film_uses_the_neighbourhood_storage_slope() {
        // Cells 0 and 1 step together, with outflow from 1 to 2.
        let topo = Topology {
            ptr: &[0, 1, 3, 4],
            list: &[0, 1, 2, 3],
            ca: &[0, 1],
            cb: &[1, 2],
            updated: &[true; 3],
        };
        let (g, film, out) = (32.2_f64, 0.01, 100.0);
        let limit = |vol| {
            let choice = Clusters::choose(
                &topo,
                (g, film),
                DrdConfig { cells: 1 },
                &[0.0001, 1.0, 1.0],
                |_, _| Ok((vec![[0.0, 2.0], [vol, 2.0]], vec![[0.0, 0.0], [1.0, out]])),
            )
            .unwrap();
            choice.limits[0].1
        };
        let slope = 2.0 + 2.0;
        let wave = (g / (slope + slope)).sqrt();
        let cutoff = 1.0e-6 * slope * film;
        for vol in [1.0e-14, cutoff] {
            assert_eq!(limit(vol), 1.0 / wave);
        }
        for vol in [2.0 * cutoff, 4.0] {
            assert_eq!(limit(vol), 1.0 / (wave + out / (vol + slope * film)));
        }
    }
}
