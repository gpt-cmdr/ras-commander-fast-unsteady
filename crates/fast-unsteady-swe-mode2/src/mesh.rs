//! The mesh of a Mode 2 engine: cells with volume tables, faces with area tables, and the
//! geometry of the momentum advection.
//!
//! The arrays are structure-of-arrays and are what the CUDA engine uploads, unchanged. A cell's
//! faces are always visited in the order of `cf_face`: the proofs of the volume limiter are about
//! sums in one fixed order, and the CPU and GPU engines agree bit for bit because they share it.

use crate::proved::ktab;
use crate::quarantine::Mode2Error;
use crate::structures::Specials;

/// The cell index of "no cell": a wall, or a ghost cell outside the mesh.
pub const WALL: u32 = u32::MAX;

/// A bed slope for the tilted-surface reconstruction. Only meshes that know their terrain have one.
#[derive(Debug, Clone, Default)]
pub struct TiltInput {
    /// The bed gradient of each cell (rise per length along x and y).
    pub slope: Vec<[f64; 2]>,
    /// For each input face, the bed elevation at the face of its first and of its second cell.
    pub side_bed: Vec<[f64; 2]>,
}

/// What a mesh is built from. Walls are faces with [`WALL`] on one side: they close the cell
/// polygons and carry no flow. The first cell of a face lies to the left of the way from its
/// first point to its second (the HEC-RAS order), so that a cell's faces run counter-clockwise
/// around it.
#[derive(Debug, Clone, Default)]
pub struct MeshInput {
    pub gravity: f64,
    /// Rows of each cell's volume table (`cells + 1` offsets).
    pub cell_ptr: Vec<u32>,
    pub cell_z: Vec<f32>,
    pub cell_v: Vec<f32>,
    /// Plan area: the volume gained per unit of stage above the last row.
    pub surf: Vec<f64>,
    /// The lowest point of each cell.
    pub bed: Vec<f64>,
    pub face_cells: Vec<[u32; 2]>,
    pub face_p0: Vec<[f64; 2]>,
    pub face_p1: Vec<[f64; 2]>,
    /// The flow area gained per unit of stage above the last row (the face length).
    pub face_width: Vec<f64>,
    /// The lowest point of each face.
    pub face_crest: Vec<f64>,
    /// Rows of each face's table (`faces + 1` offsets): level, area, hydraulic radius, Manning n
    /// already in the unit system of `gravity` (n / 1.486 in US Customary).
    pub face_ptr: Vec<u32>,
    pub face_z: Vec<f32>,
    pub face_a: Vec<f32>,
    pub face_r: Vec<f32>,
    pub face_n: Vec<f32>,
    pub tilt: Option<TiltInput>,
}

/// The mesh an engine runs on. Faces are the interior faces only; `a -> b` is the positive sense
/// of every face quantity.
#[derive(Debug, Clone, Default)]
pub struct Mesh {
    pub gravity: f64,
    pub nc: usize,
    pub nf: usize,
    pub ca: Vec<u32>,
    pub cb: Vec<u32>,
    /// Unit normal from `a` to `b`.
    pub nx: Vec<f64>,
    pub ny: Vec<f64>,
    pub width: Vec<f64>,
    /// One over the distance between the two centroids along the normal.
    pub inv_dist: Vec<f64>,
    pub crest: Vec<f64>,
    /// Perot's reconstruction: the velocity of cell `a` gains `(rax, ray) * u`, cell `b`
    /// `(rbx, rby) * u`.
    pub rax: Vec<f64>,
    pub ray: Vec<f64>,
    pub rbx: Vec<f64>,
    pub rby: Vec<f64>,
    /// The share of each cell's volume in the face's control volume.
    pub beta_a: Vec<f64>,
    pub beta_b: Vec<f64>,
    pub ft_off: Vec<u32>,
    pub ft_cnt: Vec<u32>,
    pub ft_z: Vec<f32>,
    pub ft_a: Vec<f32>,
    pub ft_r: Vec<f32>,
    pub ft_n: Vec<f32>,
    /// `K = int A dz` at each row, built with the proved `knot`.
    pub ft_k: Vec<f64>,
    /// Faces of each cell (`cells + 1` offsets); an entry is `face << 1 | side`, side 1 when the
    /// cell is the face's `b`.
    pub cf_ptr: Vec<u32>,
    pub cf_face: Vec<u32>,
    pub ct_ptr: Vec<u32>,
    pub ct_z: Vec<f32>,
    pub ct_v: Vec<f32>,
    pub surf: Vec<f64>,
    pub bed: Vec<f64>,
    pub has_tilt: bool,
    /// Size of each cell's bed slope (empty without tilt).
    pub sbm: Vec<f64>,
    /// For each entry of `cf_face`: the cosine between the way out through the face and uphill.
    pub cf_cos: Vec<f64>,
    /// The bed elevation at the face of cell `a` and of cell `b`.
    pub zsa: Vec<f64>,
    pub zsb: Vec<f64>,
    /// `-1` for a cell the engine updates, otherwise its place in `imposed`.
    pub imp_index: Vec<i32>,
    /// Cells whose stage is given (a boundary strip).
    pub imposed: Vec<u32>,
    /// Faces between an imposed cell and one the engine updates.
    pub bfaces: Vec<u32>,
    /// Polygon centroid and area of each cell. Distances and the reconstruction are measured
    /// from the centroid, as the native SWE-ELM solver measures them (not from the HEC-RAS cell
    /// centre).
    pub cx: Vec<f64>,
    pub cy: Vec<f64>,
    pub area: Vec<f64>,
    /// The input face of each face.
    pub face_of_input: Vec<u32>,
    /// The last faces, when their flow comes from a boundary line or a structure
    /// ([`Mesh::append`]). Empty on a mesh driven by imposed cells alone.
    pub specials: Specials,
}

/// A cell added to a built mesh: a storage area, or the ghost behind a boundary face.
#[derive(Debug, Clone, Default)]
pub struct NewCell {
    pub z: Vec<f32>,
    pub v: Vec<f32>,
    pub surf: f64,
    pub bed: f64,
    pub at: [f64; 2],
    /// Its velocity is the one of its face (a ghost), or none (a storage area).
    pub ghost: bool,
}

/// The table and the crest of one face.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FaceTable {
    pub crest: f64,
    pub z: Vec<f32>,
    pub a: Vec<f32>,
    pub r: Vec<f32>,
    pub n: Vec<f32>,
    pub k: Vec<f64>,
}

impl FaceTable {
    pub fn new(crest: f64, z: Vec<f32>, a: Vec<f32>, r: Vec<f32>, n: Vec<f32>) -> Self {
        let k = table_k(&z, &a);
        Self {
            crest,
            z,
            a,
            r,
            n,
            k,
        }
    }

    pub fn rows(&self) -> usize {
        self.z.len()
    }

    fn is_sound(&self) -> bool {
        let n = self.rows();
        n > 0
            && [self.a.len(), self.r.len(), self.n.len()] == [n; 3]
            && self.crest.is_finite()
            && self.z.windows(2).all(|w| w[0] < w[1])
            && self.a.windows(2).all(|w| w[0] <= w[1])
            && self
                .a
                .iter()
                .chain(&self.r)
                .chain(&self.n)
                .all(|v| *v >= 0.0)
    }
}

/// `K = int A dz` at every row of one table, with the proved `knot`.
fn table_k(z: &[f32], a: &[f32]) -> Vec<f64> {
    let mut k = vec![0.0f64; z.len()];
    for i in 1..z.len() {
        k[i] = ktab::knot(
            z[i - 1] as f64,
            z[i] as f64,
            a[i - 1] as f64,
            a[i] as f64,
            k[i - 1],
        );
    }
    k
}

/// A face on the edge of the 2D area as it is stored.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EdgeFace {
    /// The cell of the mesh it closes.
    pub inner: u32,
    pub p0: [f64; 2],
    pub p1: [f64; 2],
    pub width: f64,
    pub table: FaceTable,
    pub input: u32,
}

fn bad(message: String) -> Mode2Error {
    Mode2Error::Input(message)
}

impl Mesh {
    /// Checks the input and builds the mesh. Anything it cannot use as given is a refusal.
    #[allow(clippy::needless_range_loop)]
    pub fn build(input: MeshInput) -> Result<Self, Mode2Error> {
        let nc = input.surf.len();
        let nfi = input.face_cells.len();
        if nc == 0 {
            return Err(bad("the mesh has no cells".into()));
        }
        if !(input.gravity > 0.0 && input.gravity.is_finite()) {
            return Err(bad(format!("gravity {} is not positive", input.gravity)));
        }
        if input.cell_ptr.len() != nc + 1 || input.bed.len() != nc {
            return Err(bad("cell arrays disagree in length".into()));
        }
        if input.face_ptr.len() != nfi + 1
            || input.face_p0.len() != nfi
            || input.face_p1.len() != nfi
            || input.face_width.len() != nfi
            || input.face_crest.len() != nfi
        {
            return Err(bad("face arrays disagree in length".into()));
        }
        let rows = input.cell_z.len();
        if input.cell_v.len() != rows || *input.cell_ptr.last().unwrap() as usize != rows {
            return Err(bad("cell table rows disagree with their offsets".into()));
        }
        let frows = input.face_z.len();
        if input.face_a.len() != frows
            || input.face_r.len() != frows
            || input.face_n.len() != frows
            || *input.face_ptr.last().unwrap() as usize != frows
        {
            return Err(bad("face table rows disagree with their offsets".into()));
        }
        for c in 0..nc {
            let (lo, hi) = (input.cell_ptr[c] as usize, input.cell_ptr[c + 1] as usize);
            if hi <= lo || hi > rows {
                return Err(bad(format!("cell {c} has no volume table")));
            }
            if input.cell_v[lo] != 0.0 {
                return Err(bad(format!(
                    "cell {c}: the volume table does not start empty"
                )));
            }
            for k in lo + 1..hi {
                if !(input.cell_z[k - 1] < input.cell_z[k])
                    || !(input.cell_v[k - 1] <= input.cell_v[k])
                {
                    return Err(bad(format!("cell {c}: the volume table does not rise")));
                }
            }
            if !(input.surf[c] > 0.0 && input.surf[c].is_finite()) || !input.bed[c].is_finite() {
                return Err(bad(format!(
                    "cell {c}: plan area {} or bed {}",
                    input.surf[c], input.bed[c]
                )));
            }
        }

        // Polygon area and centroid of every cell from all its edges, walls included.
        let mut count = vec![0u32; nc + 1];
        for cells in &input.face_cells {
            for &c in cells {
                if c != WALL {
                    if c as usize >= nc {
                        return Err(bad(format!("a face names cell {c} of {nc}")));
                    }
                    count[c as usize + 1] += 1;
                }
            }
        }
        for c in 0..nc {
            count[c + 1] += count[c];
        }
        let mut edges = vec![0u32; count[nc] as usize];
        let mut fill = count.clone();
        for (f, cells) in input.face_cells.iter().enumerate() {
            for &c in cells {
                if c != WALL {
                    edges[fill[c as usize] as usize] = f as u32;
                    fill[c as usize] += 1;
                }
            }
        }
        let (mut cx, mut cy, mut area) = (vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]);
        for c in 0..nc {
            let list = &edges[count[c] as usize..count[c + 1] as usize];
            if list.len() < 3 {
                return Err(bad(format!("cell {c} has {} edges", list.len())));
            }
            let (mut rx, mut ry) = (0.0, 0.0);
            for &f in list {
                let (p, q) = (input.face_p0[f as usize], input.face_p1[f as usize]);
                rx += p[0] + q[0];
                ry += p[1] + q[1];
            }
            let n2 = (2 * list.len()) as f64;
            let (rx, ry) = (rx / n2, ry / n2);
            // Signed triangles about the reference point: right for a cell that is not convex
            // too. A face runs counter-clockwise around its first cell.
            let (mut twice, mut mx, mut my) = (0.0, 0.0, 0.0);
            for &f in list {
                let (p, q) = (input.face_p0[f as usize], input.face_p1[f as usize]);
                let (ax, ay, bx, by) = (p[0] - rx, p[1] - ry, q[0] - rx, q[1] - ry);
                let wedge = ax * by - bx * ay;
                let cross = if input.face_cells[f as usize][0] as usize == c {
                    wedge
                } else {
                    -wedge
                };
                twice += cross;
                mx += (ax + bx) * cross;
                my += (ay + by) * cross;
            }
            if !(twice > 0.0 && twice.is_finite()) {
                return Err(bad(format!(
                    "cell {c} has no area, or its faces do not run counter-clockwise around it (the first cell \
                     of a face lies to the left of its two points)"
                )));
            }
            area[c] = 0.5 * twice;
            cx[c] = rx + mx / (3.0 * twice);
            cy[c] = ry + my / (3.0 * twice);
        }

        // Interior faces with a table, in input order.
        let mut mesh = Mesh {
            gravity: input.gravity,
            nc,
            ..Mesh::default()
        };
        for f in 0..nfi {
            let [a, b] = input.face_cells[f];
            let (lo, hi) = (input.face_ptr[f] as usize, input.face_ptr[f + 1] as usize);
            if hi < lo || hi > frows {
                return Err(bad(format!("face {f}: table offsets out of order")));
            }
            if a == WALL || b == WALL || hi == lo {
                continue;
            }
            if a == b {
                return Err(bad(format!("face {f} joins cell {a} to itself")));
            }
            for k in lo..hi {
                let ok = input.face_a[k] >= 0.0
                    && input.face_r[k] >= 0.0
                    && input.face_n[k] >= 0.0
                    && (k == lo
                        || (input.face_z[k - 1] < input.face_z[k]
                            && input.face_a[k - 1] <= input.face_a[k]));
                if !ok {
                    return Err(bad(format!("face {f}: the area table does not rise")));
                }
            }
            let width = input.face_width[f];
            if !(width > 0.0 && width.is_finite()) || !input.face_crest[f].is_finite() {
                return Err(bad(format!(
                    "face {f}: width {width} or crest {}",
                    input.face_crest[f]
                )));
            }
            let (p, q) = (input.face_p0[f], input.face_p1[f]);
            let (tx, ty) = (q[0] - p[0], q[1] - p[1]);
            let chord = (tx * tx + ty * ty).sqrt();
            if !(chord > 0.0 && chord.is_finite()) {
                return Err(bad(format!("face {f} has no length")));
            }
            let (mut nx, mut ny) = (ty / chord, -tx / chord);
            let (ia, ib) = (a as usize, b as usize);
            let mut dist = (cx[ib] - cx[ia]) * nx + (cy[ib] - cy[ia]) * ny;
            if dist < 0.0 {
                nx = -nx;
                ny = -ny;
                dist = -dist;
            }
            if !(dist > 0.0) {
                return Err(bad(format!(
                    "face {f}: the two cell centres are not apart along its normal"
                )));
            }
            let (mx, my) = (0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1]));
            let (dax, day) = (mx - cx[ia], my - cy[ia]);
            let (dbx, dby) = (mx - cx[ib], my - cy[ib]);
            mesh.ca.push(a);
            mesh.cb.push(b);
            mesh.nx.push(nx);
            mesh.ny.push(ny);
            mesh.width.push(width);
            mesh.inv_dist.push(1.0 / dist);
            mesh.crest.push(input.face_crest[f]);
            mesh.rax.push(chord * dax / area[ia]);
            mesh.ray.push(chord * day / area[ia]);
            mesh.rbx.push(-chord * dbx / area[ib]);
            mesh.rby.push(-chord * dby / area[ib]);
            mesh.beta_a
                .push(chord * (dax * nx + day * ny).abs() / area[ia]);
            mesh.beta_b
                .push(chord * (dbx * nx + dby * ny).abs() / area[ib]);
            mesh.ft_off.push(lo as u32);
            mesh.ft_cnt.push((hi - lo) as u32);
            mesh.face_of_input.push(f as u32);
        }
        let nf = mesh.ca.len();
        if nf >= (1usize << 31) {
            return Err(bad("too many faces".into()));
        }
        mesh.nf = nf;

        // K at every row of every table.
        let mut ft_k = vec![0.0f64; frows];
        for f in 0..nfi {
            let (lo, hi) = (input.face_ptr[f] as usize, input.face_ptr[f + 1] as usize);
            let k = table_k(&input.face_z[lo..hi], &input.face_a[lo..hi]);
            ft_k[lo..hi].copy_from_slice(&k);
        }

        mesh.link_faces();

        if let Some(tilt) = &input.tilt {
            if tilt.slope.len() != nc || tilt.side_bed.len() != nfi {
                return Err(bad("tilt arrays disagree in length".into()));
            }
            mesh.has_tilt = true;
            mesh.sbm = tilt
                .slope
                .iter()
                .map(|s| (s[0] * s[0] + s[1] * s[1]).sqrt())
                .collect();
            mesh.cf_cos = vec![0.0; mesh.cf_face.len()];
            for c in 0..nc {
                if !(mesh.sbm[c] > 0.0) {
                    continue;
                }
                for k in mesh.cf_ptr[c] as usize..mesh.cf_ptr[c + 1] as usize {
                    let f = (mesh.cf_face[k] >> 1) as usize;
                    let sign = if mesh.cf_face[k] & 1 == 0 { 1.0 } else { -1.0 };
                    mesh.cf_cos[k] = sign
                        * (mesh.nx[f] * tilt.slope[c][0] + mesh.ny[f] * tilt.slope[c][1])
                        / mesh.sbm[c];
                }
            }
            mesh.zsa = mesh
                .face_of_input
                .iter()
                .map(|&f| tilt.side_bed[f as usize][0])
                .collect();
            mesh.zsb = mesh
                .face_of_input
                .iter()
                .map(|&f| tilt.side_bed[f as usize][1])
                .collect();
        }

        mesh.ft_z = input.face_z;
        mesh.ft_a = input.face_a;
        mesh.ft_r = input.face_r;
        mesh.ft_n = input.face_n;
        mesh.ft_k = ft_k;
        mesh.ct_ptr = input.cell_ptr;
        mesh.ct_z = input.cell_z;
        mesh.ct_v = input.cell_v;
        mesh.surf = input.surf;
        mesh.bed = input.bed;
        mesh.cx = cx;
        mesh.cy = cy;
        mesh.area = area;
        mesh.imp_index = vec![-1; nc];
        Ok(mesh)
    }

    /// Marks the cells whose stage the caller gives each step (a boundary strip).
    pub fn set_imposed(&mut self, cells: &[u32]) -> Result<(), Mode2Error> {
        self.imp_index.iter_mut().for_each(|v| *v = -1);
        self.imposed.clear();
        for &c in cells {
            let slot = self
                .imp_index
                .get_mut(c as usize)
                .ok_or_else(|| bad(format!("imposed cell {c} is not in the mesh")))?;
            if *slot < 0 {
                *slot = self.imposed.len() as i32;
                self.imposed.push(c);
            }
        }
        self.bfaces = (0..self.nf as u32)
            .filter(|&f| {
                let (a, b) = (self.ca[f as usize] as usize, self.cb[f as usize] as usize);
                (self.imp_index[a] >= 0) != (self.imp_index[b] >= 0)
            })
            .collect();
        Ok(())
    }

    /// Adds `cells` after the last cell and `faces` after the last face, each from an added cell
    /// (its place in `cells`) into the mesh: flow into the 2D area is positive. The distance along
    /// the normal runs from the face to the centroid of the inner cell, as HEC-RAS measures it on
    /// the edge of an area. `specials` says what drives each face.
    pub fn append(
        &mut self,
        cells: &[NewCell],
        faces: &[(usize, EdgeFace)],
        specials: Specials,
    ) -> Result<(), Mode2Error> {
        if specials.kind.len() != faces.len() || !self.specials.kind.is_empty() {
            return Err(bad(
                "boundary faces: the mesh has them already, or the kinds do not fit".into(),
            ));
        }
        // The tilt belongs to the engine without local steps, which runs no added face.
        self.has_tilt = false;
        self.sbm = Vec::new();
        self.cf_cos = Vec::new();
        self.zsa = Vec::new();
        self.zsb = Vec::new();
        let first = self.nc;
        for c in cells {
            let rises = c.z.windows(2).all(|w| w[0] < w[1]) && c.v.windows(2).all(|w| w[0] <= w[1]);
            if c.z.is_empty()
                || c.z.len() != c.v.len()
                || c.v[0] != 0.0
                || !rises
                || !(c.surf > 0.0 && c.surf.is_finite() && c.bed.is_finite())
            {
                return Err(bad("an added cell has no rising volume table".into()));
            }
            self.ct_z.extend_from_slice(&c.z);
            self.ct_v.extend_from_slice(&c.v);
            self.ct_ptr.push(self.ct_z.len() as u32);
            self.surf.push(c.surf);
            self.bed.push(c.bed);
            self.cx.push(c.at[0]);
            self.cy.push(c.at[1]);
            self.area.push(c.surf);
            self.imp_index.push(-1);
        }
        self.nc += cells.len();
        for (outer, f) in faces {
            let b = f.inner as usize;
            if b >= first
                || *outer >= cells.len()
                || !f.table.is_sound()
                || !(f.width > 0.0 && f.width.is_finite())
            {
                return Err(bad(format!(
                    "edge face {}: cell {b}, or its width or table",
                    f.input
                )));
            }
            let (tx, ty) = (f.p1[0] - f.p0[0], f.p1[1] - f.p0[1]);
            let chord = (tx * tx + ty * ty).sqrt();
            let (mut nx, mut ny) = (ty / chord, -tx / chord);
            let (mx, my) = (0.5 * (f.p0[0] + f.p1[0]), 0.5 * (f.p0[1] + f.p1[1]));
            let (dbx, dby) = (mx - self.cx[b], my - self.cy[b]);
            let mut dist = -(dbx * nx + dby * ny);
            if dist < 0.0 {
                nx = -nx;
                ny = -ny;
                dist = -dist;
            }
            if !(dist > 0.0 && dist.is_finite()) {
                return Err(bad(format!(
                    "edge face {} touches the centre of its cell",
                    f.input
                )));
            }
            let ghost = cells[*outer].ghost;
            self.ca.push((first + outer) as u32);
            self.cb.push(f.inner);
            self.nx.push(nx);
            self.ny.push(ny);
            self.width.push(f.width);
            self.inv_dist.push(1.0 / dist);
            self.crest.push(f.table.crest);
            self.rax.push(if ghost { nx } else { 0.0 });
            self.ray.push(if ghost { ny } else { 0.0 });
            self.rbx.push(-chord * dbx / self.area[b]);
            self.rby.push(-chord * dby / self.area[b]);
            self.beta_a.push(0.0);
            self.beta_b
                .push(chord * (dbx * nx + dby * ny).abs() / self.area[b]);
            self.ft_off.push(self.ft_z.len() as u32);
            self.ft_cnt.push(f.table.rows() as u32);
            self.ft_z.extend_from_slice(&f.table.z);
            self.ft_a.extend_from_slice(&f.table.a);
            self.ft_r.extend_from_slice(&f.table.r);
            self.ft_n.extend_from_slice(&f.table.n);
            self.ft_k.extend_from_slice(&f.table.k);
            self.face_of_input.push(f.input);
        }
        self.nf += faces.len();
        self.specials = specials;
        self.link_faces();
        Ok(())
    }

    /// The table and crest of a face.
    pub fn face_table(&self, f: usize) -> FaceTable {
        let (lo, n) = (self.ft_off[f] as usize, self.ft_cnt[f] as usize);
        let part = lo..lo + n;
        FaceTable {
            crest: self.crest[f],
            z: self.ft_z[part.clone()].to_vec(),
            a: self.ft_a[part.clone()].to_vec(),
            r: self.ft_r[part.clone()].to_vec(),
            n: self.ft_n[part.clone()].to_vec(),
            k: self.ft_k[part].to_vec(),
        }
    }

    /// Moves the table of a face to the end of the rows with room for `rows` of them, so that
    /// [`Mesh::replace_table`] can change it on a running engine.
    pub fn reserve_table(&mut self, f: usize, rows: usize) {
        let (lo, n) = (self.ft_off[f] as usize, self.ft_cnt[f] as usize);
        self.ft_off[f] = self.ft_z.len() as u32;
        for k in 0..rows.max(n) {
            let at = lo + k.min(n - 1);
            self.ft_z.push(self.ft_z[at]);
            self.ft_a.push(self.ft_a[at]);
            self.ft_r.push(self.ft_r[at]);
            self.ft_n.push(self.ft_n[at]);
            self.ft_k.push(self.ft_k[at]);
        }
    }

    /// Gives a face a new table and crest, over the rows [`Mesh::reserve_table`] set aside.
    pub fn replace_table(&mut self, f: usize, t: &FaceTable) {
        let lo = self.ft_off[f] as usize;
        let part = lo..lo + t.rows();
        self.ft_z[part.clone()].copy_from_slice(&t.z);
        self.ft_a[part.clone()].copy_from_slice(&t.a);
        self.ft_r[part.clone()].copy_from_slice(&t.r);
        self.ft_n[part.clone()].copy_from_slice(&t.n);
        self.ft_k[part].copy_from_slice(&t.k);
        self.ft_cnt[f] = t.rows() as u32;
        self.crest[f] = t.crest;
    }

    /// Faces of each cell, in face order.
    fn link_faces(&mut self) {
        let mut ptr = vec![0u32; self.nc + 1];
        for f in 0..self.nf {
            ptr[self.ca[f] as usize + 1] += 1;
            ptr[self.cb[f] as usize + 1] += 1;
        }
        for c in 0..self.nc {
            ptr[c + 1] += ptr[c];
        }
        let mut list = vec![0u32; ptr[self.nc] as usize];
        let mut fill = ptr.clone();
        for f in 0..self.nf {
            for (c, side) in [(self.ca[f] as usize, 0), (self.cb[f] as usize, 1)] {
                list[fill[c] as usize] = ((f as u32) << 1) | side;
                fill[c] += 1;
            }
        }
        self.cf_ptr = ptr;
        self.cf_face = list;
    }

    /// The first face whose flow a law gives (`nf` when there is none).
    #[inline(always)]
    pub fn first_special(&self) -> usize {
        self.nf - self.specials.kind.len()
    }

    /// The faces of a cell as `(face, is_b)`.
    #[inline(always)]
    pub fn cell_faces(&self, c: usize) -> &[u32] {
        &self.cf_face[self.cf_ptr[c] as usize..self.cf_ptr[c + 1] as usize]
    }

    #[inline(always)]
    pub fn cell_table(&self, c: usize) -> (&[f32], &[f32]) {
        let (lo, hi) = (self.ct_ptr[c] as usize, self.ct_ptr[c + 1] as usize);
        (&self.ct_z[lo..hi], &self.ct_v[lo..hi])
    }

    /// How far the cell tables are from convex: the number of cells whose storage slope (the wet
    /// area) falls anywhere going up by more than one part in a thousand, and the smallest ratio
    /// of a slope to the largest slope below it (1 when no table falls). The top of a table
    /// continues with the cell's surface area. Newton on an island converges monotonically where
    /// the tables are convex; the island solver keeps a safeguard for the cells where they are
    /// not.
    pub fn storage_slope_falls(&self) -> (usize, f64) {
        let (mut cells, mut worst) = (0usize, 1.0f64);
        for c in 0..self.nc {
            let (z, v) = self.cell_table(c);
            let mut top = 0.0f64;
            let mut least = 1.0f64;
            for k in 0..z.len() {
                let slope = if k + 1 == z.len() {
                    self.surf[c]
                } else {
                    (v[k + 1] as f64 - v[k] as f64) / (z[k + 1] as f64 - z[k] as f64)
                };
                if slope < top {
                    least = least.min(slope / top);
                } else {
                    top = slope;
                }
            }
            if least < 0.999 {
                cells += 1;
            }
            worst = worst.min(least);
        }
        (cells, worst)
    }

    /// Bytes of the arrays an engine holds for this mesh (what the CUDA engine uploads).
    pub fn bytes(&self) -> usize {
        let f8 = self.nf * 8 * (13 + if self.has_tilt { 2 } else { 0 });
        let fi = self.nf * 4 * 4;
        let rows = self.ft_z.len() * (4 * 4 + 8);
        let c8 = self.nc * 8 * (2 + usize::from(self.has_tilt));
        let ci = (self.nc + 1) * 4 * 2 + self.nc * 4;
        let csr = self.cf_face.len() * (4 + if self.has_tilt { 8 } else { 0 });
        let crow = self.ct_z.len() * 8;
        f8 + fi + rows + c8 + ci + csr + crow
    }
}
