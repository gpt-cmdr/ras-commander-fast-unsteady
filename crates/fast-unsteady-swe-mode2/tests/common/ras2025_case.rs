//! A made-up 5 x 3 mesh of leaning cells as a prepared HEC-RAS 2025 file. The bed falls along x
//! and dips in the middle row; the right-hand cells start dry; water enters on the left.

use std::path::{Path, PathBuf};

use fast_unsteady_h5::build::{attr_f32, attr_i32, attr_i32_array, compound_type, contiguous};
use fast_unsteady_h5::{Attr, Dataset, File, H5Type};

pub const NX: usize = 5;
pub const NY: usize = 3;
pub const NC: usize = NX * NY;
pub const NF: usize = (NX + 1) * NY + NX * (NY + 1);
const AREA: &str = "Geometry/2D Flow Areas";
const TICKS: i64 = 10_000_000;
/// The first time of the plan, in ticks of the calendar.
const START: i64 = 630_822_816_000_000_000;
const PLAN: &str = "Plan Data";
const MOST_WET: &str = "Maximum Wet Ratio for Minimum Advective Time Step";
const I32: H5Type = H5Type::Int {
    size: 4,
    signed: true,
};
const I64: H5Type = H5Type::Int {
    size: 8,
    signed: true,
};
const U8: H5Type = H5Type::Int {
    size: 1,
    signed: false,
};
const F32: H5Type = H5Type::Float { size: 4 };
const F64: H5Type = H5Type::Float { size: 8 };

/// The points of the inflow's line.
pub const INFLOW_LINE: [f64; 4] = [-5.0, 90.0, -5.0, 150.0];

/// A culvert barrel.
#[derive(Debug, Clone)]
pub struct Pipe {
    pub name: &'static str,
    pub shape: &'static str,
    /// Rise, span, Manning n, bottom Manning n, the depth that reaches to, and the depth blocked.
    pub size: [f64; 6],
    pub opening: &'static str,
    pub loss: [f64; 2],
    /// The points of its line.
    pub points: Vec<[f64; 2]>,
    pub invert: [f64; 2],
}

impl Pipe {
    /// A barrel between the centres of two cells.
    pub fn new(name: &'static str, shape: &'static str, rise: f64, cells: [usize; 2]) -> Self {
        Self {
            name,
            shape,
            size: [rise, 1.5 * rise, 0.013, f64::NAN, 0.0, 0.0],
            opening: "8:1",
            loss: [0.5, 1.0],
            points: cells.map(centre).to_vec(),
            invert: cells.map(|c| bed(c) + 0.1),
        }
    }
}

/// Three barrels over the mesh: two that share a cell, and one whose line runs up the valley.
pub fn pipes() -> Vec<Pipe> {
    let mut round = Pipe::new("round", "Circle", 2.0, [6, 13]);
    (round.opening, round.loss) = ("2:1", [0.2, 0.7]);
    let mut lined = Pipe::new("lined", "Box", 1.0, [3, 0]);
    (lined.size[3], lined.size[4], lined.size[5]) = (0.03, 0.5, 0.25);
    vec![Pipe::new("box", "Box", 1.5, [6, 8]), round, lined]
}

/// The cases with [`pipes`] that HEC-RAS 2025 has solved.
pub fn piped_cases() -> Vec<(&'static str, Case)> {
    let fast = |levels| Case::new(true, true, levels, 0.0);
    let thin = [0.6, 0.3, 0.05];
    let warm = i64_attr("Warmup Time", 40_000_000);
    let mut flood = fast(3).moving([3.0, 1.0, 0.2], 5.0, [6000.0, 9000.0]);
    flood.n = 0.03;
    // Level water over wide barrels, whose flows swing about zero.
    let mut level = fast(3).piped();
    (level.depth, level.flow) = (None, [400.0, 100.0]);
    for pipe in &mut level.pipes {
        for size in [0, 1, 4, 5] {
            pipe.size[size] *= 4.0;
        }
    }
    [
        ("fb", Case::new(false, false, 1, 1.0)),
        ("fbf", Case::new(true, true, 1, 1.0)),
        ("lts", fast(3)),
        (
            "plain-levels",
            Case::new(false, true, 3, 0.0).moving([2.0, 0.8, 0.1], 5.0, [300.0, 600.0]),
        ),
        ("moving", fast(3).moving([3.0; 3], 5.0, [1500.0, 500.0])),
        ("warm", fast(3).with("Boundary Conditions", warm)),
        (
            "finer",
            fast(3).moving(thin, 25.0, [20.0, 40.0]).least_step(),
        ),
        (
            "again",
            fast(3).moving(thin, 25.0, [300.0, 2000.0]).least_step(),
        ),
        ("flood", flood),
        (
            "flood4",
            fast(4).moving([2.0, 2.0, 0.5], 8.0, [9000.0, 12000.0]),
        ),
    ]
    .map(|(name, case)| (name, case.piped()))
    .into_iter()
    .chain([("level", level)])
    .collect()
}

#[derive(Debug, Clone)]
pub struct Case {
    pub symmetric: bool,
    pub advection: bool,
    pub levels: u32,
    pub implicit: f64,
    /// Flow in at 0 s and at 60 s, cfs.
    pub flow: [f64; 2],
    /// Depth of the three wet columns; the rest is dry. `None` is still water over every bed.
    pub depth: Option<[f64; 3]>,
    /// Velocity along x of the inner faces of the wet columns, ft/s.
    pub velocity: f64,
    /// Manning n of every face.
    pub n: f64,
    /// Whether a normal-depth line drains the right-hand cell of the middle row.
    pub outlet: bool,
    /// The points of the outlet's line.
    pub outlet_line: [f64; 4],
    /// The points of a stage line, and its stage at 0 s and at 60 s, ft.
    pub stage: Option<([f64; 4], [f64; 2])>,
    pub pipes: Vec<Pipe>,
    /// Attributes that replace or join the file's own, by group.
    pub attrs: Vec<(&'static str, Attr)>,
    /// A group to add, by path.
    pub group: Option<&'static str>,
    pub rain: Option<Rain>,
}

/// The group of the rain, and the dataset of a raster in it.
pub const RAIN: &str = "Boundary Conditions/Meteorology/Precipitation";
pub const RASTER: &str = "Imported Raster";

#[derive(Debug, Clone)]
pub enum Rain {
    /// The same rate everywhere, in/hr, times a ratio.
    Constant(f32, f32),
    Gridded(Raster),
}

/// A raster of rates in in/hr. Its upper left corner is at (`left`, 250) and its cells are 90 ft.
#[derive(Debug, Clone)]
pub struct Raster {
    pub left: f64,
    pub rows: usize,
    pub cols: usize,
    /// When each table of values starts, in seconds after the start of the plan.
    pub times: Vec<f64>,
    /// `rows * cols` values for each time, by rows from the top.
    pub values: Vec<f32>,
}

impl Raster {
    /// Rates that tell row, column and time apart, up to about `most`, with a gap in each table.
    pub fn over_the_mesh(times: &[f64], most: f32) -> Self {
        let (rows, cols) = (3, 7);
        let value = |k: usize| match k % 5 {
            3 => 0.0,
            _ => most * ((k * 7) % 11) as f32 / 10.0,
        };
        Self {
            left: -10.0,
            rows,
            cols,
            times: times.to_vec(),
            values: (0..times.len() * rows * cols).map(value).collect(),
        }
    }
}

impl Case {
    pub fn new(symmetric: bool, advection: bool, levels: u32, implicit: f64) -> Self {
        Self {
            symmetric,
            advection,
            levels,
            implicit,
            flow: [120.0, 300.0],
            depth: Some([3.0, 3.0, 0.8]),
            velocity: 0.0,
            n: 0.04,
            outlet: false,
            outlet_line: [523.0, 90.0, 535.0, 150.0],
            stage: None,
            pipes: Vec::new(),
            attrs: Vec::new(),
            group: None,
            rain: None,
        }
    }

    /// A stage line along the whole right-hand side.
    pub fn stage(mut self, stage: [f64; 2]) -> Self {
        self.stage = Some(([505.0, 5.0, 551.0, 235.0], stage));
        self
    }

    pub fn rained_on(mut self, rain: Rain) -> Self {
        self.rain = Some(rain);
        self
    }

    /// Water moving at `velocity`, with base steps of 8 s.
    pub fn moving(mut self, depth: [f64; 3], velocity: f64, flow: [f64; 2]) -> Self {
        (self.depth, self.velocity, self.flow) = (Some(depth), velocity, flow);
        self.with(PLAN, i64_attr("Base Compute Timestep", 8 * TICKS))
    }

    /// The plan's least outflow step of 8 s, for cells at any wet ratio.
    pub fn least_step(self) -> Self {
        self.with(PLAN, attr_i32("Use Min Advective Time Step", 1))
            .with(PLAN, f64_attr("Minimum Advective Time Step", 8.0))
            .with(PLAN, f64_attr(MOST_WET, 150.0))
    }

    /// One step for the whole area.
    pub fn global(self) -> Self {
        self.with(PLAN, Attr::text("LTS Levels", "GlobalStepping"))
    }

    /// Turbulent mixing: the base viscosity (ft2/s), then the longitudinal, transverse and
    /// Smagorinsky coefficients.
    pub fn mixed(self, coefficients: [f64; 4]) -> Self {
        let names = [
            "Base Eddy Viscosity",
            "Longitudinal Mixing Coefficient",
            "Transverse Mixing Coefficient",
            "Smagorinsky Mixing Coefficient",
        ];
        let on = self
            .with(PLAN, attr_i32("Use Diffusion", 1))
            .with(PLAN, Attr::text("Turbulence Model", "Smagorinsky"));
        let all = names.iter().zip(coefficients);
        all.fold(on, |case, (name, v)| case.with(PLAN, f64_attr(name, v)))
    }

    /// The cases with turbulent mixing or one global step that HEC-RAS 2025 was run on.
    pub fn mixed_and_global() -> [(&'static str, Self); 6] {
        let deep = |symmetric, levels, implicit| {
            let mut case = Self::new(symmetric, true, levels, implicit);
            case.outlet = true;
            case.moving([3.0; 3], 5.0, [1500.0, 500.0])
        };
        let thin = |symmetric, advection, levels, implicit| {
            Self::new(symmetric, advection, levels, implicit).moving(
                [2.0, 0.8, 0.1],
                5.0,
                [300.0, 600.0],
            )
        };
        [
            (
                "mixed-global",
                deep(true, 1, 0.0).global().mixed([2.0, 0.3, 0.1, 0.05]),
            ),
            (
                "mixed-levels",
                thin(true, true, 3, 0.0).mixed([0.0, 0.3, 0.1, 0.3]),
            ),
            (
                "mixed-plain",
                deep(false, 3, 1.0).mixed([20.0, 0.0, 0.0, 0.3]),
            ),
            (
                "mixed-alone",
                thin(false, false, 1, 1.0)
                    .global()
                    .mixed([0.0, 0.0, 0.0, 0.3]),
            ),
            ("global", deep(true, 1, 0.0).global()),
            ("global-plain", deep(false, 1, 0.0).global()),
        ]
    }

    pub fn piped(mut self) -> Self {
        self.pipes = pipes();
        self
    }

    pub fn with(mut self, group: &'static str, attr: Attr) -> Self {
        self.attrs.push((group, attr));
        self
    }
}

/// Eight seconds at 54 in/hr deposits 0.01 ft, or 80 ft³ per cell. No boundary inflow.
pub fn dry_rain() -> Case {
    Case::new(false, true, 3, 1.0)
        .moving([0.0; 3], 0.0, [0.0; 2])
        .rained_on(Rain::Constant(54.0, 1.0))
        .with(
            "Boundary Conditions",
            i64_attr("End Time", START + 8 * TICKS),
        )
}

pub const DRY_RAIN_KEY: &str = "physics.ras2025_explicit.first_step_dry_rain";

/// Cases with rain, with the depths HEC-RAS 2025 0.1.0.5048-dev saved at 24 s for a file with the
/// same contents, and how often it refused a step.
pub fn rain_cases() -> Vec<(&'static str, Case, [f32; NC], u64)> {
    let fast = |levels| Case::new(true, true, levels, 0.0);
    let grid = |times: &[f64], most| Rain::Gridded(Raster::over_the_mesh(times, most));
    let dry = Case::new(true, true, 1, 1.0).moving([0.0; 3], 0.0, [4000.0, 6000.0]);
    let warm = fast(3).with("Boundary Conditions", i64_attr("Warmup Time", 4 * TICKS));
    let thin = |levels, implicit, flow| {
        Case::new(true, true, levels, implicit)
            .moving([0.3, 0.0, 0.0], 60.0, flow)
            .least_step()
    };
    vec![
        (
            "rain-constant",
            fast(3).rained_on(Rain::Constant(80.0, 0.5)),
            [
                1.7461472, 1.8362961, 1.613205, 1.061966, 0.3322525, 1.9997635, 2.126686, 1.948204,
                1.4080734, 0.5231552, 1.7428818, 1.8337402, 1.612114, 1.0634155, 0.33544922,
            ],
            0,
        ),
        // The tables start between the steps, and the first one after the start of the plan.
        (
            "rain-gridded",
            Case::new(true, true, 1, 1.0).rained_on(grid(&[3.0, 9.5, 17.0], 200.0)),
            [
                1.7915878, 1.8480606, 1.6592789, 1.0702896, 0.31666565, 2.0344467, 2.1610641,
                2.0185165, 1.4222946, 0.43961334, 1.7666931, 1.8305893, 1.6640778, 1.0755844,
                0.33226013,
            ],
            0,
        ),
        (
            "rain-plain",
            Case::new(false, true, 3, 0.0)
                .moving([2.0, 0.8, 0.1], 5.0, [300.0, 600.0])
                .rained_on(grid(&[-5.0, 12.0], 300.0)),
            [
                0.8239136, 1.0371933, 0.8306732, 0.45124817, 0.06578064, 1.3628082, 1.2518234,
                1.2934647, 0.478302, 0.07279205, 0.77986145, 0.96268463, 0.79676056, 0.46390533,
                0.0987854,
            ],
            0,
        ),
        (
            "rain-after-warm-up",
            warm.rained_on(Rain::Constant(60.0, 1.0)),
            [
                0.03288269,
                0.03303528,
                0.03263092,
                0.03252411,
                0.033172607,
                0.4543152,
                0.1088562,
                0.038398743,
                0.03504944,
                0.036323547,
                0.03250122,
                0.032989502,
                0.032600403,
                0.03251648,
                0.033203125,
            ],
            0,
        ),
        (
            "rain-dry",
            dry.rained_on(Rain::Constant(3000.0, 1.0)),
            [
                2.8163528, 3.1172714, 2.4473724, 1.8065186, 1.7292633, 3.6549149, 3.1631088,
                2.8676224, 2.6214294, 2.5312195, 2.3556137, 2.676735, 2.1717758, 1.7119522,
                1.7149582,
            ],
            3,
        ),
        (
            "rain-retaken",
            thin(3, 1.0, [20.0, 40.0]).rained_on(Rain::Constant(500.0, 1.0)),
            [
                0.33548737, 0.36694336, 0.30769348, 0.19512177, 0.18460083, 0.47496033, 0.5112457,
                0.37117767, 0.22693634, 0.21644592, 0.33185577, 0.3676529, 0.30814362, 0.19547272,
                0.18480682,
            ],
            0,
        ),
        (
            "rain-refused",
            thin(2, 0.0, [300.0, 2000.0]).rained_on(Rain::Constant(10.0, 1.0)),
            [
                0.21128845,
                0.059173584,
                0.119766235,
                0.027404785,
                0.0052261353,
                1.2210999,
                0.5340042,
                0.15065765,
                0.018417358,
                0.0050735474,
                0.16898346,
                0.05493164,
                0.118644714,
                0.028709412,
                0.005332947,
            ],
            1,
        ),
    ]
}

fn scalar(name: &str, dtype: H5Type, bytes: [u8; 8]) -> Attr {
    let mut attr = Attr::numbers(name, dtype, 1, bytes.to_vec());
    attr.shape = None;
    attr
}

pub fn f64_attr(name: &str, v: f64) -> Attr {
    scalar(name, F64, v.to_le_bytes())
}

pub fn i64_attr(name: &str, v: i64) -> Attr {
    scalar(name, I64, v.to_le_bytes())
}

pub fn bed(c: usize) -> f64 {
    let (i, j) = (c % NX, c / NX);
    100.0 - 0.4 * i as f64 + 0.3 * (j as f64 - 1.0).abs()
}

fn doubles(path: &str, shape: &[u64], v: &[f64]) -> Dataset {
    let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    contiguous(path, F64, shape, bytes)
}

fn singles(path: &str, shape: &[u64], v: &[f64]) -> Dataset {
    let bytes = v.iter().flat_map(|x| (*x as f32).to_le_bytes()).collect();
    contiguous(path, F32, shape, bytes)
}

fn words(row: &mut Vec<u8>, text: &str, width: usize) {
    let mut b = text.as_bytes().to_vec();
    b.resize(width, 0);
    row.extend(b);
}

/// A table of named rows. A field is text of a width, or numbers.
fn rows(
    path: &str,
    count: usize,
    fields: &[(&str, u32)],
    value: impl Fn(usize, &str) -> Value,
) -> Dataset {
    let kinds: Vec<(&str, H5Type)> = fields
        .iter()
        .map(|&(name, width)| match width {
            0 => (name, F64),
            len => (name, H5Type::Str { len }),
        })
        .collect();
    let mut row = Vec::new();
    for i in 0..count {
        for &(name, width) in fields {
            match value(i, name) {
                Value::Text(t) => words(&mut row, &t, width as usize),
                Value::Number(x) => row.extend(x.to_le_bytes()),
            }
        }
    }
    contiguous(path, compound_type(&kinds), &[count as u64], row)
}

enum Value {
    Text(String),
    Number(f64),
}

/// The culvert groups of a file.
pub fn culverts(pipes: &[Pipe]) -> Vec<Dataset> {
    use Value::{Number, Text};
    let group = "Geometry/Culverts";
    let sizes = [
        "Rise",
        "Span",
        "Mann",
        "Mann Bot",
        "Mann Switch Depth",
        "Depth Blocked",
    ];
    let mut fields = vec![("Name", 24), ("Shape", 12)];
    fields.extend(sizes.map(|name| (name, 0)));
    let types = rows(
        &format!("{group}/Barrel Types/Attributes"),
        pipes.len(),
        &fields,
        |i, field| match field {
            "Name" => Text(format!("kind {}", pipes[i].name)),
            "Shape" => Text(pipes[i].shape.into()),
            _ => Number(pipes[i].size[sizes.iter().position(|s| *s == field).unwrap()]),
        },
    );
    let openings = rows(
        &format!("{group}/Opening Types/Attributes"),
        pipes.len(),
        &[("Name", 24), ("Opening", 16), ("K In", 0), ("K Out", 0)],
        |i, field| match field {
            "Name" => Text(format!("mouth {}", pipes[i].name)),
            "Opening" => Text(pipes[i].opening.into()),
            "K In" => Number(pipes[i].loss[0]),
            _ => Number(pipes[i].loss[1]),
        },
    );
    let barrels = rows(
        &format!("{group}/Barrels/Attributes"),
        pipes.len(),
        &[
            ("Name", 24),
            ("Barrel Properties", 24),
            ("Upstream Invert", 0),
            ("Upstream Opening", 24),
            ("Downstream Invert", 0),
            ("Downstream Opening", 24),
        ],
        |i, field| match field {
            "Name" => Text(pipes[i].name.into()),
            "Barrel Properties" => Text(format!("kind {}", pipes[i].name)),
            "Upstream Invert" => Number(pipes[i].invert[0]),
            "Downstream Invert" => Number(pipes[i].invert[1]),
            _ => Text(format!("mouth {}", pipes[i].name)),
        },
    );
    let points: Vec<f64> = pipes
        .iter()
        .flat_map(|p| p.points.iter().flatten().copied())
        .collect();
    let counts: Vec<i32> = pipes.iter().map(|p| p.points.len() as i32).collect();
    let starts: Vec<i32> = (0..counts.len())
        .map(|i| counts[..i].iter().sum())
        .collect();
    let mut lines = doubles(
        &format!("{group}/Barrels/Polyline"),
        &[points.len() as u64 / 2, 2],
        &points,
    );
    lines.attrs = vec![
        attr_i32_array("Start", &starts),
        attr_i32_array("Count", &counts),
    ];
    vec![types, openings, barrels, lines]
}

fn centre(c: usize) -> [f64; 2] {
    let y = 80.0 * (c / NX) as f64 + 40.0;
    [100.0 * (c % NX) as f64 + 50.0 + 0.2 * y, y]
}

/// A raster as HEC-RAS 2025 keeps it: for each time, square tiles of 256 by 256 values.
fn raster_dataset(raster: &Raster) -> Dataset {
    const TILE: usize = 256;
    let (rows, cols) = (raster.rows, raster.cols);
    assert!(rows <= TILE && cols <= TILE);
    assert_eq!(raster.values.len(), raster.times.len() * rows * cols);
    let mut tiles = vec![0.0; raster.times.len() * TILE * TILE];
    for (i, v) in raster.values.iter().enumerate() {
        let (time, at) = (i / (rows * cols), i % (rows * cols));
        tiles[time * TILE * TILE + at / cols * TILE + at % cols] = f64::from(*v);
    }
    let shape = [raster.times.len() as u64, (TILE * TILE) as u64];
    let mut d = singles(&format!("{RAIN}/{RASTER}"), &shape, &tiles);
    let times = raster.times.iter();
    let times = times.map(|t| START + (t * TICKS as f64) as i64);
    d.attrs = vec![
        f64_attr("Raster Left", raster.left),
        f64_attr("Raster Top", 250.0),
        f64_attr("Raster Cellsize", 90.0),
        attr_i32("Raster Rows", rows as i32),
        attr_i32("Raster Cols", cols as i32),
        Attr::text("Storage Configuration", "Tiled"),
        Attr::numbers(
            "Times",
            I64,
            raster.times.len(),
            times.flat_map(i64::to_le_bytes).collect(),
        ),
    ];
    d
}

/// Writes the case to a new file.
pub fn write(path: &Path, case: &Case) {
    fast_unsteady_h5::write_new(&prepared(case), path).unwrap();
}

pub fn prepared(case: &Case) -> File {
    let node = |i: usize, j: usize| (j * (NX + 1) + i) as i32;
    let cell = |i: usize, j: usize| (j * NX + i) as i32;
    let mut nodes = Vec::new();
    for j in 0..=NY {
        for i in 0..=NX {
            nodes.push([100.0 * i as f64 + 0.2 * 80.0 * j as f64, 80.0 * j as f64]);
        }
    }
    let mut faces: Vec<[i32; 4]> = Vec::new();
    for j in 0..NY {
        for i in 0..=NX {
            let (a, b) = (node(i, j), node(i, j + 1));
            faces.push(match i {
                0 => [cell(0, j), -1, b, a],
                NX => [cell(NX - 1, j), -1, a, b],
                _ => [cell(i - 1, j), cell(i, j), a, b],
            });
        }
    }
    for j in 0..=NY {
        for i in 0..NX {
            let (a, b) = (node(i, j), node(i + 1, j));
            faces.push(match j {
                0 => [cell(i, 0), -1, a, b],
                NY => [cell(i, NY - 1), -1, b, a],
                _ => [cell(i, j - 1), cell(i, j), b, a],
            });
        }
    }
    assert_eq!(faces.len(), NF);
    let centres: Vec<f64> = (0..NC).flat_map(centre).collect();
    let cells: Vec<f64> = (0..NC)
        .flat_map(|c| [bed(c), 0.0, bed(c) + 30.0, 30.0 * 8000.0])
        .collect();
    let sections: Vec<f64> = faces
        .iter()
        .flat_map(|f| {
            let mut z = bed(f[0] as usize);
            if f[1] >= 0 {
                z = z.max(bed(f[1] as usize));
            }
            let [p, q] = [nodes[f[2] as usize], nodes[f[3] as usize]];
            let long = (q[0] - p[0]).hypot(q[1] - p[1]);
            [z, 0.0, long, case.n, z + 30.0, 30.0 * long, long, case.n]
        })
        .collect();
    let depth: Vec<f64> = (0..NC)
        .map(|c| match case.depth {
            Some(d) => d.get(c % NX).copied().unwrap_or(0.0),
            None => 103.0 - bed(c),
        })
        .collect();

    let velocity: Vec<f64> = (0..NF)
        .map(|f| {
            let along_x = f < (NX + 1) * NY && faces[f][1] >= 0;
            let wet = depth[faces[f][0] as usize] > 0.0;
            if along_x && wet { case.velocity } else { 0.0 }
        })
        .collect();

    let every_two = |n: usize| (0..n as i32).map(|k| 2 * k).collect::<Vec<_>>();
    let start_of = |path: &str, n: usize| {
        let start = attr_i32_array("Start", &every_two(n));
        (path.to_string(), vec![start])
    };
    let mesh = format!("{AREA}/Mesh");
    let lines = "Boundary Conditions/BC Lines";
    let with = |mut d: Dataset, attrs: Vec<Attr>| {
        d.attrs = attrs;
        d
    };
    let table = |name: &str, width: usize, rows: &[f64]| {
        let (path, start) = start_of(
            &format!("{mesh}/Property Tables/{name}"),
            rows.len() / width / 2,
        );
        with(
            singles(&path, &[(rows.len() / width) as u64, width as u64], rows),
            start,
        )
    };

    // Name, variable, points, and either a constant or the row of a series.
    let mut placed = vec![("in", "Flow", INFLOW_LINE, None)];
    if case.outlet {
        placed.push(("out", "Normal Depth", case.outlet_line, Some(0.004)));
    }
    if let Some((points, _)) = case.stage {
        placed.push(("sea", "Stage", points, None));
    }
    let count = placed.len();
    let mut row = Vec::new();
    for (k, (name, ..)) in placed.iter().enumerate() {
        words(&mut row, name, 25);
        row.push(1);
        row.extend([k as i32, 1].iter().flat_map(|x| x.to_le_bytes()));
    }
    let named = compound_type(&[
        ("Name", H5Type::Str { len: 25 }),
        ("Enabled", U8),
        ("Start", I32),
        ("Count", I32),
    ]);
    let shape = [count as u64];
    let line_rows = contiguous(&format!("{lines}/Attributes"), named, &shape, row);
    let mut row = Vec::new();
    let mut series_rows = 0i32;
    for (name, variable, _, constant) in &placed {
        words(&mut row, name, 14);
        words(&mut row, variable, 12);
        row.push(1);
        let mode = if constant.is_some() {
            "Constant"
        } else {
            "TimeSeries"
        };
        words(&mut row, mode, 10);
        row.extend(constant.unwrap_or(0.0f64).to_le_bytes());
        let of_series = if constant.is_some() { -1 } else { series_rows };
        row.extend(of_series.to_le_bytes());
        series_rows += i32::from(constant.is_none());
    }
    let payload = compound_type(&[
        ("Name", H5Type::Str { len: 14 }),
        ("Variable", H5Type::Str { len: 12 }),
        ("Enabled", U8),
        ("Mode", H5Type::Str { len: 10 }),
        ("Constant", F64),
        ("Row", I32),
    ]);
    let payloads = contiguous(&format!("{lines}/Payloads/Payloads"), payload, &shape, row);
    let series = compound_type(&[
        ("Start (Time)", I32),
        ("Start (Value)", I32),
        ("Count", I32),
    ]);
    // Every series has the same two times and two values of its own.
    let row = (0..series_rows)
        .flat_map(|k| [0, 2 * k, 2])
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let series = contiguous(
        &format!("{lines}/Payloads/Time Series Definitions"),
        series,
        &[series_rows as u64],
        row,
    );
    let ticks = [0, 60 * TICKS]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let ticks = contiguous(&format!("{lines}/Payloads/Times"), I64, &[2], ticks);

    let points: Vec<f64> = placed.iter().flat_map(|line| line.2).collect();
    let mut values = case.flow.to_vec();
    values.extend(case.stage.iter().flat_map(|(_, stage)| stage));

    let mut area = Vec::new();
    words(&mut area, "Mesh", 8);
    let area_type = compound_type(&[("Name", H5Type::Str { len: 8 })]);
    let flat: Vec<f64> = nodes.iter().flatten().copied().collect();
    let face_bytes = faces
        .iter()
        .flatten()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let initial = "Results/Initial Conditions/2D Flow Areas/Mesh";
    let no_points = vec![
        attr_i32_array("Start", &[0; NF]),
        attr_i32_array("Count", &[0; NF]),
    ];
    let mut datasets = vec![
        contiguous(&format!("{AREA}/Attributes"), area_type, &[1], area),
        doubles(
            &format!("{mesh}/Cell Coordinates"),
            &[NC as u64, 2],
            &centres,
        ),
        doubles(
            &format!("{mesh}/Node Coordinates"),
            &[nodes.len() as u64, 2],
            &flat,
        ),
        contiguous(
            &format!("{mesh}/Face Data"),
            I32,
            &[NF as u64, 4],
            face_bytes,
        ),
        with(
            doubles(&format!("{mesh}/Face Internal Points"), &[1, 2], &[0.0; 2]),
            no_points,
        ),
        table("Cell Tables", 2, &cells),
        table("Face Tables", 4, &sections),
        line_rows,
        with(
            doubles(
                &format!("{lines}/Polyline"),
                &[2 * count as u64, 2],
                &points,
            ),
            vec![
                attr_i32_array("Start", &every_two(count)),
                attr_i32_array("Count", &vec![2; count]),
            ],
        ),
        payloads,
        series,
        ticks,
        doubles(
            &format!("{lines}/Payloads/Values"),
            &[values.len() as u64],
            &values,
        ),
        singles(&format!("{initial}/Cell Depth"), &[NC as u64], &depth),
        singles(&format!("{initial}/Face Velocity"), &[NF as u64], &velocity),
    ];
    if !case.pipes.is_empty() {
        datasets.extend(culverts(&case.pipes));
    }

    let start = START;
    let on = |name: &str, v: bool| attr_i32(name, i32::from(v));
    let mut groups = vec![
        (
            "Geometry",
            vec![Attr::text("Software Version", "0.1.0.5048-dev")],
        ),
        ("Results", vec![Attr::text("Units", "USCustomary")]),
        (
            "Boundary Conditions",
            vec![
                i64_attr("Start Time", start),
                i64_attr("End Time", start + 24 * TICKS),
                i64_attr("Warmup Time", 0),
            ],
        ),
        (
            PLAN,
            vec![
                Attr::text("Equation Set", "Shallow Water Equations"),
                Attr::text("Time-stepping", "Explicit"),
                Attr::text("Time Window Mode", "BoundaryCondition"),
                Attr::text("Advection Scheme", "ExplicitUpwind"),
                Attr::text("LTS Levels", &format!("LtsLevels{}", case.levels)),
                on("Use Diffusion", false),
                on("Use Advection", case.advection),
                on("Use FBF", case.symmetric),
                f64_attr("Linear Friction Coefficient", 0.0),
                f64_attr("Latitude for Coriolis", 0.0),
                f64_attr("Advection Implicit Factor", case.implicit),
                f64_attr("Time Step Safety Factor", 0.9),
                on("Use Min Advective Time Step", false),
                f64_attr("Minimum Advective Time Step", 1.0),
                f64_attr(MOST_WET, 50.0),
                i64_attr("Base Compute Timestep", 4 * TICKS),
                i64_attr("Base Output Interval", 8 * TICKS),
            ],
        ),
    ];
    if let Some(extra) = case.group {
        groups.push((extra, vec![on("Enabled", true)]));
    }
    if let Some(rain) = &case.rain {
        let (rate, ratio, kind) = match rain {
            Rain::Constant(rate, ratio) => (*rate, *ratio, "Constant"),
            Rain::Gridded(_) => (0.0, 1.0, "Gridded"),
        };
        groups.push((
            RAIN,
            vec![
                scalar("Enabled", U8, 1i64.to_le_bytes()),
                attr_f32("Constant", rate),
                attr_f32("Ratio", ratio),
                Attr::text("Spatial Data Type", kind),
                Attr::text("Grid Data Location", "Local"),
                Attr::text("Interpolation Method", "Nearest"),
            ],
        ));
    }
    if let Some(Rain::Gridded(raster)) = &case.rain {
        datasets.push(raster_dataset(raster));
    }
    let mut root = vec![Attr::text("Project Units", "USC")];
    for (group, attr) in &case.attrs {
        let list = match groups.iter_mut().find(|(g, _)| g == group) {
            Some((_, list)) => list,
            None if group.is_empty() => &mut root,
            None => panic!("no group {group}"),
        };
        list.retain(|a| a.name != attr.name);
        list.push(attr.clone());
    }
    File {
        attrs: root,
        datasets,
        group_attrs: groups
            .into_iter()
            .map(|(g, attrs)| (g.to_string(), attrs))
            .collect(),
        ..File::default()
    }
}

/// A path for a new file in the system's temporary directory, removed when dropped.
pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new(name: &str) -> Self {
        let file = format!("ras2025-{}-{name}.h5", std::process::id());
        let path = std::env::temp_dir().join(file);
        let _ = std::fs::remove_file(&path);
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
