//! Local time stepping of Mode 2 `swe-sx` over a real mesh, graded against the global explicit
//! run of the same scheme.
//!
//! usage: m2_lts --hdf <result.hdf> --rows <first>,<last> --out <record.json>
//!        [--engine cpu|gpu] [--device <n>] [--threads <n>]
//!        [--stepping lts|global|global-wet] [--lmax <0..6>] [--halo 1|2] [--cfl <share>] [--film <feet>] [--rings <n>] [--front <share>]
//!        [--reuse <n>] [--guard <ratio>] [--jump <feet>] [--retries <n>] [--no-skip]
//!        [--drd <cells>] [--rain <x>,<y>,... | --even-rain <in/h>,...] [--stop <seconds>] [--timed]
//!        [--budget <wall seconds>] [--log <periods>] [--profile]
//!        [--save <dir>] [--ref <dir>] [--label <text>] [--event <rain interval s>,<intervals>]
//!        [--eddy plan|off|<longitudinal>,<transverse>,<smagorinsky>]
//!        [--driven [--sidecar <plan.b##>] [--also <result.hdf>] [--keep-every <rows>]
//!         [--breach-at <node>,<hours>]]
//!
//! Without `--driven` the cells along the boundary lines take the stages of the native result, and
//! storage areas and structures do nothing. With it the plan's own boundary lines, storage areas,
//! connections, gates and breaches drive the area, and the native result only grades the run; gates,
//! breaches and storage areas need the plan's `.b##` file. `--also` grades against a second result.
//! `--breach-at` begins a breach at a time and not at its trigger stage, to grade the one without the other.
//!
//! `--engine gpu` loads the library `FAST_UNSTEADY_GPU_MODE2_LTS_LIB` names; device -1 is its host
//! reference. `--save` keeps stages and volumes of every storm at every saved row; `--ref` compares with the
//! ones another run kept. `--event` takes the first saved state, holds the edges and rains the plan's
//! own gridded rain, for a plan the native solver has no usable result of. Nothing here is a regulatory result.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use fast_unsteady_swe_mode2::drd::DrdConfig;
use fast_unsteady_swe_mode2::lts::{Eddy, LtsConfig, Stepping};
use fast_unsteady_swe_mode2::lts_gpu::{LtsLibrary, LtsOnCuda};
use fast_unsteady_swe_mode2::lts_real::{
    LtsLaunch, LtsOnCpu, LtsOutcome, LtsSpec, Snapshot, driven_run, lts_real_run, stage_difference,
};
use fast_unsteady_swe_mode2::{Mode2Error, hecras, native_drive};
use serde_json::{Value, json};

struct Args {
    hdf: PathBuf,
    out: PathBuf,
    save: Option<PathBuf>,
    reference: Option<PathBuf>,
    label: String,
    spec: LtsSpec,
    cfg: LtsConfig,
    gpu: bool,
    device: i32,
    event: Option<(f64, usize)>,
    /// None: what the plan says.
    eddy: Option<Option<Eddy>>,
    driven: bool,
    sidecar: Option<PathBuf>,
    also: Option<PathBuf>,
}

fn parse() -> Result<Args, String> {
    let mut a = Args {
        hdf: PathBuf::new(),
        out: PathBuf::from("m2_lts.json"),
        save: None,
        reference: None,
        label: String::new(),
        spec: LtsSpec {
            row0: 0,
            row1: 1,
            stop_after_s: 0.0,
            rain: vec![1.0],
            extra: Vec::new(),
            budget_s: 0.0,
            log: 0,
            profile: false,
            timed: false,
            keep_every: 0,
            breach_at: Vec::new(),
        },
        cfg: LtsConfig::new(32.2),
        gpu: false,
        device: 0,
        event: None,
        eddy: None,
        driven: false,
        sidecar: None,
        also: None,
    };
    a.cfg.threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(8);
    let mut film = None;
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        let num = |v: String| v.parse::<f64>().map_err(|_| format!("{v:?} is no number"));
        match flag.as_str() {
            "--hdf" => a.hdf = value()?.into(),
            "--out" => a.out = value()?.into(),
            "--save" => a.save = Some(value()?.into()),
            "--ref" => a.reference = Some(value()?.into()),
            "--label" => a.label = value()?,
            "--rows" => {
                let v = value()?;
                let (x, y) = v.split_once(',').ok_or_else(|| format!("--rows {v:?}"))?;
                a.spec.row0 = x.parse().map_err(|_| format!("--rows {v:?}"))?;
                a.spec.row1 = y.parse().map_err(|_| format!("--rows {v:?}"))?;
            }
            "--stepping" => {
                a.cfg.stepping = match value()?.as_str() {
                    "lts" => Stepping::Local,
                    "global" => Stepping::Global,
                    "global-wet" => Stepping::GlobalWet,
                    v => return Err(format!("--stepping {v:?}")),
                }
            }
            "--lmax" => a.cfg.l_max = num(value()?)? as usize,
            "--halo" => a.cfg.halo = num(value()?)? as u8,
            "--cfl" => a.cfg.f_cfl = num(value()?)?,
            "--accept-unstable-levels" => a.cfg.accept_unstable_levels = true,
            "--film" => film = Some(num(value()?)?),
            "--rings" => a.cfg.rings = num(value()?)? as u8,
            "--front" => a.cfg.front = num(value()?)?,
            "--reuse" => a.cfg.reuse = num(value()?)? as u32,
            "--guard" => a.cfg.guard_ratio = num(value()?)?,
            "--jump" => a.cfg.guard_jump = num(value()?)?,
            "--retries" => a.cfg.retries_max = num(value()?)? as u32,
            "--no-skip" => a.cfg.skip_idle = false,
            "--drd" => {
                a.cfg.drd = Some(DrdConfig {
                    cells: num(value()?)? as usize,
                })
            }
            "--rain" => {
                a.spec.rain = value()?
                    .split(',')
                    .map(|v| num(v.into()))
                    .collect::<Result<_, _>>()?
            }
            "--even-rain" => {
                a.spec.extra = value()?
                    .split(',')
                    .map(|v| num(v.into()).map(|inches| inches / 12.0 / 3600.0))
                    .collect::<Result<_, _>>()?;
                a.spec.rain = vec![1.0; a.spec.extra.len()];
            }
            "--stop" => a.spec.stop_after_s = num(value()?)?,
            "--budget" => a.spec.budget_s = num(value()?)?,
            "--log" => a.spec.log = num(value()?)? as usize,
            "--profile" => a.spec.profile = true,
            "--engine" => {
                a.gpu = match value()?.as_str() {
                    "cpu" => false,
                    "gpu" => true,
                    v => return Err(format!("--engine {v:?}")),
                }
            }
            "--event" => {
                let v = value()?;
                let (every, n) = v.split_once(',').ok_or_else(|| format!("--event {v:?}"))?;
                a.event = Some((num(every.into())?, num(n.into())? as usize));
            }
            "--eddy" => {
                a.eddy = match value()?.as_str() {
                    "plan" => None,
                    "off" => Some(None),
                    v => {
                        let c: Vec<f64> = v
                            .split(',')
                            .map(|c| num(c.into()))
                            .collect::<Result<_, _>>()?;
                        let [longitudinal, transverse, smagorinsky] = c[..] else {
                            return Err(format!("--eddy {v:?}"));
                        };
                        let eddy = Eddy {
                            longitudinal,
                            transverse,
                            smagorinsky,
                        };
                        Some(eddy.some())
                    }
                }
            }
            "--driven" => a.driven = true,
            "--sidecar" => a.sidecar = Some(value()?.into()),
            "--also" => a.also = Some(value()?.into()),
            "--breach-at" => {
                let v = value()?;
                let (node, h) = v
                    .split_once(',')
                    .ok_or_else(|| format!("--breach-at {v:?}"))?;
                let at = 3600.0 * num(h.into())?;
                a.spec.breach_at.push((num(node.into())? as usize, at));
            }
            "--keep-every" => a.spec.keep_every = num(value()?)? as usize,
            "--device" => a.device = num(value()?)? as i32,
            "--timed" => a.spec.timed = true,
            "--threads" => a.cfg.threads = num(value()?)? as usize,
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    if a.hdf.as_os_str().is_empty() {
        return Err("--hdf <result.hdf> is required".into());
    }
    if (a.save.is_some() || a.reference.is_some()) && a.spec.keep_every == 0 {
        a.spec.keep_every = 1;
    }
    if let Some(f) = film {
        a.cfg.film = f;
    }
    Ok(a)
}

fn file(dir: &Path, storm: usize, row: usize) -> PathBuf {
    dir.join(format!("storm{storm}.row{row}.f64"))
}

fn keep(dir: &Path, out: &LtsOutcome) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    for (k, rows) in out.rows.iter().enumerate() {
        for (r, s) in rows.iter().enumerate() {
            let bytes: Vec<u8> = std::iter::once(&s.time_s)
                .chain(&s.eta)
                .chain(&s.vol)
                .flat_map(|v| v.to_le_bytes())
                .collect();
            std::fs::write(file(dir, k, r), bytes)?;
        }
    }
    Ok(())
}

fn kept(path: &Path, cells: usize) -> Option<Snapshot> {
    let v: Vec<f64> = std::fs::read(path)
        .ok()?
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect();
    (v.len() == 1 + 2 * cells).then(|| Snapshot {
        time_s: v[0],
        eta: v[1..=cells].to_vec(),
        vol: v[cells + 1..].to_vec(),
    })
}

fn march<L: LtsLaunch>(
    on: &L,
    a: &Args,
    loaded: &hecras::Loaded,
    rows: &hecras::NativeRows,
    cfg: LtsConfig,
) -> Result<LtsOutcome, Mode2Error> {
    if !a.driven {
        return lts_real_run(on, loaded, rows, &a.spec, cfg);
    }
    let native = native_drive::read(&a.hdf, a.sidecar.as_deref(), loaded, a.spec.row0)?;
    let also = a
        .also
        .as_ref()
        .map(|p| loaded.states(Some(p)))
        .transpose()?;
    driven_run(on, loaded, rows, &native, also.as_ref(), &a.spec, cfg)
}

/// A line for each graded row: all of a short run, a dozen of a long one.
fn print_native(record: &Value) {
    let all = record["windows"].as_array().map_or(&[][..], |w| &w[..]);
    let few = all.len().div_ceil(12);
    for (k, w) in all.iter().enumerate() {
        if (k + 1) % few != 0 && k + 1 != all.len() {
            continue;
        }
        let at = |v: &Value, k: &str| v[k].as_f64().unwrap_or(f64::NAN);
        for (key, name) in [
            ("storm0_minus_native", "native"),
            ("storm0_minus_also", "also"),
        ] {
            let d = &w[key];
            if d.is_object() {
                println!(
                    "   t {}: against {name} median {:.4} p95 {:.4} p99 {:.4} max {:.3} bias {:.4}",
                    w["time_s"],
                    at(d, "median"),
                    at(d, "p95"),
                    at(d, "p99"),
                    at(d, "max"),
                    at(d, "bias"),
                );
            }
        }
        for (key, what) in [
            ("lines", "inflow"),
            ("links", "flow"),
            ("mesh_links", "flow"),
            ("pools", "stage"),
        ] {
            for l in w[key].as_array().into_iter().flatten() {
                let (mine, native) = (at(l, what), at(l, "native"));
                println!("      {} {what} {mine:.3} native {native:.3}", l["name"]);
            }
        }
    }
    if record["crests"].is_object() {
        println!("   {}", record["crests"]);
    }
}

fn run(a: &Args) -> Result<Value, Mode2Error> {
    let loaded = hecras::load(&a.hdf)?;
    let rows = match a.event {
        Some((every, n)) => loaded.event_rows(every, n)?,
        None => loaded.rows(None)?,
    };
    let mut cfg = a.cfg.clone();
    cfg.gravity = loaded.mesh.gravity;
    cfg.eddy = match a.eddy {
        Some(e) => e,
        None => native_drive::plan_eddy(&a.hdf)?,
    };
    let out = if a.gpu {
        let on = LtsOnCuda {
            lib: LtsLibrary::load()?,
            device: a.device,
        };
        march(&on, a, &loaded, &rows, cfg)?
    } else {
        march(&LtsOnCpu, a, &loaded, &rows, cfg)?
    };
    let mut record = out.report.clone();
    let fail = |e: std::io::Error| Mode2Error::Input(format!("saved rows: {e}"));
    if let Some(dir) = &a.save {
        keep(dir, &out).map_err(fail)?;
    }
    if let Some(dir) = &a.reference {
        let mut graded = Vec::new();
        for (k, mine) in out.rows.iter().enumerate() {
            for (r, s) in mine.iter().enumerate() {
                let Some(base) = kept(&file(dir, k, r), loaded.mesh.nc) else {
                    continue;
                };
                let bits = s
                    .vol
                    .iter()
                    .zip(&base.vol)
                    .chain(s.eta.iter().zip(&base.eta))
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
                graded.push(json!({
                    "storm": k, "time_s": s.time_s, "same_time": s.time_s == base.time_s,
                    "different_values": bits,
                    "wet_0p01": stage_difference(&loaded.mesh, s, &base, 0.01),
                    "wet_0p1": stage_difference(&loaded.mesh, s, &base, 0.1),
                }));
            }
        }
        record["against_reference"] = json!(graded);
    }
    Ok(record)
}

fn main() -> ExitCode {
    let a = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("m2_lts: {e}");
            return ExitCode::from(2);
        }
    };
    let (mut record, code) = match run(&a) {
        Ok(r) => (r, 0),
        Err(e) => {
            eprintln!("m2_lts: {e}");
            (json!({"error": e.to_string()}), e.exit_code())
        }
    };
    record["label"] = json!(a.label);
    if code == 0 {
        let e = &record["each"][0];
        println!(
            "{} {} L{}: {:.1} s simulated, wall {:.2} s, base steps {} (mean {:.4} s), work {:.4}, rollbacks {}, let through {}, mass {:.2e}",
            a.label,
            record["stepping"],
            record["l_max"],
            record["simulated_s"].as_f64().unwrap_or(0.0),
            record["wall_s"].as_f64().unwrap_or(0.0),
            e["base_steps"],
            e["base_step_mean_s"].as_f64().unwrap_or(0.0),
            e["work"].as_f64().unwrap_or(0.0),
            e["rollbacks"],
            e["let_through"],
            e["mass_closure"].as_f64().unwrap_or(0.0),
        );
        if a.driven {
            print_native(&record);
        }
        for g in record["against_reference"].as_array().into_iter().flatten() {
            let d = &g["wet_0p01"];
            println!(
                "   storm {} t {}: different {}, |dWSE| median {:.2e} p95 {:.2e} p99 {:.2e} max {:.3}",
                g["storm"],
                g["time_s"],
                g["different_values"],
                d["median"].as_f64().unwrap_or(0.0),
                d["p95"].as_f64().unwrap_or(0.0),
                d["p99"].as_f64().unwrap_or(0.0),
                d["max"].as_f64().unwrap_or(0.0)
            );
        }
    }
    let text = serde_json::to_string_pretty(&record).expect("a record");
    if let Err(e) = std::fs::write(&a.out, text) {
        eprintln!("m2_lts: {}: {e}", a.out.display());
        return ExitCode::from(1);
    }
    ExitCode::from(code as u8)
}
