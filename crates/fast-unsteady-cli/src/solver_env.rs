//! Solver settings from the environment, read strictly, and the refusal of the VRAM-resident path.
//!
//! The AMG solvers read their settings from `FAST_UNSTEADY_AMG_*` (CPU) and
//! `FAST_UNSTEADY_GPU_AMG_*` (GPU hybrid). The solver crates fall back to a default for a value
//! they cannot use, so a mistyped tolerance or iteration limit would change a run without a word.
//! Here, before the model is read, every such variable that applies to the chosen solver is
//! parsed; a value that cannot be used is a typed refusal (exit 3, no result file) and never a
//! default. A parsed set is then installed with the crates' own `configure`, so the values a run
//! reports are the values its solver used, not a second parse.
//!
//! The VRAM-resident diffusion-wave path is experimental and unqualified, selected only by
//! `--solver gpu-amg-vram` together with its `--allow-unqualified-feature` opt-in
//! ([`Family::GpuAmgVram`], decided by the CLI before it calls here). Every other request for
//! it — a `--solver` value that names an AMG solver and that path without the opt-in, or
//! `FAST_UNSTEADY_GPU_DW_VRAM` beside an AMG solver — is refused here, never run and never
//! replaced by the hybrid path.
//! The direct solvers (mkl, faer and the build's default) read no variable from this module, so
//! a run without `--solver amg` or `--solver gpu-amg` behaves as it did before the AMG solvers
//! existed, environment included. (The GPU solver crate also refuses a request, inside
//! `analyze`, for any caller that skips the CLI.)

use fast_unsteady_linalg::amg::{AmgOptions, AmgSmoother, parse_flag};

/// Refusal key for any request for the VRAM-resident path.
pub const VRAM_RESIDENT_UNAVAILABLE: &str = "solver.vram_resident_unavailable";
/// Refusal key for an environment value that cannot be used.
pub const SETTING_INVALID: &str = "solver.setting_invalid";
/// The environment variable the retired VRAM-resident path was switched by.
pub const VRAM_RESIDENT_ENV: &str = "FAST_UNSTEADY_GPU_DW_VRAM";

/// A typed refusal raised before the model is read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettingRefusal {
    pub key: &'static str,
    pub detail: String,
}

/// An environment lookup (`std::env::var(..).ok()` in production; a table in tests).
pub type Env<'a> = &'a dyn Fn(&str) -> Option<String>;

/// The process environment.
pub fn process_env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

fn invalid(variable: &str, value: &str, expected: &str) -> SettingRefusal {
    SettingRefusal {
        key: SETTING_INVALID,
        detail: format!(
            "{variable}={value:?} cannot be used: expected {expected}; unset it to use the default"
        ),
    }
}

/// `None` when the variable is unset; the parsed value when it is set and usable; a refusal when
/// it is set and not usable (an empty value included).
fn read<T>(
    get: Env,
    variable: &'static str,
    expected: &str,
    parse: impl Fn(&str) -> Option<T>,
) -> Result<Option<T>, SettingRefusal> {
    match get(variable) {
        None => Ok(None),
        Some(raw) => parse(raw.trim())
            .map(Some)
            .ok_or_else(|| invalid(variable, &raw, expected)),
    }
}

fn positive_f64(s: &str) -> Option<f64> {
    s.parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.0)
}

fn positive_usize(s: &str) -> Option<usize> {
    s.parse::<usize>().ok().filter(|&v| v > 0)
}

fn any_usize(s: &str) -> Option<usize> {
    s.parse::<usize>().ok()
}

#[cfg(feature = "gpu-amg")]
fn flag(s: &str) -> Option<bool> {
    match s.to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

/// The CPU AMG settings: defaults, overridden by
/// `FAST_UNSTEADY_AMG_{TOL,MAX_ITERS,THREADS,PAR_MIN_N,SMOOTHER,V_FP32,CHEB_DEGREE,CHEB_RATIO}`.
pub fn amg_options(get: Env) -> Result<AmgOptions, SettingRefusal> {
    let d = AmgOptions::default();
    Ok(AmgOptions {
        tol: read(
            get,
            "FAST_UNSTEADY_AMG_TOL",
            "a finite number above 0, for example 1e-10",
            positive_f64,
        )?
        .unwrap_or(d.tol),
        max_iters: read(
            get,
            "FAST_UNSTEADY_AMG_MAX_ITERS",
            "an integer of at least 1",
            positive_usize,
        )?
        .unwrap_or(d.max_iters),
        threads: read(
            get,
            "FAST_UNSTEADY_AMG_THREADS",
            "an integer (0 means all available cores)",
            any_usize,
        )?
        .unwrap_or(d.threads),
        par_min_n: read(
            get,
            "FAST_UNSTEADY_AMG_PAR_MIN_N",
            "an integer (the smallest level dimension that uses the worker threads)",
            any_usize,
        )?
        .unwrap_or(d.par_min_n),
        smoother: read(
            get,
            "FAST_UNSTEADY_AMG_SMOOTHER",
            "sgs or chebyshev",
            AmgSmoother::parse,
        )?
        .unwrap_or(d.smoother),
        v_fp32: read(
            get,
            "FAST_UNSTEADY_AMG_V_FP32",
            "1, 0, true, false, on, off, yes or no",
            parse_flag,
        )?
        .unwrap_or(d.v_fp32),
        cheb_degree: read(
            get,
            "FAST_UNSTEADY_AMG_CHEB_DEGREE",
            "an integer from 1 to 16",
            |s| s.parse::<usize>().ok().filter(|v| (1..=16).contains(v)),
        )?
        .unwrap_or(d.cheb_degree),
        cheb_ratio: read(
            get,
            "FAST_UNSTEADY_AMG_CHEB_RATIO",
            "a finite number above 1",
            |s| s.parse::<f64>().ok().filter(|v| v.is_finite() && *v > 1.0),
        )?
        .unwrap_or(d.cheb_ratio),
        ..d
    })
}

/// The GPU hybrid settings: defaults, overridden by `FAST_UNSTEADY_GPU_AMG_*`.
#[cfg(feature = "gpu-amg")]
pub fn gpu_amg_options(
    get: Env,
) -> Result<fast_unsteady_gpu_dw_cuda::GpuAmgOptions, SettingRefusal> {
    use fast_unsteady_gpu_dw_cuda::GpuAmgOptions;
    use fast_unsteady_gpu_dw_cuda::loader::{CYCLE_ADAPTIVE, CYCLE_KTOP2_FCG1, CYCLE_V_PCG};
    let d = GpuAmgOptions::default();
    let v_fp32_flag = read(
        get,
        "FAST_UNSTEADY_GPU_AMG_V_FP32",
        "one of 1, true, on, yes, 0, false, off, no",
        flag,
    )?
    .unwrap_or(d.v_fp32);
    let prec_choice = read(
        get,
        "FAST_UNSTEADY_GPU_AMG_PRECISION",
        "rtz-q16, rtz-q16-v32, v-fp32 or default",
        |s| match s.to_ascii_lowercase().as_str() {
            "rtz-q16" => Some((true, false)),
            "rtz-q16-v32" => Some((true, true)),
            "v-fp32" => Some((false, true)),
            "default" => Some((false, false)),
            _ => None,
        },
    )?;
    let rtz_q16 = prec_choice.map_or(d.rtz_q16, |(q, _)| q);
    let v_fp32 = v_fp32_flag || prec_choice.is_some_and(|(_, v)| v);
    // Read by the CUDA plugin itself, which ignores a value it cannot use: only checked here.
    read(
        get,
        "FAST_UNSTEADY_GPU_AMG_HOST_THREADS",
        "an integer from 1 to 64",
        |s| s.parse::<usize>().ok().filter(|v| (1..=64).contains(v)),
    )?;
    Ok(GpuAmgOptions {
        tol: read(
            get,
            "FAST_UNSTEADY_GPU_AMG_TOL",
            "a finite number above 0, for example 1e-9",
            positive_f64,
        )?
        .unwrap_or(d.tol),
        max_iters: read(
            get,
            "FAST_UNSTEADY_GPU_AMG_MAX_ITERS",
            "an integer of at least 1",
            positive_usize,
        )?
        .unwrap_or(d.max_iters),
        min_n: read(
            get,
            "FAST_UNSTEADY_GPU_AMG_MIN_N",
            "an integer (systems under this size go to the CPU AMG solver; 0 sends every system to the GPU)",
            any_usize,
        )?
        .unwrap_or(d.min_n),
        device_id: read(
            get,
            "FAST_UNSTEADY_GPU_AMG_DEVICE",
            "a CUDA device number, an integer of at least 0",
            |s| s.parse::<i32>().ok().filter(|&v| v >= 0),
        )?
        .unwrap_or(d.device_id),
        cycle_mode: read(
            get,
            "FAST_UNSTEADY_GPU_AMG_CYCLE",
            "adaptive, v (v-pcg, vpcg), k (k-top2, ktop2, fcg) or relaxed-w",
            |s| match s.to_ascii_lowercase().as_str() {
                "adaptive" => Some(CYCLE_ADAPTIVE),
                "v" | "vpcg" | "v-pcg" => Some(CYCLE_V_PCG),
                "k" | "ktop2" | "k-top2" | "fcg" => Some(CYCLE_KTOP2_FCG1),
                "relaxed-w" | "relaxed_w" => {
                    Some(fast_unsteady_gpu_dw_cuda::loader::CYCLE_RELAXED_W)
                }
                _ => None,
            },
        )?
        .unwrap_or(d.cycle_mode),
        use_fp64_smoothers: read(
            get,
            "FAST_UNSTEADY_GPU_AMG_FP64",
            "one of 1, true, on, yes, 0, false, off, no",
            flag,
        )?
        .unwrap_or(d.use_fp64_smoothers),
        v_fp32,
        rtz_q16,
        pod_k: read(
            get,
            "FAST_UNSTEADY_GPU_POD_K",
            "an integer from 0 to 4 (0 turns the POD predictor off)",
            |s| s.parse::<usize>().ok().filter(|&v| v <= 4),
        )?
        .unwrap_or(d.pod_k),
        vram_active: read(
            get,
            "FAST_UNSTEADY_GPU_VRAM_ACTIVE",
            "one of 1, true, on, yes, 0, false, off, no",
            flag,
        )?
        .unwrap_or(d.vram_active),
        freeze_steps: read(
            get,
            "FAST_UNSTEADY_GPU_AMG_FREEZE_STEPS",
            "an integer (0 turns frozen-aggregation reuse off)",
            any_usize,
        )?
        .unwrap_or(d.freeze_steps),
        max_vram_mb: read(
            get,
            "FAST_UNSTEADY_GPU_AMG_MAX_VRAM_MB",
            "an integer of at least 1 (megabytes); unset it for no cap",
            positive_usize,
        )?
        .or(d.max_vram_mb),
    })
}

/// The refusal for a request for the VRAM-resident path, by a `--solver` value that names it or
/// by `FAST_UNSTEADY_GPU_DW_VRAM`. The variable is a request when it is set to anything but `0`,
/// `false` or `off` (trimmed, case ignored; an empty value counts), as the solver crate reads it.
pub fn vram_request(solver_value: Option<&str>, get: Env) -> Option<SettingRefusal> {
    let by = if let Some(value) = solver_value {
        format!("--solver {value}")
    } else {
        let raw = get(VRAM_RESIDENT_ENV)?;
        let v = raw.trim().to_ascii_lowercase();
        if matches!(v.as_str(), "0" | "false" | "off") {
            return None;
        }
        format!("{VRAM_RESIDENT_ENV}={raw:?}")
    };
    Some(SettingRefusal {
        key: VRAM_RESIDENT_UNAVAILABLE,
        detail: format!(
            "{by} asks for the VRAM-resident diffusion-wave path without its explicit opt-in; \
             nothing was run and the hybrid GPU solver was not substituted (use --solver gpu-amg \
             without it, or --solver gpu-amg-vram with --allow-unqualified-feature solver.gpu_dw_vram)"
        ),
    })
}

/// Whether a `--solver` value names the VRAM-resident path.
pub fn names_vram_path(value: &str) -> bool {
    let v = value.to_ascii_lowercase();
    v.contains("vram") || v.contains("resident")
}

/// Whether a `--solver` value names one of the AMG solvers (`amg`, `gpu-amg` or a variant of
/// them). Only such a value can be a typed VRAM-resident request; any other unknown value is an
/// unsupported solver, as it was before the AMG solvers existed.
pub fn names_amg_solver(value: &str) -> bool {
    value.to_ascii_lowercase().contains("amg")
}

/// Which solver family the caller chose, for the settings that apply to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// mkl, faer or the build's default: no setting of this module applies, the VRAM-resident
    /// variable included.
    Direct,
    /// `--solver amg`.
    CpuAmg,
    /// `--solver gpu-amg`.
    GpuAmg,
    /// `--solver gpu-amg-vram` with its opt-in: the request itself is the selection, so no
    /// VRAM-resident request is refused for this family; the GPU settings apply as for
    /// `gpu-amg`.
    GpuAmgVram,
}

/// The parsed settings of one run, ready to install in the solver crates.
pub struct Settings {
    pub amg: Option<AmgOptions>,
    #[cfg(feature = "gpu-amg")]
    pub gpu: Option<fast_unsteady_gpu_dw_cuda::GpuAmgOptions>,
}

/// For the AMG families, refuses a VRAM-resident request, then validates every setting that
/// applies to `family` (the CPU AMG settings for both AMG families, because `gpu-amg` hands its
/// small systems to the CPU AMG solver; the GPU settings for `gpu-amg` only). For
/// `Family::Direct` it reads nothing and returns empty settings. On success returns the parsed
/// settings so the caller can install them.
pub fn check(
    family: Family,
    solver_value: Option<&str>,
    get: Env,
) -> Result<Settings, SettingRefusal> {
    if !matches!(family, Family::Direct | Family::GpuAmgVram)
        && let Some(refusal) = vram_request(solver_value.filter(|v| names_vram_path(v)), get)
    {
        return Err(refusal);
    }
    let amg = match family {
        Family::Direct => None,
        Family::CpuAmg | Family::GpuAmg | Family::GpuAmgVram => Some(amg_options(get)?),
    };
    #[cfg(feature = "gpu-amg")]
    let gpu = match family {
        Family::GpuAmg | Family::GpuAmgVram => Some(gpu_amg_options(get)?),
        _ => None,
    };
    Ok(Settings {
        amg,
        #[cfg(feature = "gpu-amg")]
        gpu,
    })
}

impl Settings {
    /// Installs the parsed settings as the process-wide options of the solver crates. They must be
    /// installed before the first solver is built; a second install in one process (a profiling
    /// repeat) keeps the first, which is the same set.
    pub fn install(self) {
        if let Some(options) = self.amg {
            let _ = fast_unsteady_linalg::amg::configure(options);
        }
        #[cfg(feature = "gpu-amg")]
        if let Some(options) = self.gpu {
            let _ = fast_unsteady_gpu_dw_cuda::configure(options);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        move |name| map.get(name).cloned()
    }

    fn refused(r: Result<impl std::fmt::Debug, SettingRefusal>, variable: &str) {
        let r = r.expect_err(&format!("{variable} must be refused"));
        assert_eq!(r.key, SETTING_INVALID);
        assert!(r.detail.contains(variable), "{}", r.detail);
    }

    #[test]
    fn an_unset_environment_gives_the_defaults() {
        let none = env(&[]);
        assert_eq!(amg_options(&none).unwrap(), AmgOptions::default());
        assert!(vram_request(None, &none).is_none());
    }

    #[test]
    fn a_usable_value_overrides_the_default() {
        let set = env(&[
            ("FAST_UNSTEADY_AMG_TOL", " 1e-8 "),
            ("FAST_UNSTEADY_AMG_MAX_ITERS", "250"),
            ("FAST_UNSTEADY_AMG_THREADS", "0"),
        ]);
        let o = amg_options(&set).unwrap();
        assert_eq!((o.tol, o.max_iters, o.threads), (1e-8, 250, 0));
    }

    #[test]
    fn the_smoother_precision_and_threshold_settings_are_read() {
        let set = env(&[
            ("FAST_UNSTEADY_AMG_PAR_MIN_N", " 4096 "),
            ("FAST_UNSTEADY_AMG_SMOOTHER", "Chebyshev"),
            ("FAST_UNSTEADY_AMG_V_FP32", "1"),
            ("FAST_UNSTEADY_AMG_CHEB_DEGREE", "3"),
            ("FAST_UNSTEADY_AMG_CHEB_RATIO", "6.5"),
        ]);
        let o = amg_options(&set).unwrap();
        assert_eq!(o.par_min_n, 4096);
        assert_eq!(o.smoother, AmgSmoother::Chebyshev);
        assert!(o.v_fp32);
        assert_eq!((o.cheb_degree, o.cheb_ratio), (3, 6.5));
    }

    /// One case per CPU AMG variable: unparsable text, an out-of-range number and an empty value
    /// are each refused with the variable's name, never replaced by the default.
    #[test]
    fn every_cpu_amg_variable_refuses_what_it_cannot_use() {
        let cases: [(&str, &[&str]); 8] = [
            (
                "FAST_UNSTEADY_AMG_TOL",
                &["tight", "0", "-1e-10", "nan", "inf", "", "  "],
            ),
            (
                "FAST_UNSTEADY_AMG_MAX_ITERS",
                &["many", "0", "-3", "1.5", "", "1e3"],
            ),
            ("FAST_UNSTEADY_AMG_THREADS", &["two", "-1", "1.5", ""]),
            ("FAST_UNSTEADY_AMG_PAR_MIN_N", &["many", "-1", "1.5", ""]),
            ("FAST_UNSTEADY_AMG_SMOOTHER", &["jacobi", "gs2", ""]),
            ("FAST_UNSTEADY_AMG_V_FP32", &["maybe", "2", "fp32", ""]),
            (
                "FAST_UNSTEADY_AMG_CHEB_DEGREE",
                &["0", "17", "two", "1.5", ""],
            ),
            (
                "FAST_UNSTEADY_AMG_CHEB_RATIO",
                &["1", "0.5", "nan", "inf", "x", ""],
            ),
        ];
        for (variable, values) in cases {
            for value in values {
                refused(amg_options(&env(&[(variable, value)])), variable);
            }
        }
    }

    #[test]
    fn a_vram_request_by_the_environment_is_refused_for_every_value_but_the_off_ones() {
        for off in ["0", "false", "off", " OFF ", "False"] {
            assert!(
                vram_request(None, &env(&[(VRAM_RESIDENT_ENV, off)])).is_none(),
                "{off}"
            );
        }
        for on in ["1", "true", "force", "on", "yes", "", " ", "anything"] {
            let r = vram_request(None, &env(&[(VRAM_RESIDENT_ENV, on)]))
                .unwrap_or_else(|| panic!("{on:?} must be a request"));
            assert_eq!(r.key, VRAM_RESIDENT_UNAVAILABLE);
            assert!(r.detail.contains(VRAM_RESIDENT_ENV), "{}", r.detail);
        }
    }

    #[test]
    fn a_vram_request_by_a_solver_value_is_refused() {
        for value in [
            "gpu-amg-vram",
            "vram",
            "gpu-vram-resident",
            "VRAM-Resident",
            "resident",
        ] {
            assert!(names_vram_path(value), "{value}");
            let r = vram_request(Some(value), &env(&[])).expect("a request");
            assert_eq!(r.key, VRAM_RESIDENT_UNAVAILABLE);
            assert!(r.detail.contains(value), "{}", r.detail);
        }
        for value in ["mkl", "faer", "amg", "gpu-amg"] {
            assert!(!names_vram_path(value), "{value}");
        }
        for value in ["amg", "gpu-amg", "gpu-amg-vram", "AMG-Resident"] {
            assert!(names_amg_solver(value), "{value}");
        }
        for value in ["mkl", "faer", "vram", "gpu-vram-resident"] {
            assert!(!names_amg_solver(value), "{value}");
        }
    }

    /// A VRAM request is refused for both AMG families, before any other setting is read.
    #[test]
    fn a_vram_request_is_refused_for_the_amg_families() {
        let requested = env(&[(VRAM_RESIDENT_ENV, "1"), ("FAST_UNSTEADY_AMG_TOL", "bad")]);
        for family in [Family::CpuAmg, Family::GpuAmg] {
            let r = check(family, None, &requested).err().expect("refused");
            assert_eq!(r.key, VRAM_RESIDENT_UNAVAILABLE, "{family:?}");
        }
        let by_flag = check(Family::GpuAmg, Some("gpu-amg-vram"), &env(&[]))
            .err()
            .expect("refused");
        assert_eq!(by_flag.key, VRAM_RESIDENT_UNAVAILABLE);
    }

    /// The opted-in VRAM-resident family is the selection itself: neither the solver value
    /// nor the variable is refused for it, and the AMG settings still apply.
    #[test]
    fn the_vram_family_is_not_refused_for_its_own_request() {
        let requested = env(&[(VRAM_RESIDENT_ENV, "1")]);
        assert!(check(Family::GpuAmgVram, Some("gpu-amg-vram"), &requested).is_ok());
        let bad = env(&[("FAST_UNSTEADY_AMG_TOL", "bad")]);
        assert!(check(Family::GpuAmgVram, Some("gpu-amg-vram"), &bad).is_err());
    }

    /// The default path reads nothing from this module: with the direct family, a set
    /// `FAST_UNSTEADY_GPU_DW_VRAM` (any value) and unusable AMG settings are not a refusal, and
    /// no settings are installed.
    #[test]
    fn the_direct_family_ignores_the_vram_variable_and_the_amg_settings() {
        for value in ["1", "true", "force", "", "0"] {
            let pairs = [
                (VRAM_RESIDENT_ENV, value),
                ("FAST_UNSTEADY_AMG_TOL", "bad"),
                ("FAST_UNSTEADY_GPU_AMG_TOL", "bad"),
            ];
            let set = env(&pairs);
            let settings = check(Family::Direct, None, &set)
                .unwrap_or_else(|r| panic!("{value:?} must not be refused: {r:?}"));
            assert!(settings.amg.is_none());
        }
        let looked_up = std::cell::RefCell::new(Vec::<String>::new());
        let recording = |name: &str| -> Option<String> {
            looked_up.borrow_mut().push(name.to_owned());
            None
        };
        assert!(check(Family::Direct, None, &recording).is_ok());
        assert!(looked_up.borrow().is_empty(), "{:?}", looked_up.borrow());
    }

    /// An AMG setting only matters to an AMG solver: mkl and faer runs do not read it, so a bad
    /// value there is not a refusal.
    #[test]
    fn amg_settings_are_checked_only_for_the_amg_families() {
        let bad = env(&[("FAST_UNSTEADY_AMG_TOL", "bad")]);
        assert!(check(Family::Direct, None, &bad).is_ok());
        assert!(check(Family::CpuAmg, None, &bad).is_err());
        assert!(check(Family::GpuAmg, None, &bad).is_err());
    }
}

#[cfg(all(test, feature = "gpu-amg"))]
mod gpu_tests {
    use super::*;
    use fast_unsteady_gpu_dw_cuda::loader::{CYCLE_ADAPTIVE, CYCLE_KTOP2_FCG1, CYCLE_V_PCG};
    use std::collections::HashMap;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        move |name| map.get(name).cloned()
    }

    #[test]
    fn an_unset_environment_gives_the_gpu_defaults() {
        let o = gpu_amg_options(&env(&[])).unwrap();
        assert_eq!(o, fast_unsteady_gpu_dw_cuda::GpuAmgOptions::default());
    }

    #[test]
    fn usable_gpu_values_override_the_defaults() {
        let o = gpu_amg_options(&env(&[
            ("FAST_UNSTEADY_GPU_AMG_TOL", "1e-8"),
            ("FAST_UNSTEADY_GPU_AMG_MAX_ITERS", "40"),
            ("FAST_UNSTEADY_GPU_AMG_MIN_N", "0"),
            ("FAST_UNSTEADY_GPU_AMG_DEVICE", "1"),
            ("FAST_UNSTEADY_GPU_AMG_CYCLE", "K-Top2"),
            ("FAST_UNSTEADY_GPU_AMG_FP64", "TRUE"),
            ("FAST_UNSTEADY_GPU_AMG_V_FP32", "1"),
            ("FAST_UNSTEADY_GPU_AMG_PRECISION", "rtz-q16"),
            ("FAST_UNSTEADY_GPU_POD_K", "4"),
            ("FAST_UNSTEADY_GPU_VRAM_ACTIVE", "on"),
            ("FAST_UNSTEADY_GPU_AMG_FREEZE_STEPS", "0"),
            ("FAST_UNSTEADY_GPU_AMG_MAX_VRAM_MB", "2048"),
            ("FAST_UNSTEADY_GPU_AMG_HOST_THREADS", "4"),
        ]))
        .unwrap();
        assert_eq!(o.tol, 1e-8);
        assert_eq!(o.max_iters, 40);
        assert_eq!(o.min_n, 0);
        assert_eq!(o.device_id, 1);
        assert_eq!(o.cycle_mode, CYCLE_KTOP2_FCG1);
        assert!(o.use_fp64_smoothers);
        assert!(o.v_fp32);
        assert!(o.rtz_q16);
        assert_eq!(o.pod_k, 4);
        assert!(o.vram_active);
        assert_eq!(o.freeze_steps, 0);
        assert_eq!(o.max_vram_mb, Some(2048));
        for (text, mode) in [
            ("adaptive", CYCLE_ADAPTIVE),
            ("v", CYCLE_V_PCG),
            ("fcg", CYCLE_KTOP2_FCG1),
            (
                "relaxed-w",
                fast_unsteady_gpu_dw_cuda::loader::CYCLE_RELAXED_W,
            ),
        ] {
            let o = gpu_amg_options(&env(&[("FAST_UNSTEADY_GPU_AMG_CYCLE", text)])).unwrap();
            assert_eq!(o.cycle_mode, mode, "{text}");
        }
    }

    /// One case per GPU variable: unparsable text, an out-of-range number and an empty value are
    /// each refused with the variable's name; the solver crate would have used the default.
    #[test]
    fn every_gpu_variable_refuses_what_it_cannot_use() {
        let cases: [(&str, &[&str]); 13] = [
            (
                "FAST_UNSTEADY_GPU_AMG_HOST_THREADS",
                &["all", "0", "65", "-1", "4x", ""],
            ),
            (
                "FAST_UNSTEADY_GPU_AMG_TOL",
                &["tight", "0", "-1e-9", "nan", ""],
            ),
            ("FAST_UNSTEADY_GPU_AMG_MAX_ITERS", &["many", "0", "-1", ""]),
            ("FAST_UNSTEADY_GPU_AMG_MIN_N", &["big", "-1", "1.5", ""]),
            ("FAST_UNSTEADY_GPU_AMG_DEVICE", &["gpu0", "-1", "0.5", ""]),
            (
                "FAST_UNSTEADY_GPU_AMG_CYCLE",
                &["w", "ktop3", "1", "", "adaptive-ish"],
            ),
            ("FAST_UNSTEADY_GPU_AMG_FP64", &["flase", "2", "maybe", ""]),
            ("FAST_UNSTEADY_GPU_AMG_V_FP32", &["flase", "2", "maybe", ""]),
            ("FAST_UNSTEADY_GPU_AMG_FREEZE_STEPS", &["long", "-5", ""]),
            ("FAST_UNSTEADY_GPU_AMG_PRECISION", &["fp16", "q16", "1", ""]),
            ("FAST_UNSTEADY_GPU_POD_K", &["many", "5", "-1", ""]),
            (
                "FAST_UNSTEADY_GPU_VRAM_ACTIVE",
                &["flase", "2", "maybe", ""],
            ),
            (
                "FAST_UNSTEADY_GPU_AMG_MAX_VRAM_MB",
                &["lots", "0", "-8", ""],
            ),
        ];
        for (variable, values) in cases {
            for value in values {
                let r = gpu_amg_options(&env(&[(variable, value)]))
                    .expect_err(&format!("{variable}={value:?} must be refused"));
                assert_eq!(r.key, SETTING_INVALID);
                assert!(r.detail.contains(variable), "{}", r.detail);
            }
        }
    }

    /// The CLI's reading of `FAST_UNSTEADY_GPU_DW_VRAM` and the solver crate's agree, so the early
    /// refusal and the one inside `analyze` can never disagree about what a request is.
    #[test]
    fn the_cli_and_the_crate_agree_on_what_a_vram_request_is() {
        for value in [
            "0", "false", "off", " OFF ", "False", "1", "true", "force", "on", "", " ", "x",
        ] {
            let by_cli = vram_request(None, &env(&[(VRAM_RESIDENT_ENV, value)])).is_some();
            let by_crate = fast_unsteady_gpu_dw_cuda::vram_resident_request_in(|name| {
                (name == VRAM_RESIDENT_ENV).then(|| value.to_owned())
            })
            .is_some();
            assert_eq!(by_cli, by_crate, "{value:?}");
        }
    }
}
