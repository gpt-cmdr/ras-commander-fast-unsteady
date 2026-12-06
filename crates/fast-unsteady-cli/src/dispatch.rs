//! Engine dispatch by plan content.
//!
//! The bundle crate's capability report is 1D-centric: it refuses every 2D feature and does not
//! know which engine will run a plan. This module turns it into the report `capabilities` and
//! `solve` both act on, so the two always agree:
//!
//! - **FD 1D** (classic finite difference): the bundle report as is, plus the single inline
//!   structure that the solve has always admitted.
//! - **FV 1D**: the plain FV plan path, or `solve_crossings` when the plan has bridges and
//!   culverts (the oracle path for 3R p01 and JH p01/p02).
//! - **2D** (DW, SWE-ELM, 1D FD + 2D DW by lateral structures): [`fast_unsteady_2d::route`]
//!   prechecks and builds the model; the 2D refusals the model accounts for become supported.
//!
//! Every non-FD path is default-deny: a feature the bundle report calls supported but the path
//! has not been qualified with becomes a `route.unqualified_feature` refusal. Refusal keys are
//! stable; ras-commander reports them.
//!
//! **Rule sets.** A plan compiled by HEC-RAS 6.6 is assessed under the 6.6 rule set
//! ([`fast_unsteady_bundle::ruleset`]). It is admitted only on 2D-only routes, and only when the
//! rule set is qualified there or [`Options::allow_unqualified_ruleset`] is set. The 1D routes
//! and the coupled 1D + 2D route always refuse it.

use fast_unsteady_2d::route;
use fast_unsteady_bundle::capability::{CapabilityReport, Feature, Support};
use fast_unsteady_bundle::ruleset::{RuleSet, TwoDEquations};
use fast_unsteady_bundle::{Bundle, hdf::Value};

/// Caller choices that change what the dispatcher admits.
#[derive(Debug, Clone, Copy, Default)]
pub struct Options {
    /// Admit a rule set that is not yet qualified on the plan's 2D-only route
    /// (`--allow-unqualified-ruleset`). For qualification runs; the reports and the result file
    /// record it.
    pub allow_unqualified_ruleset: bool,
    /// Admit 2D gridded rainfall before it is qualified
    /// (`--allow-unqualified-feature event.2d_rainfall`; 2D-only plans).
    pub allow_unqualified_rain: bool,
    /// Admit Courant-controlled 2D stepping before it is qualified
    /// (`--allow-unqualified-feature plan.2d_adaptive_time_step`; 2D-only plans).
    pub allow_unqualified_adaptive: bool,
}

impl Options {
    /// Whether the caller opted in to an unqualified route-precheck key.
    fn admits_unqualified(self, key: &str) -> bool {
        (key == route::UNQUALIFIED_RAIN && self.allow_unqualified_rain)
            || (key == route::UNQUALIFIED_ADAPTIVE && self.allow_unqualified_adaptive)
    }
}

/// Precheck keys `--allow-unqualified-feature` accepts.
pub const UNQUALIFIED_FEATURE_KEYS: &[&str] =
    &[route::UNQUALIFIED_RAIN, route::UNQUALIFIED_ADAPTIVE];

/// The capability key of a non-default rule set.
const RULESET_66: &str = "ruleset.hecras_6_6";
const RULESET_70: &str = "ruleset.hecras_7_0";

/// The path a plan takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    Fd1d,
    /// FV 1D; `crossings` selects `solve_crossings` (bridges and culverts).
    Fv1d {
        crossings: bool,
    },
    TwoD(route::Engine),
}

impl Route {
    pub fn name(self) -> &'static str {
        match self {
            Self::Fd1d => "fd1d",
            Self::Fv1d { crossings: false } => "fv1d",
            Self::Fv1d { crossings: true } => "fv1d_crossings",
            Self::TwoD(e) => e.name(),
        }
    }
}

/// Refused features every 2D-only path accounts for.
const TWO_D_ONLY_CONVERTS: &[&str] = &[
    "plan.2d_only",
    "geometry.2d_flow_areas",
    "geometry.bc_lines",
    "geometry.no_cross_sections",
    "geometry.2d_mesh_authoring",
];
/// Refused features the coupled 1D + 2D path accounts for.
const COUPLED_CONVERTS: &[&str] = &[
    "geometry.2d_flow_areas",
    "geometry.bc_lines",
    "geometry.2d_mesh_authoring",
];

/// Supported bundle features qualified on every non-FD path.
const COMMON_OK: &[&str] = &[
    "ruleset.hecras_7_0",
    "input.results_present",
    "units.us_customary",
    "event.observed_high_water_marks",
    "ic.computed",
    "bc.flow_hydrographs",
    "bc.stage_hydrographs",
    "bc.normal_depths",
];
const FV_OK: &[&str] = &[
    "plan.1d_finite_volume",
    "geometry.cross_sections",
    "geometry.junctions",
    "geometry.river_crossings",
    "geometry.fv_lateral_pool",
];
const TWO_D_ONLY_OK: &[&str] = &[
    "plan.1d_finite_difference",
    "plan.1d_pardiso_solver",
    // Metadata that does not reach the 2D solve.
    "event.meteorology_disabled",
    "geometry.infiltration_layer_unused",
    "geometry.auto_update_parameters",
    // Read by the 2D model; the route precheck refuses rainfall until it is qualified.
    "event.gridded_precipitation",
];
const COUPLED_OK: &[&str] = &[
    "plan.1d_finite_difference",
    "plan.1d_pardiso_solver",
    "geometry.cross_sections",
];

fn ok(key: &str, detail: impl Into<String>) -> Feature {
    Feature {
        key: key.into(),
        detail: detail.into(),
        support: Support::Supported,
    }
}

fn refuse(key: &str, detail: impl Into<String>, planned: &str) -> Feature {
    Feature {
        key: key.into(),
        detail: detail.into(),
        support: Support::Refused {
            planned: planned.into(),
        },
    }
}

fn is_refused(f: &Feature) -> bool {
    matches!(f.support, Support::Refused { .. })
}

pub fn is_fv(b: &Bundle) -> bool {
    b.summary
        .plan_parameters
        .get("1D Methodology")
        .and_then(|v| v.as_text())
        == Some("Finite Volume")
}

fn has_2d(b: &Bundle) -> Result<bool, String> {
    Ok(b.h5
        .members("Geometry")?
        .0
        .iter()
        .any(|g| g == "2D Flow Areas"))
}

fn finish(mut report: CapabilityReport) -> CapabilityReport {
    report.verdict = if report.is_supported() {
        "supported"
    } else {
        "refused"
    };
    report
}

/// Marks features outside `allowed` as unqualified on `path`.
fn deny_unqualified(features: &mut Vec<Feature>, allowed: &[&str], path: &str) {
    let extra: Vec<_> = features
        .iter()
        .filter(|f| !is_refused(f) && !allowed.contains(&f.key.as_str()))
        .map(|f| {
            refuse(
                "route.unqualified_feature",
                format!("{}: {} (not qualified on the {path} path)", f.key, f.detail),
                "unknown",
            )
        })
        .collect();
    features.extend(extra);
}

/// The capability report the CLI acts on, and the route when the plan is supported.
pub fn assess(b: &Bundle, options: Options) -> Result<(CapabilityReport, Option<Route>), String> {
    let mut report = fast_unsteady_bundle::capability::assess(b)?;
    let route = if has_2d(b)? {
        two_d(b, options, &mut report.features)?
    } else if is_fv(b) {
        Some(fv(b, &mut report.features)?)
    } else {
        fd(b, &mut report.features)?;
        Some(Route::Fd1d)
    };
    let report = finish(report);
    let route = route.filter(|_| report.is_supported());
    Ok((report, route))
}

fn fd(b: &Bundle, features: &mut [Feature]) -> Result<(), String> {
    // A single inline structure (IBCTYP = [2]) has always been solved through the FD path even
    // though the bundle report refuses `geometry.structures`.
    let only_structures = features.iter().any(is_refused)
        && features
            .iter()
            .filter(|f| is_refused(f))
            .all(|f| f.key == "geometry.structures");
    if only_structures
        && b.h5
            .i32_array("Geometry/GeomPreprocess/IBC_CON/IBCTYP")
            .is_ok_and(|(_, v)| v == [2])
    {
        for f in features.iter_mut().filter(|f| is_refused(f)) {
            f.support = Support::Supported;
            f.detail = format!("{} (single inline structure, FD path)", f.detail);
        }
    }
    Ok(())
}

fn fv(b: &Bundle, features: &mut Vec<Feature>) -> Result<Route, String> {
    let structures =
        b.h5.shape("Geometry/Structures/Attributes")?
            .and_then(|s| s.first().copied())
            .unwrap_or(0);
    let lateral_pool = features.iter().any(|f| f.key == "geometry.fv_lateral_pool");
    let crossings = structures > 0 && !lateral_pool;
    let allowed: Vec<&str> = COMMON_OK.iter().chain(FV_OK).copied().collect();
    deny_unqualified(features, &allowed, "finite-volume 1D");
    if !(cfg!(feature = "faer") || cfg!(feature = "mkl-link")) {
        features.push(refuse(
            "route.backend_unavailable",
            "this build has no FV linear-solver backend (build with faer or mkl-link)",
            "build",
        ));
    }
    let route = Route::Fv1d { crossings };
    features.push(ok(
        "engine.fv1d",
        if crossings {
            format!("finite-volume 1D with {structures} bridge or culvert crossing(s)")
        } else {
            "finite-volume 1D".into()
        },
    ));
    Ok(route)
}

/// Admits or explains the plan's rule set on a 2D path. Returns the rule-set key the path may
/// allow, if any. `mkl` is the oneMKL runtime this process loaded: 6.6 SWE-ELM is qualified only
/// on the oneMKL 2021.3 runtime HEC-RAS 6.6 ships (the HEC-RAS 6.6 build), and 7.0 SWE-ELM only
/// on the standard build's runtime.
fn two_d_ruleset(
    ruleset: Option<RuleSet>,
    equations: TwoDEquations,
    mkl: Option<(u32, u32)>,
    options: Options,
    two_d_only: bool,
    features: &mut [Feature],
) -> Option<&'static str> {
    let ruleset = ruleset?;
    let key = match ruleset {
        RuleSet::Hecras70 => RULESET_70,
        RuleSet::Hecras66 => RULESET_66,
    };
    let f = features.iter_mut().find(|f| f.key == key)?;
    let admitted = match ruleset {
        RuleSet::Hecras70 => None,
        RuleSet::Hecras66 => Some(RULESET_66),
    };
    if ruleset == RuleSet::Hecras66 && !two_d_only {
        f.detail = format!(
            "{}; the coupled 1D + 2D route runs only under the 7.0 rule set",
            f.detail
        );
        return None;
    }
    if ruleset.qualified_2d(equations, mkl) {
        f.support = Support::Supported;
        if ruleset == RuleSet::Hecras66 {
            let what = match equations {
                TwoDEquations::DiffusionWave => "diffusion wave: qualified",
                TwoDEquations::ShallowWater => "SWE-ELM: qualified on the oneMKL 2021.3 runtime",
            };
            f.detail = format!("{} ({what})", f.detail);
        }
        return admitted;
    }
    if ruleset == RuleSet::Hecras70 {
        f.support = Support::Refused {
            planned: "standard build".into(),
        };
    }
    f.detail = match ruleset {
        RuleSet::Hecras66 => format!(
            "{}; 6.6 SWE-ELM is qualified only on the oneMKL 2021.3 runtime HEC-RAS 6.6 ships              (the HEC-RAS 6.6 build of fast-unsteady); this process loaded {}",
            f.detail,
            mkl_label(mkl)
        ),
        RuleSet::Hecras70 => format!(
            "{}; 7.0 SWE-ELM is qualified on the standard build's oneMKL runtime; this process              loaded {} (the HEC-RAS 6.6 build)",
            f.detail,
            mkl_label(mkl)
        ),
    };
    if options.allow_unqualified_ruleset {
        f.support = Support::Supported;
        f.detail = format!(
            "{} (admitted unqualified by --allow-unqualified-ruleset; results are for              qualification only)",
            f.detail
        );
        return admitted;
    }
    f.detail = format!(
        "{}; pass --allow-unqualified-ruleset to solve it for qualification",
        f.detail
    );
    None
}

fn mkl_label(mkl: Option<(u32, u32)>) -> String {
    mkl.map_or_else(
        || "no oneMKL runtime".to_owned(),
        |(year, update)| format!("oneMKL {year}.{update}"),
    )
}

fn two_d(
    b: &Bundle,
    options: Options,
    features: &mut Vec<Feature>,
) -> Result<Option<Route>, String> {
    let two_d_only = b
        .summary
        .plan_parameters
        .get("2D Only")
        .and_then(Value::as_text)
        == Some("True");
    let equations = TwoDEquations::from_plan_parameters(&b.summary.plan_parameters);
    let mkl = fast_unsteady_linalg::mkl_version().map(|(v, _)| v);
    let ruleset_ok = two_d_ruleset(
        b.summary.ruleset,
        equations,
        mkl,
        options,
        two_d_only,
        features,
    );
    let converts = if two_d_only {
        TWO_D_ONLY_CONVERTS
    } else {
        COUPLED_CONVERTS
    };
    // Refusals a built route may account for; they do not stop the model being built.
    let structural = [
        "geometry.structures",
        "geometry.storage_areas",
        "geometry.calibration_region_output",
    ];
    let mut admitted = Vec::new();
    let mut pre: Vec<Feature> = Vec::new();
    for r in route::precheck(b)? {
        if two_d_only && options.admits_unqualified(r.key) {
            admitted.push(ok(
                r.key,
                format!(
                    "{} (admitted unqualified by --allow-unqualified-feature; results are for qualification only)",
                    r.detail
                ),
            ));
        } else {
            pre.push(refuse(r.key, r.detail, r.planned));
        }
    }
    if route::Backend::default_available().is_none() {
        pre.push(refuse(
            "route.backend_unavailable",
            "this build has no 2D linear-solver backend (build with faer or mkl-link)",
            "build",
        ));
    }
    // Build the model only when nothing else refuses the plan. A refused rule set does not
    // stop the build on a 2D-only plan, so the report still lists every other refusal.
    let blocking = features.iter().any(|f| {
        is_refused(f)
            && !converts.contains(&f.key.as_str())
            && !structural.contains(&f.key.as_str())
            && !(two_d_only && f.key == RULESET_66)
    });
    let built = if pre.is_empty() && !blocking {
        Some(route::build(b)?)
    } else {
        None
    };
    let mut result = None;
    match built {
        Some(Ok(r)) => {
            let path = r.engine.name();
            for f in features.iter_mut().filter(|f| is_refused(f)) {
                let accounted = converts.contains(&f.key.as_str())
                    || (f.key == "geometry.structures" && r.accounts_structures)
                    || (f.key == "geometry.storage_areas" && r.accounts_storage_areas)
                    || (f.key == "geometry.calibration_region_output"
                        && r.accounts_calibration_regions);
                if accounted {
                    f.support = Support::Supported;
                    f.detail = format!("{} (handled by the {path} path)", f.detail);
                }
            }
            let mut allowed: Vec<&str> = COMMON_OK.to_vec();
            allowed.extend(if two_d_only {
                TWO_D_ONLY_OK
            } else {
                COUPLED_OK
            });
            allowed.extend(converts);
            allowed.extend(ruleset_ok);
            allowed.extend(admitted.iter().map(|f| f.key.as_str()));
            if r.accounts_structures {
                allowed.push("geometry.structures");
            }
            if r.accounts_storage_areas {
                allowed.push("geometry.storage_areas");
            }
            if r.accounts_lateral_inflows {
                allowed.push("bc.lateral_inflow");
            }
            if r.accounts_calibration_regions {
                allowed.push("geometry.calibration_region_output");
            }
            deny_unqualified(features, &allowed, path);
            features.push(ok(&format!("engine.{path}"), r.detail));
            result = Some(Route::TwoD(r.engine));
        }
        Some(Err(r)) => features.push(refuse(r.key, r.detail, r.planned)),
        None => {}
    }
    features.extend(pre);
    features.extend(admitted);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ras-commander reports these names and keys; changing one is a contract change.
    #[test]
    fn route_names_and_converted_keys_are_stable() {
        let names: Vec<_> = [
            Route::Fd1d,
            Route::Fv1d { crossings: false },
            Route::Fv1d { crossings: true },
            Route::TwoD(route::Engine::DiffusionWave),
            Route::TwoD(route::Engine::SweElm),
            Route::TwoD(route::Engine::CoupledDiffusionWave),
        ]
        .into_iter()
        .map(Route::name)
        .collect();
        assert_eq!(
            names,
            [
                "fd1d",
                "fv1d",
                "fv1d_crossings",
                "2d_diffusion_wave",
                "2d_swe_elm",
                "1d_2d_coupled_diffusion_wave"
            ]
        );
        assert_eq!(
            TWO_D_ONLY_CONVERTS,
            [
                "plan.2d_only",
                "geometry.2d_flow_areas",
                "geometry.bc_lines",
                "geometry.no_cross_sections",
                "geometry.2d_mesh_authoring"
            ]
        );
        assert_eq!(
            COUPLED_CONVERTS,
            [
                "geometry.2d_flow_areas",
                "geometry.bc_lines",
                "geometry.2d_mesh_authoring"
            ]
        );
        assert_eq!(route::Backend::parse("mkl"), Some(route::Backend::Mkl));
        assert_eq!(route::Backend::parse("faer"), Some(route::Backend::Faer));
        assert_eq!(route::Backend::parse("skyline"), None);
    }

    #[test]
    fn unqualified_supported_features_become_refusals() {
        let mut features = vec![
            ok("units.us_customary", "US Customary"),
            ok("ic.restart_file", "Restart File: x.rst"),
            refuse("plan.breach", "breach", "P3"),
        ];
        deny_unqualified(&mut features, COMMON_OK, "test");
        let added: Vec<_> = features[3..].iter().map(|f| (&f.key, &f.detail)).collect();
        assert_eq!(added.len(), 1);
        assert_eq!(added[0].0, "route.unqualified_feature");
        assert!(added[0].1.starts_with("ic.restart_file: "));
    }

    const SWE: TwoDEquations = TwoDEquations::ShallowWater;
    const MKL26: Option<(u32, u32)> = Some((2026, 1));
    const MKL21: Option<(u32, u32)> = Some((2021, 3));

    #[test]
    fn ruleset_66_diffusion_wave_is_qualified_on_2d_only_plans() {
        let dw = TwoDEquations::DiffusionWave;
        let mut f = ruleset_66();
        let got = two_d_ruleset(
            Some(RuleSet::Hecras66),
            dw,
            MKL26,
            Options::default(),
            true,
            &mut f,
        );
        assert_eq!(got, Some(RULESET_66));
        assert!(!is_refused(&f[0]));
        assert!(f[0].detail.contains("qualified") && !f[0].detail.contains("unqualified"));
        let mut f = ruleset_66();
        assert_eq!(
            two_d_ruleset(
                Some(RuleSet::Hecras66),
                dw,
                MKL26,
                Options::default(),
                false,
                &mut f
            ),
            None
        );
        assert!(is_refused(&f[0]), "coupled 1D + 2D stays 7.0-only");
    }

    #[test]
    fn swe_qualification_follows_the_mkl_runtime() {
        // 6.6 SWE-ELM: qualified only on oneMKL 2021.3 (the HEC-RAS 6.6 build).
        let mut f = ruleset_66();
        let got = two_d_ruleset(
            Some(RuleSet::Hecras66),
            SWE,
            MKL21,
            Options::default(),
            true,
            &mut f,
        );
        assert_eq!(got, Some(RULESET_66));
        assert!(!is_refused(&f[0]) && f[0].detail.contains("oneMKL 2021.3"));
        let mut f = ruleset_66();
        assert_eq!(
            two_d_ruleset(
                Some(RuleSet::Hecras66),
                SWE,
                MKL26,
                Options::default(),
                true,
                &mut f
            ),
            None
        );
        assert!(is_refused(&f[0]) && f[0].detail.contains("loaded oneMKL 2026.1"));

        // 7.0 SWE-ELM in the HEC-RAS 6.6 build: refused unless the caller opts in.
        let seventy = || vec![ok(RULESET_70, "HEC-RAS 7.0.2 October 2026")];
        let mut f = seventy();
        two_d_ruleset(
            Some(RuleSet::Hecras70),
            SWE,
            MKL21,
            Options::default(),
            true,
            &mut f,
        );
        assert!(is_refused(&f[0]) && f[0].detail.contains("HEC-RAS 6.6 build"));
        let opt_in = Options {
            allow_unqualified_ruleset: true,
            ..Default::default()
        };
        let mut f = seventy();
        two_d_ruleset(Some(RuleSet::Hecras70), SWE, MKL21, opt_in, true, &mut f);
        assert!(!is_refused(&f[0]) && f[0].detail.contains("admitted unqualified"));
        // Diffusion wave is not runtime-sensitive.
        let mut f = seventy();
        two_d_ruleset(
            Some(RuleSet::Hecras70),
            TwoDEquations::DiffusionWave,
            MKL21,
            Options::default(),
            true,
            &mut f,
        );
        assert!(!is_refused(&f[0]));
    }

    fn ruleset_66() -> Vec<Feature> {
        vec![refuse(
            RULESET_66,
            "HEC-RAS 6.6 September 2024",
            "2D 6.6 qualification",
        )]
    }

    #[test]
    fn ruleset_66_is_refused_by_default_and_on_coupled_plans() {
        let mut f = ruleset_66();
        let got = two_d_ruleset(
            Some(RuleSet::Hecras66),
            SWE,
            MKL26,
            Options::default(),
            true,
            &mut f,
        );
        assert_eq!(got, None);
        assert!(is_refused(&f[0]));
        assert!(f[0].detail.contains("--allow-unqualified-ruleset"));

        let opt_in = Options {
            allow_unqualified_ruleset: true,
            ..Default::default()
        };
        let mut f = ruleset_66();
        assert_eq!(
            two_d_ruleset(Some(RuleSet::Hecras66), SWE, MKL26, opt_in, false, &mut f),
            None
        );
        assert!(is_refused(&f[0]), "coupled 1D + 2D stays 7.0-only");
    }

    #[test]
    fn ruleset_66_opt_in_admits_2d_only_and_is_recorded() {
        let opt_in = Options {
            allow_unqualified_ruleset: true,
            ..Default::default()
        };
        let mut f = ruleset_66();
        let got = two_d_ruleset(Some(RuleSet::Hecras66), SWE, MKL26, opt_in, true, &mut f);
        assert_eq!(got, Some(RULESET_66));
        assert!(!is_refused(&f[0]));
        assert!(f[0].detail.contains("admitted unqualified"));
        // The admitted key must survive the default-deny pass on the 2D path.
        let mut allowed = COMMON_OK.to_vec();
        allowed.extend(got);
        deny_unqualified(&mut f, &allowed, "test");
        assert_eq!(f.len(), 1);
    }

    #[test]
    fn ruleset_70_is_common_and_untouched() {
        assert!(COMMON_OK.contains(&"ruleset.hecras_7_0"));
        let mut f = vec![ok("ruleset.hecras_7_0", "HEC-RAS 7.0.2 October 2026")];
        let opt_in = Options {
            allow_unqualified_ruleset: true,
            ..Default::default()
        };
        assert_eq!(
            two_d_ruleset(Some(RuleSet::Hecras70), SWE, MKL26, opt_in, true, &mut f),
            None
        );
        assert!(!is_refused(&f[0]));
    }

    #[test]
    fn unqualified_feature_opt_in_is_per_key() {
        let none = Options::default();
        assert!(!none.admits_unqualified(route::UNQUALIFIED_RAIN));
        let rain = Options {
            allow_unqualified_rain: true,
            ..Default::default()
        };
        assert!(rain.admits_unqualified(route::UNQUALIFIED_RAIN));
        assert!(!rain.admits_unqualified(route::UNQUALIFIED_ADAPTIVE));
        assert!(!rain.admits_unqualified("geometry.2d_reference_output"));
        assert_eq!(
            UNQUALIFIED_FEATURE_KEYS,
            ["event.2d_rainfall", "plan.2d_adaptive_time_step"]
        );
    }
}
