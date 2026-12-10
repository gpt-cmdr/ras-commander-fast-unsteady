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

use fast_unsteady_2d::route;
use fast_unsteady_bundle::capability::{CapabilityReport, Feature, Support};
use fast_unsteady_bundle::{Bundle, hdf::Value};
use std::path::Path;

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
const TWO_D_ONLY_OK: &[&str] = &["plan.1d_finite_difference", "plan.1d_pardiso_solver"];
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

/// The refusal for a plan HDF that the results copy cannot reproduce (references,
/// variable-length types, external storage, null dataspaces, unsupported filters, or a header
/// field too small for an attribute or name), `None` when the copy can be made. Only metadata is
/// decoded; a failure decoding a dataset's values is still found after the solve. `solve` and
/// `capabilities` both use it, so they agree.
pub fn copy_refusal(hdf: &Path, route: Route) -> Option<Feature> {
    fast_unsteady_h5::image::preflight_passthrough(hdf, &["Results"])
        .err()
        .map(|e| {
            refuse(
                "input.plan_hdf_not_copyable",
                format!("{}: {e}", route.name()),
                "unknown",
            )
        })
}

/// Adds [`copy_refusal`] to the capability report of a plan that is otherwise supported (an
/// already refused plan is left as it is), and returns the report with its verdict and the route
/// the plan can take.
pub fn with_copy_check(
    mut report: CapabilityReport,
    route: Option<Route>,
    hdf: &Path,
) -> (CapabilityReport, Option<Route>) {
    let Some(found) = route else {
        return (report, route);
    };
    match copy_refusal(hdf, found) {
        Some(refusal) => {
            report.features.push(refusal);
            (finish(report), None)
        }
        None => (report, route),
    }
}

/// The capability report the CLI acts on, and the route when the plan is supported.
pub fn assess(b: &Bundle) -> Result<(CapabilityReport, Option<Route>), String> {
    assess_for_solver(b, None)
}

/// Like [`assess`], accounting for an explicitly requested `--solver` (for example, `amg` is
/// always compiled in for 2D SPD plans even when neither `faer` nor `mkl-link` is enabled).
pub fn assess_for_solver(
    b: &Bundle,
    requested_solver: Option<&str>,
) -> Result<(CapabilityReport, Option<Route>), String> {
    let mut report = fast_unsteady_bundle::capability::assess(b)?;
    let route = if has_2d(b)? {
        two_d(b, &mut report.features, requested_solver)?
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

fn two_d(
    b: &Bundle,
    features: &mut Vec<Feature>,
    requested_solver: Option<&str>,
) -> Result<Option<Route>, String> {
    let two_d_only = b
        .summary
        .plan_parameters
        .get("2D Only")
        .and_then(Value::as_text)
        == Some("True");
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
    let mut pre: Vec<Feature> = route::precheck(b)?
        .into_iter()
        .map(|r| refuse(r.key, r.detail, r.planned))
        .collect();
    let requested_backend = requested_solver.and_then(route::Backend::parse);
    let solver_available = match requested_solver {
        Some(_) => requested_backend.is_some_and(route::Backend::available),
        None => route::Backend::default_available().is_some(),
    };
    if !solver_available {
        pre.push(refuse(
            "route.backend_unavailable",
            "this build has no 2D linear-solver backend (build with faer or mkl-link, or pass --solver amg)",
            "build",
        ));
    }
    // Build the model only when nothing else refuses the plan.
    let blocking = features.iter().any(|f| {
        is_refused(f)
            && !converts.contains(&f.key.as_str())
            && !structural.contains(&f.key.as_str())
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
            if let Some(refusal) =
                requested_backend.and_then(|b| route::solver_refusal(r.engine, b))
            {
                features.push(refuse(refusal.key, refusal.detail, refusal.planned));
            }
            features.push(ok(&format!("engine.{path}"), r.detail));
            result = Some(Route::TwoD(r.engine));
        }
        Some(Err(r)) => features.push(refuse(r.key, r.detail, r.planned)),
        None => {}
    }
    features.extend(pre);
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
        assert_eq!(route::Backend::parse("amg"), Some(route::Backend::Amg));
        assert_eq!(route::Backend::parse("skyline"), None);
    }

    #[test]
    fn swe_elm_capabilities_refuse_amg_and_admit_the_default() {
        let Some(path) = std::env::var_os("FAST_UNSTEADY_SWE_TRIAL_BUNDLE") else {
            eprintln!("set FAST_UNSTEADY_SWE_TRIAL_BUNDLE to run the SWE-ELM capabilities test");
            return;
        };
        let bundle = Bundle::open(std::path::Path::new(&path), None).unwrap();
        let (report, selected) = assess_for_solver(&bundle, Some("amg")).unwrap();
        assert!(!report.is_supported());
        assert_eq!(selected, None);
        let refusal = report
            .refusals()
            .find(|f| f.key == "solver.amg_route_unqualified")
            .expect("SWE-ELM AMG refusal");
        assert!(refusal.detail.contains("use the default solver"));
        assert!(matches!(&refusal.support, Support::Refused { planned } if planned == "P4b"));

        if route::Backend::default_available().is_some() {
            let (report, selected) = assess(&bundle).unwrap();
            assert!(report.is_supported(), "{:?}", report.features);
            assert_eq!(selected, Some(Route::TwoD(route::Engine::SweElm)));
        }
    }

    #[test]
    fn diffusion_wave_capabilities_admit_amg() {
        let Some(path) = std::env::var_os("FAST_UNSTEADY_DW_TRIAL_BUNDLE") else {
            eprintln!(
                "set FAST_UNSTEADY_DW_TRIAL_BUNDLE to run the diffusion-wave capabilities test"
            );
            return;
        };
        let bundle = Bundle::open(std::path::Path::new(&path), None).unwrap();
        let (report, selected) = assess_for_solver(&bundle, Some("amg")).unwrap();
        assert!(report.is_supported(), "{:?}", report.features);
        assert_eq!(selected, Some(Route::TwoD(route::Engine::DiffusionWave)));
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
}
