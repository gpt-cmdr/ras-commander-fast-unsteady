//! What no solver runs of a 2D plan that HEC-RAS has not prepared yet.
//!
//! HEC-RAS can take hours to prepare a large plan, and only the prepared plan can be assessed in
//! full. This looks at what is there before: the text of the plan and of its flow file, and the
//! geometry HDF that RAS Mapper keeps beside the geometry. It applies the rules of
//! [`super::precheck`] to them and reports the refusals that no opt-in waives.
//!
//! It never says that a plan can run. What only the preparation settles counts in the plan's favour,
//! and [`Early::not_checked`] says what was not looked at. See `docs/early-check.md`.

use super::*;
use crate::same_mesh::{self, PlanContext};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// The answer about one plan.
#[derive(Debug, Default)]
pub struct Early {
    /// What no solver runs, whatever is opted in to.
    pub refusals: Vec<Refusal>,
    /// What could not be looked at, and why.
    pub not_checked: Vec<String>,
    /// The geometry HDF that was read.
    pub geometry_hdf: Option<PathBuf>,
    /// The geometry was edited after its HDF was written, so the HDF may not show it as it is.
    pub geometry_edited_since: bool,
    /// The rules that were applied.
    pub ruleset: Option<RuleSet>,
}

/// What the text of a plan says that the rules ask for.
#[derive(Debug, Default, PartialEq)]
struct PlanText {
    /// `6.10`
    version: String,
    /// `g01`
    geometry: String,
    /// `u01`
    flow: String,
    courant: bool,
    /// The `UNET D2 Equation` of the plan, and those of areas by name.
    equation: Option<String>,
    of_area: HashMap<String, String>,
}

impl PlanText {
    fn read(text: &str) -> Self {
        let mut out = Self::default();
        let mut area = None;
        for line in text.lines() {
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            let value = value.trim();
            match key.trim() {
                "Program Version" => out.version = value.into(),
                "Geom File" => out.geometry = value.into(),
                "Flow File" => out.flow = value.into(),
                "Computation Time Step Use Courant" => out.courant = value == "-1",
                // What follows is of this area. What came before it is of areas without an entry.
                "UNET D2 Name" => area = Some(value.to_owned()),
                "UNET D2 Equation" => match &area {
                    Some(area) => {
                        out.of_area.insert(area.clone(), value.into());
                    }
                    None => out.equation = Some(value.into()),
                },
                _ => {}
            }
        }
        out
    }

    /// The equation set of an area, or why it is not known here.
    fn equations(&self, area: &str) -> Result<&'static str, String> {
        let code = self.of_area.get(area).or(self.equation.as_ref());
        match code.map(String::as_str) {
            Some("0") => Ok("Diffusion Wave"),
            Some("1") => Ok("SWE-ELM"),
            Some(code) => Err(format!("the equation set {code:?} of {area}")),
            // HEC-RAS computes a plan that does not say with diffusion wave.
            None if self.of_area.is_empty() => Ok("Diffusion Wave"),
            None => Err(format!(
                "the equation set of {area}, which the plan does not name"
            )),
        }
    }
}

/// Whether a flow file puts precipitation on the 2D areas.
fn rains(flow: &str) -> bool {
    flow.lines()
        .filter_map(|l| l.split_once('='))
        .any(|(k, v)| {
            let k = k.trim();
            k == "Precipitation Hydrograph" || (k == "Precipitation Mode" && v.trim() == "Enable")
        })
}

fn text(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn file_name(path: &Path) -> String {
    let name = path.file_name().unwrap_or_default();
    name.to_string_lossy().into_owned()
}

/// Looks at a plan by its text file (`Model.p01`). `ruleset` is the release that will prepare it;
/// without one it is the release the plan was saved in, or 6.6 when that is older.
pub fn check(plan: &Path, ruleset: Option<RuleSet>) -> Result<Early, String> {
    let plan_text = PlanText::read(&text(plan)?);
    if plan_text.geometry.is_empty() {
        return Err(format!(
            "{} is not a HEC-RAS plan file: it names no geometry",
            plan.display()
        ));
    }
    let ruleset = ruleset.unwrap_or(if plan_text.version.starts_with('7') {
        RuleSet::Hecras70
    } else {
        RuleSet::Hecras66
    });
    let mut out = Early {
        ruleset: Some(ruleset),
        ..Early::default()
    };
    let geometry = plan.with_extension(&plan_text.geometry);
    let hdf = plan.with_extension(format!("{}.hdf", plan_text.geometry));
    if !hdf.is_file() {
        out.not_checked
            .push(format!("the geometry: there is no {} yet", file_name(&hdf)));
        return Ok(out);
    }
    let written = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    out.geometry_edited_since = written(&geometry)
        .zip(written(&hdf))
        .is_some_and(|(text, hdf)| text > hdf);
    let rain = match text(&plan.with_extension(&plan_text.flow)) {
        Ok(flow) => rains(&flow),
        // Without rain more plans can run.
        Err(_) => {
            out.not_checked
                .push("rain: the flow file cannot be read".into());
            false
        }
    };
    match H5::open(&hdf).and_then(|h5| geometry_refusals(&h5, &plan_text, rain, ruleset)) {
        Ok((refusals, not_checked)) => {
            out.refusals = refusals;
            out.not_checked.extend(not_checked);
        }
        Err(e) => out.not_checked.push(format!(
            "the geometry: {} cannot be read: {e}",
            file_name(&hdf)
        )),
    }
    out.geometry_hdf = Some(hdf);
    Ok(out)
}

fn geometry_refusals(
    h5: &H5,
    plan: &PlanText,
    rain: bool,
    ruleset: RuleSet,
) -> Result<(Vec<Refusal>, Vec<String>), String> {
    let count = |path: &str| -> Result<u64, String> {
        Ok(h5
            .shape(path)?
            .and_then(|s| s.first().copied())
            .unwrap_or(0))
    };
    let mut out = Vec::new();
    let mut not_checked = Vec::new();
    let areas = h5.members("Geometry")?.0;
    if !areas.iter().any(|g| g == "2D Flow Areas") {
        not_checked.push("a plan without 2D flow areas: HEC-RAS prepares it quickly".into());
        return Ok((out, not_checked));
    }
    let areas = h5.members("Geometry/2D Flow Areas")?.0;
    let mut equations = Vec::new();
    for area in &areas {
        match plan.equations(area) {
            Ok(set) => equations.push(set.to_owned()),
            Err(unknown) => not_checked.push(unknown),
        }
    }
    equations.sort();
    equations.dedup();
    if equations.len() > 1 {
        out.push(refusal(
            "plan.2d_equation_set",
            format!("mixed per-area equation sets {equations:?}"),
            "P4",
        ));
    }
    let two_d_only = count("Geometry/Cross Sections/Attributes")? == 0;
    // An equation set that is not known here does not speak against the connections.
    let known = equations.len() == 1 && not_checked.is_empty();
    let context = PlanContext {
        equation_sets: if known {
            equations.clone()
        } else {
            vec!["Diffusion Wave".into()]
        },
        two_d_only,
        ruleset,
    };
    let version = h5.attrs("")?;
    let version = version.get("File Version").and_then(Value::as_text);
    let written_by = version.and_then(RuleSet::from_file_version);
    match same_mesh::refused_before_preparation(h5, &context, written_by) {
        Ok((found, unread)) => {
            let refused = found.into_iter();
            out.extend(refused.map(|c| refusal(c.key(), c.detail(), "P4")));
            not_checked.extend(unread.map(|e| format!("the outlet rating curves: {e}")));
        }
        Err(e) => not_checked.push(format!("the SA/2D connections: {e}")),
    }
    if known {
        let context = InfiltrationContext {
            two_d_only,
            diffusion_wave: equations == ["Diffusion Wave"],
            areas: areas.len() as u64,
            courant: plan.courant,
            rain,
        };
        match area_infiltration(h5) {
            Ok(layers) => out.extend(losses(layers, context, &equations, ruleset)),
            Err(e) => not_checked.push(format!("the infiltration and impervious layers: {e}")),
        }
    }
    Ok((out, not_checked))
}

/// The refusals of the infiltration and impervious layers. Which members and properties a layer has
/// is for the preparation to say, so each method counts as complete. That the flow file shows no
/// rain is only used in the plan's favour: no layer is refused for the lack of it.
fn losses(
    layers: Vec<AreaInfiltration>,
    mut context: InfiltrationContext,
    equations: &[String],
    ruleset: RuleSet,
) -> Vec<Refusal> {
    let mut layers: Vec<_> = layers.into_iter().map(complete).collect();
    if !context.rain {
        layers.retain(|layer| {
            !inert_without_precipitation(layer, &context, equations, Some(ruleset))
        });
        context.rain = true;
    }
    let mut losses = infiltration_refusals_with(&layers, &context, true);
    if equations == ["SWE-ELM"] && ruleset == RuleSet::Hecras70 {
        tag_swe_curve_number(&layers, &context, &mut losses);
    }
    losses.retain(|loss| loss.gate.is_none());
    losses
}

/// A layer as the preparation writes it when all goes well, by its method.
fn complete(mut area: AreaInfiltration) -> AreaInfiltration {
    use crate::infiltration::{
        CURVE_NUMBER_DATASETS, DEFICIT_CONSTANT_DATASETS, GREEN_AMPT_DATASETS,
        PERCENT_IMPERVIOUS_DATASETS, RESET_PROPERTY,
    };
    let all = |names: &[&str]| -> Vec<String> { names.iter().map(|n| (*n).into()).collect() };
    if area.impervious.is_some() {
        area.impervious = Some(all(&PERCENT_IMPERVIOUS_DATASETS));
    }
    if let Some(members) = &area.layer {
        let named = |words: &[&str]| members.iter().any(|m| words.iter().any(|w| m.contains(w)));
        let (datasets, properties) = if named(&["Curve Number"]) {
            let mut with = CURVE_NUMBER_DATASETS.to_vec();
            with.push("Properties");
            with.sort_unstable();
            (all(&with), vec![RESET_PROPERTY.into()])
        } else if named(&["Deficit", "Percolation"]) {
            (all(&DEFICIT_CONSTANT_DATASETS), Vec::new())
        } else if named(&["Suction", "Conductivity", "Soil Water"]) {
            (all(&GREEN_AMPT_DATASETS), Vec::new())
        } else {
            return area;
        };
        (area.layer, area.properties) = (Some(datasets), properties);
    }
    area
}

#[cfg(test)]
mod tests {
    use super::*;
    use fast_unsteady_h5::build::{F32, I32, compound_type, contiguous, f32_dataset};
    use fast_unsteady_h5::{File, H5Type, write_new};
    use std::time::Duration;

    const DIFFUSION_WAVE: &str = "UNET D2 Equation= 0";
    const SWE_ELM: &str = "UNET D2 Equation= 1";
    const RAIN: &str = "Precipitation Mode=Enable\n";

    /// A 2D-only geometry with these areas and nothing else.
    fn areas(names: &[&str]) -> File {
        let mut file = File::default();
        for path in ["Geometry", "Geometry/2D Flow Areas"] {
            file.group_attrs.push((path.into(), Vec::new()));
        }
        for name in names {
            let path = format!("Geometry/2D Flow Areas/{name}");
            file.group_attrs.push((path, Vec::new()));
        }
        file
    }

    /// Adds a loss layer of one area with these per-cell datasets.
    fn layer(file: &mut File, area: &str, group: &str, datasets: &[&str]) {
        let base = format!("Geometry/2D Flow Areas/{area}/{group}");
        file.group_attrs.push((base.clone(), Vec::new()));
        for name in datasets {
            let path = format!("{base}/{name}");
            file.datasets.push(f32_dataset(&path, &[1], &[0.0], vec![]));
        }
    }

    fn table(file: &mut File, path: &str, fields: &[(&str, H5Type)], row: &[&str]) {
        let mut data = Vec::new();
        for ((_, dtype), value) in fields.iter().zip(row) {
            let mut bytes = match dtype {
                H5Type::Int { .. } => value.parse::<i32>().unwrap().to_le_bytes().to_vec(),
                H5Type::Float { .. } => value.parse::<f32>().unwrap().to_le_bytes().to_vec(),
                _ => value.as_bytes().to_vec(),
            };
            bytes.resize(dtype.size() as usize, 0);
            data.extend(bytes);
        }
        file.datasets
            .push(contiguous(path, compound_type(fields), &[1], data));
    }

    /// Adds a connection from `Area` to the area `to`, as an old release writes it: without the
    /// columns that came later.
    fn connection(file: &mut File, to: &str, weir_shape: &str, gate_groups: &str) {
        const TEXT: H5Type = H5Type::Str { len: 24 };
        let group = "Geometry/Structures";
        file.group_attrs.push((group.into(), Vec::new()));
        let fields = [
            ("Type", TEXT),
            ("Mode", TEXT),
            ("US Type", TEXT),
            ("US SA/2D", TEXT),
            ("DS Type", TEXT),
            ("DS SA/2D", TEXT),
            ("Weir Shape", TEXT),
            ("Connection", TEXT),
            ("Use 2D for Overflow", I32),
            ("Gate Groups", I32),
        ];
        let row = [
            "Connection",
            "Weir/Gate/Culverts",
            "2D",
            "Area",
            "2D",
            to,
            weir_shape,
            "Dam",
            "1",
            gate_groups,
        ];
        table(file, &format!("{group}/Attributes"), &fields, &row);
    }

    fn gate(file: &mut File, method: &str) {
        let group = "Geometry/Structures/Gate Groups";
        file.group_attrs.push((group.into(), Vec::new()));
        let fields = [
            ("Structure ID", I32),
            ("Name", H5Type::Str { len: 16 }),
            ("Height", F32),
            ("Method", I32),
            ("Head Reference", I32),
        ];
        let row = ["0", "Gate #1", "10", method, "0"];
        table(file, &format!("{group}/Attributes"), &fields, &row);
    }

    /// A plan in a folder of its own, removed with it.
    struct Project(PathBuf);

    impl Project {
        fn new(name: &str, plan: &str, flow: &str, geometry: Option<&File>) -> Self {
            let dir = std::env::temp_dir().join(format!("fu-early-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let head = "Plan Title=T\r\nProgram Version=6.10\r\nGeom File=g02\r\nFlow File=u03\r\n";
            std::fs::write(dir.join("M.p01"), format!("{head}{plan}\r\n")).unwrap();
            std::fs::write(dir.join("M.u03"), flow).unwrap();
            std::fs::write(dir.join("M.g02"), "Geom Title=G\r\n").unwrap();
            if let Some(file) = geometry {
                write_new(file, &dir.join("M.g02.hdf")).unwrap();
            }
            Self(dir)
        }

        fn check(&self, ruleset: Option<RuleSet>) -> Early {
            check(&self.0.join("M.p01"), ruleset).unwrap()
        }
    }

    impl Drop for Project {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn keys(early: &Early) -> Vec<&str> {
        early.refusals.iter().map(|r| r.key).collect()
    }

    #[test]
    fn the_plan_text_says_what_the_rules_ask_for() {
        let text = "Program Version=6.10\r\nGeom File=g02\r\nFlow File=u03\r\n\
                    Computation Time Step Use Courant=-1\r\nUNET D2 Equation= 0 \r\n\
                    UNET D2 Name=Upper           \r\nUNET D2 Equation= 1 \r\n\
                    UNET D2 Name=Lower\r\nUNET D2 Equation= 7\r\n";
        let plan = PlanText::read(text);
        assert_eq!((&*plan.geometry, &*plan.flow), ("g02", "u03"));
        assert!(plan.courant && plan.version == "6.10");
        assert_eq!(plan.equations("Upper"), Ok("SWE-ELM"));
        assert_eq!(plan.equations("Another"), Ok("Diffusion Wave"));
        assert!(plan.equations("Lower").unwrap_err().contains("\"7\""));
        assert_eq!(PlanText::read("").equations("Any"), Ok("Diffusion Wave"));
        // Areas are named, and this one is not: that is not known here.
        let named = PlanText::read("UNET D2 Name=Upper\nUNET D2 Equation= 1\n");
        assert!(named.equations("Lower").is_err());
    }

    #[test]
    fn rain_is_read_from_the_flow_text() {
        assert!(rains(RAIN));
        assert!(rains(
            "Boundary Location=,,,,,Area\nPrecipitation Hydrograph= 25\n"
        ));
        assert!(!rains(
            "Precipitation Mode=Disable\nMet BC=Precipitation|Mode=Gridded\n"
        ));
    }

    #[test]
    fn what_is_not_there_is_not_checked() {
        let early = Project::new("no-hdf", SWE_ELM, "", None).check(None);
        assert!(early.refusals.is_empty() && early.geometry_hdf.is_none());
        assert!(early.not_checked[0].contains("M.g02.hdf"));
        // 1D reaches only.
        let mut file = File::default();
        let sections = "Geometry/Cross Sections".to_owned();
        file.group_attrs = vec![("Geometry".into(), Vec::new()), (sections, Vec::new())];
        let early = Project::new("1d", "", "", Some(&file)).check(None);
        assert!(early.refusals.is_empty());
        assert!(early.not_checked[0].contains("without 2D flow areas"));
        let project = Project::new("damaged", "", "", None);
        let plan = project.0.join("M.p01");
        std::fs::write(&plan, [0xA5u8; 300]).unwrap();
        assert!(
            check(&plan, None)
                .unwrap_err()
                .contains("not a HEC-RAS plan")
        );
        // A damaged HDF is not a reason to refuse the plan.
        let project = Project::new("damaged-hdf", "", "", None);
        std::fs::write(project.0.join("M.g02.hdf"), "not HDF").unwrap();
        let early = project.check(None);
        assert!(early.refusals.is_empty());
        assert!(early.not_checked[0].contains("cannot be read"));
    }

    #[test]
    fn the_release_and_the_age_of_the_geometry_are_reported() {
        let project = Project::new("age", "", "", Some(&areas(&["Area"])));
        let early = project.check(None);
        assert_eq!(early.ruleset, Some(RuleSet::Hecras66));
        assert!(keys(&early).is_empty() && early.not_checked.is_empty());
        let edited = std::fs::File::options()
            .append(true)
            .open(project.0.join("M.g02"))
            .unwrap();
        let hdf = std::fs::metadata(project.0.join("M.g02.hdf")).unwrap();
        let hdf = hdf.modified().unwrap();
        edited.set_modified(hdf - Duration::from_secs(60)).unwrap();
        assert!(!project.check(None).geometry_edited_since);
        edited.set_modified(hdf + Duration::from_secs(60)).unwrap();
        assert!(project.check(None).geometry_edited_since);
        let plan = project.0.join("M.p01");
        std::fs::write(&plan, "Geom File=g02\nProgram Version=7.02\n").unwrap();
        assert_eq!(project.check(None).ruleset, Some(RuleSet::Hecras70));
        let asked = project.check(Some(RuleSet::Hecras66));
        assert_eq!(asked.ruleset, Some(RuleSet::Hecras66));
    }

    #[test]
    fn connections_no_solver_runs_are_refused() {
        let found = |name: &str, plan: &str, file: &File| {
            let early = Project::new(name, plan, "", Some(file)).check(None);
            assert!(early.not_checked.is_empty(), "{:?}", early.not_checked);
            let detail = |r: Refusal| {
                assert_eq!(r.key, same_mesh::REFUSAL_KEY);
                r.detail
            };
            let details: Vec<String> = early.refusals.into_iter().map(detail).collect();
            details.join("|")
        };
        let mut overflow = areas(&["Area"]);
        connection(&mut overflow, "Area", "Broad Crested", "0");
        // The columns this table lacks speak for the plan.
        assert_eq!(found("dw", DIFFUSION_WAVE, &overflow), "");
        let detail = found("swe", SWE_ELM, &overflow);
        assert!(
            detail.contains("Dam") && detail.contains("SWE-ELM"),
            "{detail}"
        );
        let mut between = areas(&["Area", "Other"]);
        connection(&mut between, "Other", "Broad Crested", "0");
        assert_eq!(found("between", SWE_ELM, &between), "", "not this rule");
        for (name, method, refused) in [("sluice", "0", false), ("radial", "1", true)] {
            let mut gated = areas(&["Area"]);
            connection(&mut gated, "Area", "Broad Crested", "1");
            gate(&mut gated, method);
            let detail = found(name, DIFFUSION_WAVE, &gated);
            assert_eq!(detail.contains("non-sluice gate"), refused, "{detail}");
            assert_eq!(detail.is_empty(), !refused, "{detail}");
        }
    }

    /// What cannot be read is said, and takes nothing back that was found.
    #[test]
    fn a_part_that_cannot_be_read_leaves_the_rest_checked() {
        let mut file = areas(&["Area"]);
        connection(&mut file, "Area", "Broad Crested", "1");
        gate(&mut file, "1");
        // Numbers where HEC-RAS writes a table of names.
        layer(&mut file, "Area", "Infiltration", &["Properties"]);
        // An outlet rating curve without its values.
        let group = "Geometry/Structures/Outlet Rating Curves";
        file.group_attrs.push((group.into(), Vec::new()));
        let fields = [("Structure ID", I32), ("Is Flow", I32), ("Station", F32)];
        let path = format!("{group}/Attributes");
        table(&mut file, &path, &fields, &["0", "0", "10"]);
        let early = Project::new("part", DIFFUSION_WAVE, "", Some(&file)).check(None);
        assert_eq!(keys(&early), [same_mesh::REFUSAL_KEY]);
        let [curves, layers] = early.not_checked.as_slice() else {
            panic!("{:?}", early.not_checked)
        };
        assert!(curves.starts_with("the outlet rating curves: "), "{curves}");
        assert!(layers.starts_with("the infiltration and"), "{layers}");
    }

    #[test]
    fn mixed_equation_sets_are_refused_and_unknown_ones_are_not() {
        let plan = |lower: &str| {
            format!("UNET D2 Name=Area\n{SWE_ELM}\nUNET D2 Name=Lower\nUNET D2 Equation= {lower}")
        };
        let mut file = areas(&["Area", "Lower"]);
        connection(&mut file, "Area", "Broad Crested", "0");
        let early = Project::new("mixed", &plan("0"), "", Some(&file)).check(None);
        assert_eq!(keys(&early), ["plan.2d_equation_set"]);
        let early = Project::new("unknown", &plan("9"), "", Some(&file)).check(None);
        assert!(keys(&early).is_empty(), "{:?}", early.refusals);
        assert_eq!(early.not_checked.len(), 1);
    }

    #[test]
    fn loss_layers_no_permission_admits_are_refused() {
        const INFILTRATED: &str = "Infiltration";
        const COVERED: &str = "Percent Impervious";
        use RuleSet::{Hecras66, Hecras70};
        let keys_of = |name: &str, plan: &str, flow: &str, file: &File, rules: RuleSet| {
            let early = Project::new(name, plan, flow, Some(file)).check(Some(rules));
            let keys = early.refusals.iter().map(|r| r.key.to_string());
            keys.collect::<Vec<_>>()
        };
        // An impervious layer alone, as in the full check: inert on a dry plan, under 6.6 on
        // diffusion wave only.
        let mut covered = areas(&["Area"]);
        layer(&mut covered, "Area", COVERED, &["Percent Impervious"]);
        for (name, plan, flow, rules, refused) in [
            ("dry66", DIFFUSION_WAVE, "", Hecras66, false),
            ("dry66-swe", SWE_ELM, "", Hecras66, true),
            ("rain66", DIFFUSION_WAVE, RAIN, Hecras66, true),
            ("dry70", DIFFUSION_WAVE, "", Hecras70, false),
            ("dry70-swe", SWE_ELM, "", Hecras70, false),
            ("rain70", DIFFUSION_WAVE, RAIN, Hecras70, true),
        ] {
            let found = keys_of(name, plan, flow, &covered, rules);
            assert_eq!(found == [PERCENT_IMPERVIOUS], refused, "{name}: {found:?}");
            assert_eq!(found.is_empty(), !refused, "{name}: {found:?}");
        }
        // A curve-number layer runs with one area, whatever members the preparation still adds.
        let mut one = areas(&["Area"]);
        layer(&mut one, "Area", INFILTRATED, &["Curve Number"]);
        layer(&mut one, "Area", COVERED, &["Percent Impervious"]);
        let mut two = areas(&["Area", "Lower"]);
        layer(&mut two, "Area", INFILTRATED, &["Curve Number"]);
        for (name, flow) in [("cn-dry", ""), ("cn-rain", RAIN)] {
            assert!(keys_of(name, DIFFUSION_WAVE, flow, &one, Hecras66).is_empty());
            assert_eq!(
                keys_of(name, DIFFUSION_WAVE, flow, &two, Hecras66),
                [INFILTRATION]
            );
        }
        // Deficit and constant has an opt-in on a diffusion-wave plan with rain, and none under
        // SWE-ELM on 6.6. That a dry plan is refused too is left to the full check.
        let mut deficit = areas(&["Area"]);
        layer(&mut deficit, "Area", INFILTRATED, &["Maximum Deficit"]);
        for (name, flow) in [("dc-dry", ""), ("dc-rain", RAIN)] {
            assert!(keys_of(name, DIFFUSION_WAVE, flow, &deficit, Hecras66).is_empty());
            let swe = keys_of(name, SWE_ELM, flow, &deficit, Hecras66);
            assert_eq!(swe, [INFILTRATION_DEFICIT_CONSTANT]);
            assert!(keys_of(name, SWE_ELM, flow, &deficit, Hecras70).is_empty());
        }
    }
}
