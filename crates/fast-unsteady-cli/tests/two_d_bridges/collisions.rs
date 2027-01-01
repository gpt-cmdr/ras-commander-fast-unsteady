//! Startup cases on the synthetic two-row channel. All cell numbers are zero-based.
use super::*;
use fast_unsteady_2d::model::Model;
use fast_unsteady_bundle::Bundle;

const LINE: &str = channel::INTERNAL_LINE_KEY;
const SAME: &str = "geometry.same_mesh_experimental";
const RULES: [(&str, Written); 2] = [("6.6", Written::Hecras66), ("7.0", Written::Hecras70)];

fn crossing() -> Placed<'static> {
    Placed {
        name: NAME,
        column: COLUMN,
        upstream: UPSTREAM,
        downstream: DOWNSTREAM,
        ends: [200.0, 0.0],
        rows: &[1, 0],
    }
}

fn flags(rules: &str) -> [&str; 8] {
    [
        "--ruleset",
        rules,
        ALLOW[0],
        KEY,
        ALLOW[0],
        LINE,
        ALLOW[0],
        SAME,
    ]
}

fn runs(plan: &Path, rules: &str) {
    let out = plan.with_file_name("accepted.hdf");
    let done = solve(plan, &out, &flags(rules));
    assert!(
        matches!(done.code, Some(0 | 4)),
        "{} {}",
        done.report,
        done.stderr
    );
    assert!(!saved(&out).variables.is_empty());
}

fn refused(plan: &Path, rules: &str) -> String {
    let out = plan.with_file_name("refused.hdf");
    let done = solve(plan, &out, &flags(rules));
    assert_eq!(done.code, Some(3), "{} {}", done.report, done.stderr);
    assert!(!out.exists());
    let check = |report: &Value| {
        let refusals = report["refusals"].as_array().unwrap();
        assert_eq!(refusals.len(), 1, "{report}");
        assert_eq!(refusals[0]["key"], KEY, "{report}");
        assert!(!report.to_string().contains("this route was not built"));
        let detail = refusals[0]["detail"].as_str().unwrap();
        assert!(
            detail.contains("internal flow boundary") && detail.contains("Mesh"),
            "{detail}"
        );
        detail.to_owned()
    };
    let detail = check(&done.report);
    // Neither the automatic warning trial nor an all-keys probe can waive this refusal.
    let result = common::cli()
        .args([
            "capabilities",
            text(plan),
            "--all-solvers",
            "--ruleset",
            rules,
        ])
        .output()
        .unwrap();
    let report: Value = serde_json::from_slice(&result.stdout)
        .unwrap_or_else(|_| panic!("{}", String::from_utf8_lossy(&result.stderr)));
    let rows = report["solvers"].as_array().unwrap();
    assert!(!rows.is_empty());
    for row in rows {
        assert_eq!(row["status"], "refused", "{row}");
        assert_eq!(row["reason_key"], KEY, "{row}");
        assert_eq!(check(row), detail);
    }
    detail
}

#[test]
fn deck_refuses_zero_flow_even_without_drag_and_approach_samples_run() {
    let scratch = Scratch::new("deck-line");
    for (rules, written) in RULES {
        let plan = bridges_with(&scratch.path(rules), written, &[crossing()], |file| {
            channel::internal_lines_with_intervals(
                file,
                &[("Source", 0., 200.)],
                &[(3, 0., 100.), (4, 100., 200.)],
            );
        });
        let detail = refused(&plan, rules);
        assert!(
            detail.contains(r#"cell 4: "Crossing" — internal flow line "Source""#),
            "{detail}"
        );
        assert!(!detail.contains("cell 3:"));
        let bundle = Bundle::open(&plan, None).unwrap();
        for drag in [true, false] {
            let err = Model::read_bridge_trial(&bundle, drag).err().unwrap();
            assert_eq!(err, format!("{KEY}: {detail}"));
        }
        for (tag, cells) in [("us", UPSTREAM), ("ds", DOWNSTREAM)] {
            let plan = bridges_with(
                &scratch.path(&format!("{rules}-{tag}")),
                written,
                &[crossing()],
                |file| {
                    channel::internal_lines_with_intervals(
                        file,
                        &[("Approach", 5., 200.)],
                        &[(cells[0], 0., 100.), (cells[1], 100., 200.)],
                    );
                },
            );
            runs(&plan, rules);
        }
    }
}

#[test]
fn shared_decks_run_but_list_every_owner_cell_and_source_on_conflict() {
    let scratch = Scratch::new("deck-owners");
    // Separate single-face centerlines, with cell 15 on both decks.
    let pair = [
        Placed {
            ends: [200., 60.],
            rows: &[1],
            ..crossing()
        },
        Placed {
            name: "Neighbor",
            column: 6,
            ends: [200., 60.],
            rows: &[1],
            ..crossing()
        },
    ];
    for (rules, written) in RULES {
        let plan = bridges(&scratch.path(rules), written, &pair);
        runs(&plan, rules);
        let plan = bridges_with(
            &scratch.path(&format!("{rules}-lines")),
            written,
            &pair,
            |file| {
                channel::internal_lines_with_intervals(
                    file,
                    &[("North", 1., 200.), ("South", 5., 200.)],
                    &[(15, 0., 100.), (14, 100., 200.)],
                );
            },
        );
        let detail = refused(&plan, rules);
        assert_eq!(
            detail.lines().skip(1).collect::<Vec<_>>(),
            [
                r#"- area "Mesh", cell 14: "Crossing" — internal flow line "North", internal flow line "South""#,
                r#"- area "Mesh", cell 15: "Crossing", "Neighbor" — internal flow line "North", internal flow line "South""#,
            ]
        );
    }
}

#[test]
fn a_wide_deck_reaches_an_approach_line_and_displaces_the_unbuilt_route_marker() {
    use Field::{Float, Int};
    let scratch = Scratch::new("wide-deck");
    for (rules, written) in RULES {
        let plan = bridges_with(&scratch.path(rules), written, &[crossing()], |file| {
            // Add a deck member outside both centerline side lists.
            let rows = [3, 4, 5, 14, 15]
                .map(|cell| vec![Int(0), Int(0), Int(cell), Float(130.), Float(120.)]);
            let deck = file
                .datasets
                .iter_mut()
                .find(|d| d.name.ends_with("/2DBR Cells"))
                .unwrap();
            *deck = table(
                "2DBR Cells",
                &[
                    "Structure ID",
                    "Mesh ID",
                    "Cell Index",
                    "High Chord",
                    "Low Chord",
                ],
                &rows,
            );
            channel::internal_lines_with_intervals(file, &[("OnDeck", 1., 100.)], &[(3, 0., 100.)]);
            // This region would normally leave a provisional refusal when no route is built.
            file.datasets.push(i32_dataset(
                "Geometry/Land Cover (Manning's n)/Attributes",
                &[1],
                &[0],
                vec![],
            ));
        });
        let detail = refused(&plan, rules);
        assert!(
            detail.contains("cell 3:") && detail.contains("OnDeck"),
            "{detail}"
        );
    }
}

#[test]
fn a_derived_deck_uses_the_same_rule() {
    let scratch = Scratch::new("deck-derived");
    for (rules, _) in RULES {
        let plan = bridges_with(
            &scratch.path(rules),
            Written::Hecras641,
            &[crossing()],
            |file| {
                channel::internal_lines_with_intervals(
                    file,
                    &[("Source", 5., 100.)],
                    &[(4, 0., 100.)],
                );
            },
        );
        assert!(refused(&plan, rules).contains("cell 4:"));
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Crest {
    Weir,
    Domain,
    Gate,
    Culvert,
}

fn opening(file: &mut File, crest: Crest, ends: [i32; 2]) {
    use Field::{Float, Int, Text};
    let (folder, id, group, member) = match crest {
        Crest::Gate => {
            file.datasets.push(table(
                "Gate Groups/Attributes",
                &[
                    "Structure ID",
                    "Name",
                    "Method",
                    "Head Reference",
                    "Height",
                    "Width",
                    "Invert",
                    "Sluice Coef",
                    "Orifice Coef",
                    "Weir Coef",
                    "Use Momentum",
                    "Use Rehbok",
                    "Use Kindsvater Carter",
                    "Spillway Shape",
                    "User Curve Set",
                ],
                &[vec![
                    Int(1),
                    Text("Sluice"),
                    Int(0),
                    Int(0),
                    Float(2.),
                    Float(1.),
                    Float(99.),
                    Float(0.6),
                    Float(0.8),
                    Float(2.6),
                    Int(0),
                    Int(0),
                    Int(0),
                    Text("Broad Crested"),
                    Text(""),
                ]],
            ));
            (
                "Gate Groups/Openings",
                "Opening ID",
                "Gate Group ID",
                "Panel",
            )
        }
        Crest::Culvert => {
            file.datasets.push(table(
                "Culvert Groups/Attributes",
                &[
                    "Structure ID",
                    "Name",
                    "Span",
                    "Rise",
                    "Mann Top",
                    "US Invert",
                    "DS Invert",
                    "Length",
                    "Entrance Loss",
                    "Exit Loss",
                    "Barrels",
                    "Shape",
                    "Chart",
                    "Scale",
                    "Depth for Bottom Mann",
                    "Depth Blocked",
                ],
                &[vec![
                    Int(1),
                    Text("Pipe"),
                    Float(1.),
                    Float(1.),
                    Float(0.013),
                    Float(99.),
                    Float(99.),
                    Float(20.),
                    Float(0.5),
                    Float(1.),
                    Int(1),
                    Int(1),
                    Int(1),
                    Int(1),
                    Float(0.),
                    Float(0.),
                ]],
            ));
            (
                "Culvert Groups/Barrels",
                "Barrel ID",
                "Culvert Group ID",
                "Barrel",
            )
        }
        _ => return,
    };
    file.datasets.push(table(
        &format!("{folder}/Attributes"),
        &[
            "Structure ID",
            group,
            "Name",
            "Station",
            "US Station",
            "DS Station",
        ],
        &[vec![
            Int(1),
            Int(0),
            Text(member),
            Float(150.),
            Float(150.),
            Float(150.),
        ]],
    ));
    for (side, cell) in ["Upstream", "Downstream"].into_iter().zip(ends) {
        file.datasets.push(table(
            &format!("{folder}/{side} Cells"),
            &[
                "Structure ID",
                id,
                "Cell Index",
                "Station Start",
                "Station End",
            ],
            &[vec![Int(1), Int(0), Int(cell), Float(0.), Float(1.)]],
        ));
    }
}

// A second chain across the channel. Both rows share the crest, but only
// the lower row has a gate or barrel station.
fn connection(dir: &Path, column: usize, crest: Crest, ends: [i32; 2]) -> PathBuf {
    use Field::{Float, Int, Text};
    let plan = bridges_with(dir, Written::Hecras66, &[crossing()], |file| {
        file.group_attrs
            .iter_mut()
            .find(|(path, _)| path == channel::PARAMETERS)
            .unwrap()
            .1
            .extend([
                attr_f32("1D-2D Weir Flow Submergence Decay Exponent", 1.0),
                attr_f32("1D-2D Flow Tolerance", 1.0),
                attr_i32("1D-2D Maximum Iterations", 0),
            ]);
        let (columns, bridge): (Vec<_>, Vec<_>) = attributes(NAME, 1).into_iter().unzip();
        let link = attributes("Spill", 2)
            .into_iter()
            .map(|(column, value)| match column {
                "Mode" => Text("Weir/Gate/Culverts"),
                "Use 2D for Overflow" => Int(i32::from(crest != Crest::Weir)),
                "Gate Groups" => Int(i32::from(crest == Crest::Gate)),
                "Culvert Groups" => Int(i32::from(crest == Crest::Culvert)),
                "Use WS for Weir Reference" => Int(1),
                "Weir Min Elevation" => Float(101.),
                _ => value,
            })
            .collect();
        let rows = file
            .datasets
            .iter_mut()
            .find(|d| d.name == format!("{ROOT}/Attributes"))
            .unwrap();
        *rows = table("Attributes", &columns, &[bridge, link]);
        opening(file, crest, ends);
    });
    let path = dir.join("Channel.x01");
    let original = std::fs::read_to_string(&path).unwrap();
    let (prefix, bridge) = original.split_at(original.find("Conn  32").unwrap());
    let mut section = format!(
        "{prefix}Section - Storage Area Connection Data\n{bridge}Section - XS Manning's/Roughness Data\n"
    );
    let domain = if crest == Crest::Weir { "F" } else { "T" };
    section += &format!("Conn   6                                                        Spill
       {domain}     2.6     .98       F              20       F       F       F       F
     2.6       2       T       4               T       1       F     .02       F       F       F       F                      20               F       T       1
       T       1       F       0       F       F       F       0       0       F       3       3       {domain}
");
    for col in [column - 1, column] {
        for row in (0..=2).rev() {
            section += &format!("{:>8}{:>8}", point(column, row), (2 - row) * 100);
        }
        section += &format!("\n{:>8}{:>8}\n", cell(col, 1), cell(col, 0));
    }
    section += "       0     101     200     101\n 3.4E+38\nSection - Gate Data\nSection - Pump Station Data\n";
    std::fs::write(path, section).unwrap();
    if crest == Crest::Gate {
        let path = dir.join("Channel.b01");
        let mut schedule = std::fs::read_to_string(&path).unwrap();
        schedule += "\nNumber of Gate Groups and Internal Boundaries with Gates
       1       2       1       0
Time Series of Gate Opening Data for:Spill
       2       1       T       F       F
Gate:Sluice
       2
       0       1       2       1
";
        std::fs::write(path, schedule).unwrap();
    }
    plan
}

#[test]
fn both_full_sides_count_except_for_a_pure_domain_crest() {
    let scratch = Scratch::new("deck-crest");
    for (rules, _) in RULES {
        let plan = connection(&scratch.path(rules), 4, Crest::Domain, [3, 4]);
        runs(&plan, rules);
        for crest in [Crest::Weir, Crest::Gate, Crest::Culvert] {
            for (column, shared) in [(4, 4), (6, 5)] {
                let dir = scratch.path(&format!("{rules}-{crest:?}-{column}"));
                let plan = connection(&dir, column, crest, [cell(column - 1, 0), cell(column, 0)]);
                let detail = refused(&plan, rules);
                assert_eq!(detail.lines().count(), 3, "{detail}");
                for cell in [shared, shared + LONG] {
                    assert!(
                        detail.contains(&format!(
                            r#"cell {cell}: "Crossing" — SA/2D connection "Spill""#
                        )),
                        "{detail}"
                    );
                }
            }
        }
    }
}

#[test]
fn either_remote_end_can_be_the_only_collision() {
    let scratch = Scratch::new("deck-endpoint");
    for (rules, _) in RULES {
        for (crest, name) in [(Crest::Gate, "Panel"), (Crest::Culvert, "Barrel")] {
            for (side, ends) in [("Upstream", [4, 8]), ("Downstream", [7, 4])] {
                let dir = scratch.path(&format!("{rules}-{crest:?}-{side}"));
                let plan = connection(&dir, 8, crest, ends);
                let detail = refused(&plan, rules);
                assert_eq!(detail.lines().count(), 2, "{detail}");
                for part in ["cell 4:", NAME, "Spill", name, side] {
                    assert!(detail.contains(part), "{detail}");
                }
            }
        }
    }
}
