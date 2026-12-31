use super::*;

const HECRAS_7: RuleSet = RuleSet::Hecras70;
const HECRAS_6: RuleSet = RuleSet::Hecras66;

/// A `columns` x `rows` grid of square cells of `size` feet, lower left corner at the origin.
/// Vertical faces come first. Outside neighbours are ghost cells past the physical ones.
struct Grid {
    columns: usize,
    rows: usize,
    size: f64,
}

impl Grid {
    fn point(&self, column: usize, row: usize) -> usize {
        row * (self.columns + 1) + column
    }

    fn cell(&self, column: usize, row: usize) -> usize {
        row * self.columns + column
    }

    /// The face left of (`column`, `row`).
    fn vertical(&self, column: usize, row: usize) -> usize {
        row * (self.columns + 1) + column
    }

    /// The face below (`column`, `row`).
    fn horizontal(&self, column: usize, row: usize) -> usize {
        (self.columns + 1) * self.rows + row * self.columns + column
    }

    fn mesh(&self) -> MeshArrays {
        let (nx, ny) = (self.columns, self.rows);
        let mut centers: Vec<Point> = (0..nx * ny)
            .map(|cell| [cell % nx, cell / nx].map(|i| (i as f64 + 0.5) * self.size))
            .collect();
        let (mut face_points, mut face_cells) = (Vec::new(), Vec::new());
        let ghost = |centers: &mut Vec<Point>| {
            centers.push([0.0; 2]);
            centers.len() - 1
        };
        for row in 0..ny {
            for column in 0..=nx {
                face_points.push([self.point(column, row), self.point(column, row + 1)]);
                face_cells.push([
                    if column > 0 {
                        self.cell(column - 1, row)
                    } else {
                        ghost(&mut centers)
                    },
                    if column < nx {
                        self.cell(column, row)
                    } else {
                        ghost(&mut centers)
                    },
                ]);
            }
        }
        for row in 0..=ny {
            for column in 0..nx {
                face_points.push([self.point(column, row), self.point(column + 1, row)]);
                face_cells.push([
                    if row > 0 {
                        self.cell(column, row - 1)
                    } else {
                        ghost(&mut centers)
                    },
                    if row < ny {
                        self.cell(column, row)
                    } else {
                        ghost(&mut centers)
                    },
                ]);
            }
        }
        let mut mesh = MeshArrays {
            points: (0..=ny)
                .flat_map(|row| (0..=nx).map(move |column| [column, row]))
                .map(|at| at.map(|i| i as f64 * self.size))
                .collect(),
            face_points,
            face_cells,
            centers,
            cell_faces: (0..nx * ny)
                .map(|cell| {
                    let (column, row) = (cell % nx, cell / nx);
                    vec![
                        (self.horizontal(column, row), 1),
                        (self.vertical(column + 1, row), 1),
                        (self.horizontal(column, row + 1), -1),
                        (self.vertical(column, row), -1),
                    ]
                })
                .collect(),
            bent: BTreeMap::new(),
        };
        // HEC-RAS puts the center of a ghost cell at the middle of its perimeter face.
        for (points, cells) in mesh.face_points.iter().zip(&mesh.face_cells) {
            let [a, b] = points.map(|point| mesh.points[point]);
            for &cell in cells.iter().filter(|&&cell| cell >= nx * ny) {
                mesh.centers[cell] = scale(add(a, b), 0.5);
            }
        }
        mesh
    }

    /// Centerline along the bottom of `row`, over the columns `span`, upstream below it.
    fn chain(&self, row: usize, span: std::ops::Range<usize>) -> Vec<CenterlineFace> {
        span.map(|column| CenterlineFace {
            face: self.horizontal(column, row),
            points: [self.point(column, row), self.point(column + 1, row)],
            headwater_cell: self.cell(column, row - 1),
            tailwater_cell: self.cell(column, row),
        })
        .collect()
    }

    fn cells(&self, rows: std::ops::Range<usize>, columns: std::ops::Range<usize>) -> Vec<usize> {
        rows.flat_map(|row| columns.clone().map(move |column| self.cell(column, row)))
            .collect()
    }
}

const GRID: Grid = Grid {
    columns: 9,
    rows: 12,
    size: 50.0,
};
/// The centerline runs along the bottom of row 6 over columns 3 to 5.
const LINE: [Point; 2] = [[150.0, 300.0], [300.0, 300.0]];

fn straight_maps() -> StationMaps {
    StationMaps {
        faces: vec![0.0, 50.0, 100.0, 150.0],
        lengths: [150.0; 4],
    }
}

fn derive_on(
    line: &[Point],
    width: f64,
    distance: f64,
    maps: &StationMaps,
) -> Result<Layout, String> {
    let deck = Deck {
        centerline: line,
        width,
        upstream_distance: distance,
    };
    derive(&GRID.mesh(), &deck, &GRID.chain(6, 3..6), maps, HECRAS_7)
}

fn error(result: Result<Layout, String>) -> String {
    result.expect_err("a refusal")
}

fn sections(row: usize) -> Vec<Section> {
    (0..3)
        .map(|i| Section {
            cell: GRID.cell(3 + i, row),
            station: [50.0 * i as f32, 50.0 * (i + 1) as f32],
        })
        .collect()
}

#[test]
fn a_cell_beyond_a_snapped_end_must_extend_into_the_authored_span() {
    let cell = GRID.mesh().outline(GRID.cell(6, 5));
    for (end, expected) in [(299.996, false), (300.0, false), (300.015, true)] {
        let end = [end, 300.0];
        assert_eq!(overlaps_span(&cell, LINE[0], end), expected);
        assert_eq!(overlaps_span(&cell, end, LINE[0]), expected);
    }
}

#[test]
fn narrow_deck_is_the_centerline_cells_and_the_faces_between_them() {
    // Half width 10, sections 35 ft from the centerline: the rows on either side of it.
    let layout = derive_on(&LINE, 20.0, 25.0, &straight_maps()).unwrap();
    assert_eq!(layout.upstream, sections(5));
    assert_eq!(layout.downstream, sections(6));
    assert_eq!(layout.deck, GRID.cells(5..7, 3..6));
    let mut faces: Vec<usize> = (3..6).map(|c| GRID.horizontal(c, 6)).collect();
    faces.extend(
        [5, 6]
            .iter()
            .flat_map(|&r| [GRID.vertical(4, r), GRID.vertical(5, r)]),
    );
    faces.sort_unstable();
    assert_eq!(layout.faces, faces);
}

#[test]
fn approach_section_can_be_wider_than_the_connectivity_cells() {
    // Half width 10 plus 60 ft: the second row, whose cells the sidecar does not list.
    let layout = derive_on(&LINE, 20.0, 60.0, &straight_maps()).unwrap();
    assert_eq!(layout.upstream, sections(4));
    assert_eq!(layout.downstream, sections(7));
    assert_eq!(layout.deck, GRID.cells(5..7, 3..6));
}

#[test]
fn wide_deck_takes_the_cells_and_faces_inside_it() {
    // Half width 80: the centers 75 ft away are deck cells, the row edges 100 ft away are not.
    let layout = derive_on(&LINE, 160.0, 40.0, &straight_maps()).unwrap();
    assert_eq!(layout.deck, GRID.cells(4..8, 3..6));
    // Rows 4 to 7 with all four vertical faces each, the end faces included, and the three
    // interior face rows.
    let mut faces: Vec<usize> = (4..8)
        .flat_map(|row| (3..7).map(move |column| GRID.vertical(column, row)))
        .chain((5..8).flat_map(|row| (3..6).map(move |column| GRID.horizontal(column, row))))
        .collect();
    faces.sort_unstable();
    assert_eq!(layout.faces, faces);
}

#[test]
fn footprint_of_stored_deck_cells_is_the_derived_one() {
    // A HEC-RAS 6.6 geometry: the deck cells come from its table.
    let deck = Deck {
        centerline: &LINE,
        width: 160.0,
        upstream_distance: 40.0,
    };
    let (mesh, chain) = (GRID.mesh(), GRID.chain(6, 3..6));
    let derived = derive(&mesh, &deck, &chain, &straight_maps(), HECRAS_7).unwrap();
    let mut members: BTreeSet<usize> = derived.deck.iter().copied().collect();
    let faces = footprint(&mesh, &deck, &chain, &straight_maps(), &members, HECRAS_7);
    assert_eq!(faces, Ok(derived.faces));
    // A table without one of the centerline cells, a width that is no number, and other stations.
    let mut maps = straight_maps();
    maps.faces[1] = 55.0;
    assert!(footprint(&mesh, &deck, &chain, &maps, &members, HECRAS_7).is_err());
    let flat = Deck { width: 0.0, ..deck };
    assert!(footprint(&mesh, &flat, &chain, &straight_maps(), &members, HECRAS_7).is_err());
    members.remove(&chain[1].tailwater_cell);
    let message =
        footprint(&mesh, &deck, &chain, &straight_maps(), &members, HECRAS_7).unwrap_err();
    assert!(message.contains("is not a deck cell"), "{message}");
}

#[test]
fn the_66_footprint_is_the_centerline_and_the_faces_of_the_cells_centered_in_the_deck() {
    let (mesh, chain) = (GRID.mesh(), GRID.chain(6, 3..6));
    let centerline: Vec<usize> = (3..6).map(|c| GRID.horizontal(c, 6)).collect();
    // Half width 10: no cell center is in the deck. Half width 30: those of the rows on either
    // side are. Half width 80: two rows on either side.
    for (width, distance, rows) in [(20.0, 25.0, 6..6), (60.0, 10.0, 5..7), (160.0, 40.0, 4..8)] {
        let deck = Deck {
            centerline: &LINE,
            width,
            upstream_distance: distance,
        };
        let layout = derive(&mesh, &deck, &chain, &straight_maps(), HECRAS_6).unwrap();
        let mut faces: Vec<usize> = rows
            .clone()
            .flat_map(|row| (3..7).map(move |column| GRID.vertical(column, row)))
            .chain(
                (rows.start..rows.end + 1)
                    .flat_map(|row| (3..6).map(move |column| GRID.horizontal(column, row))),
            )
            .collect();
        faces.extend(&centerline);
        faces.sort_unstable();
        faces.dedup();
        assert_eq!(layout.faces, faces, "width {width}");
        // Everything else is as under the 7.0 rules, and the stored deck cells give the same faces.
        let other = derive(&mesh, &deck, &chain, &straight_maps(), HECRAS_7).unwrap();
        assert_ne!(other.faces, faces, "width {width}");
        assert_eq!(
            (&layout.upstream, &layout.downstream, &layout.deck),
            (&other.upstream, &other.downstream, &other.deck)
        );
        let members = layout.deck.iter().copied().collect();
        let stored = footprint(&mesh, &deck, &chain, &straight_maps(), &members, HECRAS_6);
        assert_eq!(stored, Ok(faces));
    }
}

#[test]
fn a_66_footprint_at_the_perimeter_is_refused() {
    // Half width 276: the rows down to the first, whose lower faces are the perimeter.
    let deck = Deck {
        centerline: &LINE,
        width: 552.0,
        upstream_distance: 10.0,
    };
    let chain = GRID.chain(6, 3..6);
    let message = error(derive(
        &GRID.mesh(),
        &deck,
        &chain,
        &straight_maps(),
        HECRAS_6,
    ));
    assert!(message.contains("perimeter face"), "{message}");
}

#[test]
fn footprint_band_reaches_two_percent_past_the_deck_edge() {
    let edge_row = |width: f64| {
        derive_on(&LINE, width, 30.0, &straight_maps())
            .map(|layout| layout.faces.contains(&GRID.horizontal(4, 5)))
    };
    // The face row 50 ft from the centerline, half widths 49.5, 48.5 and 49.05.
    assert_eq!(edge_row(99.0), Ok(true));
    assert_eq!(edge_row(97.0), Ok(false));
    assert!(
        edge_row(98.1)
            .unwrap_err()
            .contains("too close to the edge")
    );
}

#[test]
fn bent_centerline_cuts_outer_corners_and_joins_inner_ones() {
    let line = [[0.0, 0.0], [100.0, 0.0], [200.0, 20.0]];
    let turn = (0.2_f64).atan();
    let total = path_length(&line);
    let left = offset(&line, 30.0).unwrap();
    let right = offset(&line, -30.0).unwrap();
    assert_eq!((left.len(), right.len()), (3, 4));
    assert!((path_length(&left) - (total - 60.0 * (turn / 2.0).tan())).abs() < 1e-9);
    assert!((path_length(&right) - (total + 60.0 * (turn / 2.0).sin())).abs() < 1e-9);
    // Offsets that swallow a segment, and sharp turns, are refused.
    assert!(offset(&line, 1100.0).unwrap_err().contains("too short"));
    let sharp = [[0.0, 0.0], [100.0, 0.0], [90.0, 100.0]];
    assert!(offset(&sharp, 1.0).unwrap_err().contains("turns sharply"));
}

#[test]
fn face_center_near_a_face_end_is_the_midpoint() {
    // One long face from (0, 0) to (0, 100) beside a centerline along y = 0. The line between
    // the cell centers crosses it at `y`; the half width is 30.
    let answer = |y: f64| {
        let mesh = MeshArrays {
            points: vec![[0.0, 0.0], [0.0, 100.0]],
            face_points: vec![[0, 1]],
            face_cells: vec![[0, 1]],
            centers: vec![[-10.0, y], [10.0, y]],
            cell_faces: vec![Vec::new(), Vec::new()],
            bent: BTreeMap::new(),
        };
        in_band(&mesh, &[[-50.0, 0.0], [50.0, 0.0]], 30.0, 0)
    };
    assert_eq!(answer(20.0), Ok(true));
    assert_eq!(answer(40.0), Ok(false));
    assert_eq!(answer(4.0), Ok(false));
    assert_eq!(answer(-20.0), Ok(false));
    assert!(answer(8.0).is_err());
}

#[test]
fn geometry_that_disagrees_with_the_sidecar_is_refused() {
    let mut maps = straight_maps();
    maps.lengths[3] = 151.0;
    assert!(error(derive_on(&LINE, 20.0, 25.0, &maps)).contains("downstream approach section"));
    let mut maps = straight_maps();
    maps.faces[1] = 55.0;
    assert!(error(derive_on(&LINE, 20.0, 25.0, &maps)).contains("face point"));
    let mut maps = straight_maps();
    maps.faces.pop();
    assert!(error(derive_on(&LINE, 20.0, 25.0, &maps)).contains("face stations"));
    let unrelated = [[150.0, 400.0], [300.0, 400.0]];
    assert!(error(derive_on(&unrelated, 20.0, 25.0, &straight_maps())).contains("not nearest"));
    // A centerline drawn the other way.
    let reversed = [LINE[1], LINE[0]];
    assert!(error(derive_on(&reversed, 20.0, 25.0, &straight_maps())).contains("do not follow"));
}

#[test]
fn the_middle_face_alone_cannot_report_a_three_face_66_bridge() {
    let chain = GRID.chain(6, 3..6);
    let stored: Vec<_> = chain.iter().map(|f| f.face).collect();
    let middle = &chain[1..2];
    // Even with internally consistent stations the shortened chain misses both ends.
    let maps = StationMaps {
        faces: vec![0.0, 50.0],
        ..straight_maps()
    };
    assert_eq!(
        super::super::check_footprint(&stored, middle, &[], HECRAS_6),
        Ok(true)
    );
    assert!(
        check_centerline(&GRID.mesh(), &LINE, middle, &maps)
            .unwrap_err()
            .contains("not nearest to the centerline end")
    );
}

#[test]
fn matching_endpoints_do_not_justify_an_interior_detour() {
    // The sidecar goes north 100 or 50 ft, east 150 ft and back south. Its stations,
    // end snaps, face directions and cell lists all agree with that route.
    let vertical = |column, row, north: bool| {
        let mut points = [GRID.point(column, row), GRID.point(column, row + 1)];
        let mut cells = [GRID.cell(column, row), GRID.cell(column - 1, row)];
        if !north {
            points.reverse();
            cells.reverse();
        }
        CenterlineFace {
            face: GRID.vertical(column, row),
            points,
            headwater_cell: cells[0],
            tailwater_cell: cells[1],
        }
    };
    let mesh = GRID.mesh();
    let deck = Deck {
        centerline: &LINE,
        width: 20.0,
        upstream_distance: 25.0,
    };
    // On the shorter detour the authored line runs along the *opposite*
    // edge of the cells bordering the chain.
    for top in [8, 7] {
        let mut chain: Vec<_> = (6..top).map(|row| vertical(3, row, true)).collect();
        chain.extend(GRID.chain(top, 3..6));
        chain.extend((6..top).rev().map(|row| vertical(6, row, false)));
        let maps = StationMaps {
            faces: (0..=chain.len()).map(|i| i as f64 * GRID.size).collect(),
            ..straight_maps()
        };
        let members = chain.iter().flat_map(CenterlineFace::cells).collect();
        for rules in [HECRAS_7, HECRAS_6] {
            let message = error(derive(&mesh, &deck, &chain, &maps, rules));
            assert!(
                message.contains("interior face point"),
                "{rules:?}: {message}"
            );
            // A file with stored cell tables still needs the same check when
            // deriving just the footprint for another rule set.
            assert_eq!(
                footprint(&mesh, &deck, &chain, &maps, &members, rules),
                Err(message)
            );
        }
    }
}

#[test]
fn a_short_offset_chain_keeps_its_own_stations_through_interior_points() {
    // The chain snaps to (150, 300) through (300, 300). The authored line is
    // longer and 20 ft to the north, outside the narrow deck's half width.
    let deck = Deck {
        centerline: &[[140.0, 320.0], [315.0, 320.0]],
        width: 20.0,
        upstream_distance: 25.0,
    };
    let maps = StationMaps {
        lengths: [175.0; 4],
        ..straight_maps()
    };
    for rules in [HECRAS_7, HECRAS_6] {
        let chain = GRID.chain(6, 3..6);
        let layout = derive(&GRID.mesh(), &deck, &chain, &maps, rules).unwrap();
        assert!(chain.iter().all(|face| layout.faces.contains(&face.face)));
        assert_eq!(layout.upstream.last().unwrap().station[1], 175.0);
    }
}

/// A centerline of `line` whose sidecar chain is the single face below cell (4, 6).
fn on_one_face(line: &[Point], rules: RuleSet) -> Layout {
    let length = path_length(line);
    let maps = StationMaps {
        faces: vec![0.0, 50.0],
        lengths: [length; 4],
    };
    let deck = Deck {
        centerline: line,
        width: 20.0,
        upstream_distance: 25.0,
    };
    derive(&GRID.mesh(), &deck, &GRID.chain(6, 4..5), &maps, rules).unwrap()
}

#[test]
fn a_centerline_longer_than_its_single_face_keeps_its_own_sections() {
    // HEC-RAS 7.0.2, 6.6 and 6.4.1 all take this: the face runs from 200 to 250 ft, the centerline
    // from 190 to 265 ft. The approach sections have the length of the centerline.
    for rules in [HECRAS_7, HECRAS_6] {
        let layout = on_one_face(&[[190.0, 300.0], [265.0, 300.0]], rules);
        let section = |row: usize| -> Vec<Section> {
            [(3, [0.0, 10.0]), (4, [10.0, 60.0]), (5, [60.0, 75.0])]
                .map(|(column, station)| Section {
                    cell: GRID.cell(column, row),
                    station,
                })
                .to_vec()
        };
        assert_eq!(layout.upstream, section(5), "{rules:?}");
        assert_eq!(layout.downstream, section(6), "{rules:?}");
        assert_eq!(layout.deck, [GRID.cell(4, 5), GRID.cell(4, 6)], "{rules:?}");
        assert_eq!(layout.faces, [GRID.horizontal(4, 6)], "{rules:?}");
    }
}

#[test]
fn a_centerline_shorter_than_its_single_face_or_beside_it_is_derived() {
    let face = [GRID.horizontal(4, 6)];
    let short = on_one_face(&[[210.0, 300.0], [240.0, 300.0]], HECRAS_7);
    assert_eq!(short.faces, face);
    assert_eq!(short.upstream.len(), 1);
    assert_eq!(short.upstream[0].station, [0.0, 30.0]);
    let beside = on_one_face(&[[200.5, 303.0], [249.5, 303.0]], HECRAS_7);
    assert_eq!(beside.faces, face);
    assert_eq!(beside.upstream[0].cell, GRID.cell(4, 5));
}

#[test]
fn unverified_topology_is_refused() {
    // Along a face row and off the mesh.
    assert!(error(derive_on(&LINE, 20.0, 40.0, &straight_maps())).contains("along a face"));
    assert!(error(derive_on(&LINE, 20.0, 400.0, &straight_maps())).contains("leaves the mesh"));
    // A second-row center exactly on the deck edge.
    assert!(error(derive_on(&LINE, 150.0, 30.0, &straight_maps())).contains("on a deck edge"));
    // Widths and distances that are not numbers.
    assert!(derive_on(&LINE, f64::NAN, 30.0, &straight_maps()).is_err());
    assert!(derive_on(&LINE, 20.0, f64::NAN, &straight_maps()).is_err());
    assert!(derive_on(&LINE, 0.0, 30.0, &straight_maps()).is_err());
}

#[test]
fn bent_faces_cut_the_section_where_they_are() {
    // The section runs 25 ft above the straight bottom of the bottom row.
    let mut mesh = GRID.mesh();
    let deck = Deck {
        centerline: &LINE,
        width: 20.0,
        upstream_distance: 265.0,
    };
    let faces = GRID.chain(6, 3..6);
    let upstream = |mesh: &MeshArrays| {
        derive(mesh, &deck, &faces, &straight_maps(), HECRAS_7).map(|layout| layout.upstream)
    };
    assert_eq!(upstream(&mesh), Ok(sections(0)));
    // A face between two of its cells that bends 10 ft into the second one.
    let bend = vec![[200.0, 0.0], [210.0, 25.0], [200.0, 50.0]];
    mesh.bent.insert(GRID.vertical(4, 0), bend);
    let mut expected = sections(0);
    expected[0].station[1] = 60.0;
    expected[1].station[0] = 60.0;
    assert_eq!(upstream(&mesh), Ok(expected.clone()));
    // A perimeter face that stays below the section, and one that reaches past it.
    let bottom = GRID.horizontal(5, 0);
    mesh.bent
        .insert(bottom, vec![[250.0, 0.0], [275.0, 20.0], [300.0, 0.0]]);
    assert_eq!(upstream(&mesh), Ok(expected));
    mesh.bent
        .insert(bottom, vec![[250.0, 0.0], [275.0, 30.0], [300.0, 0.0]]);
    assert!(upstream(&mesh).unwrap_err().contains("leaves the mesh"));
}

#[test]
fn perimeter_faces_are_outside_the_footprint_or_refused() {
    // The centers of the outer rows are 275 ft from the centerline and the perimeter 300 ft:
    // half widths of 276 and 296.
    let layout = derive_on(&LINE, 552.0, 10.0, &straight_maps()).unwrap();
    assert_eq!(layout.deck, GRID.cells(0..12, 3..6));
    assert!(!layout.faces.contains(&GRID.horizontal(4, 0)));
    let message = error(derive_on(&LINE, 592.0, 2.0, &straight_maps()));
    assert!(message.contains("perimeter face"), "{message}");
}

#[test]
fn cells_on_both_sides_are_refused_by_number() {
    assert_eq!(check_sides([4, 5, 6], [7, 8]), Ok(()));
    let shared = check_sides([4, 5, 6, 9], [9, 7, 5, 5]).unwrap_err();
    assert!(shared.ends_with(": 5, 9"), "{shared}");
    // In the sidecar's lists, whether the layout or only the footprint is derived.
    let deck = Deck {
        centerline: &LINE,
        width: 20.0,
        upstream_distance: 25.0,
    };
    let mut faces = GRID.chain(6, 3..6);
    let (first, last) = (faces[0].headwater_cell, faces[1].headwater_cell);
    faces[2].tailwater_cell = last;
    faces[1].tailwater_cell = first;
    let expected = format!("cells on both the upstream and the downstream side: {first}, {last}");
    let mesh = GRID.mesh();
    let layout = derive(&mesh, &deck, &faces, &straight_maps(), HECRAS_7);
    assert_eq!(error(layout), expected);
    let members = GRID.cells(5..7, 3..6).into_iter().collect();
    let footprint = footprint(&mesh, &deck, &faces, &straight_maps(), &members, HECRAS_7);
    assert_eq!(footprint, Err(expected));
}

#[test]
fn a_cell_that_reaches_both_approach_sections_is_refused_under_the_70_rules_only() {
    // One cell of the row below the centerline reaches into the row above it, where the
    // downstream section runs 35 ft above the centerline.
    let answer = |reach: &[Point], rules: RuleSet| {
        let mut mesh = GRID.mesh();
        let ends = [[200.0, 300.0], [250.0, 300.0]];
        let face = [&ends[..1], reach, &ends[1..]].concat();
        mesh.bent.insert(GRID.horizontal(4, 6), face);
        let deck = Deck {
            centerline: &LINE,
            width: 20.0,
            upstream_distance: 25.0,
        };
        derive(&mesh, &deck, &GRID.chain(6, 3..6), &straight_maps(), rules)
    };
    let shared = GRID.cell(4, 5);
    assert!(answer(&[[230.0, 330.0]], HECRAS_7).is_ok());
    // Touched at one point, and crossed.
    for reach in [&[[230.0, 335.0]][..], &[[200.0, 340.0], [250.0, 340.0]]] {
        let message = error(answer(reach, HECRAS_7));
        assert!(message.ends_with(&format!("side: {shared}")), "{message}");
    }
    // HEC-RAS 6.6 keeps the crossing cell in both lists, each with its own interval.
    let layout = answer(&[[200.0, 340.0], [250.0, 340.0]], HECRAS_6).unwrap();
    for section in [&layout.upstream, &layout.downstream] {
        assert!(section.iter().any(|s| s.cell == shared), "{section:?}");
    }
}

#[test]
fn a_headwater_cell_left_of_the_centerline_is_refused() {
    let deck = Deck {
        centerline: &LINE,
        width: 20.0,
        upstream_distance: 25.0,
    };
    let mut faces = GRID.chain(6, 3..6);
    for face in &mut faces {
        std::mem::swap(&mut face.headwater_cell, &mut face.tailwater_cell);
    }
    let message = error(derive(
        &GRID.mesh(),
        &deck,
        &faces,
        &straight_maps(),
        HECRAS_7,
    ));
    assert!(message.contains("not right of the centerline"));
}

const MAPS: &str = "\
Mesh centerline profile (with bridge opening)
       2
       0     100  1050.5     100
Connectivity Stationing Maps - Face Stationing, XSUS Stationing, BRUS Stationing, BRDS Stationing, XSDS Stationing
       3
       084.186821050.500
       2
84.186821049.250
       3
       084.186821050.100
       3
       084.186821050.900
       2
84.186821051.750
";

#[test]
fn stationing_maps_are_read_from_eight_character_fields() {
    let maps = read_maps(&mut MAPS.lines()).expect("valid maps");
    assert_eq!(maps.faces, [0.0, 84.18682, 1050.5]);
    assert_eq!(maps.lengths, [1049.25, 1050.1, 1050.9, 1051.75]);
}

#[test]
fn malformed_stationing_maps_are_rejected() {
    let rejected = |text: String| read_maps(&mut text.lines()).is_none();
    assert!(rejected(
        MAPS.replace("Connectivity Stationing Maps", "Other")
    ));
    assert!(rejected(MAPS.replacen("       3", "       4", 1)));
    assert!(rejected(MAPS.replacen("       3", "       0", 1)));
    assert!(rejected(MAPS.replacen("84.18682", "84.1x682", 1)));
    assert!(rejected(MAPS.replacen("84.18682", "     NaN", 1)));
    assert!(rejected(MAPS.replacen("84.18682", "2000.000", 1)));
    assert!(rejected(MAPS.rsplit_once("       2").unwrap().0.to_owned()));
    // The maps of the next connection do not belong to this one.
    assert!(rejected(format!("Conn  32\n{MAPS}")));
}
