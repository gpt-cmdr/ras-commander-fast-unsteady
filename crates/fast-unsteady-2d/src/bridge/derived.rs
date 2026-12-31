//! Bridge layout for a geometry without the `2DBR *` tables (HEC-RAS 6.4.1 writes none), and the
//! footprint faces for one with the tables of the other rule set, whose `2DBR Faces` follow
//! another rule.
//!
//! The rules below reproduce the tables HEC-RAS 7.0.2 and 6.6 write; `docs/2d-bridges.md` has the
//! evidence. Every case outside that evidence is an error, never a guess.
//!
//! - An approach section is the structure centerline offset by half the deck width plus the
//!   upstream distance, cut where it crosses cell boundaries.
//! - A deck cell has its center between the two deck edges (the centerline offset by half the
//!   deck width), or touches a centerline face. In 6.6 the latter must also extend into the
//!   authored span on a straight bridge.
//! - A 7.0 footprint face separates two deck cells, or bounds one deck cell and has its face
//!   center within 1.02 half widths of the centerline.
//! - The 6.6 footprint is the centerline faces and every face of each cell whose center is between
//!   the two deck edges.

use super::CenterlineFace;
use fast_unsteady_bundle::ruleset::RuleSet;
use std::collections::{BTreeMap, BTreeSet};

type Point = [f64; 2];

/// Reach of the footprint band in half deck widths. HEC-RAS 7.0.2 takes face centers up to
/// 1.0185 and leaves them from 1.0200; a face between the two is refused.
const BAND: [f64; 2] = [1.018_54, 1.020_03];
/// Distance of the crossing from the nearer face end, as a share of the face length: up to the
/// first value the face center is the face midpoint, from the second it is the crossing.
const FACE_END: [f64; 2] = [0.0496, 0.1089];
/// A cell center this close to a deck edge (feet) could fall on either side.
const EDGE_TIE: f64 = 1e-3;
/// Allowed difference between the sidecar's stations, printed in eight characters, and the mesh.
const STATION_TOLERANCE: f64 = 0.05;
/// Largest turn of the centerline at one point: beyond it the offset corner is unverified.
const MAX_TURN_COSINE: f64 = 0.5;
/// Sections shorter than this inside a cell (feet) are a touch, not a crossing.
const TOUCH: f64 = 1e-7;
/// A section this close to a face (feet) runs along it.
const ALONG: f64 = 1e-8;

/// The `Connectivity Stationing Maps` of one `Conn  32` execution record.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct StationMaps {
    /// Station along the chain, measured from its first face point.
    pub faces: Vec<f64>,
    /// Lengths of the upstream approach section, the two deck edges and the downstream section.
    pub lengths: [f64; 4],
}

/// Mesh arrays of the bridge's 2D flow area, as stored.
pub(super) struct MeshArrays {
    pub points: Vec<Point>,
    pub face_points: Vec<[usize; 2]>,
    pub face_cells: Vec<[usize; 2]>,
    pub centers: Vec<Point>,
    /// Faces of each physical cell with their orientation, in ring order.
    pub cell_faces: Vec<Vec<(usize, i32)>>,
    /// Points of the faces that are not straight, from the first face point to the second.
    pub bent: BTreeMap<usize, Vec<Point>>,
}

impl MeshArrays {
    /// Distance between the two face points of a face.
    fn face_length(&self, face: usize) -> f64 {
        path_length(&self.face_points[face].map(|point| self.points[point]))
    }

    /// Corners of a cell in ring order.
    fn outline(&self, cell: usize) -> Vec<Point> {
        let mut outline = Vec::new();
        for &(face, orientation) in &self.cell_faces[cell] {
            let ends = self.face_points[face].map(|point| self.points[point]);
            let line = self.bent.get(&face).map_or(&ends[..], Vec::as_slice);
            // The last point of a face starts the next one.
            let kept = line.len() - 1;
            if orientation < 0 {
                outline.extend(line.iter().rev().take(kept));
            } else {
                outline.extend(&line[..kept]);
            }
        }
        outline
    }
}

/// Deck position from `Geometry/Structures`.
pub(super) struct Deck<'a> {
    pub centerline: &'a [Point],
    pub width: f64,
    pub upstream_distance: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Section {
    pub cell: usize,
    pub station: [f32; 2],
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Layout {
    pub upstream: Vec<Section>,
    pub downstream: Vec<Section>,
    pub deck: Vec<usize>,
    pub faces: Vec<usize>,
}

/// Derive the layout. Upstream is right of the centerline, as HEC-RAS defines it.
pub(super) fn derive(
    mesh: &MeshArrays,
    deck: &Deck<'_>,
    faces: &[CenterlineFace],
    maps: &StationMaps,
    rules: RuleSet,
) -> Result<Layout, String> {
    let line = deck.centerline;
    let half = half_width(deck)?;
    if !(deck.upstream_distance.is_finite() && deck.upstream_distance >= 0.0) {
        return Err(format!(
            "upstream distance {} is not valid",
            deck.upstream_distance
        ));
    }
    check_centerline(mesh, line, faces, maps)?;

    let approach = half + deck.upstream_distance;
    let [us_section, us_edge, ds_edge, ds_section] =
        [-approach, -half, half, approach].map(|distance| offset(line, distance));
    let (us_section, us_edge, ds_edge, ds_section) = (us_section?, us_edge?, ds_edge?, ds_section?);
    for (path, stored, what) in [
        (&us_section, maps.lengths[0], "upstream approach section"),
        (&us_edge, maps.lengths[1], "upstream deck edge"),
        (&ds_edge, maps.lengths[2], "downstream deck edge"),
        (&ds_section, maps.lengths[3], "downstream approach section"),
    ] {
        let length = path_length(path);
        if (length - stored).abs() > STATION_TOLERANCE {
            return Err(format!(
                "the {what} is {length:.3} ft long but {stored} ft in the execution sidecar"
            ));
        }
    }

    let upstream = sample(mesh, &us_section, "upstream")?;
    let downstream = sample(mesh, &ds_section, "downstream")?;
    if rules == RuleSet::Hecras70 {
        // The cells a section only touches are not in its list, but count as cells of its side here.
        let side = |section: &[Section], other: &[Section], path: &[Point]| -> Vec<usize> {
            let touched = other.iter().filter(|s| touches(mesh, s.cell, path));
            section.iter().chain(touched).map(|s| s.cell).collect()
        };
        check_sides(
            side(&upstream, &downstream, &us_section),
            side(&downstream, &upstream, &ds_section),
        )?;
    }

    let mut members: BTreeSet<usize> = faces
        .iter()
        .flat_map(|face| [face.headwater_cell, face.tailwater_cell])
        .collect();
    let faces = match rules {
        RuleSet::Hecras70 => {
            members.extend(centered_cells(mesh, us_edge, ds_edge, &members)?);
            band_faces(mesh, line, half, &members)?
        }
        RuleSet::Hecras66 => {
            let centered = centered_cells(mesh, us_edge, ds_edge, &BTreeSet::new())?;
            let footprint = centered_faces(mesh, faces, &centered)?;
            // A snapped end face can have a neighbour wholly beyond the authored span.
            // Native 6.6 keeps that face for drag and discharge but omits the cell from
            // 2DBR Cells. The test is longitudinal, independent of the deck width.
            if let &[start, end] = line {
                members.retain(|&cell| overlaps_span(&mesh.outline(cell), start, end));
            }
            members.extend(centered);
            footprint
        }
    };
    Ok(Layout {
        upstream,
        downstream,
        deck: members.into_iter().collect(),
        faces,
    })
}

fn overlaps_span(outline: &[Point], start: Point, end: Point) -> bool {
    let axis = sub(end, start);
    outline.iter().any(|&p| dot(sub(p, start), axis) > 0.0)
        && outline.iter().any(|&p| dot(sub(p, end), axis) < 0.0)
}

/// The cells with their center between the two deck edges. Those of `known` are left out: they are
/// deck cells wherever their center is.
fn centered_cells(
    mesh: &MeshArrays,
    us_edge: Vec<Point>,
    ds_edge: Vec<Point>,
    known: &BTreeSet<usize>,
) -> Result<BTreeSet<usize>, String> {
    let mut outline = us_edge;
    outline.extend(ds_edge.into_iter().rev());
    let mut centered = BTreeSet::new();
    let bounds = Bounds::of(&outline);
    for cell in 0..mesh.cell_faces.len() {
        let center = mesh.centers[cell];
        if known.contains(&cell) || !bounds.contains(center, EDGE_TIE) {
            continue;
        }
        if boundary_distance(&outline, center) < EDGE_TIE {
            return Err(format!("the center of cell {cell} is on a deck edge"));
        }
        if inside(&outline, center) {
            centered.insert(cell);
        }
    }
    Ok(centered)
}

/// The HEC-RAS 6.6 footprint: the centerline faces and every face of the `centered` cells.
fn centered_faces(
    mesh: &MeshArrays,
    centerline: &[CenterlineFace],
    centered: &BTreeSet<usize>,
) -> Result<Vec<usize>, String> {
    let mut footprint: BTreeSet<usize> = centerline.iter().map(|face| face.face).collect();
    for &cell in centered {
        for &(face, _) in &mesh.cell_faces[cell] {
            if mesh.face_cells[face]
                .iter()
                .any(|&c| c >= mesh.cell_faces.len())
            {
                return Err(perimeter_face(face, cell));
            }
            footprint.insert(face);
        }
    }
    Ok(footprint.into_iter().collect())
}

fn perimeter_face(face: usize, cell: usize) -> String {
    format!("perimeter face {face} of cell {cell} is in the bridge footprint")
}

/// No cell may be on both sides of a bridge: HEC-RAS 7.0.2 stops on such a geometry.
pub(super) fn check_sides(
    upstream: impl IntoIterator<Item = usize>,
    downstream: impl IntoIterator<Item = usize>,
) -> Result<(), String> {
    let upstream: BTreeSet<usize> = upstream.into_iter().collect();
    let shared: BTreeSet<usize> = downstream
        .into_iter()
        .filter(|cell| upstream.contains(cell))
        .collect();
    if shared.is_empty() {
        return Ok(());
    }
    let cells: Vec<String> = shared.iter().map(usize::to_string).collect();
    Err(format!(
        "cells on both the upstream and the downstream side: {}",
        cells.join(", ")
    ))
}

/// The footprint faces of a bridge whose deck cells are known.
pub(super) fn footprint(
    mesh: &MeshArrays,
    deck: &Deck<'_>,
    faces: &[CenterlineFace],
    maps: &StationMaps,
    members: &BTreeSet<usize>,
    rules: RuleSet,
) -> Result<Vec<usize>, String> {
    let half = half_width(deck)?;
    check_centerline(mesh, deck.centerline, faces, maps)?;
    if let Some(cell) = faces
        .iter()
        .flat_map(|face| [face.headwater_cell, face.tailwater_cell])
        .find(|cell| !members.contains(cell))
    {
        return Err(format!("centerline cell {cell} is not a deck cell"));
    }
    match rules {
        RuleSet::Hecras70 => band_faces(mesh, deck.centerline, half, members),
        RuleSet::Hecras66 => {
            let edge = |distance| offset(deck.centerline, distance);
            let centered = centered_cells(mesh, edge(-half)?, edge(half)?, &BTreeSet::new())?;
            centered_faces(mesh, faces, &centered)
        }
    }
}

fn half_width(deck: &Deck<'_>) -> Result<f64, String> {
    let half = deck.width * 0.5;
    if half.is_finite() && half > 0.0 {
        Ok(half)
    } else {
        Err(format!("deck width {} is not positive", deck.width))
    }
}

fn band_faces(
    mesh: &MeshArrays,
    line: &[Point],
    half: f64,
    members: &BTreeSet<usize>,
) -> Result<Vec<usize>, String> {
    let mut footprint = BTreeSet::new();
    for &cell in members {
        for &(face, _) in &mesh.cell_faces[cell] {
            let sides = mesh.face_cells[face];
            let within =
                sides.iter().all(|c| members.contains(c)) || in_band(mesh, line, half, face)?;
            if within && sides.iter().any(|&c| c >= mesh.cell_faces.len()) {
                return Err(perimeter_face(face, cell));
            }
            if within {
                footprint.insert(face);
            }
        }
    }
    Ok(footprint.into_iter().collect())
}

/// The sidecar's face chain must have the lengths of the mesh and run in the direction of the
/// stored centerline, with the headwater cells on the right.
pub(super) fn check_centerline(
    mesh: &MeshArrays,
    line: &[Point],
    faces: &[CenterlineFace],
    maps: &StationMaps,
) -> Result<(), String> {
    if line.len() < 2
        || line.iter().flatten().any(|v| !v.is_finite())
        || line.windows(2).any(|w| length(sub(w[1], w[0])) < TOUCH)
    {
        return Err("the structure centerline has fewer than two distinct points".into());
    }
    let (Some(first), Some(last)) = (faces.first(), faces.last()) else {
        return Err("the centerline has no faces".into());
    };
    let chain: Vec<usize> = std::iter::once(first.points[0])
        .chain(faces.iter().map(|face| face.points[1]))
        .collect();
    if maps.faces.len() != chain.len() {
        return Err(format!(
            "{} face stations for {} centerline face points",
            maps.faces.len(),
            chain.len()
        ));
    }
    // The sidecar counts stations along the faces from the first face point. HEC-RAS takes the
    // faces between the face points nearest to the two ends of the centerline, so the chain can be
    // shorter than the centerline (down to a single face), start inside it and lie beside it.
    let mut station = 0.0;
    for (i, &stored) in maps.faces.iter().enumerate() {
        if i > 0 {
            station += mesh.face_length(faces[i - 1].face);
        }
        if (station - stored).abs() > STATION_TOLERANCE {
            return Err(format!(
                "face point {} is at station {station:.3} along the centerline faces, but at \
                 station {stored} in the execution sidecar",
                chain[i]
            ));
        }
    }
    let ends = [chain[0], chain[faces.len()]].map(|point| project(line, mesh.points[point]).1);
    if ends[0] >= ends[1] {
        return Err(format!(
            "the centerline faces {} to {} do not follow the centerline",
            first.face, last.face
        ));
    }
    // A short chain must still belong to this line. A distant parallel sidecar would also
    // have consistent face lengths and direction, but would put the drag on unrelated cells.
    for (end, point) in [
        (line[0], first.points[0]),
        (line[line.len() - 1], last.points[1]),
    ] {
        let distance = length(sub(mesh.points[point], end));
        if distance > STATION_TOLERANCE
            && mesh
                .points
                .iter()
                .any(|&other| length(sub(other, end)) + STATION_TOLERANCE < distance)
        {
            return Err(format!(
                "face point {point} is not nearest to the centerline end"
            ));
        }
    }
    // Matching end snaps alone allow a detour through unrelated cells. At each
    // interior join the line must reach the point or cross a cell beside
    // either incident face. Running along the opposite edge of a cell would
    // allow a detour by one whole row. A single face has no interior joins.
    for pair in faces.windows(2) {
        let point = pair[0].points[1];
        if project(line, mesh.points[point]).0 <= STATION_TOLERANCE {
            continue;
        }
        let mut adjacent = pair.iter().flat_map(|face| mesh.face_cells[face.face]);
        if !adjacent.any(|cell| crosses_interior(mesh, cell, line)) {
            return Err(format!(
                "the centerline misses interior face point {point} and the cells beside its faces"
            ));
        }
    }
    check_sides(
        faces.iter().map(|face| face.headwater_cell),
        faces.iter().map(|face| face.tailwater_cell),
    )?;
    for face in faces {
        let [a, b] = face.points.map(|point| mesh.points[point]);
        let side = |cell: usize| cross(sub(b, a), sub(mesh.centers[cell], a));
        if side(face.headwater_cell) >= 0.0 || side(face.tailwater_cell) <= 0.0 {
            return Err(format!(
                "face {}: the headwater cell is not right of the centerline",
                face.face
            ));
        }
    }
    Ok(())
}

/// The centerline moved `distance` to its left (negative: right). HEC-RAS cuts the corner on the
/// outside of a bend and extends the segments to their crossing on the inside.
fn offset(line: &[Point], distance: f64) -> Result<Vec<Point>, String> {
    let units: Vec<Point> = line
        .windows(2)
        .map(|w| scale(sub(w[1], w[0]), 1.0 / length(sub(w[1], w[0]))))
        .collect();
    let shifted = |point: Point, unit: Point| add(point, [-unit[1] * distance, unit[0] * distance]);
    // One start and end per source segment.
    let mut segments: Vec<[Point; 2]> = line
        .windows(2)
        .zip(&units)
        .map(|(w, &unit)| [shifted(w[0], unit), shifted(w[1], unit)])
        .collect();
    for i in 1..units.len() {
        let cosine = dot(units[i - 1], units[i]);
        if cosine < MAX_TURN_COSINE {
            return Err(format!("the centerline turns sharply at point {i}"));
        }
        if cross(units[i - 1], units[i]) * distance > 0.0 {
            let normals = add(units[i - 1], units[i]);
            let along = scale(normals, 1.0 / (1.0 + cosine));
            let corner = shifted(line[i], along);
            segments[i - 1][1] = corner;
            segments[i][0] = corner;
        }
    }
    let mut path: Vec<Point> = Vec::with_capacity(2 * segments.len());
    for (segment, &unit) in segments.iter().zip(&units) {
        if dot(sub(segment[1], segment[0]), unit) <= TOUCH {
            return Err(format!(
                "a centerline segment is too short for an offset of {:.3} ft",
                distance.abs()
            ));
        }
        for &point in segment {
            if path
                .last()
                .is_none_or(|&last| length(sub(point, last)) > TOUCH)
            {
                path.push(point);
            }
        }
    }
    Ok(path)
}

/// Cells crossed by `path`, with their station interval along it. A cell the path only touches at
/// a point is left out: HEC-RAS lists some of these with a zero interval, which has no weight.
fn sample(mesh: &MeshArrays, path: &[Point], side: &str) -> Result<Vec<Section>, String> {
    let mut pieces: Vec<(f64, f64, usize)> = Vec::new();
    let bounds = Bounds::of(path);
    for cell in 0..mesh.cell_faces.len() {
        let outline = mesh.outline(cell);
        if outline.len() < 3 || !Bounds::of(&outline).overlaps(&bounds) {
            continue;
        }
        let mut origin = 0.0;
        for w in path.windows(2) {
            for [start, end] in clip(&outline, w[0], w[1], Boundary::Include) {
                pieces.push((origin + start, origin + end, cell));
            }
            origin += length(sub(w[1], w[0]));
        }
    }
    pieces.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut joined: Vec<(f64, f64, usize)> = Vec::new();
    for piece in pieces {
        let end = joined.last().map_or(0.0, |last| last.1);
        if (piece.0 - end).abs() > 1e-6 {
            return Err(format!(
                "the {side} approach section leaves the mesh or runs along a face near station \
                 {end:.3}"
            ));
        }
        match joined.last_mut() {
            Some(last) if last.2 == piece.2 => last.1 = piece.1,
            _ => joined.push((end, piece.1, piece.2)),
        }
    }
    let total = path_length(path);
    if joined
        .last()
        .is_none_or(|last| (last.1 - total).abs() > 1e-6)
    {
        return Err(format!("the {side} approach section leaves the mesh"));
    }
    let mut seen = BTreeSet::new();
    joined
        .into_iter()
        .map(|(start, end, cell)| {
            if !seen.insert(cell) {
                return Err(format!(
                    "the {side} approach section crosses cell {cell} twice"
                ));
            }
            Ok(Section {
                cell,
                station: [start as f32, end as f32],
            })
        })
        .collect()
}

/// Whether the boundary of a cell has a corner on the path, or the path a corner on it.
fn touches(mesh: &MeshArrays, cell: usize, path: &[Point]) -> bool {
    let outline = mesh.outline(cell);
    outline.iter().any(|&point| project(path, point).0 < 1e-6)
        || path
            .iter()
            .any(|&point| boundary_distance(&outline, point) < 1e-6)
}

fn crosses_interior(mesh: &MeshArrays, cell: usize, line: &[Point]) -> bool {
    if cell >= mesh.cell_faces.len() {
        return false;
    }
    let outline = mesh.outline(cell);
    outline.len() >= 3
        && line
            .windows(2)
            .any(|w| !clip(&outline, w[0], w[1], Boundary::Exclude).is_empty())
}

/// A section along a face overlaps both cells, which `sample` must detect.
/// A centerline along that face does not cross the interior of either cell.
enum Boundary {
    Include,
    Exclude,
}

/// The parts of the segment from `a` to `b` inside a cell.
fn clip(outline: &[Point], a: Point, b: Point, boundary: Boundary) -> Vec<[f64; 2]> {
    let span = length(sub(b, a));
    let unit = scale(sub(b, a), 1.0 / span);
    let mut cuts = vec![0.0, span];
    let mut previous = outline[outline.len() - 1];
    for &current in outline {
        // Signed distances of the edge's ends from the line through the segment.
        let [p, q] = [previous, current].map(|point| cross(unit, sub(point, a)));
        if (p <= 0.0) != (q <= 0.0) {
            let [s, t] = [previous, current].map(|point| dot(unit, sub(point, a)));
            cuts.push((s + (t - s) * p / (p - q)).clamp(0.0, span));
        }
        previous = current;
    }
    cuts.sort_by(f64::total_cmp);
    cuts.windows(2)
        .filter(|w| w[1] - w[0] > TOUCH)
        .filter(|w| {
            let middle = add(a, scale(unit, 0.5 * (w[0] + w[1])));
            if boundary_distance(outline, middle) < ALONG {
                matches!(boundary, Boundary::Include)
            } else {
                inside(outline, middle)
            }
        })
        .map(|w| [w[0], w[1]])
        .collect()
}

/// Whether the center of a face with one deck cell is within the footprint band.
/// HEC-RAS takes a bent face as straight between its face points here.
fn in_band(mesh: &MeshArrays, line: &[Point], half: f64, face: usize) -> Result<bool, String> {
    let [a, b] = mesh.face_points[face].map(|point| mesh.points[point]);
    let [p, q] = mesh.face_cells[face].map(|cell| mesh.centers[cell]);
    let along = sub(b, a);
    let between = sub(q, p);
    let within = |point: Point| {
        let reach = project(line, point).0 / half;
        if reach <= BAND[0] {
            Some(true)
        } else if reach >= BAND[1] {
            Some(false)
        } else {
            None
        }
    };
    let midpoint = within(scale(add(a, b), 0.5));
    // Share of the face at which the line between the two cell centers crosses it.
    let share = cross(sub(p, a), between) / cross(along, between);
    let answer = if share.is_finite() {
        let crossing = within(add(a, scale(along, share)));
        let margin = share.min(1.0 - share);
        if margin <= FACE_END[0] {
            midpoint
        } else if margin >= FACE_END[1] || crossing == midpoint {
            crossing
        } else {
            None
        }
    } else {
        midpoint
    };
    answer.ok_or_else(|| format!("face {face} is too close to the edge of the bridge footprint"))
}

/// Parses the stationing maps that follow the connectivity lists of a `Conn  32` record.
pub(super) fn read_maps(lines: &mut std::str::Lines<'_>) -> Option<StationMaps> {
    lines
        .by_ref()
        .take_while(|line| !line.starts_with("Conn  "))
        .find(|line| line.starts_with("Connectivity Stationing Maps"))?;
    let mut read = || -> Option<Vec<f64>> {
        let values = super::read_list::<f64>(lines, usize::MAX)?;
        let ordered = values.iter().all(|v| v.is_finite()) && values.is_sorted();
        ordered.then_some(values)
    };
    let faces = read()?;
    let mut lengths = [0.0; 4];
    for length in &mut lengths {
        *length = *read()?.last()?;
    }
    Some(StationMaps { faces, lengths })
}

/// Reads and checks the arrays of one 2D flow area.
pub(super) fn read_mesh(
    h: &fast_unsteady_bundle::hdf::H5,
    path: &str,
    cells: usize,
) -> Result<MeshArrays, String> {
    let points = pairs(h.f64_array(&format!("{path}/FacePoints Coordinate"))?, path)?;
    let centers = pairs(
        h.f64_array(&format!("{path}/Cells Center Coordinate"))?,
        path,
    )?;
    let indexes = |name: &str| -> Result<Vec<[usize; 2]>, String> {
        pairs(h.i32_array(&format!("{path}/{name}"))?, path)?
            .into_iter()
            .map(|pair: [i32; 2]| {
                let [a, b] = pair.map(usize::try_from);
                Ok([a, b].map(|v| v.unwrap_or(usize::MAX)))
            })
            .collect()
    };
    let face_points = indexes("Faces FacePoint Indexes")?;
    let face_cells = indexes("Faces Cell Indexes")?;
    let info = indexes("Cells Face and Orientation Info")?;
    let rings = pairs(
        h.i32_array(&format!("{path}/Cells Face and Orientation Values"))?,
        path,
    )?;
    let extra = indexes("Faces Perimeter Info")?;
    let extra_points = pairs(
        h.f64_array(&format!("{path}/Faces Perimeter Values"))?,
        path,
    )?;
    let invalid = || format!("{path}: inconsistent mesh topology");
    if face_cells.len() != face_points.len()
        || extra.len() != face_points.len()
        || info.len() < cells
        || centers.len() < cells
        || face_points.iter().flatten().any(|&p| p >= points.len())
        || face_cells.iter().flatten().any(|&c| c >= centers.len())
    {
        return Err(invalid());
    }
    let cell_faces = info[..cells]
        .iter()
        .map(|&[start, count]| {
            start
                .checked_add(count)
                .and_then(|end| rings.get(start..end))
                .ok_or_else(invalid)?
                .iter()
                .map(|&[face, orientation]| {
                    usize::try_from(face)
                        .ok()
                        .filter(|&face| face < face_points.len())
                        .map(|face| (face, orientation))
                        .ok_or_else(invalid)
                })
                .collect()
        })
        .collect::<Result<_, String>>()?;
    let bent = extra
        .iter()
        .enumerate()
        .filter(|(_, [_, count])| *count > 0)
        .map(|(face, &[start, count])| {
            let between = start
                .checked_add(count)
                .and_then(|end| extra_points.get(start..end))
                .ok_or_else(invalid)?;
            let [a, b] = face_points[face].map(|point| points[point]);
            let line = std::iter::once(a)
                .chain(between.iter().copied())
                .chain(std::iter::once(b));
            Ok((face, line.collect()))
        })
        .collect::<Result<_, String>>()?;
    Ok(MeshArrays {
        points,
        face_points,
        face_cells,
        centers,
        cell_faces,
        bent,
    })
}

pub(super) fn pairs<T: Copy>(
    (shape, values): (Vec<u64>, Vec<T>),
    path: &str,
) -> Result<Vec<[T; 2]>, String> {
    match shape[..] {
        [_, 2] => Ok(values.as_chunks::<2>().0.to_vec()),
        _ => Err(format!("{path}: expected pairs, shape {shape:?}")),
    }
}

/// Meshes by HDF path, read once each.
#[derive(Default)]
pub(super) struct Meshes(BTreeMap<String, MeshArrays>);

impl Meshes {
    pub(super) fn get(
        &mut self,
        h: &fast_unsteady_bundle::hdf::H5,
        path: &str,
        cells: usize,
    ) -> Result<&MeshArrays, String> {
        if !self.0.contains_key(path) {
            self.0.insert(path.to_owned(), read_mesh(h, path, cells)?);
        }
        Ok(&self.0[path])
    }
}

struct Bounds {
    low: Point,
    high: Point,
}

impl Bounds {
    fn from_points(points: impl Iterator<Item = Point>) -> Self {
        let mut bounds = Self {
            low: [f64::INFINITY; 2],
            high: [f64::NEG_INFINITY; 2],
        };
        for point in points {
            for (axis, value) in point.into_iter().enumerate() {
                bounds.low[axis] = bounds.low[axis].min(value);
                bounds.high[axis] = bounds.high[axis].max(value);
            }
        }
        bounds
    }

    fn of(path: &[Point]) -> Self {
        Self::from_points(path.iter().copied())
    }

    fn overlaps(&self, other: &Self) -> bool {
        (0..2).all(|axis| self.low[axis] <= other.high[axis] && other.low[axis] <= self.high[axis])
    }

    fn contains(&self, point: Point, margin: f64) -> bool {
        (0..2).all(|axis| {
            self.low[axis] - margin <= point[axis] && point[axis] <= self.high[axis] + margin
        })
    }
}

/// Distance from the path and station along it of the nearest point.
fn project(path: &[Point], point: Point) -> (f64, f64) {
    let mut best = (f64::INFINITY, 0.0);
    let mut origin = 0.0;
    for w in path.windows(2) {
        let step = sub(w[1], w[0]);
        let span = length(step);
        let along = (dot(sub(point, w[0]), step) / span).clamp(0.0, span);
        let distance = length(sub(point, add(w[0], scale(step, along / span))));
        if distance < best.0 {
            best = (distance, origin + along);
        }
        origin += span;
    }
    best
}

fn boundary_distance(outline: &[Point], point: Point) -> f64 {
    let closing = [outline[outline.len() - 1], outline[0]];
    project(outline, point).0.min(project(&closing, point).0)
}

fn inside(outline: &[Point], [x, y]: Point) -> bool {
    let mut inside = false;
    let mut previous = outline[outline.len() - 1];
    for &current in outline {
        let ([x0, y0], [x1, y1]) = (previous, current);
        if (y0 > y) != (y1 > y) && x < (x1 - x0) * (y - y0) / (y1 - y0) + x0 {
            inside = !inside;
        }
        previous = current;
    }
    inside
}

fn path_length(path: &[Point]) -> f64 {
    path.windows(2).map(|w| length(sub(w[1], w[0]))).sum()
}

fn add(a: Point, b: Point) -> Point {
    [a[0] + b[0], a[1] + b[1]]
}

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

fn scale(a: Point, factor: f64) -> Point {
    [a[0] * factor, a[1] * factor]
}

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn cross(a: Point, b: Point) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn length(a: Point) -> f64 {
    dot(a, a).sqrt()
}

#[cfg(test)]
mod tests;
