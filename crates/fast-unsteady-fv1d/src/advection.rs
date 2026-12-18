//! Characteristic departure across wet reaches and junctions with downstream flow.

use crate::grid::Grid;
use fast_unsteady_fd1d::steady::XGeometry;

#[derive(Debug, Clone, Copy)]
pub struct AdvectingFace {
    pub trial_velocity_ft_s: f64,
    pub previous_velocity_ft_s: f64,
    pub trial_area_ft2: f64,
}

#[derive(Default)]
pub(crate) struct TrackingOptions {
    pub reconstruct_reached_discharge: bool,
    pub choose_junction_by_flow: bool,
    pub native_junction: bool,
}

impl AdvectingFace {
    /// Forms the next characteristic input from the accepted and newly solved face velocities.
    pub fn after_outer_solve(
        previous_velocity_ft_s: f64,
        solved_velocity_ft_s: f64,
        lagged_area_ft2: f64,
    ) -> Self {
        Self {
            trial_velocity_ft_s: 0.5 * (previous_velocity_ft_s + solved_velocity_ft_s),
            previous_velocity_ft_s,
            trial_area_ft2: lagged_area_ft2,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AdvectingCell {
    pub channel_length_ft: f64,
    pub effective_length_ft: f64,
}

impl AdvectingCell {
    /// Uses the combined wet areas of the two bounding faces to weight the zone lengths.
    /// Each input array follows channel, left overbank, right overbank order.
    pub fn from_wet_areas(
        [channel, left, right]: [f64; 3],
        upstream_area: [f64; 3],
        downstream_area: [f64; 3],
    ) -> Option<Self> {
        let a_channel = upstream_area[0] + downstream_area[0];
        let a_left = upstream_area[1] + downstream_area[1];
        let a_right = upstream_area[2] + downstream_area[2];
        let area = (a_channel + a_left) + a_right;
        if !area.is_finite() || area <= 0.0 {
            return None;
        }
        let distance = ((channel * a_channel) + (left * a_left)) + (right * a_right);
        let effective_length_ft = distance / area;
        (channel > 0.0 && effective_length_ft.is_finite() && effective_length_ft > 0.0).then_some(
            Self {
                channel_length_ft: channel,
                effective_length_ft,
            },
        )
    }
}

/// Computes the initial backward-tracking speed at an ordinary cross section.
pub fn departure_speed(
    face: AdvectingFace,
    upstream: AdvectingFace,
    channel_length_ft: f64,
) -> f64 {
    if face.trial_area_ft2 < 1e-6 {
        return 0.0;
    }
    let v = face.trial_velocity_ft_s;
    let up = upstream.trial_velocity_ft_s;
    let simple_average = (v + up) * 0.5;
    let discharge_average =
        (0.5 * ((v * face.trial_area_ft2) + (up * upstream.trial_area_ft2))) / face.trial_area_ft2;
    let fraction = (((v - up) / channel_length_ft) / 0.2).clamp(0.0, 1.0);
    (simple_average * fraction) + ((1.0 - fraction) * discharge_average)
}

/// Tracks an ordinary face backwards along one reach at its trial velocities.
/// If the trajectory reaches an upstream junction, the caller needs the junction calculation.
/// The returned velocity interpolates the previous solution at the departure location.
pub fn reach_departure_velocity(
    faces: &[AdvectingFace],
    cells: &[AdvectingCell],
    face: usize,
    dt_s: f64,
    upstream_is_external: bool,
) -> Option<f64> {
    match track_reach(faces, cells, face, dt_s, false)? {
        ReachDeparture::Velocity(velocity) => Some(velocity),
        ReachDeparture::Upstream { .. } => {
            upstream_is_external.then_some(faces[0].previous_velocity_ft_s)
        }
    }
}

enum ReachDeparture {
    Velocity(f64),
    Upstream { remaining_s: f64, speed_ft_s: f64 },
}

fn track_reach(
    faces: &[AdvectingFace],
    cells: &[AdvectingCell],
    mut face: usize,
    dt_s: f64,
    native_tracking: bool,
) -> Option<ReachDeparture> {
    if cells.len().checked_add(1) != Some(faces.len())
        || face >= faces.len()
        || !dt_s.is_finite()
        || dt_s < 0.0
    {
        return None;
    }
    if face == 0 {
        return Some(ReachDeparture::Upstream {
            remaining_s: dt_s,
            speed_ft_s: faces[0].trial_velocity_ft_s,
        });
    }
    let mut remaining = dt_s;
    let mut speed = departure_speed(
        faces[face],
        faces[face - 1],
        cells[face - 1].channel_length_ft,
    );
    while face > 0 {
        let length = cells[face - 1].effective_length_ft;
        if !speed.is_finite() || speed <= 1e-12 || !length.is_finite() || length <= 0.0 {
            return None;
        }
        let crossing = length / speed;
        if remaining < crossing {
            let fraction = (remaining * speed) / length;
            let upstream = faces[face - 1].previous_velocity_ft_s;
            let downstream = faces[face].previous_velocity_ft_s;
            return Some(ReachDeparture::Velocity(
                ((1.0 - fraction) * downstream) + (fraction * upstream),
            ));
        }
        remaining -= crossing;
        face -= 1;
        let reached = faces[face];
        speed = if native_tracking {
            // Preserve the rounding in the reached face's reconstructed trial discharge.
            (reached.trial_velocity_ft_s * reached.trial_area_ft2) / reached.trial_area_ft2
        } else {
            reached.trial_velocity_ft_s
        };
    }
    Some(ReachDeparture::Upstream {
        remaining_s: remaining,
        speed_ft_s: speed,
    })
}

/// One incident reach that carries downstream flow into the junction.
/// Faces and cells are in downstream order and the last face borders the junction.
#[derive(Debug, Clone, Copy)]
pub struct UpstreamTrack<'a> {
    pub faces: &'a [AdvectingFace],
    pub cells: &'a [AdvectingCell],
    pub junction_length_ft: f64,
    pub trial_discharge_cfs: f64,
}

/// Computes the starting backward speed for a wet face on the downstream side of a junction.
pub fn junction_departure_speed(
    face: AdvectingFace,
    incoming: &[UpstreamTrack<'_>],
) -> Option<f64> {
    junction_seed_speed(face, incoming, false)
}

fn junction_seed_speed(
    face: AdvectingFace,
    incoming: &[UpstreamTrack<'_>],
    prioritize_flow: bool,
) -> Option<f64> {
    let branch = incoming
        .iter()
        .filter(|branch| branch.trial_discharge_cfs > 0.0 && branch.junction_length_ft > 0.0)
        .min_by(|a, b| {
            if prioritize_flow {
                b.trial_discharge_cfs.total_cmp(&a.trial_discharge_cfs)
            } else {
                a.junction_length_ft.total_cmp(&b.junction_length_ft)
            }
        })?;
    Some(departure_speed(
        face,
        *branch.faces.last()?,
        branch.junction_length_ft,
    ))
}

/// Tracks a wet downstream characteristic through a single junction to the incoming reaches.
/// The entry face's previous velocity is indexed in `junction_velocities_ft_s`.
pub fn junction_departure_velocity(
    incoming: &[UpstreamTrack<'_>],
    junction_velocities_ft_s: &[f64],
    entry_face: usize,
    interpolation_length_ft: f64,
    time_remaining_s: f64,
    entry_speed_ft_s: f64,
) -> Option<f64> {
    if !time_remaining_s.is_finite()
        || time_remaining_s < 0.0
        || !entry_speed_ft_s.is_finite()
        || entry_speed_ft_s <= 0.0
        || entry_face >= junction_velocities_ft_s.len()
    {
        return None;
    }
    let branches = incoming
        .iter()
        .filter(|branch| branch.trial_discharge_cfs > 0.0);
    let weight_sum: f64 = branches
        .clone()
        .map(|branch| branch.trial_discharge_cfs)
        .sum();
    if !weight_sum.is_finite() || weight_sum <= 0.0 {
        return None;
    }
    let mut velocity = 0.0;
    for branch in branches {
        if !branch.junction_length_ft.is_finite() || branch.junction_length_ft <= 0.0 {
            return None;
        }
        let crossing = branch.junction_length_ft / entry_speed_ft_s;
        let departure = if time_remaining_s < crossing {
            let traveled = time_remaining_s * entry_speed_ft_s;
            let distance = traveled.min(branch.junction_length_ft - traveled);
            junction_interpolate(
                junction_velocities_ft_s,
                entry_face,
                distance / interpolation_length_ft,
            )?
        } else {
            reach_departure_velocity(
                branch.faces,
                branch.cells,
                branch.faces.len().checked_sub(1)?,
                time_remaining_s - crossing,
                true,
            )?
        };
        velocity += (branch.trial_discharge_cfs / weight_sum) * departure;
    }
    Some(velocity)
}

/// Native junction transit: the entry arm and each incoming arm are crossed in
/// separate steps, using float32 branch lengths measured from the junction
/// centre. A point inside the junction interpolates the previous junction-face
/// velocities with normalized weights. Each incoming arm is weighted by its share
/// of the inflow. Branches are visited in junction-face order.
fn native_junction_departure(
    incoming: &[(UpstreamTrack<'_>, f64)],
    junction_velocities_ft_s: &[f64],
    entry_face: usize,
    entry_length_ft: f64,
    time_remaining_s: f64,
    entry_speed_ft_s: f64,
) -> Option<f64> {
    if !time_remaining_s.is_finite()
        || time_remaining_s < 0.0
        || !entry_speed_ft_s.is_finite()
        || entry_speed_ft_s <= 0.0
        || entry_face >= junction_velocities_ft_s.len()
        || entry_length_ft.is_nan()
        || entry_length_ft <= 0.0
    {
        return None;
    }
    let speed = entry_speed_ft_s.abs();
    if entry_length_ft / speed > time_remaining_s {
        return native_junction_interpolate(
            junction_velocities_ft_s,
            entry_face,
            (time_remaining_s * speed) / entry_length_ft,
        );
    }
    let remaining = time_remaining_s - entry_length_ft / speed;
    // Native weights are |q| / sum(|q| c) * c, with c the dot product of the
    // junction face normals; zero junction angles give c = 1 exactly.
    let mut weight_sum = 0.0;
    for (branch, _) in incoming.iter().filter(|(b, _)| b.trial_discharge_cfs > 0.0) {
        weight_sum += branch.trial_discharge_cfs.abs();
    }
    if !weight_sum.is_finite() || weight_sum <= 0.0 {
        return None;
    }
    let mut velocity = 0.0;
    for &(branch, length) in incoming.iter().filter(|(b, _)| b.trial_discharge_cfs > 0.0) {
        let weight = branch.trial_discharge_cfs.abs() / weight_sum;
        if weight.is_nan() || weight <= 0.0 {
            continue;
        }
        if !length.is_finite() || length <= 0.0 {
            return None;
        }
        let crossing = length / speed;
        let departure = if crossing > remaining {
            native_junction_interpolate(
                junction_velocities_ft_s,
                entry_face,
                (length - remaining * speed) / length,
            )?
        } else {
            // Like the entry reach, each incoming arm reconstructs the trial
            // discharge at every face it reaches.
            match track_reach(
                branch.faces,
                branch.cells,
                branch.faces.len().checked_sub(1)?,
                remaining - crossing,
                true,
            )? {
                ReachDeparture::Velocity(velocity) => velocity,
                ReachDeparture::Upstream { .. } => branch.faces[0].previous_velocity_ft_s,
            }
        };
        velocity += departure * weight;
    }
    Some(velocity)
}

/// Area-weighted length of one junction branch, refreshed on every pass.
/// Each zone's weight is the mean of the branch face's wet area and the zone's
/// wet area averaged over all junction faces (summed in junction-face order).
/// The authored branch length applies to all three zones. Areas are in
/// channel, left overbank, right overbank order.
fn native_branch_length(
    junction_faces: &[usize],
    areas_ft2: &[[f64; 3]],
    face: usize,
    zone_length_ft: f64,
) -> f64 {
    let count = junction_faces.len() as f64;
    let mut sum = [0.0; 3];
    for &member in junction_faces {
        for (total, area) in sum.iter_mut().zip(areas_ft2[member]) {
            *total += area;
        }
    }
    let mean = sum.map(|total| total / count);
    if (mean[0] + mean[1]) + mean[2] < 1e-12 {
        return zone_length_ft;
    }
    let [channel, left, right] = [0, 1, 2].map(|zone| (mean[zone] + areas_ft2[face][zone]) * 0.5);
    (((zone_length_ft * channel) + (zone_length_ft * left)) + (zone_length_ft * right))
        / ((channel + left) + right)
}

/// Junction-cell barycentric interpolation with the weights divided by their sum.
fn native_junction_interpolate(
    velocities: &[f64],
    entry_face: usize,
    fraction: f64,
) -> Option<f64> {
    if !(0.0..=1.0).contains(&fraction) {
        return None;
    }
    let average_weight = (1.0 / velocities.len() as f64) * fraction;
    let weight = |face: usize| {
        if face == entry_face {
            (1.0 - fraction) + average_weight
        } else {
            average_weight
        }
    };
    let mut total = 0.0;
    for face in 0..velocities.len() {
        total += weight(face);
    }
    let mut velocity = 0.0;
    for (face, &previous) in velocities.iter().enumerate() {
        velocity += if total > 0.001 {
            (weight(face) / total) * previous
        } else {
            weight(face) * previous
        };
    }
    Some(velocity)
}

fn junction_interpolate(velocities: &[f64], entry_face: usize, fraction: f64) -> Option<f64> {
    if !(0.0..=1.0).contains(&fraction) {
        return None;
    }
    let average_weight = (1.0 / velocities.len() as f64) * fraction;
    Some(
        velocities
            .iter()
            .enumerate()
            .fold(0.0, |velocity, (face, &previous)| {
                let weight = if face == entry_face {
                    (1.0 - fraction) + average_weight
                } else {
                    average_weight
                };
                velocity + weight * previous
            }),
    )
}

/// Tracks the first wet outer pass from the startup profile and trial cross-section areas.
/// The initial trial discharge for tracking is the product of velocity and wet area.
pub fn starting_departures(
    grid: &Grid,
    geometry: &XGeometry,
    areas_ft2: &[[f64; 3]],
    velocities_ft_s: &[f64],
    dt_s: f64,
) -> Result<Vec<f64>, String> {
    let n = grid.faces().len();
    if [geometry.nodes.len(), areas_ft2.len(), velocities_ft_s.len()] != [n; 3] {
        return Err("Q1D advection profile dimensions differ from the grid".into());
    }
    let faces: Vec<_> = velocities_ft_s
        .iter()
        .zip(areas_ft2)
        .map(|(&velocity, &[channel, left, right])| AdvectingFace {
            trial_velocity_ft_s: velocity,
            previous_velocity_ft_s: velocity,
            trial_area_ft2: (channel + left) + right,
        })
        .collect();
    let discharge: Vec<_> = faces
        .iter()
        .map(|face| face.trial_velocity_ft_s * face.trial_area_ft2)
        .collect();
    wet_departures(grid, geometry, areas_ft2, &faces, &discharge, dt_s)
}

/// Tracks a wet outer pass from the lagged face state and its current transport lengths.
pub fn wet_departures(
    grid: &Grid,
    geometry: &XGeometry,
    areas_ft2: &[[f64; 3]],
    faces: &[AdvectingFace],
    discharge_cfs: &[f64],
    dt_s: f64,
) -> Result<Vec<f64>, String> {
    wet_departures_with_tracking(
        grid,
        geometry,
        areas_ft2,
        faces,
        discharge_cfs,
        dt_s,
        TrackingOptions::default(),
    )
}

pub(crate) fn wet_departures_with_tracking(
    grid: &Grid,
    geometry: &XGeometry,
    areas_ft2: &[[f64; 3]],
    faces: &[AdvectingFace],
    discharge_cfs: &[f64],
    dt_s: f64,
    tracking: TrackingOptions,
) -> Result<Vec<f64>, String> {
    let n = grid.faces().len();
    if [
        geometry.nodes.len(),
        areas_ft2.len(),
        faces.len(),
        discharge_cfs.len(),
    ] != [n; 4]
    {
        return Err("Q1D advection profile dimensions differ from the grid".into());
    }
    let reaches = grid.reach_extents();
    let cells: Vec<Vec<_>> = reaches
        .iter()
        .map(|&(first, last)| {
            (first..last)
                .map(|index| {
                    let [left, channel, right] = geometry.nodes[index].len.map(f64::from);
                    AdvectingCell::from_wet_areas(
                        [channel, left, right],
                        areas_ft2[index],
                        areas_ft2[index + 1],
                    )
                    .ok_or_else(|| format!("Q1D face {} has no wet transport cell", index + 1))
                })
                .collect()
        })
        .collect::<Result<_, _>>()?;
    let cell_faces = grid.cell_face_order(geometry)?;
    let mut values = vec![0.0; n];
    for (reach, &(first, last)) in reaches.iter().enumerate() {
        let upstream_junction = grid.faces()[first].upstream;
        let mut tracks = Vec::new();
        let mut junction_velocities = Vec::new();
        let mut entry = 0;
        let mut interpolation_length = 0.0;
        let mut entry_length = 0.0;
        let mut branch_lengths = Vec::new();
        if let Some(junction_index) = upstream_junction {
            let junction = &geometry.junctions[junction_index];
            let order = &cell_faces[junction_index];
            entry = order.iter().position(|&face| face == first).unwrap();
            junction_velocities
                .extend(order.iter().map(|&face| faces[face].previous_velocity_ft_s));
            interpolation_length = 0.5
                * f64::from(
                    junction
                        .lengths
                        .iter()
                        .copied()
                        .fold(f32::INFINITY, f32::min),
                );
            // Native branch lengths run from the junction centre, at half the
            // shortest authored length, and are formed in float32.
            let half = 0.5f32
                * junction
                    .lengths
                    .iter()
                    .copied()
                    .fold(f32::INFINITY, f32::min);
            let confluence = junction.up.len() > 1;
            entry_length = if confluence {
                f64::from(half)
            } else {
                let arm = junction
                    .down
                    .iter()
                    .position(|&arm| arm == reach + 1)
                    .unwrap();
                f64::from(junction.lengths[arm] - half)
            };
            for (branch, &incoming) in junction.up.iter().enumerate() {
                let index = incoming - 1;
                let (start, end) = reaches[index];
                let length = if junction.up.len() > 1 {
                    junction.lengths[branch]
                } else {
                    let arm = junction
                        .down
                        .iter()
                        .position(|&arm| arm == reach + 1)
                        .unwrap();
                    junction.lengths[arm]
                };
                branch_lengths.push(if confluence {
                    f64::from(junction.lengths[branch] - half)
                } else {
                    f64::from(half)
                });
                tracks.push(UpstreamTrack {
                    faces: &faces[start..=end],
                    cells: &cells[index],
                    junction_length_ft: f64::from(length),
                    trial_discharge_cfs: discharge_cfs[end],
                });
            }
            if tracking.native_junction {
                // Native refreshes every branch length on each pass from the
                // current wet areas, as it does for the ordinary cells.
                entry_length = native_branch_length(order, areas_ft2, first, entry_length);
                for (length, &incoming) in branch_lengths.iter_mut().zip(&junction.up) {
                    let (_, end) = reaches[incoming - 1];
                    *length = native_branch_length(order, areas_ft2, end, *length);
                }
            }
        }
        for (local, value) in values[first..=last].iter_mut().enumerate() {
            let result = (|| {
                let departure = track_reach(
                    &faces[first..=last],
                    &cells[reach],
                    local,
                    dt_s,
                    tracking.reconstruct_reached_discharge,
                )?;
                match departure {
                    ReachDeparture::Velocity(velocity) => Some(velocity),
                    ReachDeparture::Upstream { .. } if upstream_junction.is_none() => {
                        Some(faces[first].previous_velocity_ft_s)
                    }
                    ReachDeparture::Upstream {
                        remaining_s,
                        speed_ft_s,
                    } => {
                        let speed = if local == 0 {
                            junction_seed_speed(
                                faces[first],
                                &tracks,
                                tracking.choose_junction_by_flow,
                            )?
                        } else {
                            speed_ft_s
                        };
                        if tracking.native_junction {
                            let arms: Vec<_> = tracks
                                .iter()
                                .copied()
                                .zip(branch_lengths.iter().copied())
                                .collect();
                            return native_junction_departure(
                                &arms,
                                &junction_velocities,
                                entry,
                                entry_length,
                                remaining_s,
                                speed,
                            );
                        }
                        junction_departure_velocity(
                            &tracks,
                            &junction_velocities,
                            entry,
                            interpolation_length,
                            remaining_s,
                            speed,
                        )
                    }
                }
            })();
            *value = result.ok_or_else(|| {
                format!("unsupported Q1D departure at face {}", first + local + 1)
            })?;
        }
    }
    Ok(values)
}

#[cfg(test)]
mod native_junction_tests {
    use super::*;

    fn face(bits: (u64, u64, u64)) -> AdvectingFace {
        AdvectingFace {
            trial_velocity_ft_s: f64::from_bits(bits.0),
            previous_velocity_ft_s: f64::from_bits(bits.1),
            trial_area_ft2: f64::from_bits(bits.2),
        }
    }

    fn cell(bits: (u64, u64)) -> AdvectingCell {
        AdvectingCell {
            channel_length_ft: f64::from_bits(bits.0),
            effective_length_ft: f64::from_bits(bits.1),
        }
    }

    /// Windows HEC-RAS 7.0.2 one-core 3ReachUnsteady p01 FV, step 8, face 15
    /// (first face below the confluence). Operands are the Rust trial state,
    /// which matches the native face lanes; the authored lengths are 50 and 60 ft.
    #[test]
    fn confluence_departure_matches_windows_step_8() {
        // pass 1
        {
            let faces0 = [
                face((0x3fececeb40000000, 0x3fececeb40000000, 0x4081d3e1816b1c2a)),
                face((0x4003dc0d24b8c307, 0x4003dc0d24b8c307, 0x406a4b91a13f023a)),
                face((0x40013ca39f9f8d6c, 0x40013ca39f9f8d6c, 0x406e693ad5a7f48e)),
                face((0x40026d1e0dabf17f, 0x40026d1e0dabf17f, 0x406c78800e90e084)),
                face((0x400428c9915f00b2, 0x400428c9915f00b2, 0x406a0bd146e84266)),
                face((0x400275aab76ab84f, 0x400275aab76ab84f, 0x406c82e5624c7e97)),
                face((0x40048ed357d5ecdb, 0x40048ed357d5ecdb, 0x4069b46df4eeceaa)),
                face((0x4003f4a717b7c243, 0x4003f4a717b7c243, 0x406a97897fc0711f)),
            ];
            let cells0 = [
                cell((0x407f400000000000, 0x407f0a2030f50814)),
                cell((0x407f400000000000, 0x407f3d6db2f75662)),
                cell((0x4059000000000000, 0x4059000000000001)),
                cell((0x405b800000000000, 0x405b800000000000)),
                cell((0x4072200000000000, 0x4072200000000000)),
                cell((0x407f400000000000, 0x407f3f56262e490e)),
                cell((0x407f400000000000, 0x407f3d9851482365)),
            ];
            let faces1 = [
                face((0x3ffc94d2a0000000, 0x3ffc94d2a0000000, 0x40657c52cfa777a6)),
                face((0x40091c2e0944ca64, 0x40091c2e0944ca64, 0x405879f0df0ea3ee)),
                face((0x400ac07ec56bfa3b, 0x400ac07ec56bfa3b, 0x4056fe7ceef4b248)),
                face((0x400c4fe9f391dfbf, 0x400c4fe9f391dfbf, 0x4055bb3f30a1d3d1)),
                face((0x400dfec88cc1c0f4, 0x400dfec88cc1c0f4, 0x40548949bd2be171)),
                face((0x4011216d54d8b9e6, 0x4011216d54d8b9e6, 0x405202b7b4965ac1)),
            ];
            let cells1 = [
                cell((0x407f400000000000, 0x407f400000000000)),
                cell((0x407f400000000000, 0x407f400000000001)),
                cell((0x405e000000000000, 0x405e000000000001)),
                cell((0x407f400000000000, 0x407f400000000001)),
                cell((0x407f400000000000, 0x407f400000000000)),
            ];
            let arms = [
                (
                    UpstreamTrack {
                        faces: &faces0,
                        cells: &cells0,
                        junction_length_ft: 50.0,
                        trial_discharge_cfs: f64::from_bits(0x40809547f6d3901a),
                    },
                    f64::from(50.0f32 - 25.0f32),
                ),
                (
                    UpstreamTrack {
                        faces: &faces1,
                        cells: &cells1,
                        junction_length_ft: 60.0,
                        trial_discharge_cfs: f64::from_bits(0x40734883dcc9ef2f),
                    },
                    f64::from(60.0f32 - 25.0f32),
                ),
            ];
            let velocity = native_junction_departure(
                &arms,
                &[
                    f64::from_bits(0x4003f4a717b7c243),
                    f64::from_bits(0x4011216d54d8b9e6),
                    f64::from_bits(0x400a642a2d2e7817),
                ],
                2,
                25.0,
                f64::from_bits(0x4072c00000000000),
                f64::from_bits(0x4005ab2f09a90c15),
            )
            .unwrap();
            assert_eq!(velocity.to_bits(), 2.798901890176519f64.to_bits());
        }
        // pass 2
        {
            let faces0 = [
                face((0x3fed1b86a0000000, 0x3fececeb40000000, 0x4081bdbb9f6c1844)),
                face((0x4003e4ef0c470754, 0x4003dc0d24b8c307, 0x406a43e347e35368)),
                face((0x40014332987c018c, 0x40013ca39f9f8d6c, 0x406e6011fa51d3a2)),
                face((0x400272eaaa65c5a2, 0x40026d1e0dabf17f, 0x406c714e4ce887ee)),
                face((0x40042ee3694d86c8, 0x400428c9915f00b2, 0x406a050aadea6c37)),
                face((0x40027b14294dd7c9, 0x400275aab76ab84f, 0x406c7a4094d561f0)),
                face((0x400494eb0c7dba20, 0x40048ed357d5ecdb, 0x4069aa2e451521a4)),
                face((0x4003f8c06e911732, 0x4003f4a717b7c243, 0x406a8c9c81d263aa)),
            ];
            let cells0 = [
                cell((0x407f400000000000, 0x407f0a2716d6d443)),
                cell((0x407f400000000000, 0x407f3da6d265b1cc)),
                cell((0x4059000000000000, 0x4059000000000000)),
                cell((0x405b800000000000, 0x405b800000000000)),
                cell((0x4072200000000000, 0x4072200000000000)),
                cell((0x407f400000000000, 0x407f3f737eef5f56)),
                cell((0x407f400000000000, 0x407f3dcf398d9a57)),
            ];
            let faces1 = [
                face((0x3ffc901830000000, 0x3ffc94d2a0000000, 0x4065859d631b67cd)),
                face((0x4009238796954896, 0x40091c2e0944ca64, 0x40587b2bce5cd1ae)),
                face((0x400acace7b2edf92, 0x400ac07ec56bfa3b, 0x4056fe1651b03e90)),
                face((0x400c5ad7284426d6, 0x400c4fe9f391dfbf, 0x4055bb0669500a44)),
                face((0x400e0c9ae319dece, 0x400dfec88cc1c0f4, 0x405487d1dc544b42)),
                face((0x40112b41183aefb0, 0x4011216d54d8b9e6, 0x4051ff0acee5452d)),
            ];
            let cells1 = [
                cell((0x407f400000000000, 0x407f3fffffffffff)),
                cell((0x407f400000000000, 0x407f400000000000)),
                cell((0x405e000000000000, 0x405e000000000000)),
                cell((0x407f400000000000, 0x407f400000000001)),
                cell((0x407f400000000000, 0x407f400000000000)),
            ];
            let arms = [
                (
                    UpstreamTrack {
                        faces: &faces0,
                        cells: &cells0,
                        junction_length_ft: 50.0,
                        trial_discharge_cfs: f64::from_bits(0x40808e71df72f764),
                    },
                    f64::from(50.0f32 - 25.0f32),
                ),
                (
                    UpstreamTrack {
                        faces: &faces1,
                        cells: &cells1,
                        junction_length_ft: 60.0,
                        trial_discharge_cfs: f64::from_bits(0x407356bbdfe28503),
                    },
                    f64::from(60.0f32 - 25.0f32),
                ),
            ];
            let velocity = native_junction_departure(
                &arms,
                &[
                    f64::from_bits(0x4003f4a717b7c243),
                    f64::from_bits(0x4011216d54d8b9e6),
                    f64::from_bits(0x400a642a2d2e7817),
                ],
                2,
                25.0,
                f64::from_bits(0x4072c00000000000),
                f64::from_bits(0x4005b2bbcc8ad0d9),
            )
            .unwrap();
            assert_eq!(velocity.to_bits(), 2.798369729862325f64.to_bits());
        }
    }

    /// Windows HEC-RAS 7.0.2 one-core 3ReachUnsteady p01 FV, step 49, pass 2,
    /// face 15. Both arms reach past their junction-adjacent face, so each arm
    /// must reconstruct the trial discharge at the faces it reaches.
    #[test]
    fn confluence_departure_matches_windows_step_49_pass_2() {
        let faces0 = [
            face((0x3fece3ef20000000, 0x3fecebd740000000, 0x40864237a9f336de)),
            face((0x40052b5464e36d1a, 0x4005206088687463, 0x406e0c0f34041880)),
            face((0x40028fb8f533a2aa, 0x400286b1b7d6f0d5, 0x40710fb78af10f3f)),
            face((0x40044bae563f8172, 0x400440fb66b2418f, 0x406f2d984532a681)),
            face((0x40066fc84b29a9e5, 0x40066365738f6e03, 0x406c2fb5ccd89162)),
            face((0x40041d0d150fd45d, 0x400413962a73739e, 0x406f64ea3a6d8084)),
            face((0x4005f6c092903936, 0x4005edeadbfca5f4, 0x406ca75ead47e4d9)),
            face((0x4005507918b8783c, 0x4005489d514247cb, 0x406d6ee2cf94dbf2)),
        ];
        let cells0 = [
            cell((0x407f400000000000, 0x407f0edc19ab2231)),
            cell((0x407f400000000000, 0x407f32a80a7c110e)),
            cell((0x4059000000000000, 0x4058ffffffffffff)),
            cell((0x405b800000000000, 0x405b800000000000)),
            cell((0x4072200000000000, 0x40721fffffffffff)),
            cell((0x407f400000000000, 0x407f387e85165e1e)),
            cell((0x407f400000000000, 0x407f35d26aa9ad39)),
        ];
        let faces1 = [
            face((0x3ffbb9daf0000000, 0x3ffbbdaf60000000, 0x406a40cc6b4cc9fc)),
            face((0x4007c54a3880f5e0, 0x4007c1428aa8385c, 0x405e6f2a70af9960)),
            face((0x400bb5e5ef973e1a, 0x400baf8566e82fad, 0x405a05e0b37bec54)),
            face((0x400dee34e9dbb686, 0x400de5ca153415c6, 0x405815609efaf27e)),
            face((0x400f4c8334c2225c, 0x400f46da0ad1d3e7, 0x4056fead40354856)),
            face((0x401200df6b4db9e6, 0x4011fe676eade1b1, 0x4053f512d990b654)),
        ];
        let cells1 = [
            cell((0x407f400000000000, 0x407f400000000000)),
            cell((0x407f400000000000, 0x407f400000000002)),
            cell((0x405e000000000000, 0x405e000000000000)),
            cell((0x407f400000000000, 0x407f400000000000)),
            cell((0x407f400000000000, 0x407f400000000000)),
        ];
        let arms = [
            (
                UpstreamTrack {
                    faces: &faces0,
                    cells: &cells0,
                    junction_length_ft: 50.0,
                    trial_discharge_cfs: f64::from_bits(0x4083a6abc6f396e8),
                },
                f64::from(50.0f32 - 25.0f32),
            ),
            (
                UpstreamTrack {
                    faces: &faces1,
                    cells: &cells1,
                    junction_length_ft: 60.0,
                    trial_discharge_cfs: f64::from_bits(0x40767c5926e6e724),
                },
                f64::from(60.0f32 - 25.0f32),
            ),
        ];
        let velocity = native_junction_departure(
            &arms,
            &[
                f64::from_bits(0x4005489d514247cb),
                f64::from_bits(0x4011fe676eade1b1),
                f64::from_bits(0x400c040f02cce6ea),
            ],
            2,
            25.0,
            f64::from_bits(0x4072c00000000000),
            f64::from_bits(0x40071646cb02acea),
        )
        .unwrap();
        assert_eq!(velocity.to_bits(), 2.9153946717811197f64.to_bits());
    }
}
