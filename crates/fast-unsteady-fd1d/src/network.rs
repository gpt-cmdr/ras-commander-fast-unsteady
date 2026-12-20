//! Network topology: cross-section nodes, reaches, junction connections and the row/column
//! numbering of the unknowns.
//!
//! Sources (all from the geometry preprocessor groups in the plan HDF):
//! - `Geometry/GeomPreprocess/Reach Connections`: `ICSU`/`ICSD` (first/last node of each reach,
//!   one-based), `IUSTYP`/`IDSTYP` (end types), `NUCON`/`NDCON` (connected nodes),
//!   `NNUCON`/`NNDCON`, `QSIGNU`/`QSIGND` (flow signs).
//! - `Geometry/GeomPreprocess/Skyline/IROWZ`: the row of each node's stage increment; the flow
//!   increment is the row before it (P1-02 section 1).
//!
//! End-type codes, as observed on our own JunctionHydraulics g03 and 3ReachUnsteady g02 data and
//! cross-checked numerically against the native PARDISO-captured matrix of JH p04 (rows 8, 9, 17):
//! | code | end | row on the end node | meaning |
//! |---|---|---|---|
//! | 0 | either | external boundary condition | from `Event Conditions` |
//! | 5 | downstream | stage row of the last node | flow continuity: `sum QSIGND * dQ` over `NDCON` |
//! | 3 | upstream | flow row of the first node | stage equality with the `NUCON` node |
//! | 6 | downstream | stage row of the last node | stage equality with the `NDCON` node |
//! | 2 | upstream | flow row of the first node | flow continuity: `sum QSIGNU * dQ` over `NUCON` |
//! | 7 | downstream | stage row of the last node | stage equality with the storage area in `NDCON` |
//! | 5 | upstream | flow row of the first node | stage equality with the storage area in `NUCON`, plus the node's stage row |
//! Codes 2 and 6 are inferred from 3ReachUnsteady's confluence by symmetry with 3 and 5 and are
//! not yet confirmed against a captured matrix.

use crate::Refusal;
use fast_unsteady_bundle::hdf::H5;
use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum EndKind {
    /// External boundary (a boundary condition row).
    External,
    /// `sum(sign * dQ_node)` over the listed nodes = `-sum(sign * Q*)`.
    FlowContinuity { nodes: Vec<usize>, signs: Vec<f32> },
    /// `+dZ_this - dZ_partner = Z_partner* - Z_this*`.
    StageEquality { partner: usize },
    /// Storage area at the reach end, with a zero-based pool and one-based stage row.
    StorageStage { pool: usize, row: usize },
}

/// A reach end that opens into a storage area.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StorageEnd {
    /// Zero-based cross section.
    pub(crate) node: usize,
    /// The pool heads the reach, so positive reach flow leaves the pool.
    pub(crate) upstream: bool,
}

impl StorageEnd {
    /// The flow into the pool when the section carries `q`.
    pub(crate) fn into_pool(self, q: f32) -> f32 {
        if self.upstream { -q } else { q }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Reach {
    /// Zero-based node range, inclusive.
    pub first: usize,
    pub last: usize,
    pub upstream: EndKind,
    pub downstream: EndKind,
}

#[derive(Debug, Clone, Serialize)]
pub struct Network {
    pub nodes: usize,
    pub reaches: Vec<Reach>,
    /// One-based skyline row of each node's stage unknown (`IROWZ`); flow is `row_z - 1`.
    pub row_z: Vec<usize>,
    pub nrow: usize,
    /// The first reach's upstream flow is supplied by the mesh at each trial.
    #[serde(skip)]
    pub(crate) upstream_mesh: bool,
    /// The first reach's downstream stage is supplied by the mesh at each trial.
    #[serde(skip)]
    pub(crate) downstream_mesh: bool,
    /// The mesh's interface stage that closes the steady initial profile at a downstream mesh
    /// end, once the area has warmed up with the reach-end flow. `None` before then.
    #[serde(skip)]
    pub(crate) mesh_end_stage: Option<f32>,
    /// Pools sit beside lateral weirs into 2D areas (a lateral-coupled layout with pools).
    #[serde(skip)]
    pub(crate) mesh_pools: bool,
    /// Reach ends in native NSACON order for each geometry storage area.
    #[serde(skip)]
    pub(crate) storage_attachments: Vec<Vec<StorageEnd>>,
}

impl Network {
    /// Reads cross-section connectivity for the shared steady initialization.
    pub(crate) fn from_hdf(hdf: &H5, nodes: usize) -> Result<Self, Refusal> {
        const RC: &str = "Geometry/GeomPreprocess/Reach Connections";
        const SK: &str = "Geometry/GeomPreprocess/Skyline";
        let i32s = |p: &str| -> Result<Vec<i32>, Refusal> { Ok(hdf.i32_array(p)?.1) };
        let f32s = |p: &str| -> Result<Vec<f32>, Refusal> { Ok(hdf.f32_array(p)?.1) };
        let nrow = hdf
            .attrs(SK)?
            .get("NROW")
            .and_then(|v| v.as_i64())
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| Refusal::invalid("Skyline@NROW missing or invalid"))?;
        let (ushape, nucon) = hdf.i32_array(&format!("{RC}/NUCON"))?;
        let width = *ushape.get(1).unwrap_or(&1) as usize;
        Self::new(
            nodes,
            nrow,
            &i32s(&format!("{SK}/IROWZ"))?,
            &i32s(&format!("{RC}/ICSU"))?,
            &i32s(&format!("{RC}/ICSD"))?,
            &i32s(&format!("{RC}/IUSTYP"))?,
            &i32s(&format!("{RC}/IDSTYP"))?,
            &nucon,
            &i32s(&format!("{RC}/NDCON"))?,
            &i32s(&format!("{RC}/NNUCON"))?,
            &i32s(&format!("{RC}/NNDCON"))?,
            &f32s(&format!("{RC}/QSIGNU"))?,
            &f32s(&format!("{RC}/QSIGND"))?,
            width,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        nodes: usize,
        nrow: usize,
        irowz: &[i32],
        icsu: &[i32],
        icsd: &[i32],
        iustyp: &[i32],
        idstyp: &[i32],
        nucon: &[i32],
        ndcon: &[i32],
        nnucon: &[i32],
        nndcon: &[i32],
        qsignu: &[f32],
        qsignd: &[f32],
        width: usize,
    ) -> Result<Self, Refusal> {
        Self::build(
            nodes, nrow, irowz, icsu, icsd, iustyp, idstyp, nucon, ndcon, nnucon, nndcon, qsignu,
            qsignd, width, None,
        )
    }

    /// Builds a network whose reach ends may open into storage areas.
    ///
    /// IROWZSA defines the storage rows in geometry order. NSAC partitions the signed
    /// one-based NSACON node list in that same order; a negative node is an upstream end.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_storage(
        nodes: usize,
        nrow: usize,
        irowz: &[i32],
        icsu: &[i32],
        icsd: &[i32],
        iustyp: &[i32],
        idstyp: &[i32],
        nucon: &[i32],
        ndcon: &[i32],
        nnucon: &[i32],
        nndcon: &[i32],
        qsignu: &[f32],
        qsignd: &[f32],
        width: usize,
        storage_rows: &[i32],
        nsac: &[i32],
        nsacon: &[i32],
    ) -> Result<Self, Refusal> {
        Self::build(
            nodes,
            nrow,
            irowz,
            icsu,
            icsd,
            iustyp,
            idstyp,
            nucon,
            ndcon,
            nnucon,
            nndcon,
            qsignu,
            qsignd,
            width,
            (!storage_rows.is_empty() || !nsac.is_empty() || !nsacon.is_empty()).then_some((
                storage_rows,
                nsac,
                nsacon,
            )),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        nodes: usize,
        nrow: usize,
        irowz: &[i32],
        icsu: &[i32],
        icsd: &[i32],
        iustyp: &[i32],
        idstyp: &[i32],
        nucon: &[i32],
        ndcon: &[i32],
        nnucon: &[i32],
        nndcon: &[i32],
        qsignu: &[f32],
        qsignd: &[f32],
        width: usize,
        storage: Option<(&[i32], &[i32], &[i32])>,
    ) -> Result<Self, Refusal> {
        if irowz.len() != nodes {
            return Err(Refusal::invalid("IROWZ length differs from the node count"));
        }
        let row_z: Vec<usize> = irowz.iter().map(|&r| r as usize).collect();
        for (i, &r) in row_z.iter().enumerate() {
            if r < 2 || r > nrow {
                return Err(Refusal::invalid(format!(
                    "IROWZ[{}] = {r} out of range",
                    i + 1
                )));
            }
        }
        let nr = icsu.len();
        let entries = nr.saturating_mul(width);
        if [
            icsd.len(),
            iustyp.len(),
            idstyp.len(),
            nnucon.len(),
            nndcon.len(),
        ]
        .into_iter()
        .any(|size| size != nr)
            || [nucon.len(), ndcon.len(), qsignu.len(), qsignd.len()]
                .into_iter()
                .any(|size| size < entries)
        {
            return Err(Refusal::invalid("inconsistent reach connection dimensions"));
        }
        let storage_rows = storage.map_or(&[][..], |(rows, _, _)| rows);
        let node = |v: i32| -> Result<usize, Refusal> {
            if v < 1 || v as usize > nodes {
                Err(Refusal::invalid(format!("node index {v} out of range")))
            } else {
                Ok(v as usize - 1)
            }
        };
        let storage_end = |reach: usize, count: i32, index: Option<i32>, table: &str| {
            let index = index.filter(|_| count == 1).ok_or_else(|| {
                Refusal::invalid(format!(
                    "reach {reach} storage end needs one {table} storage area"
                ))
            })?;
            let pool = usize::try_from(index)
                .ok()
                .and_then(|i| i.checked_sub(1))
                .filter(|&i| i < storage_rows.len())
                .ok_or_else(|| {
                    Refusal::invalid(format!(
                        "reach {reach} {table} storage area {index} is out of range"
                    ))
                })?;
            let row = storage_rows[pool] as usize;
            if !(1..=nrow).contains(&row) {
                return Err(Refusal::invalid(format!(
                    "reach {reach} storage area {index} has no valid stage row"
                )));
            }
            Ok(EndKind::StorageStage { pool, row })
        };
        let mut reaches = Vec::with_capacity(nr);
        for r in 0..nr {
            let (first, last) = (node(icsu[r])?, node(icsd[r])?);
            if last < first + 1 {
                return Err(Refusal::unsupported(
                    "network.single_node_reach",
                    format!("reach {} has fewer than two cross sections", r + 1),
                    "P2",
                ));
            }
            for i in first..last {
                if row_z[i + 1] != row_z[i] + 2 {
                    return Err(Refusal::invalid(format!(
                        "reach {}: IROWZ is not consecutive pairs",
                        r + 1
                    )));
                }
            }
            let row = |v: &[i32], k: usize| v[r * width + k];
            let rowf = |v: &[f32], k: usize| v[r * width + k];
            let upstream = match iustyp[r] {
                0 => EndKind::External,
                3 => {
                    if nnucon[r] != 1 || width == 0 {
                        return Err(Refusal::unsupported(
                            "network.junction",
                            format!(
                                "reach {} upstream type 3 with {} partners",
                                r + 1,
                                nnucon[r]
                            ),
                            "P2",
                        ));
                    }
                    EndKind::StageEquality {
                        partner: node(row(nucon, 0))?,
                    }
                }
                2 => {
                    let k = continuity_terms(nnucon[r], width)?;
                    EndKind::FlowContinuity {
                        nodes: (0..k)
                            .map(|j| node(row(nucon, j)))
                            .collect::<Result<_, _>>()?,
                        signs: (0..k).map(|j| rowf(qsignu, j)).collect(),
                    }
                }
                5 if storage.is_some() => {
                    let index = (width > 0).then(|| row(nucon, 0));
                    storage_end(r + 1, nnucon[r], index, "NUCON")?
                }
                t => {
                    return Err(Refusal::unsupported(
                        "network.reach_end_type",
                        format!("reach {} upstream end type {t}", r + 1),
                        "P2",
                    ));
                }
            };
            let downstream = match idstyp[r] {
                0 => EndKind::External,
                5 => {
                    let k = continuity_terms(nndcon[r], width)?;
                    EndKind::FlowContinuity {
                        nodes: (0..k)
                            .map(|j| node(row(ndcon, j)))
                            .collect::<Result<_, _>>()?,
                        signs: (0..k).map(|j| rowf(qsignd, j)).collect(),
                    }
                }
                6 => {
                    if nndcon[r] != 1 || width == 0 {
                        return Err(Refusal::unsupported(
                            "network.junction",
                            format!(
                                "reach {} downstream type 6 with {} partners",
                                r + 1,
                                nndcon[r]
                            ),
                            "P2",
                        ));
                    }
                    EndKind::StageEquality {
                        partner: node(row(ndcon, 0))?,
                    }
                }
                7 if storage.is_some() => {
                    let index = (width > 0).then(|| row(ndcon, 0));
                    storage_end(r + 1, nndcon[r], index, "NDCON")?
                }
                t => {
                    return Err(Refusal::unsupported(
                        "network.reach_end_type",
                        format!("reach {} downstream end type {t}", r + 1),
                        "P2",
                    ));
                }
            };
            reaches.push(Reach {
                first,
                last,
                upstream,
                downstream,
            });
        }
        let storage_attachments = match storage {
            Some((rows, nsac, nsacon)) => {
                validate_rows(nrow, &row_z, rows)?;
                read_storage_attachments(nodes, &reaches, rows.len(), nsac, nsacon)?
            }
            None => Vec::new(),
        };
        Ok(Self {
            nodes,
            reaches,
            row_z,
            nrow,
            upstream_mesh: false,
            downstream_mesh: false,
            mesh_end_stage: None,
            mesh_pools: false,
            storage_attachments,
        })
    }

    /// Whether one reach end takes its flow from a directly attached 2D area at each trial.
    #[inline]
    pub(crate) fn mesh_end(&self) -> bool {
        self.upstream_mesh || self.downstream_mesh
    }

    /// Whether the network is solved with 2D areas, so 1D-2D plan settings govern its pool
    /// laterals.
    #[inline]
    pub(crate) fn with_2d(&self) -> bool {
        self.mesh_end() || self.mesh_pools
    }

    /// One-based column of the flow unknown of a zero-based node.
    #[inline]
    pub fn col_q(&self, node: usize) -> usize {
        self.row_z[node] - 1
    }

    /// One-based column of the stage unknown of a zero-based node.
    #[inline]
    pub fn col_z(&self, node: usize) -> usize {
        self.row_z[node]
    }
}

fn continuity_terms(connected: i32, width: usize) -> Result<usize, Refusal> {
    usize::try_from(connected)
        .ok()
        .filter(|&count| count < width)
        .map(|count| count + 1)
        .ok_or_else(|| Refusal::invalid("junction connection count exceeds width"))
}

fn validate_rows(nrow: usize, row_z: &[usize], rows: &[i32]) -> Result<(), Refusal> {
    let mut present = vec![false; nrow];
    for row in row_z.iter().flat_map(|&row| [row - 1, row]).chain(
        rows.iter()
            .filter(|&&row| row != 0)
            .map(|&row| row as usize),
    ) {
        let slot = present
            .get_mut(row - 1)
            .ok_or_else(|| Refusal::invalid("storage stage row is out of range"))?;
        if std::mem::replace(slot, true) {
            return Err(Refusal::invalid(format!("skyline row {row} is reused")));
        }
    }
    if present.contains(&false) {
        return Err(Refusal::invalid(
            "IROWZ and IROWZSA do not cover every skyline row",
        ));
    }
    Ok(())
}

fn read_storage_attachments(
    nodes: usize,
    reaches: &[Reach],
    pools: usize,
    nsac: &[i32],
    mut nsacon: &[i32],
) -> Result<Vec<Vec<StorageEnd>>, Refusal> {
    if nsac.len() != pools {
        return Err(Refusal::invalid("NSAC length differs from IROWZSA"));
    }
    // A section is the first of one reach or the last of one, never both.
    let mut expected = vec![None; nodes];
    for reach in reaches {
        for (end, node, upstream) in [
            (&reach.upstream, reach.first, true),
            (&reach.downstream, reach.last, false),
        ] {
            if let EndKind::StorageStage { pool, .. } = *end
                && expected[node].replace((pool, upstream)).is_some()
            {
                return Err(Refusal::invalid("duplicate reach end at storage area"));
            }
        }
    }
    let mut attachments = Vec::with_capacity(pools);
    for (pool, &count) in nsac.iter().enumerate() {
        let count = usize::try_from(count)
            .map_err(|_| Refusal::invalid("negative NSAC attachment count"))?;
        let (ends, rest) = nsacon
            .split_at_checked(count)
            .ok_or_else(|| Refusal::invalid("NSACON list is shorter than NSAC counts"))?;
        nsacon = rest;
        let mut pool_ends = Vec::with_capacity(count);
        for &end in ends {
            let upstream = end < 0;
            let node = (end.unsigned_abs() as usize)
                .checked_sub(1)
                .filter(|&node| node < nodes)
                .ok_or_else(|| Refusal::invalid(format!("NSACON node {end} out of range")))?;
            if expected[node].take() != Some((pool, upstream)) {
                return Err(Refusal::invalid(format!(
                    "NSACON node {end} does not match a unique reach end at storage area {}",
                    pool + 1
                )));
            }
            pool_ends.push(StorageEnd { node, upstream });
        }
        attachments.push(pool_ends);
    }
    if !nsacon.is_empty() || expected.iter().any(Option::is_some) {
        return Err(Refusal::invalid(
            "NSACON list does not cover exactly the storage reach ends",
        ));
    }
    Ok(attachments)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One reach of three sections between an optional pool at each end. The pools take rows 7
    /// and 8.
    fn reach(
        types: [i32; 2],
        pools: [i32; 2],
        nsac: &[i32],
        nsacon: &[i32],
    ) -> Result<Network, Refusal> {
        let [up, down] = types.map(|kind| [kind]);
        let [nucon, ndcon] = pools.map(|pool| [pool]);
        Network::new_with_storage(
            3,
            8,
            &[2, 4, 6],
            &[1],
            &[3],
            &up,
            &down,
            &nucon,
            &ndcon,
            &[1],
            &[1],
            &[0.0],
            &[0.0],
            1,
            &[7, 8],
            nsac,
            nsacon,
        )
    }

    #[test]
    fn a_pool_can_head_or_end_a_reach() {
        let net = reach([5, 7], [2, 1], &[1, 1], &[3, -1]).unwrap();
        assert_eq!(
            net.reaches[0].upstream,
            EndKind::StorageStage { pool: 1, row: 8 }
        );
        assert_eq!(
            net.reaches[0].downstream,
            EndKind::StorageStage { pool: 0, row: 7 }
        );
        let [end, head] = [&net.storage_attachments[0], &net.storage_attachments[1]];
        assert_eq!((end[0].node, end[0].into_pool(5.0)), (2, 5.0));
        assert_eq!((head[0].node, head[0].into_pool(5.0)), (0, -5.0));
    }

    #[test]
    fn the_attachment_list_must_match_the_reach_ends() {
        for (nsac, nsacon) in [
            // The sign names the other end.
            (&[0, 1], &[1][..]),
            // The wrong section, the wrong pool, no entry, and no such section.
            (&[0, 1], &[-2]),
            (&[1, 0], &[-1]),
            (&[0, 0], &[]),
            (&[0, 1], &[0]),
        ] {
            let net = reach([5, 0], [2, 0], nsac, nsacon);
            assert!(net.is_err(), "{nsac:?} {nsacon:?}");
        }
        assert!(reach([5, 0], [3, 0], &[0, 1], &[-1]).is_err());
    }
}
