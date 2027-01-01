//! The regulatory quarantine of Mode 2.
//!
//! Mode 2 never produces a regulatory result. Three things enforce that here, none of which a
//! caller can switch off:
//!
//! 1. An engine cannot be built without an [`UnqualifiedMode2Token`], and a token exists only
//!    after an explicit opt-in (the CLI's `--allow-unqualified-feature` list, or a call whose
//!    name says what is being accepted). A missing opt-in is a refusal with exit code 3.
//! 2. The [`PercolationGuard`] refuses a `swe-sx` run whose implicit islands have grown past a
//!    tenth of the wet cells: that is a river mesh, where the micro-island scheme has no case.
//! 3. Every result carries [`Mode2Provenance`]: `RegulatoryParityQualified` is false and cannot
//!    be set, and the tier is `NON_PARITY_CONSERVATIVE_SWE`.

use fast_unsteady_h5::{Attr, H5Type, Values};

/// The process exit code of a Mode 2 refusal (the same code the solver uses for its refusals).
pub const REFUSAL_EXIT_CODE: i32 = 3;
/// The opt-in key that admits `swe-hll-tsg` and `swe-sx`. `ras2025-explicit` needs its own.
pub const FEATURE_KEY: &str = "physics.mode2";
/// Additional Mode 2b rule. It never grants access to the physics on its own.
pub const FIRST_STEP_DRY_RAIN: &str = "physics.ras2025_explicit.first_step_dry_rain";
/// The parity tier written with every Mode 2 result.
pub const NATIVE_702_PARITY_TIER: &str = "NON_PARITY_CONSERVATIVE_SWE";
/// The formal packs behind `swe-hll-tsg`: the exact-arithmetic results on its scheme (FloodProofs)
/// and the kernels its steps call ([`crate::proved`]). A pack is named only where it is used.
pub const HLL_PROOF_PACKS: &str = "floodproofs:PR#58,PR#60;rattle:fdonor,fsecant,fhll,fktab";
/// The packs behind `swe-sx` with global steps: the edge charge and the islands' reduction too.
pub const SX_PROOF_PACKS: &str = "floodproofs:PR#58,PR#59;rattle:fdonor,fktab,fcharge";
/// The packs behind local time steps, which have no implicit cells. The command line runs these.
pub const LTS_PROOF_PACKS: &str = "floodproofs:PR#58;rattle:fdonor,fktab";
/// What stands there for `ras2025-explicit`, whose kernels have no proof packs.
pub const NO_PROOF_PACKS: &str = "none";
/// Where the provenance attributes go in a result file.
pub const HDF_GROUP: &str = "Results/Unsteady/FastUnsteady/Mode2";

/// The Mode 2 physics. None is graded against native SWE-ELM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhysicsMode {
    /// Shock-accurate explicit scheme: thrust-form pressure on the face tables, HLL donor split,
    /// tilted-surface reconstruction where a cell has a bed slope.
    SweHllTsg,
    /// Semi-explicit scheme on the HEC-RAS face rule: explicit almost everywhere, with a few
    /// cells at wetting fronts solved implicitly as micro-islands.
    SweSx,
    /// The explicit scheme of HEC-RAS 2025 (a development release), graded against that solver
    /// and not against HEC-RAS 7.0.2.
    Ras2025Explicit,
}

impl PhysicsMode {
    pub const ALL: [Self; 3] = [Self::SweHllTsg, Self::SweSx, Self::Ras2025Explicit];

    /// The value of `--physics`.
    pub fn cli_name(self) -> &'static str {
        match self {
            Self::SweHllTsg => "swe-hll-tsg",
            Self::SweSx => "swe-sx",
            Self::Ras2025Explicit => "ras2025-explicit",
        }
    }

    /// The opt-in key of this physics alone.
    pub fn feature_key(self) -> &'static str {
        match self {
            Self::SweHllTsg => "physics.swe_hll_tsg",
            Self::SweSx => "physics.swe_sx",
            Self::Ras2025Explicit => "physics.ras2025_explicit",
        }
    }

    /// The key that admits this physics along with others, if there is one.
    pub fn shared_key(self) -> Option<&'static str> {
        (self != Self::Ras2025Explicit).then_some(FEATURE_KEY)
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.cli_name() == name)
    }
}

/// Why Mode 2 stopped.
#[derive(Debug, Clone, PartialEq)]
pub enum Mode2Error {
    /// No opt-in was given for the physics.
    NotOptedIn { mode: PhysicsMode },
    /// The implicit islands hold too large a share of the wet cells.
    Percolation {
        implicit_cells: usize,
        wet_cells: usize,
        limit_fraction: f64,
        step: u64,
    },
    /// An island left a dense core larger than the direct solve accepts.
    IslandCore {
        core: usize,
        limit: usize,
        step: u64,
    },
    /// The input is not something Mode 2 can run.
    Input(String),
    /// A solve failed (not a refusal).
    Solver(String),
    /// The CUDA engine failed or is not available.
    Gpu(String),
}

impl Mode2Error {
    /// 3 for a refusal, 1 for a failure.
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::NotOptedIn { .. }
            | Self::Percolation { .. }
            | Self::IslandCore { .. }
            | Self::Input(_) => REFUSAL_EXIT_CODE,
            Self::Solver(_) | Self::Gpu(_) => 1,
        }
    }

    pub fn is_refusal(&self) -> bool {
        self.exit_code() == REFUSAL_EXIT_CODE
    }
}

impl std::fmt::Display for Mode2Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotOptedIn { mode } => {
                write!(
                    f,
                    "--physics {} is unqualified, non-parity physics: it needs \
                     --allow-unqualified-feature {}",
                    mode.cli_name(),
                    mode.feature_key()
                )?;
                mode.shared_key()
                    .map_or(Ok(()), |key| write!(f, " (or {key})"))
            }
            Self::Percolation {
                implicit_cells,
                wet_cells,
                limit_fraction,
                step,
            } => write!(
                f,
                "refused at step {step}: {implicit_cells} of {wet_cells} wet cells are in implicit \
                 islands, more than {:.0} %. This mesh is not a micro-island case; use --physics \
                 hecras-702",
                limit_fraction * 100.0
            ),
            Self::IslandCore { core, limit, step } => write!(
                f,
                "refused at step {step}: an implicit island left a dense core of {core} cells \
                 (limit {limit})"
            ),
            Self::Input(m) => write!(f, "refused: {m}"),
            Self::Solver(m) => write!(f, "solver failure: {m}"),
            Self::Gpu(m) => write!(f, "CUDA engine: {m}"),
        }
    }
}

impl std::error::Error for Mode2Error {}

/// Proof that the caller opted in to unqualified Mode 2 physics. It cannot be built any other
/// way: the field is private and there is no `Default`.
#[derive(Debug)]
pub struct UnqualifiedMode2Token {
    mode: PhysicsMode,
    first_step_dry_rain: bool,
}

impl UnqualifiedMode2Token {
    /// From the keys of `--allow-unqualified-feature`. Refuses (exit code 3) unless the list
    /// names this physics or the key it shares with others.
    pub fn from_allowed_features<'a>(
        mode: PhysicsMode,
        allowed: impl IntoIterator<Item = &'a str>,
    ) -> Result<Self, Mode2Error> {
        let mut named = false;
        let mut first_step_dry_rain = false;
        for key in allowed {
            named |= Some(key) == mode.shared_key() || key == mode.feature_key();
            first_step_dry_rain |=
                mode == PhysicsMode::Ras2025Explicit && key == FIRST_STEP_DRY_RAIN;
        }
        if named {
            Ok(Self {
                mode,
                first_step_dry_rain,
            })
        } else {
            Err(Mode2Error::NotOptedIn { mode })
        }
    }

    /// For a caller that is not the CLI: the name is the acknowledgement.
    pub fn i_accept_results_that_are_not_regulatory(mode: PhysicsMode) -> Self {
        Self {
            mode,
            first_step_dry_rain: false,
        }
    }

    /// Whether the caller explicitly requested rain on dry cells from the first rainy step.
    pub fn first_step_dry_rain(&self) -> bool {
        self.first_step_dry_rain
    }

    pub fn mode(&self) -> PhysicsMode {
        self.mode
    }
}

/// Refuses a run whose implicit islands percolate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PercolationGuard {
    /// The largest share of the wet cells that may be island unknowns (0.10).
    pub max_fraction: f64,
    /// Islands of at most this many cells in all never trip the guard: a handful of cells is a
    /// large share of a mesh that has only begun to wet, and is exactly the micro-island case.
    pub min_cells: usize,
}

impl Default for PercolationGuard {
    fn default() -> Self {
        Self {
            max_fraction: 0.10,
            min_cells: 32,
        }
    }
}

impl PercolationGuard {
    pub fn check(
        &self,
        implicit_cells: usize,
        wet_cells: usize,
        step: u64,
    ) -> Result<(), Mode2Error> {
        let over_share = implicit_cells as f64 > self.max_fraction * wet_cells as f64;
        if implicit_cells > self.min_cells && over_share {
            return Err(Mode2Error::Percolation {
                implicit_cells,
                wet_cells,
                limit_fraction: self.max_fraction,
                step,
            });
        }
        Ok(())
    }
}

/// The non-parity provenance of a Mode 2 result.
#[derive(Debug, Clone, PartialEq)]
pub struct Mode2Provenance {
    physics_mode: PhysicsMode,
    first_step_dry_rain: bool,
    /// `cpu` or `cuda`.
    pub engine: String,
    /// The source revision, when the caller knows it.
    pub source_revision: Option<String>,
}

impl Mode2Provenance {
    pub fn new(token: &UnqualifiedMode2Token, engine: &str) -> Self {
        Self {
            physics_mode: token.mode(),
            first_step_dry_rain: token.first_step_dry_rain(),
            engine: engine.to_string(),
            source_revision: None,
        }
    }

    pub fn physics_mode(&self) -> PhysicsMode {
        self.physics_mode
    }

    /// Always false: there is no way to set it.
    pub fn regulatory_parity_qualified(&self) -> bool {
        false
    }

    pub fn native_702_parity_tier(&self) -> &'static str {
        NATIVE_702_PARITY_TIER
    }

    /// The formal packs behind what this engine runs, not all that the crate carries.
    pub fn formal_proof_packs(&self) -> &'static str {
        match self.physics_mode {
            PhysicsMode::Ras2025Explicit => NO_PROOF_PACKS,
            _ if self.local_steps() => LTS_PROOF_PACKS,
            PhysicsMode::SweSx => SX_PROOF_PACKS,
            PhysicsMode::SweHllTsg => HLL_PROOF_PACKS,
        }
    }

    /// `cpu-lts`, `cuda-lts` and `cuda-lts-host-reference` step each cell by itself.
    fn local_steps(&self) -> bool {
        self.engine.split('-').any(|part| part == "lts")
    }

    /// Refuses to let this provenance stand in a new result file. A writer calls it before it makes
    /// anything, with the physics whose results it writes and the engines that make them, so a file
    /// cannot say it came from another physics or another kind of machine, and no file is replaced.
    pub(crate) fn admit(
        &self,
        path: &std::path::Path,
        physics: &[PhysicsMode],
        engines: &[&str],
    ) -> Result<(), Mode2Error> {
        let name = self.physics_mode.cli_name();
        if !physics.contains(&self.physics_mode) {
            let made: Vec<_> = physics.iter().map(|p| p.cli_name()).collect();
            return Err(Mode2Error::Input(format!(
                "the provenance says {name}, and this is a result of {}",
                made.join(" or ")
            )));
        }
        if !engines.contains(&self.engine.as_str()) {
            return Err(Mode2Error::Input(format!(
                "the provenance names the engine {:?}; a {name} result comes from {}",
                self.engine,
                engines.join(", ")
            )));
        }
        // A link that leads nowhere is in the way too.
        match std::fs::symlink_metadata(path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(Mode2Error::Input(format!("{}: {e}", path.display()))),
            Ok(_) => Err(Mode2Error::Input(format!(
                "refusing to overwrite {}",
                path.display()
            ))),
        }
    }

    /// The attributes of the [`HDF_GROUP`] group. `RegulatoryParityQualified` is an unsigned
    /// byte, 0.
    pub fn hdf_attrs(&self) -> Vec<Attr> {
        let mut attrs = vec![
            Attr::text("PhysicsMode", self.physics_mode.cli_name()),
            Attr {
                name: "RegulatoryParityQualified".into(),
                dtype: H5Type::Int {
                    size: 1,
                    signed: false,
                },
                shape: None,
                values: Values::Bytes(vec![u8::from(self.regulatory_parity_qualified())]),
            },
            Attr::text("Native702ParityTier", self.native_702_parity_tier()),
            Attr::text("FormalProofPacks", self.formal_proof_packs()),
            Attr::text("Engine", &self.engine),
        ];
        if self.first_step_dry_rain {
            attrs.push(Attr::text("UnqualifiedFeaturesUsed", FIRST_STEP_DRY_RAIN));
        }
        if let Some(rev) = &self.source_revision {
            attrs.push(Attr::text("SourceRevision", rev));
        }
        attrs
    }

    /// The same facts for a run receipt.
    pub fn receipt(&self) -> serde_json::Value {
        serde_json::json!({
            "physics_mode": self.physics_mode.cli_name(),
            "regulatory_parity_eligible": false,
            "RegulatoryParityQualified": self.regulatory_parity_qualified(),
            "Native702ParityTier": self.native_702_parity_tier(),
            "FormalProofPacks": self.formal_proof_packs(),
            "engine": self.engine,
            "source_revision": self.source_revision,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_opt_in_is_a_refusal_with_exit_code_3() {
        let err =
            UnqualifiedMode2Token::from_allowed_features(PhysicsMode::SweSx, ["solver.gpu_swe"])
                .unwrap_err();
        assert_eq!(
            err,
            Mode2Error::NotOptedIn {
                mode: PhysicsMode::SweSx
            }
        );
        assert_eq!(err.exit_code(), 3);
        assert!(
            err.to_string()
                .contains("--allow-unqualified-feature physics.swe_sx")
        );
        let none: [&str; 0] = [];
        assert!(
            UnqualifiedMode2Token::from_allowed_features(PhysicsMode::SweHllTsg, none).is_err()
        );
        // the other physics' key is not an opt-in for this one
        assert!(
            UnqualifiedMode2Token::from_allowed_features(
                PhysicsMode::SweSx,
                ["physics.swe_hll_tsg"]
            )
            .is_err()
        );
    }

    #[test]
    fn an_opt_in_names_the_physics() {
        for mode in PhysicsMode::ALL {
            let t =
                UnqualifiedMode2Token::from_allowed_features(mode, [mode.feature_key()]).unwrap();
            assert_eq!(t.mode(), mode);
            assert_eq!(
                UnqualifiedMode2Token::from_allowed_features(mode, [FEATURE_KEY]).is_ok(),
                mode != PhysicsMode::Ras2025Explicit
            );
            assert_eq!(PhysicsMode::parse(mode.cli_name()), Some(mode));
        }
        assert_eq!(PhysicsMode::parse("hecras-702"), None);
    }

    #[test]
    fn provenance_is_never_parity_qualified() {
        let token =
            UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(PhysicsMode::SweSx);
        let p = Mode2Provenance::new(&token, "cpu");
        assert!(!p.regulatory_parity_qualified());
        assert_eq!(p.native_702_parity_tier(), "NON_PARITY_CONSERVATIVE_SWE");
        let r = p.receipt();
        assert_eq!(r["regulatory_parity_eligible"], false);
        assert_eq!(r["RegulatoryParityQualified"], false);
        assert_eq!(r["physics_mode"], "swe-sx");
        let attrs = p.hdf_attrs();
        let names: Vec<&str> = attrs.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "PhysicsMode",
                "RegulatoryParityQualified",
                "Native702ParityTier",
                "FormalProofPacks",
                "Engine"
            ]
        );
        match &attrs[1].values {
            Values::Bytes(b) => assert_eq!(b, &[0u8]),
            _ => panic!("a byte"),
        }
    }

    #[test]
    fn a_result_names_only_the_proofs_its_engine_uses() {
        let hll = "floodproofs:PR#58,PR#60;rattle:fdonor,fsecant,fhll,fktab";
        let sx = "floodproofs:PR#58,PR#59;rattle:fdonor,fktab,fcharge";
        let lts = "floodproofs:PR#58;rattle:fdonor,fktab";
        for (mode, engine, packs) in [
            (PhysicsMode::SweHllTsg, "cpu", hll),
            (PhysicsMode::SweHllTsg, "cuda", hll),
            (PhysicsMode::SweSx, "cpu", sx),
            (PhysicsMode::SweSx, "cuda", sx),
            (PhysicsMode::SweSx, "cpu-lts", lts),
            (PhysicsMode::SweSx, "cuda-lts", lts),
            (PhysicsMode::SweSx, "cuda-lts-host-reference", lts),
            (PhysicsMode::Ras2025Explicit, "cpu", "none"),
        ] {
            let token = UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(mode);
            let p = Mode2Provenance::new(&token, engine);
            assert_eq!(p.formal_proof_packs(), packs, "{mode:?} {engine}");
            assert_eq!(p.receipt()["FormalProofPacks"], packs);
            // `jury::stable` has no caller but its unit test. Name it here when an engine calls it.
            assert!(!packs.contains("fjury"));
        }
    }

    #[test]
    fn the_hecras_2025_scheme_claims_no_proof_and_no_parity() {
        let mode = PhysicsMode::Ras2025Explicit;
        let refused =
            UnqualifiedMode2Token::from_allowed_features(mode, [FEATURE_KEY]).unwrap_err();
        assert!(!refused.to_string().contains(FEATURE_KEY), "{refused}");
        let token = UnqualifiedMode2Token::i_accept_results_that_are_not_regulatory(mode);
        let r = Mode2Provenance::new(&token, "cpu").receipt();
        assert_eq!(r["physics_mode"], "ras2025-explicit");
        assert_eq!(r["FormalProofPacks"], "none");
        assert_eq!(r["RegulatoryParityQualified"], false);
    }

    #[test]
    fn the_guard_refuses_a_percolating_island_and_spares_a_handful_of_cells() {
        let g = PercolationGuard::default();
        assert!(g.check(0, 0, 0).is_ok());
        assert!(g.check(20, 40, 1).is_ok(), "20 cells are under the floor");
        assert!(g.check(100, 1000, 1).is_ok(), "exactly a tenth is allowed");
        let err = g.check(101, 1000, 7).unwrap_err();
        assert!(err.is_refusal());
        assert!(matches!(
            err,
            Mode2Error::Percolation {
                implicit_cells: 101,
                wet_cells: 1000,
                step: 7,
                ..
            }
        ));
        assert!(err.to_string().contains("hecras-702"));
    }
}
