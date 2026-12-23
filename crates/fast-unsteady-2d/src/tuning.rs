//! Exact (strict-safe) speed-ups that can be switched off for A/B checks.
//!
//! Each one returns bit-for-bit what the code without it computes; a performance study showed that on every
//! qualified 2D case with MKL and faer. `FAST_UNSTEADY_2D_OFF` takes a comma-separated list of
//! the names below (or `all`) and turns those off, for timing and for re-proving parity.
//!
//! | Name | Change |
//! |---|---|
//! | `face_memo` | per-face memo of `face_section`, keyed by elevation bits |
//! | `trace_edges` | SWE characteristic trace reads precomputed oriented edge vectors |
//! | `active_reuse` | DW keeps the active domain's structure while the wet set is unchanged |
//! | `storage_cache` | DW keeps each cell's `cell_storage`, keyed by stage bits, across iterations and steps |
//! | `fused_rows` | multi-thread DW takes each iteration's rows, pressure product and residual scan in one row pass |

use std::sync::OnceLock;

#[derive(Debug, Clone, Copy)]
pub struct Switches {
    pub face_memo: bool,
    pub trace_edges: bool,
    pub active_reuse: bool,
    pub storage_cache: bool,
    pub fused_rows: bool,
}

impl Switches {
    fn from_env() -> Self {
        let off = std::env::var("FAST_UNSTEADY_2D_OFF").unwrap_or_default();
        let off: Vec<&str> = off.split(',').map(str::trim).collect();
        let on = |name: &str| !(off.contains(&"all") || off.contains(&name));
        Self {
            face_memo: on("face_memo"),
            trace_edges: on("trace_edges"),
            active_reuse: on("active_reuse"),
            storage_cache: on("storage_cache"),
            fused_rows: on("fused_rows"),
        }
    }
}

/// The switches in force (read once from the environment).
#[inline]
pub fn switches() -> &'static Switches {
    static SWITCHES: OnceLock<Switches> = OnceLock::new();
    SWITCHES.get_or_init(Switches::from_env)
}
