//! Beagle 5.5 phasing engine (`PhaseLS`: `PbwtDivUpdater`, `PhaseBaum2`, `Stage2Baum`).

use beaglers_core::{Config, Window};

/// Placeholder phasing engine descriptor for Milestone 3.
pub struct PhaseEngine;

impl PhaseEngine {
    pub fn describe(_cfg: &Config, _win: &Window) -> &'static str {
        "beaglers-phase"
    }
}
