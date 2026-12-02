//! Beagle 5.5 imputation engine (`ImpLS`: `ImpData`, `ImpIbs`, `ImpStates`, `ImpLSBaum`).

use beaglers_core::{Config, Window};

/// Placeholder imputation engine descriptor for Milestone 2.
pub struct ImpEngine;

impl ImpEngine {
    pub fn describe(_cfg: &Config, _win: &Window) -> &'static str {
        "beaglers-imp"
    }
}
