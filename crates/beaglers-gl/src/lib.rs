//! Beagle 4.1 GL front-end (`MergeableDag`, `SingleBaum`, `RecombSingleBaum`, `ConsensusPhaser`).

use beaglers_core::{Config, GlMatrix};

/// Placeholder GL calling/phasing engine descriptor for Milestone 4.
pub struct GlEngine;

impl GlEngine {
    pub fn describe(_cfg: &Config, _gl: &GlMatrix) -> &'static str {
        "beaglers-gl"
    }
}
