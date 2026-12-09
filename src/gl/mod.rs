//! Beagle 4.1 GL front-end: arena-flattened CSR `MergeableDag`/`ImmutableDag`,
//! `LinkageEquilibriumDag`, `SingleBaum`, `RecombSingleBaum`, `ConsensusPhaser`,
//! `GenotypeCorrection`, `GenotypeValues`, and `gl_phase_window`.

pub mod consensus;
pub mod dag;
pub mod gl_pipeline;
pub mod gl_view;
pub mod recomb_baum;
pub mod sampler;
pub mod single_baum;

pub use consensus::{
    ConsensusPhaser, GenotypeCorrection, GenotypeValues, HapPair, hap_pairs_to_matrix,
};
pub use dag::{
    Dag, ImmutableDag, ImmutableLevelSlices, LinkageEquilibriumDag, MergeableDag, MergeableDagLevel,
};
pub use gl_pipeline::{GlPipelineContext, gl_phase_window, gl_phase_window_with_ctx};
pub use gl_view::GlView;
pub use recomb_baum::{
    PermittedStates, RecombSingleBaum, RecombSingleNodes, RestrictedDag,
};
pub use sampler::{GlBaumPool, HapPairSampler, RecombHapPairSampler, compute_recomb_rate, compute_weights};
pub use single_baum::{SingleBaum, SingleNodes};
