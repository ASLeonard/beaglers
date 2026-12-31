//! Beagle 4.1 GL front-end: arena-flattened CSR `MergeableDag`/`ImmutableDag`,
//! `LinkageEquilibriumDag`, `SingleBaum`, `RecombSingleBaum`, `ConsensusPhaser`,
//! `GenotypeValues`, and `gl_phase_window`.

pub mod consensus;
pub mod dag;
pub mod gl_pipeline;
pub mod gl_view;
pub mod recomb_baum;
pub mod sampler;
pub mod single_baum;

pub use consensus::{
    ConsensusPhaser, GenotypeValues, GvSiteScratch, GvSiteStats, HapPair, hap_pairs_to_matrix,
    r2_estimator_dr2,
};
pub use dag::{
    Dag, ImmutableDag, ImmutableLevelSlices, LinkageEquilibriumDag, MergeableDag, MergeableDagLevel,
};
pub use gl_pipeline::{
    GlPipelineContext, PrebuiltRefDagModel, gl_call_unphased_chunk_with_ref_dag,
    gl_call_unphased_window_with_ctx, gl_phase_chunk_with_ref_dag, gl_phase_window,
    gl_phase_window_with_ctx,
};
pub use gl_view::GlView;
pub use recomb_baum::{
    PermittedStates, RecombSingleBaum, RecombSingleNodes, RestrictedDag,
};
pub use sampler::{GlBaumPool, HapPairSampler, RecombHapPairSampler, compute_recomb_rate, compute_weights};
pub use single_baum::{SingleBaum, SingleNodes};
