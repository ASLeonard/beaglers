//! Continuous-GL Li & Stephens calling & phasing front-end: PBWT-driven
//! `BitHapPool`, `PbwtDonorPlan`, `SymWorkspace` exact diploid FB,
//! `ConsensusPhaser`, `GenotypeValues`, and `gl_phase_window`.

pub mod consensus;
pub mod gl_pipeline;
pub mod gl_view;
pub mod ls_gl;
pub mod ls_pool;

pub use consensus::{
    ConsensusPhaser, GenotypeCorrection, GenotypeValues, HapPair, hap_pairs_to_matrix,
};
pub use gl_pipeline::{GlPipelineContext, gl_phase_window, gl_phase_window_with_ctx};
pub use gl_view::GlView;
pub use ls_gl::gl_phase_window_ls;
pub use ls_pool::{BitHapPool, PbwtDonorPlan, init_haps_from_gl_pbwt};
