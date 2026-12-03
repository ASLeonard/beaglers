//! Beagle 5.5 imputation engine (`ImpLS`: `ImpData`, `HaplotypeCoder`, `CodedSteps`,
//! `ImpIbs`, `ImpStates`, `ImpLSBaum`, CSR `CsrStateProbs`, and streaming QC `emitter`).

pub mod coded_steps;
pub mod emitter;
pub mod haplotype_coder;
pub mod imp_data;
pub mod imp_ibs;
pub mod imp_ls_baum;
pub mod imp_states;
pub mod state_probs;

pub use coded_steps::{CodedSteps, StepSeqs};
pub use emitter::{
    ClusterRawEmit, EmitOptions, EmitStats, EmitterScratch, ImputedCluster, RefHapHash,
    active_cluster_range, beagle_dr2, beagle_dr2_f64, cluster_ref_bounds,
    compute_site_dr2_and_maf, compute_site_dr2_and_maf_f64, emit_cluster, emit_cluster_raw,
    emit_window_clusters, stream_imputed_window, stream_imputed_window_raw,
};
pub use haplotype_coder::{ClusterSeqs, HaplotypeCoder, HaplotypeCoderScratch, PackedSeqs};
pub use imp_data::ImpData;
pub use imp_ibs::ImpIbs;
pub use imp_ls_baum::{ImpLS, ImpLSBaum, ImpWorkerScratch};
pub use imp_states::ImpStates;
pub use state_probs::{
    ClusterHandle, ClusterHapSlice, ClusterProbSlice, CsrStateProbs, StateHapIndices,
    StateProbValues, StateProbsAccess, WindowStateProbs,
};

use anyhow::Result;
use crate::core::{ChromIds, Config, HaplotypeMatrix, Window};
use crate::io::ImputedWriter;

/// Runs full Beagle 5.5 `ImpLS` imputation on `window` using phased target haplotypes
/// `phased_targ`, streaming ordered QC-filtered sites in `[prev_splice, next_splice)`
/// to `writer`.
pub fn impute_window(
    config: &Config,
    window: &Window,
    phased_targ: &HaplotypeMatrix,
    chrom_ids: &ChromIds,
    writer: &mut dyn ImputedWriter,
) -> Result<EmitStats> {
    let imp_data = ImpData::new(config, window, phased_targ)?;
    let win_start = window.indices.prev_splice;
    let win_end = window.indices.next_splice;
    let active = active_cluster_range(&imp_data, win_start, win_end);
    let state_probs = ImpLS::window_state_probs(&imp_data, active);
    let options = EmitOptions::from_config(config);
    stream_imputed_window(
        &imp_data,
        &state_probs,
        chrom_ids,
        win_start,
        win_end,
        options,
        writer,
    )
}
