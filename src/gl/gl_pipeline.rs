//! GL window phasing & calling entrypoint (`gl_phase_window`).

use crate::gl::consensus::{GenotypeValues, hap_pairs_to_matrix};
use crate::gl::gl_view::GlView;
use crate::gl::ls_gl::gl_phase_window_ls;
use anyhow::{Result, bail};
use crate::core::{Config, HaplotypeMatrix, MarkerTable, Pedigree, Window};
use std::sync::Arc;

/// Persistent across-window scratch state for `gl_phase_window_with_ctx`.
#[derive(Default)]
pub struct GlPipelineContext {
    pub gv_buf: Option<GenotypeValues>,
}

/// Runs Beagle 4.1 GL calling & phasing for one sliding `Window`, returning:
/// 1. Phased, GT-consistent `HaplotypeMatrix` (ready for `ImpLS` or phased output),
/// 2. `GenotypeValues` accumulating `GP`, `DS`, and best-guess `GT`,
/// 3. Optional `next_overlap: Option<HaplotypeMatrix>` for splicing into the next window.
pub fn gl_phase_window(
    config: &Config,
    ped: &Pedigree,
    window: &Window,
    overlap_haps: Option<&HaplotypeMatrix>,
) -> Result<(HaplotypeMatrix, GenotypeValues, Option<HaplotypeMatrix>)> {
    let mut ctx = GlPipelineContext::default();
    let (phased, _gv_ref, next_ov) =
        gl_phase_window_with_ctx(config, ped, window, overlap_haps, &mut ctx)?;
    let gv = ctx
        .gv_buf
        .take()
        .expect("gl_phase_window_with_ctx always populates gv_buf");
    Ok((phased, gv, next_ov))
}

/// Runs Beagle 4.1 GL calling & phasing for one sliding `Window`, reusing `ctx`
/// HMM workspaces and `GenotypeValues` backing buffers across windows.
pub fn gl_phase_window_with_ctx<'a>(
    config: &Config,
    ped: &Pedigree,
    window: &Window,
    overlap_haps: Option<&HaplotypeMatrix>,
    ctx: &'a mut GlPipelineContext,
) -> Result<(HaplotypeMatrix, &'a GenotypeValues, Option<HaplotypeMatrix>)> {
    let targ_gl = window
        .targ_gl
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("gl_phase_window requires window.targ_gl"))?;
    let n_samples = targ_gl.n_samples();
    let n_markers = targ_gl.n_markers();
    if ped.n_samples() != n_samples {
        bail!(
            "ped.n_samples() ({}) != targ_gl.n_samples() ({n_samples})",
            ped.n_samples()
        );
    }
    if let Some(ov) = overlap_haps {
        if ov.n_samples() != n_samples {
            bail!(
                "overlap_haps.n_samples() ({}) != targ_gl.n_samples() ({n_samples})",
                ov.n_samples()
            );
        }
        if ov.n_markers() >= n_markers {
            bail!(
                "overlap_haps.n_markers() ({}) >= targ_gl.n_markers() ({n_markers})",
                ov.n_markers()
            );
        }
    }

    let markers = targ_gl.markers_arc().clone();
    let samples = targ_gl.samples_arc().clone();
    let gv = ctx
        .gv_buf
        .get_or_insert_with(|| GenotypeValues::new(Arc::new(MarkerTable::new()), samples.clone()));
    gv.reset_for_window(markers.clone(), samples.clone());
    if config.gtgl.is_some() {
        gv.initialize_from_gt(targ_gl);
    }

    let gl_fwd = GlView::new(targ_gl).with_overlap(overlap_haps);

    // Fast path when all genotypes in target GL are already phased hard calls
    if gl_fwd.is_ref_data() && overlap_haps.is_none() {
        let mut alleles = vec![0u8; n_markers * 2 * n_samples];
        for m in 0..n_markers {
            for s in 0..n_samples {
                let a1 = targ_gl.allele1(m, s).max(0) as u8;
                let a2 = targ_gl.allele2(m, s).max(0) as u8;
                alleles[m * 2 * n_samples + 2 * s] = a1;
                alleles[m * 2 * n_samples + 2 * s + 1] = a2;
            }
        }
        if config.gtgl.is_none() {
            gv.initialize_from_gt(targ_gl);
        }
        let phased = HaplotypeMatrix::from_phased_alleles(markers, samples, &alleles)?;
        let next_ov = extract_next_overlap(&phased, window)?;
        return Ok((phased, &*gv, next_ov));
    }

    let prev_splice = overlap_haps.map_or(0, |ov| ov.n_markers());
    let consensus = {
        let _prof = crate::core::profiler::guard_gl_baum();
        gl_phase_window_ls(
            config,
            ped,
            &gl_fwd,
            window.restrict_ref_gt.as_ref(),
            &window.gen_map,
            window.window_index,
            prev_splice,
            gv,
        )
    };

    let phased = hap_pairs_to_matrix(markers, samples, &consensus)?;
    let next_ov = extract_next_overlap(&phased, window)?;
    Ok((phased, &*gv, next_ov))
}

fn extract_next_overlap(
    phased: &HaplotypeMatrix,
    window: &Window,
) -> Result<Option<HaplotypeMatrix>> {
    if window.last_window {
        return Ok(None);
    }
    let start = window.indices.targ_overlap_start;
    let end = window.indices.targ_next_splice;
    if end <= start {
        return Ok(None);
    }
    Ok(Some(phased.restrict_markers(start..end)?))
}
