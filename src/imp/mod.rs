//! Beagle 5.5 imputation engine (`ImpLS`: `ImpData`, `HaplotypeCoder`, `CodedSteps`,
//! `ImpIbs`, `ImpStates`, `ImpLSBaum`, CSR `CsrStateProbs`, and streaming QC `emitter`).

pub mod coded_steps;
pub mod emitter;
pub mod haplotype_coder;
pub mod imp_data;
pub mod imp_ibs;
pub mod imp_ls_baum;
pub mod imp_states;
pub mod pbwt_ibs;
pub mod state_probs;

pub use coded_steps::{CodedSteps, StepSeqs};
pub use emitter::{
    EmitOptions, EmitStats, EmitterScratch, ImputedCluster, RefHapHash, ShardSiteRaw,
    ShardTaskOutput, active_cluster_range, beagle_dr2, cluster_ref_bounds,
    compute_site_dr2_and_maf, emit_cluster, emit_window_clusters, stream_imputed_window,
    stream_imputed_window_shard,
};
pub use haplotype_coder::{ClusterSeqs, HaplotypeCoder, HaplotypeCoderScratch, PackedSeqs};
pub use imp_data::ImpData;
pub use imp_ibs::ImpIbs;
pub use imp_ls_baum::{ImpLS, ImpLSBaum, ImpWorkerScratch};
pub use imp_states::ImpStates;
pub use pbwt_ibs::{PbwtQueryScratch, RefPbwtIbs};
pub use state_probs::{
    ClusterHandle, ClusterHapSlice, ClusterProbSlice, CsrStateProbs, StateHapIndices,
    StateProbsAccess, WINDOW_BUCKET_CLUSTERS, WindowStateProbs,
};

use anyhow::Result;
use crate::core::{ChromIds, Config, HaplotypeMatrix, Window, profiler};
use crate::io::ImputedWriter;
use std::ops::Range;
use std::sync::atomic::AtomicU32;

/// Plans `(hmm_range, emit_range)` passes for `active` target clusters so that live
/// [`WindowStateProbs`] memory stays within `config.imp_state_mem_gb` without temporary disk shards.
///
/// Always returns a single unsplit `(0..n_clusters, active)` pass with zero probing overhead
/// when `--imp-state-mem-gb == 0` or the upper-bound footprint fits easily.
pub fn plan_imp_subwindows(
    imp_data: &ImpData<'_>,
    ibs_haps: &ImpIbs,
    active: Range<usize>,
) -> Vec<(Range<usize>, Range<usize>)> {
    if active.is_empty() {
        return Vec::new();
    }
    let cfg = imp_data.config();
    let n_clusters = imp_data.n_clusters();
    if cfg.imp_state_mem_gb <= 0.0 || active.len() <= 1 {
        return vec![(0..n_clusters, active)];
    }

    let n_targ_haps = imp_data.n_targ_haps();
    if n_targ_haps == 0 {
        return vec![(0..n_clusters, active)];
    }

    let budget_bytes = (cfg.imp_state_mem_gb as f64) * 1024.0 * 1024.0 * 1024.0;
    // Fast skip for small/medium cohorts: avoid running any probe HMM passes.
    if (n_targ_haps as f64) * (active.len() as f64) * 256.0 <= budget_bytes {
        return vec![(0..n_clusters, active)];
    }

    let avg_b = ImpLS::estimate_state_probs_bytes_per_hap_cluster(imp_data, ibs_haps, active.clone());
    let est_total = avg_b * (n_targ_haps as f64) * (active.len() as f64) * 1.2;
    if est_total <= budget_bytes {
        return vec![(0..n_clusters, active)];
    }

    let max_passes = active.len().div_ceil(WINDOW_BUCKET_CLUSTERS).max(2).min(active.len());
    let n_passes = ((est_total / budget_bytes).ceil() as usize).clamp(2, max_passes);

    let flank_cm = if n_passes > 12 {
        (cfg.overlap as f64).max(2.0)
    } else {
        (cfg.overlap as f64).max(4.0)
    };
    const MIN_FLANK_CLUSTERS: usize = 32;

    let active_start = active.start;
    let active_end = active.end;
    let align_buckets = active.len() >= 2 * WINDOW_BUCKET_CLUSTERS;

    let mut slices = Vec::with_capacity(n_passes);
    let mut cur = active_start;
    for p in 0..n_passes {
        if cur >= active_end {
            break;
        }
        let rem_passes = n_passes - p;
        let rem_clusters = active_end - cur;
        let s_end = if rem_passes == 1 {
            active_end
        } else {
            let ideal = cur + rem_clusters.div_ceil(rem_passes);
            if align_buckets {
                let offset = ideal - active_start;
                let nearest = ((offset + WINDOW_BUCKET_CLUSTERS / 2) / WINDOW_BUCKET_CLUSTERS)
                    * WINDOW_BUCKET_CLUSTERS;
                let snapped = active_start + nearest;
                if snapped > cur && snapped < active_end {
                    snapped
                } else {
                    ideal.min(active_end)
                }
            } else {
                ideal.min(active_end)
            }
        };
        slices.push(cur..s_end);
        cur = s_end;
    }

    let mut passes = Vec::with_capacity(slices.len());
    for emit_range in slices {
        let hmm_start = if emit_range.start == 0 {
            0
        } else {
            let target_pos = imp_data.pos(emit_range.start) - flank_cm;
            let mut st = emit_range.start.saturating_sub(MIN_FLANK_CLUSTERS);
            while st > 0 && imp_data.pos(st) > target_pos {
                st -= 1;
            }
            st
        };
        let hmm_end = if emit_range.end >= n_clusters {
            n_clusters
        } else {
            let target_pos = imp_data.pos(emit_range.end - 1) + flank_cm;
            let mut end = (emit_range.end + MIN_FLANK_CLUSTERS).min(n_clusters);
            while end < n_clusters && imp_data.pos(end - 1) < target_pos {
                end += 1;
            }
            end.max((emit_range.end + 1).min(n_clusters))
        };
        passes.push((hmm_start..hmm_end, emit_range));
    }

    if passes.len() > 1 {
        log::info!(
            "Sub-window WindowStateProbs streaming: est={:.2} GiB > budget={:.2} GiB -> {} passes (flank>={:.1} cM)",
            est_total / (1024.0 * 1024.0 * 1024.0),
            cfg.imp_state_mem_gb,
            passes.len(),
            flank_cm
        );
    }
    passes
}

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
    if active.is_empty() {
        return Ok(EmitStats::default());
    }

    let ibs_haps = {
        let _prof = profiler::guard_imp_setup();
        ImpIbs::new(&imp_data)
    };
    let subwindows = plan_imp_subwindows(&imp_data, &ibs_haps, active);
    let cached_hap_errs: Option<Vec<AtomicU32>> = (subwindows.len() > 1 && config.err.is_none())
        .then(|| (0..imp_data.n_targ_haps()).map(|_| AtomicU32::new(0)).collect());
    let cached_hap_weights: Option<Vec<std::sync::OnceLock<Box<[f32]>>>> = (subwindows.len() > 1)
        .then(|| {
            (0..imp_data.n_targ_haps())
                .map(|_| std::sync::OnceLock::new())
                .collect()
        });
    let cached_hap_mosaics: Option<Vec<std::sync::OnceLock<crate::imp::imp_states::CachedHapMosaic>>> =
        (subwindows.len() > 1).then(|| {
            (0..imp_data.n_targ_haps())
                .map(|_| std::sync::OnceLock::new())
                .collect()
        });
    let options = EmitOptions::from_config(config);
    let mut total_stats = EmitStats::default();

    for (hmm_range, emit_range) in subwindows {
        let sub_ref_start = cluster_ref_bounds(&imp_data, win_start, win_end, emit_range.start).0;
        let sub_ref_end =
            cluster_ref_bounds(&imp_data, win_start, win_end, emit_range.end - 1).2;
        let sub_sp = ImpLS::window_state_probs_with_ibs_cached(
            &imp_data,
            &ibs_haps,
            hmm_range,
            emit_range,
            cached_hap_errs.as_deref(),
            cached_hap_weights.as_deref(),
            cached_hap_mosaics.as_deref(),
        );
        let sub_stats = stream_imputed_window(
            &imp_data,
            &sub_sp,
            chrom_ids,
            sub_ref_start,
            sub_ref_end,
            options,
            writer,
        )?;
        total_stats.merge(&sub_stats);
    }
    Ok(total_stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subwindow_bucket_streaming_matches_single_pass_across_vcf_and_bcf() {
        use crate::core::{
            ChromIds, Config, GeneticMap, HaplotypeMatrix, MarkerIndices, MarkerTable, RefPanel,
            RefRecord, SampleTable, Window,
        };
        use crate::io::{BcfImputedWriter, BcfTargetReader, VcfImputedWriter, VcfTargetReader};
        use std::process::Command;
        use std::sync::Arc;
        use tempfile::tempdir;

        let dir = tempdir().unwrap();
        let mut chrom_ids = ChromIds::new();
        let c0 = chrom_ids.get_or_insert("1").unwrap();

        // 160 clusters spaced 0.2 cM apart (200k bp on default 1 cM/Mb map -> 32 cM total window),
        // with 1 imputed marker between each consecutive typed cluster -> 319 total markers, 160 target markers.
        let n_clust = 160usize;
        let n_ref_samples = 16usize;
        let n_ref_haps = n_ref_samples * 2;
        let ref_ids: Vec<String> = (0..n_ref_samples).map(|i| format!("R{i}")).collect();
        let ref_samples = Arc::new(SampleTable::all_diploid(ref_ids).unwrap());

        let mut ref_mt = MarkerTable::new();
        let mut is_targ = Vec::new();
        let mut recs = Vec::new();
        for cl in 0..n_clust {
            let t_pos = 100_000 + (cl as u32) * 200_000;
            let idx = recs.len();
            ref_mt
                .push(c0, t_pos, -1, &format!("t_{cl}"), "A", &["G"], None)
                .unwrap();
            let mut tv = vec![0u8; n_ref_haps];
            for (h, slot) in tv.iter_mut().enumerate() {
                if (h + cl) % 3 == 0 {
                    *slot = 1;
                }
            }
            recs.push(RefRecord::dense_from_alleles(2, &tv));
            is_targ.push(true);

            if cl + 1 < n_clust {
                let g_pos = t_pos + 100_000;
                ref_mt
                    .push(c0, g_pos, -1, &format!("i_{cl}"), "C", &["T"], None)
                    .unwrap();
                let mut gv = vec![0u8; n_ref_haps];
                for (h, slot) in gv.iter_mut().enumerate() {
                    if (h * 3 + idx) % 5 == 0 {
                        *slot = 1;
                    }
                }
                recs.push(RefRecord::dense_from_alleles(2, &gv));
                is_targ.push(false);
            }
        }
        let n_total = recs.len();
        let ref_panel = RefPanel::new(Arc::new(ref_mt), ref_samples, recs).unwrap();
        let targ_idxs: Vec<usize> = is_targ
            .iter()
            .enumerate()
            .filter_map(|(i, &t)| t.then_some(i))
            .collect();
        let targ_markers = Arc::new(ref_panel.markers().restrict(&targ_idxs).unwrap());

        let n_targ_samples = 64usize; // 128 haps * 160 clusters
        let targ_ids: Vec<String> = (0..n_targ_samples).map(|i| format!("T{i}")).collect();
        let targ_samples = Arc::new(SampleTable::all_diploid(targ_ids).unwrap());
        let mut targ_alleles = vec![0u8; targ_idxs.len() * 2 * n_targ_samples];
        for (tm, row) in targ_alleles
            .chunks_exact_mut(2 * n_targ_samples)
            .enumerate()
        {
            for s in 0..n_targ_samples {
                // Mirror two mosaic haplotypes for strong LD
                let h_ref0 = (s * 2) % n_ref_haps;
                let h_ref1 = (s * 2 + 1) % n_ref_haps;
                row[2 * s] = u8::from((h_ref0 + tm).is_multiple_of(3));
                row[2 * s + 1] = u8::from((h_ref1 + tm).is_multiple_of(3));
            }
        }
        let phased_targ =
            HaplotypeMatrix::from_phased_alleles(targ_markers, targ_samples, &targ_alleles)
                .unwrap();
        let mi = MarkerIndices::new(&is_targ, 0, n_total).unwrap();
        let window = Window::new(
            Arc::new(GeneticMap::default()),
            0,
            true,
            mi,
            None,
            None,
            Some(ref_panel),
        )
        .unwrap();

        let cfg_single = Config {
            imp_states: 16,
            imp_segment: 0.4,
            cluster: 0.05,
            overlap: 2.0,
            nthreads: 4,
            imp_state_mem_gb: 0.0,
            ..Config::default()
        };
        let cfg_sub = Config {
            imp_state_mem_gb: 0.0002, // ~209 KiB -> forces >= 3 bucket-aligned flanked passes
            ..cfg_single.clone()
        };

        let imp_check = ImpData::new(&cfg_sub, &window, &phased_targ).unwrap();
        let ibs_check = ImpIbs::new(&imp_check);
        let passes = plan_imp_subwindows(&imp_check, &ibs_check, 0..n_clust);
        assert!(
            passes.len() >= 3,
            "expected >= 3 passes under 0.0002 GiB budget, got {}",
            passes.len()
        );

        // Compare single-pass vs multi-pass VCF.GZ + .tbi
        let single_vcf = dir.path().join("single.vcf.gz");
        let sub_vcf = dir.path().join("sub.vcf.gz");
        let mut ws = VcfImputedWriter::with_options(&single_vcf, true, false, false, 0.0, 0.0, 2);
        ws.write_header(phased_targ.samples(), &chrom_ids).unwrap();
        let st_single = impute_window(&cfg_single, &window, &phased_targ, &chrom_ids, &mut ws).unwrap();
        ws.finish().unwrap();

        let mut wm = VcfImputedWriter::with_options(&sub_vcf, true, false, false, 0.0, 0.0, 2);
        wm.write_header(phased_targ.samples(), &chrom_ids).unwrap();
        let st_sub = impute_window(&cfg_sub, &window, &phased_targ, &chrom_ids, &mut wm).unwrap();
        wm.finish().unwrap();

        assert_eq!(st_sub, st_single);
        assert_eq!(wm.written_sites(), ws.written_sites());
        assert!(dir.path().join("sub.vcf.gz.tbi").exists());

        let gt_single = VcfTargetReader::open(&single_vcf).unwrap().read_all().unwrap();
        let gt_sub = VcfTargetReader::open(&sub_vcf).unwrap().read_all().unwrap();
        assert_eq!(gt_sub.n_markers(), n_total);
        assert_eq!(gt_sub.n_markers(), gt_single.n_markers());
        let mut agree = 0usize;
        let total_haps = gt_single.n_markers() * gt_single.n_haps();
        for m in 0..gt_single.n_markers() {
            assert_eq!(gt_sub.markers().pos(m), gt_single.markers().pos(m));
            for h in 0..gt_single.n_haps() {
                if gt_sub.allele(m, h) == gt_single.allele(m, h) {
                    agree += 1;
                }
            }
        }
        let conc = (agree as f64) / (total_haps as f64);
        assert!(conc > 0.999, "sub-window concordance too low: {conc}");

        // Compare single-pass vs multi-pass BCF + .bcf.csi + real CLI queries across pass boundary
        let single_bcf = dir.path().join("single.bcf");
        let sub_bcf = dir.path().join("sub.bcf");
        let mut bs = BcfImputedWriter::with_options(&single_bcf, true, false, false, 0.0, 0.0, 2);
        bs.write_header(phased_targ.samples(), &chrom_ids).unwrap();
        impute_window(&cfg_single, &window, &phased_targ, &chrom_ids, &mut bs).unwrap();
        bs.finish().unwrap();

        let mut bm = BcfImputedWriter::with_options(&sub_bcf, true, false, false, 0.0, 0.0, 2);
        bm.write_header(phased_targ.samples(), &chrom_ids).unwrap();
        impute_window(&cfg_sub, &window, &phased_targ, &chrom_ids, &mut bm).unwrap();
        bm.finish().unwrap();
        assert!(dir.path().join("sub.bcf.csi").exists());

        let gt_bcf = BcfTargetReader::open(&sub_bcf).unwrap().read_all().unwrap();
        assert_eq!(gt_bcf.n_markers(), n_total);
        for m in 0..n_total {
            assert_eq!(gt_bcf.markers().pos(m), gt_sub.markers().pos(m));
            for h in 0..gt_sub.n_haps() {
                assert_eq!(gt_bcf.allele(m, h), gt_sub.allele(m, h));
            }
        }

        // Verify tabix & bcftools queries across bucket boundaries (64*200k = 12.8M) succeed cleanly
        let region = "1:12000000-14000000";
        let tabix_bin = if std::path::Path::new("/opt/homebrew/bin/tabix").exists() {
            "/opt/homebrew/bin/tabix"
        } else {
            "tabix"
        };
        let bcftools_bin = if std::path::Path::new("/opt/homebrew/bin/bcftools").exists() {
            "/opt/homebrew/bin/bcftools"
        } else {
            "bcftools"
        };
        let tq = Command::new(tabix_bin)
            .args([sub_vcf.to_str().unwrap(), region])
            .output()
            .unwrap();
        assert!(tq.status.success(), "tabix failed: {}", String::from_utf8_lossy(&tq.stderr));
        let bq = Command::new(bcftools_bin)
            .args(["view", "-H", sub_bcf.to_str().unwrap(), region])
            .output()
            .unwrap();
        assert!(
            bq.status.success(),
            "bcftools failed: {}",
            String::from_utf8_lossy(&bq.stderr)
        );
        let t_lines: Vec<&str> = std::str::from_utf8(&tq.stdout).unwrap().lines().collect();
        let b_lines: Vec<&str> = std::str::from_utf8(&bq.stdout).unwrap().lines().collect();
        assert!(!t_lines.is_empty());
        assert_eq!(t_lines.len(), b_lines.len());
    }
}
