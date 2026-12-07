//! Reference haplotype sequence hashing (`RefHapHash`), per-site posterior statistics
//! (`DS`, `AP`, `GP`, `AF`, `DR2`), inline QC filtering (`--min-dr2`, `--min-maf`), and
//! bounded ordered streaming to `crate::io::ImputedWriter`, matching
//! `beagle5/imp/{RefHapHash,ImputedVcfWriter,ImputedRecBuilder}.java`.

use crate::imp::imp_data::ImpData;
use crate::imp::state_probs::{ClusterHandle, CsrStateProbs, StateProbsAccess};
use anyhow::Result;
use crate::core::{
    ChromIds, Config, JavaRng, OutFormat, RefPanel, RefRecord, genotype_index, n_genotypes,
    profiler,
};
use crate::io::{
    FusedEncoder, FusedWorkerBufs, ImputedSiteSummary, ImputedWriter, PreencodedChunk, RawSiteMeta,
};
use crossbeam_channel::bounded;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Instant;

/// Options controlling emitted site payloads and inline QC thresholds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmitOptions {
    pub include_ds: bool,
    pub include_ap: bool,
    pub include_gp: bool,
    pub min_dr2: f32,
    pub min_maf: f32,
    pub exact: bool,
}

impl Default for EmitOptions {
    fn default() -> Self {
        Self {
            include_ds: true,
            include_ap: false,
            include_gp: false,
            min_dr2: 0.0,
            min_maf: 0.0,
            exact: false,
        }
    }
}

impl EmitOptions {
    /// Derives emission options from `Config` (enabling `GP` when `gp` or `hardcall_thresh > 0`,
    /// and skipping `DS` allocation for hardcall-only `Bed` / `Pgen` outputs).
    pub fn from_config(cfg: &Config) -> Self {
        Self {
            include_ds: matches!(
                cfg.out_format,
                OutFormat::Vcf | OutFormat::Bcf | OutFormat::PgenDosage
            ),
            include_ap: cfg.ap,
            include_gp: cfg.gp || cfg.hardcall_thresh > 0.0,
            min_dr2: cfg.min_dr2,
            min_maf: cfg.min_maf,
            exact: cfg.exact,
        }
    }
}

/// Site-level QC filtering counts accumulated across a cluster or window.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EmitStats {
    pub total_sites: usize,
    pub emitted_sites: usize,
    pub filtered_dr2: usize,
    pub filtered_maf: usize,
}

impl EmitStats {
    #[inline]
    pub fn merge(&mut self, other: &Self) {
        self.total_sites += other.total_sites;
        self.emitted_sites += other.emitted_sites;
        self.filtered_dr2 += other.filtered_dr2;
        self.filtered_maf += other.filtered_maf;
    }
}

/// Emitted sites and QC counts for one target cluster.
#[derive(Debug, Clone)]
pub struct ImputedCluster {
    pub cluster_idx: usize,
    pub sites: Vec<ImputedSiteSummary>,
    pub stats: EmitStats,
}

/// Unfiltered per-chunk cluster emission plus additive per-allele sufficient statistics
/// (`sum_al_probs`, `sum_al_probs2`) for exact cross-chunk `AF`/`DR2` aggregation.
#[derive(Debug, Clone)]
pub struct ClusterRawEmit {
    pub cluster_idx: usize,
    pub sites: Vec<ImputedSiteSummary>,
    pub sum_al_probs: Vec<f64>,
    pub sum_al_probs2: Vec<f64>,
    pub al_spans: Vec<(usize, usize)>,
}

/// Borrowed raw site payload passed to shard encoders inside parallel emission tasks.
pub struct ShardSiteRaw<'a> {
    pub ref_marker: usize,
    pub n_alleles: usize,
    pub imputed: bool,
    pub hap_alleles: &'a [u8],
    pub dosages: Option<&'a [f32]>,
}

/// Completed parallel emission + shard-encoding payload for one subcluster task.
pub struct ShardTaskOutput {
    pub shard_bytes: Vec<u8>,
    pub ref_markers: Vec<u32>,
    pub imputed_flags: Vec<u8>,
    pub has_dosage_flags: Vec<u8>,
    pub has_ap: bool,
    pub has_gp: bool,
    pub al_spans: Vec<(u32, u16)>,
    pub sum_al_probs: Vec<f64>,
    pub sum_al_probs2: Vec<f64>,
}

impl ShardTaskOutput {
    #[inline]
    fn approx_bytes(&self) -> usize {
        self.shard_bytes.len()
            + self.ref_markers.len() * 4
            + self.sum_al_probs.len() * 16
    }
}

/// Sparse haplotype sequence index & hash table over `[start, end)` for reference haplotypes
/// present in `state_probs` at `targ_cluster` (`beagle5/imp/RefHapHash.java`).
#[derive(Debug, Default)]
pub struct RefHapHash {
    targ_cluster: usize,
    start: usize,
    end: usize,
    i2hap: Vec<u32>,
    i2hash: Vec<u64>,
    alt_alleles: Vec<Vec<(u32, u16)>>,
    allele_hashes_scratch: Vec<u64>,
    hap_seen_words: Vec<u64>,
    hap_to_idx: Vec<u32>,
    hap_to_seq: Vec<u32>,
    seq_rep_idx: Vec<u32>,
    seq_next: Vec<u32>,
    seq_buckets: FxHashMap<u64, u32>,
}

impl RefHapHash {
    /// Builds a new `RefHapHash` for `[start, end)`.
    pub fn new(
        state_probs: &[CsrStateProbs],
        targ_cluster: usize,
        ref_gt: &RefPanel,
        start: usize,
        end: usize,
    ) -> Self {
        let mut rhh = Self::default();
        rhh.rebuild(state_probs, targ_cluster, ref_gt, start, end);
        rhh
    }

    /// Rebuilds `self` in place, reusing existing heap capacity.
    pub fn rebuild(
        &mut self,
        state_probs: &[CsrStateProbs],
        targ_cluster: usize,
        ref_gt: &RefPanel,
        start: usize,
        end: usize,
    ) {
        let cluster_sp = state_probs.acquire_cluster(targ_cluster);
        self.rebuild_from_handle(&cluster_sp, targ_cluster, ref_gt, start, end);
    }

    /// Rebuilds `self` in place from a cluster handle (using the cluster's cached haplotype set
    /// when backed by a `ClusterBucket`).
    pub fn rebuild_from_handle(
        &mut self,
        cluster_sp: &ClusterHandle<'_>,
        targ_cluster: usize,
        ref_gt: &RefPanel,
        start: usize,
        end: usize,
    ) {
        assert!(start < end && end <= ref_gt.n_markers());
        self.targ_cluster = targ_cluster;
        self.start = start;
        self.end = end;

        let n_ref_haps = ref_gt.n_haps();
        if self.hap_to_idx.len() != n_ref_haps {
            self.hap_to_idx.clear();
            self.hap_to_idx.resize(n_ref_haps, u32::MAX);
            self.hap_to_seq.clear();
            self.hap_to_seq.resize(n_ref_haps, u32::MAX);
        } else {
            for &old_hap in &self.i2hap {
                let oh = old_hap as usize;
                self.hap_to_idx[oh] = u32::MAX;
                self.hap_to_seq[oh] = u32::MAX;
            }
        }

        cluster_sp.collect_unique_haps(n_ref_haps, &mut self.hap_seen_words, &mut self.i2hap);
        for (idx, &hap) in self.i2hap.iter().enumerate() {
            self.hap_to_idx[hap as usize] = idx as u32;
        }

        let n_haps = self.i2hap.len();
        self.i2hash.clear();
        self.i2hash.resize(n_haps, 0);
        if self.alt_alleles.len() < n_haps {
            self.alt_alleles.resize_with(n_haps, || Vec::with_capacity(6));
        }
        for v in &mut self.alt_alleles[..n_haps] {
            v.clear();
        }

        let mut rng = JavaRng::new(start as i64);
        let markers = ref_gt.markers();
        for m in start..end {
            let rec = ref_gt.record(m);
            let marker_offset = (m - start) as u32;
            let n_alleles = markers.n_alleles(m) as usize;
            if let RefRecord::AlleleCoded {
                major_allele: 0,
                minor_haps,
            } = rec
            {
                for (al, copies) in minor_haps.iter().enumerate().skip(1) {
                    let hash = rng.next_long() as u64;
                    if n_haps < copies.len() {
                        for (i, &hap) in self.i2hap.iter().enumerate() {
                            if copies.binary_search(&hap).is_ok() {
                                self.i2hash[i] = self.i2hash[i].wrapping_add(hash);
                                self.alt_alleles[i].push((marker_offset, al as u16));
                            }
                        }
                    } else {
                        for &hap in copies.iter() {
                            if let Some(i) = self.hap_to_index(hap) {
                                self.i2hash[i] = self.i2hash[i].wrapping_add(hash);
                                self.alt_alleles[i].push((marker_offset, al as u16));
                            }
                        }
                    }
                }
            } else {
                self.allele_hashes_scratch.clear();
                self.allele_hashes_scratch.resize(n_alleles, 0);
                for slot in self.allele_hashes_scratch.iter_mut().skip(1) {
                    *slot = rng.next_long() as u64;
                }
                for (i, &hap) in self.i2hap.iter().enumerate() {
                    let al = rec.allele(hap as usize) as usize;
                    if al != 0 {
                        self.i2hash[i] = self.i2hash[i].wrapping_add(self.allele_hashes_scratch[al]);
                        self.alt_alleles[i].push((marker_offset, al as u16));
                    }
                }
            }
        }

        // Pre-deduplicate retained haplotypes into dense unique allele sequences once per cluster.
        self.seq_rep_idx.clear();
        self.seq_next.clear();
        self.seq_buckets.clear();
        if self.seq_buckets.capacity() < n_haps {
            self.seq_buckets.reserve(n_haps);
        }
        for (i, &hap) in self.i2hap.iter().enumerate() {
            let hash = self.i2hash[i];
            let head = *self.seq_buckets.get(&hash).unwrap_or(&u32::MAX);
            let mut cur = head;
            let mut found = None;
            while cur != u32::MAX {
                let cu = cur as usize;
                let rep_i = self.seq_rep_idx[cu] as usize;
                if self.alt_alleles[rep_i] == self.alt_alleles[i] {
                    found = Some(cur);
                    break;
                }
                cur = self.seq_next[cu];
            }
            let seq_id = match found {
                Some(id) => id,
                None => {
                    let id = self.seq_rep_idx.len() as u32;
                    self.seq_rep_idx.push(i as u32);
                    self.seq_next.push(head);
                    self.seq_buckets.insert(hash, id);
                    id
                }
            };
            self.hap_to_seq[hap as usize] = seq_id;
        }
    }

    #[inline]
    pub fn targ_cluster(&self) -> usize {
        self.targ_cluster
    }

    #[inline]
    pub fn start(&self) -> usize {
        self.start
    }

    #[inline]
    pub fn end(&self) -> usize {
        self.end
    }

    #[inline]
    pub fn n_haps(&self) -> usize {
        self.i2hap.len()
    }

    #[inline]
    pub fn hap(&self, index: usize) -> u32 {
        self.i2hap[index]
    }

    #[inline]
    pub fn hap_to_index(&self, hap: u32) -> Option<usize> {
        self.hap_to_idx
            .get(hap as usize)
            .copied()
            .filter(|&idx| idx != u32::MAX)
            .map(|idx| idx as usize)
    }

    #[inline]
    pub fn hash(&self, index: usize) -> u64 {
        self.i2hash[index]
    }

    #[inline]
    pub fn alt_alleles(&self, index: usize) -> &[(u32, u16)] {
        &self.alt_alleles[index]
    }

    #[inline]
    pub fn n_unique_seqs(&self) -> usize {
        self.seq_rep_idx.len()
    }

    #[inline]
    pub fn hap_to_seq(&self, hap: u32) -> Option<usize> {
        self.hap_to_seq
            .get(hap as usize)
            .copied()
            .filter(|&id| id != u32::MAX)
            .map(|id| id as usize)
    }

    #[inline]
    pub fn seq_alt_alleles(&self, seq_id: usize) -> &[(u32, u16)] {
        &self.alt_alleles[self.seq_rep_idx[seq_id] as usize]
    }

    /// Populates `alleles[..(end - start)]` for the `index`-th haplotype in the sublist.
    #[inline]
    pub fn set_alleles(&self, index: usize, alleles: &mut [u16]) {
        let len = self.end - self.start;
        alleles[..len].fill(0);
        for &(off, al) in &self.alt_alleles[index] {
            alleles[off as usize] = al;
        }
    }
}

/// Reusable per-thread scratch state for cluster emission.
#[derive(Debug, Default)]
pub struct EmitterScratch {
    rhh: RefHapHash,
    seq_indices: Vec<usize>,
    seq_hashes: Vec<u64>,
    seq_probs: Vec<f32>,
    seq_probs_p1: Vec<f32>,
    seq_gen: Vec<u32>,
    cur_seq_gen: u32,
    marker_gen: Vec<u32>,
    cur_marker_gen: u32,
    dirty_markers: Vec<usize>,
    targ_markers: Vec<(usize, usize)>,
    alleles_buf: Vec<u16>,
    a1_probs: Vec<f32>,
    a2_probs: Vec<f32>,
    sum_al_probs: Vec<f32>,
    sum_al_probs2: Vec<f32>,
    sum_al_probs_f64: Vec<f64>,
    sum_al_probs2_f64: Vec<f64>,
    al_offsets: Vec<usize>,
    n_alleles: Vec<usize>,
    targ_m: Vec<i32>,
    keep_mask: Vec<bool>,
    out_slot_map: Vec<usize>,
    slab_hap: Vec<u8>,
    slab_ds: Vec<f32>,
    tile_hap: Vec<u8>,
    tile_ds: Vec<f32>,
    af_buf: Vec<f32>,
    allele_dr2_buf: Vec<f32>,
    slab_ds_offsets: Vec<usize>,
    tile_ds_offsets: Vec<usize>,
}

/// Computes cluster boundary `(ref_start, clust_end, ref_end)` matching `ImputedVcfWriter.java:71-95`.
#[inline]
pub fn cluster_ref_bounds(
    imp_data: &ImpData<'_>,
    win_ref_start: usize,
    win_ref_end: usize,
    targ_cluster: usize,
) -> (usize, usize, usize) {
    let ref_start = if targ_cluster == 0 {
        win_ref_start
    } else {
        win_ref_start.max(imp_data.ref_cluster_start(targ_cluster))
    };
    if targ_cluster + 1 < imp_data.n_clusters() {
        let tmp_clust_end = win_ref_start.max(imp_data.ref_cluster_end(targ_cluster));
        let clust_end = tmp_clust_end.min(win_ref_end);
        let ref_end = imp_data.ref_cluster_start(targ_cluster + 1).min(win_ref_end);
        (ref_start, clust_end, ref_end)
    } else {
        (ref_start, win_ref_end, win_ref_end)
    }
}

/// Returns the contiguous range `first_active..(last_active + 1)` of target clusters that
/// overlap `[win_ref_start, win_ref_end)` (or `0..0` if no clusters emit in this window).
pub fn active_cluster_range(
    imp_data: &ImpData<'_>,
    win_ref_start: usize,
    win_ref_end: usize,
) -> Range<usize> {
    let n_clusters = imp_data.n_clusters();
    let mut first = None;
    let mut last = 0usize;
    for c in 0..n_clusters {
        let (ref_start, _, ref_end) = cluster_ref_bounds(imp_data, win_ref_start, win_ref_end, c);
        if ref_start < ref_end {
            if first.is_none() {
                first = Some(c);
            }
            last = c;
        }
    }
    match first {
        Some(f) => f..(last + 1),
        None => 0..0,
    }
}

/// Computes all sites in `targ_cluster` within `[win_ref_start, win_ref_end)` and applies
/// `--min-dr2` / `--min-maf` QC filtering inline before materializing output `ImputedSiteSummary` buffers.
#[allow(clippy::too_many_arguments)]
pub fn emit_cluster<S: StateProbsAccess + ?Sized>(
    imp_data: &ImpData<'_>,
    state_probs: &S,
    chrom_ids: &ChromIds,
    win_ref_start: usize,
    win_ref_end: usize,
    targ_cluster: usize,
    options: EmitOptions,
    scratch: &mut EmitterScratch,
) -> ImputedCluster {
    let (ref_start, clust_end, ref_end) =
        cluster_ref_bounds(imp_data, win_ref_start, win_ref_end, targ_cluster);
    if ref_start >= ref_end {
        return ImputedCluster {
            cluster_idx: targ_cluster,
            sites: Vec::new(),
            stats: EmitStats::default(),
        };
    }
    let cluster_sp = state_probs.acquire_cluster(targ_cluster);
    emit_subcluster(
        imp_data,
        &cluster_sp,
        chrom_ids,
        targ_cluster,
        ref_start,
        clust_end,
        ref_end,
        options,
        scratch,
    )
}

/// Prepares `scratch` metadata (`rhh`, `al_offsets`, `n_alleles`, `targ_m`, `targ_markers`,
/// `sum_al_probs*`) and optionally runs sparse/dense Pass 1 QC accumulation for `[ref_start, ref_end)`.
#[allow(clippy::too_many_arguments)]
fn prepare_subcluster_and_qc_pass1(
    imp_data: &ImpData<'_>,
    cluster_sp: &ClusterHandle<'_>,
    targ_cluster: usize,
    ref_start: usize,
    clust_end: usize,
    ref_end: usize,
    options: EmitOptions,
    scratch: &mut EmitterScratch,
) -> (usize, EmitStats, Vec<usize>) {
    let n_m = ref_end - ref_start;
    let ref_gt = imp_data.ref_gt();
    let ref_markers = ref_gt.markers();
    let targ_gt = imp_data.targ_gt();
    let marker_to_targ = &imp_data.marker_indices().marker_to_targ;
    let targ_samples = imp_data.targ_samples();
    let n_samples = imp_data.n_targ_samples();
    let n_input_targ_haps = imp_data.n_input_targ_haps() as f32;

    scratch
        .rhh
        .rebuild_from_handle(cluster_sp, targ_cluster, ref_gt, ref_start, ref_end);
    if options.exact {
        scratch.alleles_buf.resize(n_m, 0);
    }
    scratch.al_offsets.clear();
    scratch.al_offsets.reserve(n_m + 1);
    scratch.n_alleles.clear();
    scratch.targ_m.clear();
    scratch.targ_markers.clear();

    let mut total_al = 0usize;
    for mm in 0..n_m {
        let m = ref_start + mm;
        let na = ref_markers.n_alleles(m) as usize;
        let tm = marker_to_targ[m];
        scratch.al_offsets.push(total_al);
        scratch.n_alleles.push(na);
        scratch.targ_m.push(tm);
        if tm >= 0 {
            scratch.targ_markers.push((mm, tm as usize));
        }
        total_al += na;
    }
    scratch.al_offsets.push(total_al);

    scratch.a1_probs.resize(total_al, 0.0);
    scratch.a2_probs.resize(total_al, 0.0);
    if scratch.marker_gen.len() < n_m {
        scratch.marker_gen.resize(n_m, 0);
    }
    if options.exact {
        scratch.sum_al_probs.clear();
        scratch.sum_al_probs.resize(total_al, 0.0);
        scratch.sum_al_probs2.clear();
        scratch.sum_al_probs2.resize(total_al, 0.0);
    } else {
        scratch.sum_al_probs_f64.clear();
        scratch.sum_al_probs_f64.resize(total_al, 0.0);
        scratch.sum_al_probs2_f64.clear();
        scratch.sum_al_probs2_f64.resize(total_al, 0.0);
    }

    let has_qc = options.min_dr2 > 0.0 || options.min_maf > 0.0;
    let can_use_sparse_qc = !options.exact && targ_samples.is_all_diploid();
    let clust_rel_end = clust_end - ref_start;
    let track_sparse = profiler::is_enabled();
    let mut stats = EmitStats {
        total_sites: n_m,
        emitted_sites: 0,
        filtered_dr2: 0,
        filtered_maf: 0,
    };

    if !has_qc {
        return (total_al, stats, Vec::new());
    }

    if can_use_sparse_qc {
        scratch.a1_probs[..total_al].fill(0.0);
        scratch.a2_probs[..total_al].fill(0.0);
        let mut visited_cells = 0u64;
        for s in 0..n_samples {
            let h = s << 1;
            let stamp = next_marker_stamp(
                &mut scratch.marker_gen,
                &mut scratch.cur_marker_gen,
                &mut scratch.dirty_markers,
                n_m,
            );
            let (tot1, tot1_p1) = set_hap_al_probs_sparse(
                imp_data,
                cluster_sp,
                h,
                ref_start,
                clust_end,
                ref_end,
                &scratch.rhh,
                &scratch.al_offsets,
                &mut scratch.seq_indices,
                &mut scratch.seq_probs,
                &mut scratch.seq_probs_p1,
                &mut scratch.seq_gen,
                &mut scratch.cur_seq_gen,
                &mut scratch.marker_gen,
                stamp,
                &mut scratch.dirty_markers,
                &mut scratch.a1_probs,
            );
            let (tot2, tot2_p1) = set_hap_al_probs_sparse(
                imp_data,
                cluster_sp,
                h + 1,
                ref_start,
                clust_end,
                ref_end,
                &scratch.rhh,
                &scratch.al_offsets,
                &mut scratch.seq_indices,
                &mut scratch.seq_probs,
                &mut scratch.seq_probs_p1,
                &mut scratch.seq_gen,
                &mut scratch.cur_seq_gen,
                &mut scratch.marker_gen,
                stamp,
                &mut scratch.dirty_markers,
                &mut scratch.a2_probs,
            );
            mark_nonzero_targ_markers(
                targ_gt,
                h,
                &scratch.targ_markers,
                &mut scratch.marker_gen,
                stamp,
                &mut scratch.dirty_markers,
            );
            if track_sparse {
                visited_cells += scratch.dirty_markers.len() as u64;
            }
            for &mm in &scratch.dirty_markers {
                let off = scratch.al_offsets[mm];
                let na = scratch.n_alleles[mm];
                let tm = scratch.targ_m[mm];
                let a1 = &mut scratch.a1_probs[off..off + na];
                let a2 = &mut scratch.a2_probs[off..off + na];
                if tm >= 0 {
                    let tmu = tm as usize;
                    let ta1 = targ_gt.allele(tmu, h) as usize;
                    let ta2 = targ_gt.allele(tmu, h + 1) as usize;
                    a1.fill(0.0);
                    a2.fill(0.0);
                    if ta1 == 0 && ta2 == 0 {
                        continue;
                    }
                    a1[ta1] = 1.0;
                    a2[ta2] = 1.0;
                } else {
                    let (total_m1, total_m2) = if mm < clust_rel_end {
                        (tot1, tot2)
                    } else {
                        let wt = imp_data.weight_f32(ref_start + mm);
                        (
                            wt.mul_add(tot1 - tot1_p1, tot1_p1),
                            wt.mul_add(tot2 - tot2_p1, tot2_p1),
                        )
                    };
                    normalize_marker_from_alt(a1, total_m1);
                    normalize_marker_from_alt(a2, total_m2);
                }
                if !(a1[0] == 1.0 && a2[0] == 1.0) {
                    for a in 1..na {
                        let p1 = a1[a] as f64;
                        let p2 = a2[a] as f64;
                        scratch.sum_al_probs_f64[off + a] += p1 + p2;
                        scratch.sum_al_probs2_f64[off + a] += p1 * p1 + p2 * p2;
                    }
                }
                a1.fill(0.0);
                a2.fill(0.0);
            }
        }
        if track_sparse {
            profiler::add_emit_sparse_counts(visited_cells, (n_samples * n_m) as u64);
        }
    } else {
        for s in 0..n_samples {
            let h = s << 1;
            let is_diploid = targ_samples.is_diploid(s);
            scratch.a1_probs[..total_al].fill(0.0);
            set_hap_al_probs_dispatch(
                options.exact,
                imp_data,
                cluster_sp,
                h,
                ref_start,
                clust_end,
                ref_end,
                &scratch.rhh,
                &scratch.al_offsets,
                &scratch.n_alleles,
                &mut scratch.seq_indices,
                &mut scratch.seq_hashes,
                &mut scratch.seq_probs,
                &mut scratch.seq_probs_p1,
                &mut scratch.seq_gen,
                &mut scratch.cur_seq_gen,
                &mut scratch.alleles_buf,
                &mut scratch.a1_probs,
            );
            if is_diploid {
                scratch.a2_probs[..total_al].fill(0.0);
                set_hap_al_probs_dispatch(
                    options.exact,
                    imp_data,
                    cluster_sp,
                    h + 1,
                    ref_start,
                    clust_end,
                    ref_end,
                    &scratch.rhh,
                    &scratch.al_offsets,
                    &scratch.n_alleles,
                    &mut scratch.seq_indices,
                    &mut scratch.seq_hashes,
                    &mut scratch.seq_probs,
                    &mut scratch.seq_probs_p1,
                    &mut scratch.seq_gen,
                    &mut scratch.cur_seq_gen,
                    &mut scratch.alleles_buf,
                    &mut scratch.a2_probs,
                );
            }

            for mm in 0..n_m {
                let off = scratch.al_offsets[mm];
                let na = scratch.n_alleles[mm];
                let a1 = &mut scratch.a1_probs[off..off + na];
                let tm = scratch.targ_m[mm];
                if tm >= 0 {
                    let tmu = tm as usize;
                    a1.fill(0.0);
                    a1[targ_gt.allele(tmu, h) as usize] = 1.0;
                } else if options.exact {
                    scale_probs(a1);
                }

                if is_diploid {
                    let a2 = &mut scratch.a2_probs[off..off + na];
                    if tm >= 0 {
                        let tmu = tm as usize;
                        a2.fill(0.0);
                        a2[targ_gt.allele(tmu, h + 1) as usize] = 1.0;
                    } else if options.exact {
                        scale_probs(a2);
                    }
                    if !(a1[0] == 1.0 && a2[0] == 1.0) {
                        if options.exact {
                            for a in 1..na {
                                let p1 = a1[a];
                                let p2 = a2[a];
                                scratch.sum_al_probs[off + a] += p1 + p2;
                                scratch.sum_al_probs2[off + a] += p1 * p1 + p2 * p2;
                            }
                        } else {
                            for a in 1..na {
                                let p1 = a1[a] as f64;
                                let p2 = a2[a] as f64;
                                scratch.sum_al_probs_f64[off + a] += p1 + p2;
                                scratch.sum_al_probs2_f64[off + a] += p1 * p1 + p2 * p2;
                            }
                        }
                    }
                } else if options.exact {
                    for a in 1..na {
                        let p1 = a1[a];
                        scratch.sum_al_probs[off + a] += p1;
                        scratch.sum_al_probs2[off + a] += p1 * p1;
                    }
                } else {
                    for a in 1..na {
                        let p1 = a1[a] as f64;
                        scratch.sum_al_probs_f64[off + a] += p1;
                        scratch.sum_al_probs2_f64[off + a] += p1 * p1;
                    }
                }
            }
        }
    }

    scratch.keep_mask.clear();
    scratch.keep_mask.resize(n_m, false);
    scratch.out_slot_map.clear();
    scratch.out_slot_map.resize(n_m, usize::MAX);

    let mut kept_indices = Vec::new();
    for mm in 0..n_m {
        let off = scratch.al_offsets[mm];
        let na = scratch.n_alleles[mm];
        let (site_dr2, site_maf) = if options.exact {
            compute_site_dr2_and_maf(
                &scratch.sum_al_probs[off..off + na],
                &scratch.sum_al_probs2[off..off + na],
                n_input_targ_haps,
            )
        } else {
            compute_site_dr2_and_maf_f64(
                &scratch.sum_al_probs_f64[off..off + na],
                &scratch.sum_al_probs2_f64[off..off + na],
                n_input_targ_haps as f64,
            )
        };
        let pass_dr2 = site_dr2 >= options.min_dr2;
        let pass_maf = site_maf >= options.min_maf;
        if !pass_dr2 {
            stats.filtered_dr2 += 1;
        }
        if !pass_maf {
            stats.filtered_maf += 1;
        }
        if pass_dr2 && pass_maf {
            scratch.keep_mask[mm] = true;
            scratch.out_slot_map[mm] = kept_indices.len();
            kept_indices.push(mm);
        }
    }
    stats.emitted_sites = kept_indices.len();
    (total_al, stats, kept_indices)
}

#[allow(clippy::too_many_arguments)]
fn emit_subcluster(
    imp_data: &ImpData<'_>,
    cluster_sp: &ClusterHandle<'_>,
    chrom_ids: &ChromIds,
    targ_cluster: usize,
    ref_start: usize,
    clust_end: usize,
    ref_end: usize,
    options: EmitOptions,
    scratch: &mut EmitterScratch,
) -> ImputedCluster {
    let (total_al, mut stats, kept_indices) = prepare_subcluster_and_qc_pass1(
        imp_data,
        cluster_sp,
        targ_cluster,
        ref_start,
        clust_end,
        ref_end,
        options,
        scratch,
    );

    let n_m = ref_end - ref_start;
    let ref_markers = imp_data.ref_gt().markers();
    let targ_gt = imp_data.targ_gt();
    let targ_samples = imp_data.targ_samples();
    let n_samples = imp_data.n_targ_samples();
    let n_haps = 2 * n_samples;
    let n_input_targ_haps = imp_data.n_input_targ_haps() as f32;
    let has_qc = options.min_dr2 > 0.0 || options.min_maf > 0.0;
    let can_use_sparse_emit =
        !options.exact && targ_samples.is_all_diploid() && !options.include_ap && !options.include_gp;
    let clust_rel_end = clust_end - ref_start;
    let track_sparse = profiler::is_enabled();

    if has_qc {
        if kept_indices.is_empty() {
            return ImputedCluster {
                cluster_idx: targ_cluster,
                sites: Vec::new(),
                stats,
            };
        }

        let mut sites = allocate_site_summaries(
            ref_markers,
            chrom_ids,
            ref_start,
            &kept_indices,
            &scratch.targ_m,
            n_samples,
            n_haps,
            options,
        );
        for (slot, &mm) in kept_indices.iter().enumerate() {
            let off = scratch.al_offsets[mm];
            let na = scratch.n_alleles[mm];
            if options.exact {
                finalize_site_qc(
                    &mut sites[slot],
                    &scratch.sum_al_probs[off..off + na],
                    &scratch.sum_al_probs2[off..off + na],
                    n_input_targ_haps,
                );
            } else {
                finalize_site_qc_f64(
                    &mut sites[slot],
                    &scratch.sum_al_probs_f64[off..off + na],
                    &scratch.sum_al_probs2_f64[off..off + na],
                    n_input_targ_haps as f64,
                );
            }
        }

        // Pass 2: materialize output payloads ONLY for kept markers
        if can_use_sparse_emit {
            scratch.a1_probs[..total_al].fill(0.0);
            scratch.a2_probs[..total_al].fill(0.0);
            for s in 0..n_samples {
                let h = s << 1;
                let stamp = next_marker_stamp(
                    &mut scratch.marker_gen,
                    &mut scratch.cur_marker_gen,
                    &mut scratch.dirty_markers,
                    n_m,
                );
                let (tot1, tot1_p1) = set_hap_al_probs_sparse(
                    imp_data,
                    cluster_sp,
                    h,
                    ref_start,
                    clust_end,
                    ref_end,
                    &scratch.rhh,
                    &scratch.al_offsets,
                    &mut scratch.seq_indices,
                    &mut scratch.seq_probs,
                    &mut scratch.seq_probs_p1,
                    &mut scratch.seq_gen,
                    &mut scratch.cur_seq_gen,
                    &mut scratch.marker_gen,
                    stamp,
                    &mut scratch.dirty_markers,
                    &mut scratch.a1_probs,
                );
                let (tot2, tot2_p1) = set_hap_al_probs_sparse(
                    imp_data,
                    cluster_sp,
                    h + 1,
                    ref_start,
                    clust_end,
                    ref_end,
                    &scratch.rhh,
                    &scratch.al_offsets,
                    &mut scratch.seq_indices,
                    &mut scratch.seq_probs,
                    &mut scratch.seq_probs_p1,
                    &mut scratch.seq_gen,
                    &mut scratch.cur_seq_gen,
                    &mut scratch.marker_gen,
                    stamp,
                    &mut scratch.dirty_markers,
                    &mut scratch.a2_probs,
                );
                mark_nonzero_targ_markers(
                    targ_gt,
                    h,
                    &scratch.targ_markers,
                    &mut scratch.marker_gen,
                    stamp,
                    &mut scratch.dirty_markers,
                );
                for &mm in &scratch.dirty_markers {
                    let off = scratch.al_offsets[mm];
                    let na = scratch.n_alleles[mm];
                    let a1 = &mut scratch.a1_probs[off..off + na];
                    let a2 = &mut scratch.a2_probs[off..off + na];
                    if !scratch.keep_mask[mm] {
                        a1.fill(0.0);
                        a2.fill(0.0);
                        continue;
                    }
                    let tm = scratch.targ_m[mm];
                    if tm >= 0 {
                        let tmu = tm as usize;
                        let ta1 = targ_gt.allele(tmu, h) as usize;
                        let ta2 = targ_gt.allele(tmu, h + 1) as usize;
                        a1.fill(0.0);
                        a2.fill(0.0);
                        if ta1 == 0 && ta2 == 0 {
                            continue;
                        }
                        a1[ta1] = 1.0;
                        a2[ta2] = 1.0;
                    } else {
                        let (total_m1, total_m2) = if mm < clust_rel_end {
                            (tot1, tot2)
                        } else {
                            let wt = imp_data.weight_f32(ref_start + mm);
                            (
                                wt.mul_add(tot1 - tot1_p1, tot1_p1),
                                wt.mul_add(tot2 - tot2_p1, tot2_p1),
                            )
                        };
                        normalize_marker_from_alt(a1, total_m1);
                        normalize_marker_from_alt(a2, total_m2);
                    }
                    let slot = scratch.out_slot_map[mm];
                    record_diploid_sample(&mut sites[slot], s, na, a1, a2, options);
                    a1.fill(0.0);
                    a2.fill(0.0);
                }
            }
        } else {
            for s in 0..n_samples {
                let h = s << 1;
                let is_diploid = targ_samples.is_diploid(s);
                scratch.a1_probs[..total_al].fill(0.0);
                set_hap_al_probs_dispatch(
                    options.exact,
                    imp_data,
                    cluster_sp,
                    h,
                    ref_start,
                    clust_end,
                    ref_end,
                    &scratch.rhh,
                    &scratch.al_offsets,
                    &scratch.n_alleles,
                    &mut scratch.seq_indices,
                    &mut scratch.seq_hashes,
                    &mut scratch.seq_probs,
                    &mut scratch.seq_probs_p1,
                    &mut scratch.seq_gen,
                    &mut scratch.cur_seq_gen,
                    &mut scratch.alleles_buf,
                    &mut scratch.a1_probs,
                );
                if is_diploid {
                    scratch.a2_probs[..total_al].fill(0.0);
                    set_hap_al_probs_dispatch(
                        options.exact,
                        imp_data,
                        cluster_sp,
                        h + 1,
                        ref_start,
                        clust_end,
                        ref_end,
                        &scratch.rhh,
                        &scratch.al_offsets,
                        &scratch.n_alleles,
                        &mut scratch.seq_indices,
                        &mut scratch.seq_hashes,
                        &mut scratch.seq_probs,
                        &mut scratch.seq_probs_p1,
                        &mut scratch.seq_gen,
                        &mut scratch.cur_seq_gen,
                        &mut scratch.alleles_buf,
                        &mut scratch.a2_probs,
                    );
                }

                for &mm in &kept_indices {
                    let slot = scratch.out_slot_map[mm];
                    let off = scratch.al_offsets[mm];
                    let na = scratch.n_alleles[mm];
                    let a1 = &mut scratch.a1_probs[off..off + na];
                    let tm = scratch.targ_m[mm];
                    if tm >= 0 {
                        let tmu = tm as usize;
                        a1.fill(0.0);
                        a1[targ_gt.allele(tmu, h) as usize] = 1.0;
                    } else if options.exact {
                        scale_probs(a1);
                    }

                    if is_diploid {
                        let a2 = &mut scratch.a2_probs[off..off + na];
                        if tm >= 0 {
                            let tmu = tm as usize;
                            a2.fill(0.0);
                            a2[targ_gt.allele(tmu, h + 1) as usize] = 1.0;
                        } else if options.exact {
                            scale_probs(a2);
                        }
                        record_diploid_sample(&mut sites[slot], s, na, a1, a2, options);
                    } else {
                        record_haploid_sample(&mut sites[slot], s, na, a1, options);
                    }
                }
            }
        }

        stats.emitted_sites = sites.len();
        ImputedCluster {
            cluster_idx: targ_cluster,
            sites,
            stats,
        }
    } else {
        // Single-pass when no inline QC filtering is active
        let all_indices: Vec<usize> = (0..n_m).collect();
        let mut sites = allocate_site_summaries(
            ref_markers,
            chrom_ids,
            ref_start,
            &all_indices,
            &scratch.targ_m,
            n_samples,
            n_haps,
            options,
        );

        if can_use_sparse_emit {
            scratch.a1_probs[..total_al].fill(0.0);
            scratch.a2_probs[..total_al].fill(0.0);
            let mut visited_cells = 0u64;
            for s in 0..n_samples {
                let h = s << 1;
                let stamp = next_marker_stamp(
                    &mut scratch.marker_gen,
                    &mut scratch.cur_marker_gen,
                    &mut scratch.dirty_markers,
                    n_m,
                );
                let (tot1, tot1_p1) = set_hap_al_probs_sparse(
                    imp_data,
                    cluster_sp,
                    h,
                    ref_start,
                    clust_end,
                    ref_end,
                    &scratch.rhh,
                    &scratch.al_offsets,
                    &mut scratch.seq_indices,
                    &mut scratch.seq_probs,
                    &mut scratch.seq_probs_p1,
                    &mut scratch.seq_gen,
                    &mut scratch.cur_seq_gen,
                    &mut scratch.marker_gen,
                    stamp,
                    &mut scratch.dirty_markers,
                    &mut scratch.a1_probs,
                );
                let (tot2, tot2_p1) = set_hap_al_probs_sparse(
                    imp_data,
                    cluster_sp,
                    h + 1,
                    ref_start,
                    clust_end,
                    ref_end,
                    &scratch.rhh,
                    &scratch.al_offsets,
                    &mut scratch.seq_indices,
                    &mut scratch.seq_probs,
                    &mut scratch.seq_probs_p1,
                    &mut scratch.seq_gen,
                    &mut scratch.cur_seq_gen,
                    &mut scratch.marker_gen,
                    stamp,
                    &mut scratch.dirty_markers,
                    &mut scratch.a2_probs,
                );
                mark_nonzero_targ_markers(
                    targ_gt,
                    h,
                    &scratch.targ_markers,
                    &mut scratch.marker_gen,
                    stamp,
                    &mut scratch.dirty_markers,
                );
                if track_sparse {
                    visited_cells += scratch.dirty_markers.len() as u64;
                }
                for &mm in &scratch.dirty_markers {
                    let off = scratch.al_offsets[mm];
                    let na = scratch.n_alleles[mm];
                    let a1 = &mut scratch.a1_probs[off..off + na];
                    let a2 = &mut scratch.a2_probs[off..off + na];
                    let tm = scratch.targ_m[mm];
                    if tm >= 0 {
                        let tmu = tm as usize;
                        let ta1 = targ_gt.allele(tmu, h) as usize;
                        let ta2 = targ_gt.allele(tmu, h + 1) as usize;
                        a1.fill(0.0);
                        a2.fill(0.0);
                        if ta1 == 0 && ta2 == 0 {
                            continue;
                        }
                        a1[ta1] = 1.0;
                        a2[ta2] = 1.0;
                    } else {
                        let (total_m1, total_m2) = if mm < clust_rel_end {
                            (tot1, tot2)
                        } else {
                            let wt = imp_data.weight_f32(ref_start + mm);
                            (
                                wt.mul_add(tot1 - tot1_p1, tot1_p1),
                                wt.mul_add(tot2 - tot2_p1, tot2_p1),
                            )
                        };
                        normalize_marker_from_alt(a1, total_m1);
                        normalize_marker_from_alt(a2, total_m2);
                    }
                    if !(a1[0] == 1.0 && a2[0] == 1.0) {
                        for a in 1..na {
                            let p1 = a1[a] as f64;
                            let p2 = a2[a] as f64;
                            scratch.sum_al_probs_f64[off + a] += p1 + p2;
                            scratch.sum_al_probs2_f64[off + a] += p1 * p1 + p2 * p2;
                        }
                    }
                    record_diploid_sample(&mut sites[mm], s, na, a1, a2, options);
                    a1.fill(0.0);
                    a2.fill(0.0);
                }
            }
            if track_sparse {
                profiler::add_emit_sparse_counts(visited_cells, (n_samples * n_m) as u64);
            }
        } else {
            for s in 0..n_samples {
                let h = s << 1;
                let is_diploid = targ_samples.is_diploid(s);
                scratch.a1_probs[..total_al].fill(0.0);
                set_hap_al_probs_dispatch(
                    options.exact,
                    imp_data,
                    cluster_sp,
                    h,
                    ref_start,
                    clust_end,
                    ref_end,
                    &scratch.rhh,
                    &scratch.al_offsets,
                    &scratch.n_alleles,
                    &mut scratch.seq_indices,
                    &mut scratch.seq_hashes,
                    &mut scratch.seq_probs,
                    &mut scratch.seq_probs_p1,
                    &mut scratch.seq_gen,
                    &mut scratch.cur_seq_gen,
                    &mut scratch.alleles_buf,
                    &mut scratch.a1_probs,
                );
                if is_diploid {
                    scratch.a2_probs[..total_al].fill(0.0);
                    set_hap_al_probs_dispatch(
                        options.exact,
                        imp_data,
                        cluster_sp,
                        h + 1,
                        ref_start,
                        clust_end,
                        ref_end,
                        &scratch.rhh,
                        &scratch.al_offsets,
                        &scratch.n_alleles,
                        &mut scratch.seq_indices,
                        &mut scratch.seq_hashes,
                        &mut scratch.seq_probs,
                        &mut scratch.seq_probs_p1,
                        &mut scratch.seq_gen,
                        &mut scratch.cur_seq_gen,
                        &mut scratch.alleles_buf,
                        &mut scratch.a2_probs,
                    );
                }

                for mm in 0..n_m {
                    let off = scratch.al_offsets[mm];
                    let na = scratch.n_alleles[mm];
                    let a1 = &mut scratch.a1_probs[off..off + na];
                    let tm = scratch.targ_m[mm];
                    if tm >= 0 {
                        let tmu = tm as usize;
                        a1.fill(0.0);
                        a1[targ_gt.allele(tmu, h) as usize] = 1.0;
                    } else if options.exact {
                        scale_probs(a1);
                    }

                    if is_diploid {
                        let a2 = &mut scratch.a2_probs[off..off + na];
                        if tm >= 0 {
                            let tmu = tm as usize;
                            a2.fill(0.0);
                            a2[targ_gt.allele(tmu, h + 1) as usize] = 1.0;
                        } else if options.exact {
                            scale_probs(a2);
                        }
                        if !(a1[0] == 1.0 && a2[0] == 1.0) {
                            if options.exact {
                                for a in 1..na {
                                    let p1 = a1[a];
                                    let p2 = a2[a];
                                    scratch.sum_al_probs[off + a] += p1 + p2;
                                    scratch.sum_al_probs2[off + a] += p1 * p1 + p2 * p2;
                                }
                            } else {
                                for a in 1..na {
                                    let p1 = a1[a] as f64;
                                    let p2 = a2[a] as f64;
                                    scratch.sum_al_probs_f64[off + a] += p1 + p2;
                                    scratch.sum_al_probs2_f64[off + a] += p1 * p1 + p2 * p2;
                                }
                            }
                        }
                        record_diploid_sample(&mut sites[mm], s, na, a1, a2, options);
                    } else {
                        if options.exact {
                            for a in 1..na {
                                let p1 = a1[a];
                                scratch.sum_al_probs[off + a] += p1;
                                scratch.sum_al_probs2[off + a] += p1 * p1;
                            }
                        } else {
                            for a in 1..na {
                                let p1 = a1[a] as f64;
                                scratch.sum_al_probs_f64[off + a] += p1;
                                scratch.sum_al_probs2_f64[off + a] += p1 * p1;
                            }
                        }
                        record_haploid_sample(&mut sites[mm], s, na, a1, options);
                    }
                }
            }
        }

        for mm in 0..n_m {
            let off = scratch.al_offsets[mm];
            let na = scratch.n_alleles[mm];
            if options.exact {
                finalize_site_qc(
                    &mut sites[mm],
                    &scratch.sum_al_probs[off..off + na],
                    &scratch.sum_al_probs2[off..off + na],
                    n_input_targ_haps,
                );
            } else {
                finalize_site_qc_f64(
                    &mut sites[mm],
                    &scratch.sum_al_probs_f64[off..off + na],
                    &scratch.sum_al_probs2_f64[off..off + na],
                    n_input_targ_haps as f64,
                );
            }
        }

        stats.emitted_sites = sites.len();
        ImputedCluster {
            cluster_idx: targ_cluster,
            sites,
            stats,
        }
    }
}

/// Computes all clusters for `[win_ref_start, win_ref_end)` in parallel and returns them in order.
pub fn emit_window_clusters<S: StateProbsAccess + ?Sized>(
    imp_data: &ImpData<'_>,
    state_probs: &S,
    chrom_ids: &ChromIds,
    win_ref_start: usize,
    win_ref_end: usize,
    options: EmitOptions,
) -> Vec<ImputedCluster> {
    let _prof = profiler::guard_imp_emit();
    let n_clusters = imp_data.n_clusters();
    (0..n_clusters)
        .into_par_iter()
        .map_init(EmitterScratch::default, |scratch, c| {
            emit_cluster(
                imp_data,
                state_probs,
                chrom_ids,
                win_ref_start,
                win_ref_end,
                c,
                options,
                scratch,
            )
        })
        .collect()
}

#[inline]
fn compute_emit_batch_size(
    n_threads: usize,
    n_clusters: usize,
    n_samples: usize,
    n_sites_win: usize,
    options: EmitOptions,
) -> usize {
    let threads = n_threads.max(1);
    let target_batch_bytes =
        (threads.saturating_mul(64 * 1024 * 1024)).clamp(512 * 1024 * 1024, 4 * 1024 * 1024 * 1024);
    let max_batch = (threads * 4).max(8);
    let bytes_per_site_sample = 2usize
        + if options.include_ds { 4 } else { 0 }
        + if options.include_ap { 8 } else { 0 }
        + if options.include_gp { 12 } else { 0 };
    let avg_sites = n_sites_win.div_ceil(n_clusters.max(1)).max(1);
    let bytes_per_cluster = avg_sites
        .saturating_mul(n_samples.max(1))
        .saturating_mul(bytes_per_site_sample)
        .max(1);
    let budget_batch = (target_batch_bytes / bytes_per_cluster).max(1);
    max_batch.min(budget_batch).max(1)
}

const FUSED_S_TILE: usize = 256;
// 256 samples * 2 u8 = 512 bytes, padded to 576 to break 4 KiB L1 set aliasing across markers.
const FUSED_TILE_HAP_STRIDE: usize = 576;

#[derive(Debug, Clone, Copy)]
struct FusedTask {
    targ_cluster: usize,
    sub_start: usize,
    sub_clust_end: usize,
    sub_end: usize,
}

struct CompletedFusedTask {
    chunk: PreencodedChunk,
    stats: EmitStats,
}

fn plan_fused_tasks(
    imp_data: &ImpData<'_>,
    win_ref_start: usize,
    win_ref_end: usize,
    options: EmitOptions,
) -> Vec<FusedTask> {
    let n_clusters = imp_data.n_clusters();
    let n_samples = imp_data.targ_gt().n_samples().max(1);
    let bytes_per_site_sample = 2usize
        + if options.include_ds { 4 } else { 0 }
        + if options.include_ap { 8 } else { 0 }
        + if options.include_gp { 12 } else { 0 };
    let max_sites_per_task =
        (64 * 1024 * 1024 / (n_samples.saturating_mul(bytes_per_site_sample))).clamp(16, 128);

    let mut tasks = Vec::with_capacity(n_clusters);
    for c in 0..n_clusters {
        let (ref_start, clust_end, ref_end) =
            cluster_ref_bounds(imp_data, win_ref_start, win_ref_end, c);
        if ref_start >= ref_end {
            continue;
        }
        let mut s = ref_start;
        while s < ref_end {
            let e = (s + max_sites_per_task).min(ref_end);
            tasks.push(FusedTask {
                targ_cluster: c,
                sub_start: s,
                sub_clust_end: clust_end.clamp(s, e),
                sub_end: e,
            });
            s = e;
        }
    }
    tasks
}

#[inline(always)]
fn normalize_biallelic_alt(raw_p1: f32, total_m: f32) -> (f32, f32) {
    if raw_p1 == 0.0 && total_m > 0.0 {
        return (1.0, 0.0);
    }
    let p0 = (total_m - raw_p1).max(0.0);
    let sum = p0 + raw_p1;
    if sum > 0.0 {
        let inv = 1.0_f32 / sum;
        (p0 * inv, raw_p1 * inv)
    } else {
        (1.0, 0.0)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_tiled_subcluster_slabs(
    imp_data: &ImpData<'_>,
    cluster_sp: &ClusterHandle<'_>,
    targ_cluster: usize,
    ref_start: usize,
    clust_end: usize,
    ref_end: usize,
    options: EmitOptions,
    scratch: &mut EmitterScratch,
    prof: bool,
) -> (usize, EmitStats, Vec<usize>, bool) {
    let n_m = ref_end - ref_start;
    let targ_gt = imp_data.targ_gt();
    let n_samples = imp_data.n_targ_samples();
    let has_qc = options.min_dr2 > 0.0 || options.min_maf > 0.0;

    let (total_al, stats, qc_kept) = prepare_subcluster_and_qc_pass1(
        imp_data,
        cluster_sp,
        targ_cluster,
        ref_start,
        clust_end,
        ref_end,
        options,
        scratch,
    );

    if has_qc && qc_kept.is_empty() {
        return (0, stats, qc_kept, true);
    }

    let n_kept = if has_qc { qc_kept.len() } else { n_m };
    let hap_stride = 2 * n_samples;
    scratch.slab_hap.resize(n_kept.saturating_mul(hap_stride), 0);
    scratch
        .tile_hap
        .resize(n_kept.saturating_mul(FUSED_TILE_HAP_STRIDE), 0);
    scratch.slab_ds_offsets.clear();
    scratch.tile_ds_offsets.clear();
    let mut total_slab_ds = 0usize;
    let mut total_tile_ds = 0usize;
    if has_qc {
        for &mm in &qc_kept {
            let n_alt = scratch.n_alleles[mm].saturating_sub(1);
            scratch.slab_ds_offsets.push(total_slab_ds);
            scratch.tile_ds_offsets.push(total_tile_ds);
            if options.include_ds && n_alt > 0 {
                total_slab_ds += n_alt.saturating_mul(n_samples);
                total_tile_ds += n_alt.saturating_mul(FUSED_S_TILE).saturating_add(16);
            }
        }
    } else {
        for &na in &scratch.n_alleles {
            let n_alt = na.saturating_sub(1);
            scratch.slab_ds_offsets.push(total_slab_ds);
            scratch.tile_ds_offsets.push(total_tile_ds);
            if options.include_ds && n_alt > 0 {
                total_slab_ds += n_alt.saturating_mul(n_samples);
                total_tile_ds += n_alt.saturating_mul(FUSED_S_TILE).saturating_add(16);
            }
        }
    }
    if options.include_ds && total_slab_ds > 0 {
        scratch.slab_ds.resize(total_slab_ds, 0.0);
        scratch.tile_ds.resize(total_tile_ds, 0.0);
    }

    scratch.a1_probs[..total_al].fill(0.0);
    scratch.a2_probs[..total_al].fill(0.0);
    let clust_rel_end = clust_end - ref_start;
    let track_sparse = !has_qc && prof;
    let mut visited_cells = 0u64;

    for s0 in (0..n_samples).step_by(FUSED_S_TILE) {
        let s1 = (s0 + FUSED_S_TILE).min(n_samples);
        let tile_n = s1 - s0;
        scratch.tile_hap[..n_kept * FUSED_TILE_HAP_STRIDE].fill(0);
        if options.include_ds && total_tile_ds > 0 {
            scratch.tile_ds[..total_tile_ds].fill(0.0);
        }

        for s in s0..s1 {
            let ls = s - s0;
            let h = s << 1;
            let stamp = next_marker_stamp(
                &mut scratch.marker_gen,
                &mut scratch.cur_marker_gen,
                &mut scratch.dirty_markers,
                n_m,
            );
            let (tot1, tot1_p1) = set_hap_al_probs_sparse(
                imp_data,
                cluster_sp,
                h,
                ref_start,
                clust_end,
                ref_end,
                &scratch.rhh,
                &scratch.al_offsets,
                &mut scratch.seq_indices,
                &mut scratch.seq_probs,
                &mut scratch.seq_probs_p1,
                &mut scratch.seq_gen,
                &mut scratch.cur_seq_gen,
                &mut scratch.marker_gen,
                stamp,
                &mut scratch.dirty_markers,
                &mut scratch.a1_probs,
            );
            let (tot2, tot2_p1) = set_hap_al_probs_sparse(
                imp_data,
                cluster_sp,
                h + 1,
                ref_start,
                clust_end,
                ref_end,
                &scratch.rhh,
                &scratch.al_offsets,
                &mut scratch.seq_indices,
                &mut scratch.seq_probs,
                &mut scratch.seq_probs_p1,
                &mut scratch.seq_gen,
                &mut scratch.cur_seq_gen,
                &mut scratch.marker_gen,
                stamp,
                &mut scratch.dirty_markers,
                &mut scratch.a2_probs,
            );
            mark_nonzero_targ_markers(
                targ_gt,
                h,
                &scratch.targ_markers,
                &mut scratch.marker_gen,
                stamp,
                &mut scratch.dirty_markers,
            );
            if track_sparse {
                visited_cells += scratch.dirty_markers.len() as u64;
            }

            for &mm in &scratch.dirty_markers {
                let off = scratch.al_offsets[mm];
                let na = scratch.n_alleles[mm];
                let tm = scratch.targ_m[mm];

                if na == 2 && tm < 0 {
                    let raw1 = scratch.a1_probs[off + 1];
                    let raw2 = scratch.a2_probs[off + 1];
                    scratch.a1_probs[off + 1] = 0.0;
                    scratch.a2_probs[off + 1] = 0.0;
                    if has_qc && !scratch.keep_mask[mm] {
                        continue;
                    }
                    let (total_m1, total_m2) = if mm < clust_rel_end {
                        (tot1, tot2)
                    } else {
                        let wt = imp_data.weight_f32(ref_start + mm);
                        (
                            wt.mul_add(tot1 - tot1_p1, tot1_p1),
                            wt.mul_add(tot2 - tot2_p1, tot2_p1),
                        )
                    };
                    let (p0_1, p1_1) = normalize_biallelic_alt(raw1, total_m1);
                    let (p0_2, p1_2) = normalize_biallelic_alt(raw2, total_m2);
                    if !(p0_1 == 1.0 && p0_2 == 1.0) {
                        if !has_qc {
                            let q1 = p1_1 as f64;
                            let q2 = p1_2 as f64;
                            scratch.sum_al_probs_f64[off + 1] += q1 + q2;
                            scratch.sum_al_probs2_f64[off + 1] += q1 * q1 + q2 * q2;
                        }
                        let slot = if has_qc { scratch.out_slot_map[mm] } else { mm };
                        let th_off = slot * FUSED_TILE_HAP_STRIDE + (ls << 1);
                        scratch.tile_hap[th_off] = u8::from(p1_1 > p0_1);
                        scratch.tile_hap[th_off + 1] = u8::from(p1_2 > p0_2);
                        if options.include_ds {
                            let ds_base = scratch.tile_ds_offsets[slot] + ls;
                            scratch.tile_ds[ds_base] = p1_1 + p1_2;
                        }
                    }
                    continue;
                }

                let a1 = &mut scratch.a1_probs[off..off + na];
                let a2 = &mut scratch.a2_probs[off..off + na];
                if has_qc && !scratch.keep_mask[mm] {
                    a1.fill(0.0);
                    a2.fill(0.0);
                    continue;
                }
                if tm >= 0 {
                    let tmu = tm as usize;
                    let ta1 = targ_gt.allele(tmu, h) as usize;
                    let ta2 = targ_gt.allele(tmu, h + 1) as usize;
                    a1.fill(0.0);
                    a2.fill(0.0);
                    if ta1 == 0 && ta2 == 0 {
                        continue;
                    }
                    a1[ta1] = 1.0;
                    a2[ta2] = 1.0;
                } else {
                    let (total_m1, total_m2) = if mm < clust_rel_end {
                        (tot1, tot2)
                    } else {
                        let wt = imp_data.weight_f32(ref_start + mm);
                        (
                            wt.mul_add(tot1 - tot1_p1, tot1_p1),
                            wt.mul_add(tot2 - tot2_p1, tot2_p1),
                        )
                    };
                    normalize_marker_from_alt(a1, total_m1);
                    normalize_marker_from_alt(a2, total_m2);
                }

                if !(a1[0] == 1.0 && a2[0] == 1.0) {
                    if !has_qc {
                        for a in 1..na {
                            let p1 = a1[a] as f64;
                            let p2 = a2[a] as f64;
                            scratch.sum_al_probs_f64[off + a] += p1 + p2;
                            scratch.sum_al_probs2_f64[off + a] += p1 * p1 + p2 * p2;
                        }
                    }
                    let slot = if has_qc { scratch.out_slot_map[mm] } else { mm };
                    let th_off = slot * FUSED_TILE_HAP_STRIDE + (ls << 1);
                    scratch.tile_hap[th_off] = max_index(a1);
                    scratch.tile_hap[th_off + 1] = max_index(a2);
                    let n_alt = na.saturating_sub(1);
                    if options.include_ds && n_alt >= 1 {
                        let ds_base = scratch.tile_ds_offsets[slot] + ls * n_alt;
                        for a in 1..na {
                            scratch.tile_ds[ds_base + (a - 1)] = a1[a] + a2[a];
                        }
                    }
                }
                a1.fill(0.0);
                a2.fill(0.0);
            }
        }

        // Flush L2-resident 256-sample tile sequentially into marker-major slabs.
        for slot in 0..n_kept {
            let mm = if has_qc { qc_kept[slot] } else { slot };
            let na = scratch.n_alleles[mm];
            let n_alt = na.saturating_sub(1);
            let src_h = slot * FUSED_TILE_HAP_STRIDE;
            let dst_h = slot * hap_stride + (s0 << 1);
            scratch.slab_hap[dst_h..dst_h + (tile_n << 1)]
                .copy_from_slice(&scratch.tile_hap[src_h..src_h + (tile_n << 1)]);
            if options.include_ds && n_alt > 0 {
                let src_d = scratch.tile_ds_offsets[slot];
                let dst_d = scratch.slab_ds_offsets[slot] + s0 * n_alt;
                let count = tile_n * n_alt;
                scratch.slab_ds[dst_d..dst_d + count]
                    .copy_from_slice(&scratch.tile_ds[src_d..src_d + count]);
            }
        }
    }

    if track_sparse {
        profiler::add_emit_sparse_counts(visited_cells, (n_samples * n_m) as u64);
    }

    (n_kept, stats, qc_kept, false)
}

#[allow(clippy::too_many_arguments)]
fn emit_and_encode_task<S: StateProbsAccess + ?Sized>(
    imp_data: &ImpData<'_>,
    state_probs: &S,
    chrom_ids: &ChromIds,
    task: FusedTask,
    options: EmitOptions,
    encoder: &FusedEncoder,
    scratch: &mut EmitterScratch,
    enc_bufs: &mut FusedWorkerBufs,
) -> Result<(CompletedFusedTask, u64, u64)> {
    let prof = profiler::is_enabled();
    let t_emit0 = prof.then(Instant::now);

    let ref_start = task.sub_start;
    let clust_end = task.sub_clust_end;
    let ref_end = task.sub_end;
    let targ_cluster = task.targ_cluster;
    let cluster_sp = &state_probs.acquire_cluster(targ_cluster);

    let ref_markers = imp_data.ref_gt().markers();
    let targ_samples = imp_data.targ_samples();
    let n_samples = imp_data.n_targ_samples();
    let has_qc = options.min_dr2 > 0.0 || options.min_maf > 0.0;
    let fast_tiled =
        !options.exact && targ_samples.is_all_diploid() && !options.include_ap && !options.include_gp;

    if !fast_tiled {
        let cluster = emit_subcluster(
            imp_data,
            cluster_sp,
            chrom_ids,
            targ_cluster,
            ref_start,
            clust_end,
            ref_end,
            options,
            scratch,
        );
        let emit_ns = t_emit0.map_or(0, |t| t.elapsed().as_nanos() as u64);
        let t_vcf0 = prof.then(Instant::now);
        let mut chunk = PreencodedChunk::default();
        chunk
            .primary
            .reserve((cluster.sites.len() * n_samples.max(1)) / 2 + 4096);
        for site in &cluster.sites {
            encoder.encode_site_summary(site, enc_bufs, &mut chunk)?;
        }
        encoder.finish_chunk(enc_bufs, &mut chunk)?;
        let vcf_ns = t_vcf0.map_or(0, |t| t.elapsed().as_nanos() as u64);
        return Ok((
            CompletedFusedTask {
                chunk,
                stats: cluster.stats,
            },
            emit_ns,
            vcf_ns,
        ));
    }

    let (n_kept, mut stats, qc_kept, empty_after_qc) = run_tiled_subcluster_slabs(
        imp_data,
        cluster_sp,
        targ_cluster,
        ref_start,
        clust_end,
        ref_end,
        options,
        scratch,
        prof,
    );
    if empty_after_qc {
        let emit_ns = t_emit0.map_or(0, |t| t.elapsed().as_nanos() as u64);
        return Ok((
            CompletedFusedTask {
                chunk: PreencodedChunk::default(),
                stats,
            },
            emit_ns,
            0,
        ));
    }
    let hap_stride = 2 * n_samples;

    let n_input_targ_haps_f64 = imp_data.n_input_targ_haps() as f64;
    let emit_ns = t_emit0.map_or(0, |t| t.elapsed().as_nanos() as u64);
    let t_vcf0 = prof.then(Instant::now);

    let mut chunk = PreencodedChunk::default();
    chunk
        .primary
        .reserve((n_kept * n_samples.max(1)) / 2 + 4096);

    for slot in 0..n_kept {
        let mm = if has_qc { qc_kept[slot] } else { slot };
        let m = ref_start + mm;
        let off = scratch.al_offsets[mm];
        let na = scratch.n_alleles[mm];
        let n_alt = na.saturating_sub(1);

        scratch.af_buf.clear();
        scratch.allele_dr2_buf.clear();
        let mut max_dr2 = 0.0_f32;
        for a in 1..na {
            scratch
                .af_buf
                .push((scratch.sum_al_probs_f64[off + a] / n_input_targ_haps_f64) as f32);
            let dr2 = beagle_dr2_f64(
                scratch.sum_al_probs_f64[off + a],
                scratch.sum_al_probs2_f64[off + a],
                n_input_targ_haps_f64,
            );
            scratch.allele_dr2_buf.push(dr2);
            if dr2 > max_dr2 {
                max_dr2 = dr2;
            }
        }

        let chrom_idx = ref_markers.chrom_idx(m);
        let chrom = chrom_ids.id(chrom_idx);
        let meta = RawSiteMeta {
            chrom_idx,
            chrom,
            pos: ref_markers.pos(m),
            end_pos: ref_markers.end_pos(m),
            id: ref_markers.id(m),
            ref_allele: ref_markers.ref_allele(m),
            alt_raw: ref_markers.alt_raw(m),
            n_alleles: na,
            af: &scratch.af_buf,
            dr2: max_dr2,
            allele_dr2: &scratch.allele_dr2_buf,
            imputed: scratch.targ_m[mm] < 0,
        };
        let hap_slice = &scratch.slab_hap[slot * hap_stride..(slot + 1) * hap_stride];
        let ds_slice = if options.include_ds && n_alt > 0 {
            let d0 = scratch.slab_ds_offsets[slot];
            Some(&scratch.slab_ds[d0..d0 + n_samples * n_alt])
        } else {
            None
        };
        encoder.encode_raw_site(&meta, hap_slice, ds_slice, enc_bufs, &mut chunk)?;
    }
    encoder.finish_chunk(enc_bufs, &mut chunk)?;
    stats.emitted_sites = n_kept;
    let vcf_ns = t_vcf0.map_or(0, |t| t.elapsed().as_nanos() as u64);

    Ok((CompletedFusedTask { chunk, stats }, emit_ns, vcf_ns))
}

struct ReorderInner<T> {
    pending: BTreeMap<usize, T>,
    next_to_claim: usize,
    next_expected: usize,
    buffered_bytes: usize,
    draining: bool,
    aborted: bool,
}

struct ReorderCoordinator<T> {
    n_tasks: usize,
    worker_count: usize,
    max_reorder_bytes: usize,
    mu: Mutex<ReorderInner<T>>,
    cv: Condvar,
}

struct AbortGuard<'a, T> {
    coord: &'a ReorderCoordinator<T>,
    armed: bool,
}

impl<T> Drop for AbortGuard<'_, T> {
    fn drop(&mut self) {
        if self.armed {
            let mut g = self
                .coord
                .mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            g.aborted = true;
            g.draining = false;
            self.coord.cv.notify_all();
        }
    }
}

impl<T> ReorderCoordinator<T> {
    fn new(n_tasks: usize, worker_count: usize, max_reorder_bytes: usize) -> Self {
        Self {
            n_tasks,
            worker_count: worker_count.max(1),
            max_reorder_bytes,
            mu: Mutex::new(ReorderInner {
                pending: BTreeMap::new(),
                next_to_claim: 0,
                next_expected: 0,
                buffered_bytes: 0,
                draining: false,
                aborted: false,
            }),
            cv: Condvar::new(),
        }
    }

    fn claim_next(&self) -> Option<usize> {
        let mut g = self.mu.lock().unwrap();
        loop {
            if g.aborted || g.next_to_claim >= self.n_tasks {
                return None;
            }
            if g.buffered_bytes < self.max_reorder_bytes || g.next_expected == g.next_to_claim {
                let idx = g.next_to_claim;
                g.next_to_claim += 1;
                return Some(idx);
            }
            let t0 = profiler::is_enabled().then(Instant::now);
            g = self.cv.wait(g).unwrap();
            if let Some(t) = t0 {
                profiler::add_emit_queue_wait_ns(
                    (t.elapsed().as_nanos() as u64) / (self.worker_count as u64),
                );
            }
        }
    }

    fn abort(&self) {
        let mut g = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        g.aborted = true;
        self.cv.notify_all();
    }

    fn submit_and_drain<D>(
        &self,
        idx: usize,
        task: T,
        task_bytes: usize,
        drain_mu: &Mutex<D>,
        mut size_of: impl FnMut(&T) -> usize,
        mut consume: impl FnMut(&mut D, T) -> Result<()>,
    ) -> Result<()> {
        let mut g = self.mu.lock().unwrap();
        if g.aborted {
            return Ok(());
        }
        g.buffered_bytes += task_bytes;
        g.pending.insert(idx, task);
        if g.draining || !g.pending.contains_key(&g.next_expected) {
            return Ok(());
        }
        g.draining = true;
        drop(g);

        let mut panic_guard = AbortGuard {
            coord: self,
            armed: true,
        };
        let mut drain_state = drain_mu.lock().unwrap();
        loop {
            let mut ready: Vec<T> = Vec::new();
            let mut freed_bytes = 0usize;
            {
                let mut g = self.mu.lock().unwrap();
                if g.aborted {
                    g.draining = false;
                    self.cv.notify_all();
                    break;
                }
                loop {
                    let next_exp = g.next_expected;
                    let Some(t) = g.pending.remove(&next_exp) else {
                        break;
                    };
                    freed_bytes += size_of(&t);
                    g.next_expected += 1;
                    ready.push(t);
                }
                if ready.is_empty() {
                    g.draining = false;
                    if g.buffered_bytes < self.max_reorder_bytes {
                        self.cv.notify_all();
                    }
                    break;
                }
                g.buffered_bytes = g.buffered_bytes.saturating_sub(freed_bytes);
                self.cv.notify_all();
            }

            for t in ready {
                if let Err(e) = consume(&mut drain_state, t) {
                    let mut g = self.mu.lock().unwrap();
                    g.aborted = true;
                    g.draining = false;
                    self.cv.notify_all();
                    panic_guard.armed = false;
                    return Err(e);
                }
            }
        }
        panic_guard.armed = false;
        Ok(())
    }
}

struct ClusterTaskGuard<'a, S: StateProbsAccess + ?Sized> {
    sp: &'a S,
    targ_cluster: usize,
}

impl<S: StateProbsAccess + ?Sized> Drop for ClusterTaskGuard<'_, S> {
    #[inline]
    fn drop(&mut self) {
        self.sp.complete_cluster_task(self.targ_cluster);
    }
}

#[allow(clippy::too_many_arguments)]
fn stream_imputed_window_fused<S: StateProbsAccess + ?Sized>(
    imp_data: &ImpData<'_>,
    state_probs: &S,
    chrom_ids: &ChromIds,
    win_ref_start: usize,
    win_ref_end: usize,
    options: EmitOptions,
    encoder: FusedEncoder,
    writer: &mut dyn ImputedWriter,
) -> Result<EmitStats> {
    let t_wall0 = profiler::is_enabled().then(Instant::now);
    let _wall = profiler::guard_emit_write_wall();

    let tasks = plan_fused_tasks(imp_data, win_ref_start, win_ref_end, options);
    let mut task_counts = vec![0usize; imp_data.n_clusters()];
    for t in &tasks {
        task_counts[t.targ_cluster] += 1;
    }
    state_probs.prepare_task_refcounts(&task_counts);
    let n_tasks = tasks.len();
    if n_tasks == 0 {
        return Ok(EmitStats::default());
    }

    let n_threads = imp_data.config().nthreads.max(1);
    let worker_count = n_threads.min(n_tasks);
    let max_reorder_bytes =
        (n_threads.saturating_mul(64 * 1024 * 1024)).clamp(1024 * 1024 * 1024, 4 * 1024 * 1024 * 1024);

    let coord = ReorderCoordinator::<CompletedFusedTask>::new(n_tasks, worker_count, max_reorder_bytes);
    let writer_mu = Mutex::new((writer, EmitStats::default()));
    let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    let emit_cpu_ns_acc = AtomicU64::new(0);
    let vcf_cpu_ns_acc = AtomicU64::new(0);

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for w in 0..worker_count {
            let h = std::thread::Builder::new()
                .name(format!("beaglers-fused-{w}"))
                .spawn_scoped(scope, || {
                    let mut worker_guard = AbortGuard {
                        coord: &coord,
                        armed: true,
                    };
                    let mut scratch = EmitterScratch::default();
                    let mut enc_bufs = encoder.new_worker_bufs();
                    let mut local_emit_ns = 0u64;
                    let mut local_vcf_ns = 0u64;

                    while let Some(idx) = coord.claim_next() {
                        let _task_guard = ClusterTaskGuard {
                            sp: state_probs,
                            targ_cluster: tasks[idx].targ_cluster,
                        };
                        match emit_and_encode_task(
                            imp_data,
                            state_probs,
                            chrom_ids,
                            tasks[idx],
                            options,
                            &encoder,
                            &mut scratch,
                            &mut enc_bufs,
                        ) {
                            Ok((completed, e_ns, v_ns)) => {
                                local_emit_ns += e_ns;
                                local_vcf_ns += v_ns;
                                let bytes = completed.chunk.total_bytes();
                                if let Err(err) = coord.submit_and_drain(
                                    idx,
                                    completed,
                                    bytes,
                                    &writer_mu,
                                    |t| t.chunk.total_bytes(),
                                    |(w, st), t| {
                                        st.merge(&t.stats);
                                        w.write_preencoded_chunk(t.chunk)
                                    },
                                ) {
                                    let mut eg =
                                        first_err.lock().unwrap_or_else(|e| e.into_inner());
                                    if eg.is_none() {
                                        *eg = Some(err);
                                    }
                                    coord.abort();
                                    break;
                                }
                            }
                            Err(err) => {
                                let mut eg = first_err.lock().unwrap_or_else(|e| e.into_inner());
                                if eg.is_none() {
                                    *eg = Some(err);
                                }
                                coord.abort();
                                break;
                            }
                        }
                    }

                    worker_guard.armed = false;
                    emit_cpu_ns_acc.fetch_add(local_emit_ns, Ordering::Relaxed);
                    vcf_cpu_ns_acc.fetch_add(local_vcf_ns, Ordering::Relaxed);
                });
            match h {
                Ok(handle) => handles.push(handle),
                Err(e) => {
                    let mut eg = first_err.lock().unwrap_or_else(|pe| pe.into_inner());
                    if eg.is_none() {
                        *eg = Some(anyhow::anyhow!("failed to spawn fused worker thread {w}: {e}"));
                    }
                    coord.abort();
                    break;
                }
            }
        }
        for handle in handles {
            if handle.join().is_err() {
                let mut eg = first_err.lock().unwrap_or_else(|e| e.into_inner());
                if eg.is_none() {
                    *eg = Some(anyhow::anyhow!("fused worker thread panicked"));
                }
                coord.abort();
            }
        }
    });

    if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }

    if let Some(t0) = t_wall0 {
        let wall_ns = t0.elapsed().as_nanos() as u64;
        let active_clusters_emitted = task_counts.iter().filter(|&&c| c > 0).count();
        profiler::add_emit_tasks(n_tasks, active_clusters_emitted);
        profiler::record_fused_window_timings(
            wall_ns,
            emit_cpu_ns_acc.load(Ordering::Relaxed),
            vcf_cpu_ns_acc.load(Ordering::Relaxed),
        );
    }

    let (_, stats) = writer_mu.into_inner().unwrap();
    Ok(stats)
}

/// Computes clusters in bounded parallel batches (`O(threads)` output RAM) and streams ordered
/// sites to `writer` — using zero-barrier fused `emit -> format -> BGZF` streaming for VCF/BCF outputs
/// or bounded pipelined batch streaming for binary formats.
pub fn stream_imputed_window<S: StateProbsAccess + ?Sized>(
    imp_data: &ImpData<'_>,
    state_probs: &S,
    chrom_ids: &ChromIds,
    win_ref_start: usize,
    win_ref_end: usize,
    options: EmitOptions,
    writer: &mut dyn ImputedWriter,
) -> Result<EmitStats> {
    if let Some(encoder) = writer.fused_encoder() {
        return stream_imputed_window_fused(
            imp_data,
            state_probs,
            chrom_ids,
            win_ref_start,
            win_ref_end,
            options,
            encoder,
            writer,
        );
    }

    let _wall = profiler::guard_emit_write_wall();
    let n_clusters = imp_data.n_clusters();
    let task_counts = vec![1usize; n_clusters];
    state_probs.prepare_task_refcounts(&task_counts);
    let batch_size = compute_emit_batch_size(
        imp_data.config().nthreads,
        n_clusters,
        imp_data.targ_gt().n_samples(),
        win_ref_end.saturating_sub(win_ref_start),
        options,
    );
    let mut total_stats = EmitStats::default();

    if n_clusters <= batch_size {
        let _pipe_wr = profiler::guard_pipelined_write_scope();
        let clusters: Vec<ImputedCluster> = {
            let _prof = profiler::guard_imp_emit();
            (0..n_clusters)
                .into_par_iter()
                .map_init(EmitterScratch::default, |scratch, c| {
                    let _task_guard = ClusterTaskGuard {
                        sp: state_probs,
                        targ_cluster: c,
                    };
                    emit_cluster(
                        imp_data,
                        state_probs,
                        chrom_ids,
                        win_ref_start,
                        win_ref_end,
                        c,
                        options,
                        scratch,
                    )
                })
                .collect()
        };
        profiler::add_emit_batch(n_clusters);
        let total_batch_sites: usize = clusters.iter().map(|c| c.sites.len()).sum();
        let mut batch_sites = Vec::with_capacity(total_batch_sites);
        for mut cluster in clusters {
            total_stats.merge(&cluster.stats);
            batch_sites.append(&mut cluster.sites);
        }
        if !batch_sites.is_empty() {
            writer.write_sites_batch(&batch_sites)?;
        }
        return Ok(total_stats);
    }

    let (tx, rx) = bounded::<Vec<ImputedSiteSummary>>(1);
    std::thread::scope(|scope| -> Result<()> {
        let writer_handle = std::thread::Builder::new()
            .name("beaglers-pipe-wr".into())
            .spawn_scoped(scope, || -> Result<()> {
                let _pipe_wr = profiler::guard_pipelined_write_scope();
                loop {
                    let batch = {
                        let _wait = profiler::guard_writer_idle_wait();
                        rx.recv()
                    };
                    let Ok(batch_sites) = batch else {
                        break;
                    };
                    writer.write_sites_batch(&batch_sites)?;
                    drop(batch_sites);
                }
                Ok(())
            })?;

        let mut send_failed = false;
        for batch_start in (0..n_clusters).step_by(batch_size) {
            let batch_end = (batch_start + batch_size).min(n_clusters);
            let clusters: Vec<ImputedCluster> = {
                let _prof = profiler::guard_imp_emit();
                (batch_start..batch_end)
                    .into_par_iter()
                    .map_init(EmitterScratch::default, |scratch, c| {
                        let _task_guard = ClusterTaskGuard {
                            sp: state_probs,
                            targ_cluster: c,
                        };
                        emit_cluster(
                            imp_data,
                            state_probs,
                            chrom_ids,
                            win_ref_start,
                            win_ref_end,
                            c,
                            options,
                            scratch,
                        )
                    })
                    .collect()
            };
            profiler::add_emit_batch(batch_end - batch_start);

            let total_batch_sites: usize = clusters.iter().map(|c| c.sites.len()).sum();
            let mut batch_sites = Vec::with_capacity(total_batch_sites);
            for mut cluster in clusters {
                total_stats.merge(&cluster.stats);
                batch_sites.append(&mut cluster.sites);
            }
            if !batch_sites.is_empty() {
                let _wait = profiler::guard_emit_queue_wait();
                if tx.send(batch_sites).is_err() {
                    send_failed = true;
                    break;
                }
            }
        }

        drop(tx);
        match writer_handle.join() {
            Ok(Ok(())) => {
                if send_failed {
                    anyhow::bail!("emitter writer thread closed channel unexpectedly");
                }
                Ok(())
            }
            Ok(Err(e)) => Err(e),
            Err(_) => anyhow::bail!("emitter writer thread panicked"),
        }
    })?;

    Ok(total_stats)
}

/// Streams L1-tiled chunked shard bytes and site sufficient statistics in strict task order,
/// encoding each subcluster's shard output inside the parallel worker threads.
#[allow(clippy::too_many_arguments)]
pub fn stream_imputed_window_shard<WBuf, InitF, RawEncF, SummaryEncF, DrainF, S>(
    imp_data: &ImpData<'_>,
    state_probs: &S,
    chrom_ids: &ChromIds,
    win_ref_start: usize,
    win_ref_end: usize,
    options: EmitOptions,
    hardcall_thresh: f32,
    init_bufs: InitF,
    raw_enc: RawEncF,
    summary_enc: SummaryEncF,
    on_task: DrainF,
) -> Result<()>
where
    S: StateProbsAccess + ?Sized + Sync,
    WBuf: Send,
    InitF: Fn() -> WBuf + Sync,
    RawEncF: Fn(&ShardSiteRaw<'_>, &mut WBuf, &mut Vec<u8>) -> Result<()> + Sync,
    SummaryEncF: Fn(&ImputedSiteSummary, &mut WBuf, &mut Vec<u8>) -> Result<()> + Sync,
    DrainF: FnMut(ShardTaskOutput) -> Result<()> + Send,
{
    let raw_opts = EmitOptions {
        min_dr2: 0.0,
        min_maf: 0.0,
        ..options
    };
    let tasks = plan_fused_tasks(imp_data, win_ref_start, win_ref_end, raw_opts);
    let mut task_counts = vec![0usize; imp_data.n_clusters()];
    for t in &tasks {
        task_counts[t.targ_cluster] += 1;
    }
    state_probs.prepare_task_refcounts(&task_counts);
    let n_tasks = tasks.len();
    if n_tasks == 0 {
        return Ok(());
    }

    let prof = profiler::is_enabled();
    let _emit_prof = profiler::guard_imp_emit();
    if prof {
        let active_clusters_emitted = task_counts.iter().filter(|&&c| c > 0).count();
        profiler::add_emit_tasks(n_tasks, active_clusters_emitted);
    }

    let n_threads = imp_data.config().nthreads.max(1);
    let worker_count = n_threads.min(n_tasks);
    let max_reorder_bytes =
        (n_threads.saturating_mul(32 * 1024 * 1024)).clamp(256 * 1024 * 1024, 1024 * 1024 * 1024);

    let coord = ReorderCoordinator::<ShardTaskOutput>::new(n_tasks, worker_count, max_reorder_bytes);
    let drain_mu = Mutex::new(on_task);
    let first_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);

    let fast_tiled = !raw_opts.exact
        && imp_data.targ_samples().is_all_diploid()
        && !raw_opts.include_ap
        && !raw_opts.include_gp
        && hardcall_thresh <= 0.0;
    let n_samples = imp_data.n_targ_samples();
    let hap_stride = 2 * n_samples;

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for w in 0..worker_count {
            let h = std::thread::Builder::new()
                .name(format!("beaglers-shard-emit-{w}"))
                .spawn_scoped(scope, || {
                    let mut worker_guard = AbortGuard {
                        coord: &coord,
                        armed: true,
                    };
                    let mut scratch = EmitterScratch::default();
                    let mut enc_bufs = init_bufs();

                    while let Some(idx) = coord.claim_next() {
                        let task = tasks[idx];
                        let _task_guard = ClusterTaskGuard {
                            sp: state_probs,
                            targ_cluster: task.targ_cluster,
                        };
                        let ref_start = task.sub_start;
                        let clust_end = task.sub_clust_end;
                        let ref_end = task.sub_end;
                        let targ_cluster = task.targ_cluster;
                        let cluster_sp = &state_probs.acquire_cluster(targ_cluster);

                        let res: Result<ShardTaskOutput> = if fast_tiled {
                            let (n_kept, _stats, _qc_kept, _empty) = run_tiled_subcluster_slabs(
                                imp_data,
                                cluster_sp,
                                targ_cluster,
                                ref_start,
                                clust_end,
                                ref_end,
                                raw_opts,
                                &mut scratch,
                                prof,
                            );
                            let mut out = ShardTaskOutput {
                                shard_bytes: Vec::with_capacity((n_kept * n_samples.max(1)) / 4 + 256),
                                ref_markers: Vec::with_capacity(n_kept),
                                imputed_flags: Vec::with_capacity(n_kept),
                                has_dosage_flags: Vec::with_capacity(n_kept),
                                has_ap: false,
                                has_gp: false,
                                al_spans: Vec::with_capacity(n_kept),
                                sum_al_probs: Vec::with_capacity(n_kept * 2),
                                sum_al_probs2: Vec::with_capacity(n_kept * 2),
                            };
                            let mut enc_res = Ok(());
                            for slot in 0..n_kept {
                                let m = ref_start + slot;
                                let off = scratch.al_offsets[slot];
                                let na = scratch.n_alleles[slot];
                                let n_alt = na.saturating_sub(1);
                                let hap_slice =
                                    &scratch.slab_hap[slot * hap_stride..(slot + 1) * hap_stride];
                                let ds_slice = if raw_opts.include_ds && n_alt > 0 {
                                    let d0 = scratch.slab_ds_offsets[slot];
                                    Some(&scratch.slab_ds[d0..d0 + n_samples * n_alt])
                                } else {
                                    None
                                };
                                let imputed = scratch.targ_m[slot] < 0;
                                if let Err(e) = raw_enc(
                                    &ShardSiteRaw {
                                        ref_marker: m,
                                        n_alleles: na,
                                        imputed,
                                        hap_alleles: hap_slice,
                                        dosages: ds_slice,
                                    },
                                    &mut enc_bufs,
                                    &mut out.shard_bytes,
                                ) {
                                    enc_res = Err(e);
                                    break;
                                }
                                out.ref_markers.push(m as u32);
                                out.imputed_flags.push(u8::from(imputed));
                                out.has_dosage_flags.push(u8::from(ds_slice.is_some()));
                                let span_off = out.sum_al_probs.len() as u32;
                                out.al_spans.push((span_off, na as u16));
                                out.sum_al_probs
                                    .extend_from_slice(&scratch.sum_al_probs_f64[off..off + na]);
                                out.sum_al_probs2
                                    .extend_from_slice(&scratch.sum_al_probs2_f64[off..off + na]);
                            }
                            enc_res.map(|()| out)
                        } else {
                            let cluster = emit_subcluster(
                                imp_data,
                                cluster_sp,
                                chrom_ids,
                                targ_cluster,
                                ref_start,
                                clust_end,
                                ref_end,
                                raw_opts,
                                &mut scratch,
                            );
                            let n_m = cluster.sites.len();
                            let mut out = ShardTaskOutput {
                                shard_bytes: Vec::with_capacity((n_m * n_samples.max(1)) / 4 + 256),
                                ref_markers: Vec::with_capacity(n_m),
                                imputed_flags: Vec::with_capacity(n_m),
                                has_dosage_flags: Vec::with_capacity(n_m),
                                has_ap: raw_opts.include_ap,
                                has_gp: raw_opts.include_gp || raw_opts.include_ap,
                                al_spans: Vec::with_capacity(n_m),
                                sum_al_probs: Vec::with_capacity(n_m * 2),
                                sum_al_probs2: Vec::with_capacity(n_m * 2),
                            };
                            let mut enc_res = Ok(());
                            for (mm, site) in cluster.sites.iter().enumerate() {
                                if let Err(e) = summary_enc(site, &mut enc_bufs, &mut out.shard_bytes) {
                                    enc_res = Err(e);
                                    break;
                                }
                                out.ref_markers.push((ref_start + mm) as u32);
                                out.imputed_flags.push(u8::from(site.imputed));
                                let has_ds = site.dosages.is_some()
                                    || site.hap_allele_probs.is_some()
                                    || (site.genotype_probs.is_some() && site.alt_alleles.len() == 1);
                                out.has_dosage_flags.push(u8::from(has_ds));
                                let off = scratch.al_offsets[mm];
                                let na = scratch.n_alleles[mm];
                                let span_off = out.sum_al_probs.len() as u32;
                                out.al_spans.push((span_off, na as u16));
                                if raw_opts.exact {
                                    out.sum_al_probs.extend(
                                        scratch.sum_al_probs[off..off + na]
                                            .iter()
                                            .map(|&v| v as f64),
                                    );
                                    out.sum_al_probs2.extend(
                                        scratch.sum_al_probs2[off..off + na]
                                            .iter()
                                            .map(|&v| v as f64),
                                    );
                                } else {
                                    out.sum_al_probs
                                        .extend_from_slice(&scratch.sum_al_probs_f64[off..off + na]);
                                    out.sum_al_probs2.extend_from_slice(
                                        &scratch.sum_al_probs2_f64[off..off + na],
                                    );
                                }
                            }
                            enc_res.map(|()| out)
                        };

                        match res {
                            Ok(completed) => {
                                let bytes = completed.approx_bytes();
                                if let Err(err) = coord.submit_and_drain(
                                    idx,
                                    completed,
                                    bytes,
                                    &drain_mu,
                                    ShardTaskOutput::approx_bytes,
                                    |f, t| f(t),
                                ) {
                                    let mut eg =
                                        first_err.lock().unwrap_or_else(|e| e.into_inner());
                                    if eg.is_none() {
                                        *eg = Some(err);
                                    }
                                    coord.abort();
                                    break;
                                }
                            }
                            Err(err) => {
                                let mut eg = first_err.lock().unwrap_or_else(|e| e.into_inner());
                                if eg.is_none() {
                                    *eg = Some(err);
                                }
                                coord.abort();
                                break;
                            }
                        }
                    }

                    worker_guard.armed = false;
                });
            match h {
                Ok(handle) => handles.push(handle),
                Err(e) => {
                    let mut eg = first_err.lock().unwrap_or_else(|pe| pe.into_inner());
                    if eg.is_none() {
                        *eg = Some(anyhow::anyhow!("failed to spawn shard worker thread {w}: {e}"));
                    }
                    coord.abort();
                    break;
                }
            }
        }
        for handle in handles {
            if handle.join().is_err() {
                let mut eg = first_err.lock().unwrap_or_else(|e| e.into_inner());
                if eg.is_none() {
                    *eg = Some(anyhow::anyhow!("shard worker thread panicked"));
                }
                coord.abort();
            }
        }
    });

    if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }
    Ok(())
}

/// Computes all sites in `targ_cluster` within `[win_ref_start, win_ref_end)` without
/// inline QC filtering, returning per-site payloads and additive allele-probability sums
/// (`sum_al_probs`, `sum_al_probs2`) for chunked `--sample-chunk` aggregation.
#[allow(clippy::too_many_arguments)]
pub fn emit_cluster_raw<S: StateProbsAccess + ?Sized>(
    imp_data: &ImpData<'_>,
    state_probs: &S,
    chrom_ids: &ChromIds,
    win_ref_start: usize,
    win_ref_end: usize,
    targ_cluster: usize,
    options: EmitOptions,
    scratch: &mut EmitterScratch,
) -> ClusterRawEmit {
    let raw_opts = EmitOptions {
        min_dr2: 0.0,
        min_maf: 0.0,
        ..options
    };
    let cluster = emit_cluster(
        imp_data,
        state_probs,
        chrom_ids,
        win_ref_start,
        win_ref_end,
        targ_cluster,
        raw_opts,
        scratch,
    );
    let n_m = cluster.sites.len();
    let mut al_spans = Vec::with_capacity(n_m);
    for mm in 0..n_m {
        al_spans.push((scratch.al_offsets[mm], scratch.n_alleles[mm]));
    }
    let (sum_al_probs, sum_al_probs2) = if raw_opts.exact {
        (
            scratch.sum_al_probs.iter().map(|&v| v as f64).collect(),
            scratch.sum_al_probs2.iter().map(|&v| v as f64).collect(),
        )
    } else {
        (
            scratch.sum_al_probs_f64.clone(),
            scratch.sum_al_probs2_f64.clone(),
        )
    };
    ClusterRawEmit {
        cluster_idx: targ_cluster,
        sites: cluster.sites,
        sum_al_probs,
        sum_al_probs2,
        al_spans,
    }
}

/// Streams unfiltered `ClusterRawEmit` batches in cluster order for `--sample-chunk` execution.
pub fn stream_imputed_window_raw<F, S: StateProbsAccess + ?Sized>(
    imp_data: &ImpData<'_>,
    state_probs: &S,
    chrom_ids: &ChromIds,
    win_ref_start: usize,
    win_ref_end: usize,
    options: EmitOptions,
    mut on_cluster: F,
) -> Result<()>
where
    F: FnMut(ClusterRawEmit) -> Result<()>,
{
    let n_clusters = imp_data.n_clusters();
    let task_counts = vec![1usize; n_clusters];
    state_probs.prepare_task_refcounts(&task_counts);
    let batch_size = compute_emit_batch_size(
        imp_data.config().nthreads,
        n_clusters,
        imp_data.targ_gt().n_samples(),
        win_ref_end.saturating_sub(win_ref_start),
        options,
    );
    for batch_start in (0..n_clusters).step_by(batch_size) {
        let batch_end = (batch_start + batch_size).min(n_clusters);
        let clusters: Vec<ClusterRawEmit> = {
            let _prof = profiler::guard_imp_emit();
            (batch_start..batch_end)
                .into_par_iter()
                .map_init(EmitterScratch::default, |scratch, c| {
                    let _task_guard = ClusterTaskGuard {
                        sp: state_probs,
                        targ_cluster: c,
                    };
                    emit_cluster_raw(
                        imp_data,
                        state_probs,
                        chrom_ids,
                        win_ref_start,
                        win_ref_end,
                        c,
                        options,
                        scratch,
                    )
                })
                .collect()
        };
        for cluster in clusters {
            on_cluster(cluster)?;
        }
    }
    Ok(())
}

#[inline]
fn dedup_seq_probs(
    cluster_sp: &ClusterHandle<'_>,
    targ_hap: usize,
    rhh: &RefHapHash,
    seq_indices: &mut Vec<usize>,
    seq_hashes: &mut Vec<u64>,
    seq_probs: &mut Vec<f32>,
    seq_probs_p1: &mut Vec<f32>,
) {
    seq_indices.clear();
    seq_hashes.clear();
    seq_probs.clear();
    seq_probs_p1.clear();

    cluster_sp.for_each_state(targ_hap, |hap, val, val_p1| {
        let index = rhh.hap_to_index(hap).expect("hap must exist in RefHapHash");
        let hash = rhh.hash(index);

        let mut found = None;
        for i in 0..seq_hashes.len() {
            if seq_hashes[i] == hash && rhh.alt_alleles(seq_indices[i]) == rhh.alt_alleles(index) {
                found = Some(i);
                break;
            }
        }
        if let Some(i) = found {
            seq_probs[i] += val;
            seq_probs_p1[i] += val_p1;
        } else {
            seq_indices.push(index);
            seq_hashes.push(hash);
            seq_probs.push(val);
            seq_probs_p1.push(val_p1);
        }
    });
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn set_hap_al_probs_dispatch(
    exact: bool,
    imp_data: &ImpData<'_>,
    cluster_sp: &ClusterHandle<'_>,
    targ_hap: usize,
    ref_start: usize,
    clust_end: usize,
    ref_end: usize,
    rhh: &RefHapHash,
    al_offsets: &[usize],
    n_alleles: &[usize],
    seq_indices: &mut Vec<usize>,
    seq_hashes: &mut Vec<u64>,
    seq_probs: &mut Vec<f32>,
    seq_probs_p1: &mut Vec<f32>,
    seq_gen: &mut Vec<u32>,
    cur_seq_gen: &mut u32,
    alleles_buf: &mut [u16],
    al_probs: &mut [f32],
) {
    if exact {
        set_hap_al_probs(
            imp_data,
            cluster_sp,
            targ_hap,
            ref_start,
            clust_end,
            ref_end,
            rhh,
            al_offsets,
            seq_indices,
            seq_hashes,
            seq_probs,
            seq_probs_p1,
            alleles_buf,
            al_probs,
        );
    } else {
        set_hap_al_probs_fast(
            imp_data,
            cluster_sp,
            targ_hap,
            ref_start,
            clust_end,
            ref_end,
            rhh,
            al_offsets,
            n_alleles,
            seq_indices,
            seq_probs,
            seq_probs_p1,
            seq_gen,
            cur_seq_gen,
            al_probs,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn set_hap_al_probs(
    imp_data: &ImpData<'_>,
    cluster_sp: &ClusterHandle<'_>,
    targ_hap: usize,
    ref_start: usize,
    clust_end: usize,
    ref_end: usize,
    rhh: &RefHapHash,
    al_offsets: &[usize],
    seq_indices: &mut Vec<usize>,
    seq_hashes: &mut Vec<u64>,
    seq_probs: &mut Vec<f32>,
    seq_probs_p1: &mut Vec<f32>,
    alleles_buf: &mut [u16],
    al_probs: &mut [f32],
) {
    dedup_seq_probs(
        cluster_sp,
        targ_hap,
        rhh,
        seq_indices,
        seq_hashes,
        seq_probs,
        seq_probs_p1,
    );

    let n_seq = seq_probs.len();
    let n_m = ref_end - ref_start;
    if n_seq == 1 {
        rhh.set_alleles(seq_indices[0], alleles_buf);
        for mm in 0..n_m {
            let off = al_offsets[mm];
            al_probs[off + (alleles_buf[mm] as usize)] = 1.0_f32;
        }
    } else {
        let clust_rel_end = clust_end - ref_start;
        for j in 0..n_seq {
            rhh.set_alleles(seq_indices[j], alleles_buf);
            let prob = seq_probs[j];
            let prob_p1 = seq_probs_p1[j];
            for mm in 0..clust_rel_end {
                let off = al_offsets[mm];
                al_probs[off + (alleles_buf[mm] as usize)] += prob;
            }
            for mm in clust_rel_end..n_m {
                let wt = imp_data.weight(ref_start + mm);
                let off = al_offsets[mm];
                let idx = off + (alleles_buf[mm] as usize);
                al_probs[idx] = ((al_probs[idx] as f64)
                    + (wt * (prob as f64) + (1.0 - wt) * (prob_p1 as f64))) as f32;
            }
        }
    }
}

#[inline(always)]
fn normalize_marker_from_alt(probs: &mut [f32], total_m: f32) {
    let na = probs.len();
    if na == 2 {
        let p1 = probs[1];
        if p1 == 0.0 && total_m > 0.0 {
            probs[0] = 1.0;
            return;
        }
        let p0 = (total_m - p1).max(0.0);
        let sum = p0 + p1;
        if sum > 0.0 {
            let inv = 1.0_f32 / sum;
            probs[0] = p0 * inv;
            probs[1] = p1 * inv;
        } else {
            probs[0] = 1.0;
            probs[1] = 0.0;
        }
    } else if na == 1 {
        probs[0] = 1.0;
    } else {
        let mut alt_sum = 0.0_f32;
        for &p in &probs[1..] {
            alt_sum += p;
        }
        if alt_sum == 0.0 && total_m > 0.0 {
            probs[0] = 1.0;
            return;
        }
        let p0 = (total_m - alt_sum).max(0.0);
        probs[0] = p0;
        let sum = p0 + alt_sum;
        if sum > 0.0 {
            let inv = 1.0_f32 / sum;
            for v in probs.iter_mut() {
                *v *= inv;
            }
        } else {
            probs[0] = 1.0;
        }
    }
}

#[inline(always)]
fn next_marker_stamp(
    marker_gen: &mut Vec<u32>,
    cur_marker_gen: &mut u32,
    dirty_markers: &mut Vec<usize>,
    n_m: usize,
) -> u32 {
    if marker_gen.len() < n_m {
        marker_gen.resize(n_m, 0);
    }
    *cur_marker_gen = cur_marker_gen.wrapping_add(1);
    if *cur_marker_gen == 0 {
        marker_gen.fill(0);
        *cur_marker_gen = 1;
    }
    dirty_markers.clear();
    *cur_marker_gen
}

#[inline]
fn mark_nonzero_targ_markers(
    targ_gt: &crate::core::HaplotypeMatrix,
    h: usize,
    targ_markers: &[(usize, usize)],
    marker_gen: &mut [u32],
    stamp: u32,
    dirty_markers: &mut Vec<usize>,
) {
    for &(mm, tmu) in targ_markers {
        if (targ_gt.allele(tmu, h) != 0 || targ_gt.allele(tmu, h + 1) != 0)
            && marker_gen[mm] != stamp
        {
            marker_gen[mm] = stamp;
            dirty_markers.push(mm);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn set_hap_al_probs_sparse(
    imp_data: &ImpData<'_>,
    cluster_sp: &ClusterHandle<'_>,
    targ_hap: usize,
    ref_start: usize,
    clust_end: usize,
    ref_end: usize,
    rhh: &RefHapHash,
    al_offsets: &[usize],
    active_seqs: &mut Vec<usize>,
    seq_probs_dense: &mut Vec<f32>,
    seq_probs_p1_dense: &mut Vec<f32>,
    seq_gen: &mut Vec<u32>,
    cur_seq_gen: &mut u32,
    marker_gen: &mut [u32],
    stamp: u32,
    dirty_markers: &mut Vec<usize>,
    al_probs: &mut [f32],
) -> (f32, f32) {
    let n_unique = rhh.n_unique_seqs();
    let _n_m = ref_end - ref_start;
    if n_unique == 0 {
        return (0.0, 0.0);
    }

    if seq_gen.len() < n_unique {
        seq_gen.resize(n_unique, 0);
        seq_probs_dense.resize(n_unique, 0.0);
        seq_probs_p1_dense.resize(n_unique, 0.0);
    }
    *cur_seq_gen = cur_seq_gen.wrapping_add(1);
    if *cur_seq_gen == 0 {
        seq_gen.fill(0);
        *cur_seq_gen = 1;
    }
    let seq_stamp = *cur_seq_gen;
    active_seqs.clear();

    cluster_sp.for_each_state(targ_hap, |hap, val, val_p1| {
        let u = rhh.hap_to_seq(hap).expect("hap must exist in RefHapHash");
        if seq_gen[u] != seq_stamp {
            seq_gen[u] = seq_stamp;
            seq_probs_dense[u] = val;
            seq_probs_p1_dense[u] = val_p1;
            active_seqs.push(u);
        } else {
            seq_probs_dense[u] += val;
            seq_probs_p1_dense[u] += val_p1;
        }
    });

    let n_seq = active_seqs.len();
    if n_seq == 0 {
        return (0.0, 0.0);
    }
    if n_seq == 1 {
        for &(mm_u32, al_u16) in rhh.seq_alt_alleles(active_seqs[0]) {
            let mm = mm_u32 as usize;
            if marker_gen[mm] != stamp {
                marker_gen[mm] = stamp;
                dirty_markers.push(mm);
            }
            let off = al_offsets[mm];
            al_probs[off + (al_u16 as usize)] = 1.0_f32;
        }
        return (1.0, 1.0);
    }

    let clust_rel_end = clust_end - ref_start;
    let mut tot_prob = 0.0_f32;
    let mut tot_prob_p1 = 0.0_f32;
    for &u in active_seqs.iter() {
        let prob = seq_probs_dense[u];
        let prob_p1 = seq_probs_p1_dense[u];
        tot_prob += prob;
        tot_prob_p1 += prob_p1;

        let alts = rhh.seq_alt_alleles(u);
        let split = alts.partition_point(|&(mm, _)| (mm as usize) < clust_rel_end);
        for &(mm_u32, al_u16) in &alts[..split] {
            let mm = mm_u32 as usize;
            if marker_gen[mm] != stamp {
                marker_gen[mm] = stamp;
                dirty_markers.push(mm);
            }
            let off = al_offsets[mm];
            al_probs[off + (al_u16 as usize)] += prob;
        }
        for &(mm_u32, al_u16) in &alts[split..] {
            let mm = mm_u32 as usize;
            if marker_gen[mm] != stamp {
                marker_gen[mm] = stamp;
                dirty_markers.push(mm);
            }
            let wt_f32 = imp_data.weight_f32(ref_start + mm);
            let off = al_offsets[mm];
            al_probs[off + (al_u16 as usize)] += wt_f32.mul_add(prob - prob_p1, prob_p1);
        }
    }

    (tot_prob, tot_prob_p1)
}

#[allow(clippy::too_many_arguments)]
fn set_hap_al_probs_fast(
    imp_data: &ImpData<'_>,
    cluster_sp: &ClusterHandle<'_>,
    targ_hap: usize,
    ref_start: usize,
    clust_end: usize,
    ref_end: usize,
    rhh: &RefHapHash,
    al_offsets: &[usize],
    n_alleles: &[usize],
    active_seqs: &mut Vec<usize>,
    seq_probs_dense: &mut Vec<f32>,
    seq_probs_p1_dense: &mut Vec<f32>,
    seq_gen: &mut Vec<u32>,
    cur_seq_gen: &mut u32,
    al_probs: &mut [f32],
) {
    let n_unique = rhh.n_unique_seqs();
    let n_m = ref_end - ref_start;
    if n_unique == 0 {
        for &off in &al_offsets[..n_m] {
            al_probs[off] = 1.0_f32;
        }
        return;
    }

    if seq_gen.len() < n_unique {
        seq_gen.resize(n_unique, 0);
        seq_probs_dense.resize(n_unique, 0.0);
        seq_probs_p1_dense.resize(n_unique, 0.0);
    }
    *cur_seq_gen = cur_seq_gen.wrapping_add(1);
    if *cur_seq_gen == 0 {
        seq_gen.fill(0);
        *cur_seq_gen = 1;
    }
    let stamp = *cur_seq_gen;
    active_seqs.clear();

    cluster_sp.for_each_state(targ_hap, |hap, val, val_p1| {
        let u = rhh.hap_to_seq(hap).expect("hap must exist in RefHapHash");
        if seq_gen[u] != stamp {
            seq_gen[u] = stamp;
            seq_probs_dense[u] = val;
            seq_probs_p1_dense[u] = val_p1;
            active_seqs.push(u);
        } else {
            seq_probs_dense[u] += val;
            seq_probs_p1_dense[u] += val_p1;
        }
    });

    let n_seq = active_seqs.len();
    if n_seq == 0 {
        for &off in &al_offsets[..n_m] {
            al_probs[off] = 1.0_f32;
        }
        return;
    }
    if n_seq == 1 {
        for &off in &al_offsets[..n_m] {
            al_probs[off] = 1.0_f32;
        }
        for &(mm_u32, al_u16) in rhh.seq_alt_alleles(active_seqs[0]) {
            let off = al_offsets[mm_u32 as usize];
            al_probs[off] = 0.0_f32;
            al_probs[off + (al_u16 as usize)] = 1.0_f32;
        }
        return;
    }

    let clust_rel_end = clust_end - ref_start;
    let mut tot_prob = 0.0_f32;
    let mut tot_prob_p1 = 0.0_f32;
    for &u in active_seqs.iter() {
        let prob = seq_probs_dense[u];
        let prob_p1 = seq_probs_p1_dense[u];
        tot_prob += prob;
        tot_prob_p1 += prob_p1;

        let alts = rhh.seq_alt_alleles(u);
        let split = alts.partition_point(|&(mm, _)| (mm as usize) < clust_rel_end);
        for &(mm_u32, al_u16) in &alts[..split] {
            let off = al_offsets[mm_u32 as usize];
            al_probs[off + (al_u16 as usize)] += prob;
        }
        for &(mm_u32, al_u16) in &alts[split..] {
            let mm = mm_u32 as usize;
            let wt_f32 = imp_data.weight_f32(ref_start + mm);
            let off = al_offsets[mm];
            al_probs[off + (al_u16 as usize)] += wt_f32.mul_add(prob - prob_p1, prob_p1);
        }
    }

    for mm in 0..clust_rel_end {
        let off = al_offsets[mm];
        let na = n_alleles[mm];
        normalize_marker_from_alt(&mut al_probs[off..off + na], tot_prob);
    }
    for mm in clust_rel_end..n_m {
        let off = al_offsets[mm];
        let na = n_alleles[mm];
        let wt_f32 = imp_data.weight_f32(ref_start + mm);
        let total_m = wt_f32.mul_add(tot_prob - tot_prob_p1, tot_prob_p1);
        normalize_marker_from_alt(&mut al_probs[off..off + na], total_m);
    }
}

#[allow(clippy::too_many_arguments)]
fn allocate_site_summaries(
    ref_markers: &crate::core::MarkerTable,
    chrom_ids: &ChromIds,
    ref_start: usize,
    kept_mm: &[usize],
    targ_m: &[i32],
    n_samples: usize,
    n_haps: usize,
    options: EmitOptions,
) -> Vec<ImputedSiteSummary> {
    let mut sites = Vec::with_capacity(kept_mm.len());
    for &mm in kept_mm {
        let m = ref_start + mm;
        let chrom_idx = ref_markers.chrom_idx(m);
        let chrom = chrom_ids.id(chrom_idx).to_owned();
        let pos = ref_markers.pos(m);
        let id = ref_markers.id(m).to_owned();
        let ref_allele = ref_markers.ref_allele(m).to_owned();
        let alt_raw = ref_markers.alt_raw(m);
        let alt_alleles: Vec<String> = if alt_raw == "." {
            Vec::new()
        } else {
            alt_raw.split(',').map(str::to_owned).collect()
        };
        let na = ref_markers.n_alleles(m) as usize;
        let ngt = n_genotypes(na as u16) as usize;

        sites.push(ImputedSiteSummary {
            chrom_idx,
            chrom,
            pos,
            end_pos: ref_markers.end_pos(m),
            id,
            ref_allele,
            alt_alleles,
            af: vec![0.0; na.saturating_sub(1)],
            dr2: 0.0,
            allele_dr2: vec![0.0; na.saturating_sub(1)],
            imputed: targ_m[mm] < 0,
            hap_alleles: vec![0u8; n_haps],
            dosages: if options.include_ds && na >= 2 {
                Some(vec![0.0; n_samples * (na - 1)])
            } else {
                None
            },
            hap_allele_probs: if options.include_ap {
                Some(vec![0.0; n_haps * na])
            } else {
                None
            },
            genotype_probs: if options.include_gp {
                Some(vec![0.0; n_samples * ngt])
            } else {
                None
            },
        });
    }
    sites
}

#[inline]
fn record_diploid_sample(
    site: &mut ImputedSiteSummary,
    s: usize,
    n_alleles: usize,
    a1: &[f32],
    a2: &[f32],
    options: EmitOptions,
) {
    let h = s << 1;
    if a1[0] == 1.0 && a2[0] == 1.0 {
        if let Some(ref mut ap) = site.hap_allele_probs {
            ap[h * n_alleles] = 1.0;
            ap[(h + 1) * n_alleles] = 1.0;
        }
        if let Some(ref mut gp) = site.genotype_probs {
            let ngt = n_genotypes(n_alleles as u16) as usize;
            gp[s * ngt] = 1.0;
        }
        return;
    }

    site.hap_alleles[h] = max_index(a1);
    site.hap_alleles[h + 1] = max_index(a2);
    let n_alt = n_alleles.saturating_sub(1);
    if options.include_ds
        && n_alt >= 1
        && let Some(ref mut ds) = site.dosages
    {
        let base = s * n_alt;
        for a in 1..n_alleles {
            ds[base + (a - 1)] = a1[a] + a2[a];
        }
    }
    if let Some(ref mut ap) = site.hap_allele_probs {
        let base1 = h * n_alleles;
        let base2 = (h + 1) * n_alleles;
        ap[base1..base1 + n_alleles].copy_from_slice(a1);
        ap[base2..base2 + n_alleles].copy_from_slice(a2);
    }
    if let Some(ref mut gp) = site.genotype_probs {
        let ngt = n_genotypes(n_alleles as u16) as usize;
        let base = s * ngt;
        for i2 in 0..n_alleles {
            for i1 in 0..=i2 {
                let mut prob = a1[i1] * a2[i2];
                if i1 != i2 {
                    prob += a1[i2] * a2[i1];
                }
                gp[base + genotype_index(i1, i2)] = prob;
            }
        }
    }
}

#[inline]
fn record_haploid_sample(
    site: &mut ImputedSiteSummary,
    s: usize,
    n_alleles: usize,
    a1: &[f32],
    options: EmitOptions,
) {
    let h = s << 1;
    let call = max_index(a1);
    site.hap_alleles[h] = call;
    site.hap_alleles[h + 1] = call;
    let n_alt = n_alleles.saturating_sub(1);
    if options.include_ds
        && n_alt >= 1
        && let Some(ref mut ds) = site.dosages
    {
        let base = s * n_alt;
        for a in 1..n_alleles {
            ds[base + (a - 1)] = a1[a];
        }
    }
    if let Some(ref mut ap) = site.hap_allele_probs {
        let base1 = h * n_alleles;
        ap[base1..base1 + n_alleles].copy_from_slice(a1);
    }
    if let Some(ref mut gp) = site.genotype_probs {
        let ngt = n_genotypes(n_alleles as u16) as usize;
        let base = s * ngt;
        for a in 0..n_alleles {
            gp[base + genotype_index(a, a)] = a1[a];
        }
    }
}

#[inline]
fn scale_probs(fa: &mut [f32]) {
    let sum: f32 = fa.iter().sum();
    if sum > 0.0 {
        for v in fa.iter_mut() {
            *v /= sum;
        }
    } else if !fa.is_empty() {
        fa[0] = 1.0;
    }
}

#[inline]
fn max_index(fa: &[f32]) -> u8 {
    let mut max_idx = 0usize;
    let mut max_val = fa[0];
    for (j, &v) in fa.iter().enumerate().skip(1) {
        if v > max_val {
            max_val = v;
            max_idx = j;
        }
    }
    max_idx as u8
}

/// Computes Beagle dosage R^2 (`DR2`) for a single ALT allele (`ImputedRecBuilder.java:317-329`).
#[inline]
pub fn beagle_dr2(sum_al_prob: f32, sum_al_prob2: f32, n_input_targ_haps: f32) -> f32 {
    if sum_al_prob <= 0.0 || n_input_targ_haps <= 0.0 {
        return 0.0;
    }
    let mean_term = (sum_al_prob * sum_al_prob) / n_input_targ_haps;
    let num = sum_al_prob2 - mean_term;
    let den = sum_al_prob - mean_term;
    if num <= 0.0 || den <= 0.0 {
        0.0
    } else {
        (num / den).min(1.0)
    }
}

pub fn compute_site_dr2_and_maf(
    sum_al_probs: &[f32],
    sum_al_probs2: &[f32],
    n_input_targ_haps: f32,
) -> (f32, f32) {
    let na = sum_al_probs.len();
    if na <= 1 {
        return (0.0, 0.0);
    }
    let mut max_dr2 = 0.0_f32;
    let mut af_sum = 0.0_f32;
    let mut first = 0.0_f32;
    let mut second = 0.0_f32;
    for a in 1..na {
        let dr2 = beagle_dr2(sum_al_probs[a], sum_al_probs2[a], n_input_targ_haps);
        if dr2 > max_dr2 {
            max_dr2 = dr2;
        }
        let af = (sum_al_probs[a] / n_input_targ_haps).max(0.0);
        af_sum += af;
        if af >= first {
            second = first;
            first = af;
        } else if af > second {
            second = af;
        }
    }
    let p0 = (1.0 - af_sum).max(0.0);
    let maf = if p0 >= first {
        first
    } else if p0 > second {
        p0
    } else {
        second
    };
    (max_dr2, maf)
}

fn finalize_site_qc(
    site: &mut ImputedSiteSummary,
    sum_al_probs: &[f32],
    sum_al_probs2: &[f32],
    n_input_targ_haps: f32,
) {
    let na = sum_al_probs.len();
    if na <= 1 {
        site.dr2 = 0.0;
        return;
    }
    let mut max_dr2 = 0.0_f32;
    for a in 1..na {
        site.af[a - 1] = sum_al_probs[a] / n_input_targ_haps;
        let dr2 = beagle_dr2(sum_al_probs[a], sum_al_probs2[a], n_input_targ_haps);
        site.allele_dr2[a - 1] = dr2;
        if dr2 > max_dr2 {
            max_dr2 = dr2;
        }
    }
    site.dr2 = max_dr2;
}

/// Computes Beagle dosage R^2 (`DR2`) using `f64` accumulators (safe at N=800k+ samples).
#[inline]
pub fn beagle_dr2_f64(sum_al_prob: f64, sum_al_prob2: f64, n_input_targ_haps: f64) -> f32 {
    if sum_al_prob <= 0.0 || n_input_targ_haps <= 0.0 {
        return 0.0;
    }
    let mean_term = (sum_al_prob * sum_al_prob) / n_input_targ_haps;
    let num = sum_al_prob2 - mean_term;
    let den = sum_al_prob - mean_term;
    if num <= 0.0 || den <= 0.0 {
        0.0
    } else {
        (num / den).min(1.0) as f32
    }
}

pub fn compute_site_dr2_and_maf_f64(
    sum_al_probs: &[f64],
    sum_al_probs2: &[f64],
    n_input_targ_haps: f64,
) -> (f32, f32) {
    let na = sum_al_probs.len();
    if na <= 1 {
        return (0.0, 0.0);
    }
    let mut max_dr2 = 0.0_f32;
    let mut af_sum = 0.0_f32;
    let mut first = 0.0_f32;
    let mut second = 0.0_f32;
    for a in 1..na {
        let dr2 = beagle_dr2_f64(sum_al_probs[a], sum_al_probs2[a], n_input_targ_haps);
        if dr2 > max_dr2 {
            max_dr2 = dr2;
        }
        let af = (sum_al_probs[a] / n_input_targ_haps).max(0.0) as f32;
        af_sum += af;
        if af >= first {
            second = first;
            first = af;
        } else if af > second {
            second = af;
        }
    }
    let p0 = (1.0 - af_sum).max(0.0);
    let maf = if p0 >= first {
        first
    } else if p0 > second {
        p0
    } else {
        second
    };
    (max_dr2, maf)
}

fn finalize_site_qc_f64(
    site: &mut ImputedSiteSummary,
    sum_al_probs: &[f64],
    sum_al_probs2: &[f64],
    n_input_targ_haps: f64,
) {
    let na = sum_al_probs.len();
    if na <= 1 {
        site.dr2 = 0.0;
        return;
    }
    let mut max_dr2 = 0.0_f32;
    for a in 1..na {
        site.af[a - 1] = (sum_al_probs[a] / n_input_targ_haps) as f32;
        let dr2 = beagle_dr2_f64(sum_al_probs[a], sum_al_probs2[a], n_input_targ_haps);
        site.allele_dr2[a - 1] = dr2;
        if dr2 > max_dr2 {
            max_dr2 = dr2;
        }
    }
    site.dr2 = max_dr2;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emit_batch_size_bounds_biobank_memory_and_keeps_small_cohort_parallelism() {
        let small = compute_emit_batch_size(
            96,
            1000,
            1000,
            20_000,
            EmitOptions::default(),
        );
        assert_eq!(small, 384);

        // 800k samples, 40 sites/cluster, DS included (~6 B/sample/site -> ~192 MB/cluster)
        let hpc_ds = compute_emit_batch_size(
            96,
            12_000,
            800_000,
            480_000,
            EmitOptions {
                include_ds: true,
                ..EmitOptions::default()
            },
        );
        assert!((8..=32).contains(&hpc_ds), "hpc_ds={hpc_ds}");

        // Hardcall-only (no DS: 2 B/sample/site -> ~64 MB/cluster)
        let hpc_gt = compute_emit_batch_size(
            96,
            12_000,
            800_000,
            480_000,
            EmitOptions {
                include_ds: false,
                ..EmitOptions::default()
            },
        );
        assert!((32..=96).contains(&hpc_gt) && hpc_gt > hpc_ds, "hpc_gt={hpc_gt}");
    }

    #[test]
    fn sparse_emit_cluster_and_pipelined_stream_match_exact() {
        use crate::imp::imp_ls_baum::ImpLS;
        use crate::core::{
            ChromIds, Config, GeneticMap, HaplotypeMatrix, MarkerIndices, MarkerTable, RefPanel,
            RefRecord, SampleTable, Window,
        };
        use std::sync::Arc;

        #[derive(Default)]
        struct CollectWriter {
            sites: Vec<ImputedSiteSummary>,
        }
        impl ImputedWriter for CollectWriter {
            fn write_header(&mut self, _samples: &SampleTable, _chrom_ids: &ChromIds) -> Result<()> {
                Ok(())
            }
            fn write_site(&mut self, site: &ImputedSiteSummary) -> Result<()> {
                self.sites.push(site.clone());
                Ok(())
            }
            fn finish(&mut self) -> Result<()> {
                Ok(())
            }
        }

        let mut chrom_ids = ChromIds::new();
        let c0 = chrom_ids.get_or_insert("1").unwrap();
        let mut ref_mt = MarkerTable::new();
        // 8 markers across multiple typed anchors & imputed gaps, including 1 multiallelic site (m=3)
        // Positions span 0..700k to form multiple clusters when cluster=0.005 (or 0.05 cM).
        let positions = [
            100_000u32, 120_000, 150_000, 180_000, 300_000, 350_000, 500_000, 650_000,
        ];
        for (i, &pos) in positions.iter().enumerate() {
            if i == 3 {
                ref_mt
                    .push(c0, pos, -1, "m3_multi", "A", &["G", "T"], None)
                    .unwrap();
            } else {
                ref_mt
                    .push(c0, pos, -1, &format!("m{i}"), "A", &["G"], None)
                    .unwrap();
            }
        }
        let ref_markers = Arc::new(ref_mt);
        let n_ref_samples = 6usize;
        let ref_ids: Vec<String> = (0..n_ref_samples).map(|i| format!("R{i}")).collect();
        let ref_samples = Arc::new(SampleTable::all_diploid(ref_ids).unwrap());

        // Mix of hom-ref haplotypes, common haplotypes, multiallelic haplotypes, and singletons
        let m0 = vec![0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0];
        let m1 = vec![0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0];
        let m2 = vec![0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0];
        let m3 = vec![0, 0, 1, 0, 0, 2, 1, 2, 0, 0, 0, 0];
        let m4 = vec![0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0];
        let m5 = vec![0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0];
        let m6 = vec![0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0];
        let m7 = vec![0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0];
        let recs = vec![
            RefRecord::dense_from_alleles(2, &m0),
            RefRecord::dense_from_alleles(2, &m1),
            RefRecord::dense_from_alleles(2, &m2),
            RefRecord::dense_from_alleles(3, &m3),
            RefRecord::dense_from_alleles(2, &m4),
            RefRecord::dense_from_alleles(2, &m5),
            RefRecord::dense_from_alleles(2, &m6),
            RefRecord::dense_from_alleles(2, &m7),
        ];
        let ref_panel = RefPanel::new(ref_markers, ref_samples, recs).unwrap();
        // Target markers at indices 0, 1, 4, 6, 7 -> 5 clusters (> batch_size=4) to exercise multi-batch pipeline.
        let targ_markers = Arc::new(ref_panel.markers().restrict(&[0, 1, 4, 6, 7]).unwrap());
        let targ_samples = Arc::new(
            SampleTable::all_diploid(vec![
                "T0".into(),
                "T1".into(),
                "T2".into(),
                "T3".into(),
            ])
            .unwrap(),
        );
        // Sample T0 is all-0 (exercises hom-ref fast skip); T1..T3 exercise heterozygous, hom-alt, and mixed haplotypes.
        let targ_alleles = [
            0u8, 0, 1, 0, 0, 1, 1, 1, // m0
            0, 0, 1, 0, 0, 0, 1, 0, // m1
            0, 0, 0, 1, 1, 0, 1, 1, // m4
            0, 0, 1, 1, 0, 1, 1, 0, // m6
            0, 0, 0, 1, 1, 1, 0, 1, // m7
        ];
        let phased_targ =
            HaplotypeMatrix::from_phased_alleles(targ_markers, targ_samples, &targ_alleles)
                .unwrap();
        let mi = MarkerIndices::new(&[true, true, false, false, true, false, true, true], 0, 8)
            .unwrap();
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

        let cfg_exact = Config {
            exact: true,
            imp_states: 12,
            imp_segment: 0.05,
            nthreads: 1, // forces batch_size = 4, and with 3 clusters we also test both single-batch & multi-batch below
            ..Config::default()
        };
        let cfg_fast = Config {
            exact: false,
            ..cfg_exact.clone()
        };

        let imp_exact = ImpData::new(&cfg_exact, &window, &phased_targ).unwrap();
        let sp_exact = ImpLS::state_probs(&imp_exact);
        let imp_fast = ImpData::new(&cfg_fast, &window, &phased_targ).unwrap();
        let sp_fast = ImpLS::state_probs(&imp_fast);

        for (min_dr2, min_maf) in [(0.0_f32, 0.0_f32), (0.3_f32, 0.05_f32)] {
            let opt_exact = EmitOptions {
                include_ds: true,
                include_ap: false,
                include_gp: false,
                min_dr2,
                min_maf,
                exact: true,
            };
            let opt_fast = EmitOptions {
                exact: false,
                ..opt_exact
            };

            let cl_exact = emit_window_clusters(&imp_exact, &sp_exact, &chrom_ids, 0, 8, opt_exact);
            let cl_fast = emit_window_clusters(&imp_fast, &sp_fast, &chrom_ids, 0, 8, opt_fast);
            assert_eq!(cl_exact.len(), cl_fast.len());
            for (ce, cf) in cl_exact.iter().zip(cl_fast.iter()) {
                assert_eq!(ce.stats, cf.stats);
                assert_eq!(ce.sites.len(), cf.sites.len());
                for (se, sf) in ce.sites.iter().zip(cf.sites.iter()) {
                    assert_eq!(se.pos, sf.pos);
                    assert_eq!(se.hap_alleles, sf.hap_alleles, "hap_alleles mismatch at pos {}", se.pos);
                    assert!((se.dr2 - sf.dr2).abs() < 2e-3, "dr2 mismatch at {}: {} vs {}", se.pos, se.dr2, sf.dr2);
                    for (ae, af) in se.af.iter().zip(sf.af.iter()) {
                        assert!((ae - af).abs() < 2e-3, "af mismatch at {}: {ae} vs {af}", se.pos);
                    }
                    let de = se.dosages.as_ref().unwrap();
                    let df = sf.dosages.as_ref().unwrap();
                    assert_eq!(de.len(), df.len());
                    for (i, (&ve, &vf)) in de.iter().zip(df.iter()).enumerate() {
                        assert!(
                            (ve - vf).abs() < 2e-3,
                            "dosage mismatch at pos {} idx {i}: {ve} vs {vf}",
                            se.pos
                        );
                    }
                }
            }

            // Also verify stream_imputed_window matches emit_window_clusters site-for-site.
            let mut streamed = CollectWriter::default();
            let stats =
                stream_imputed_window(&imp_fast, &sp_fast, &chrom_ids, 0, 8, opt_fast, &mut streamed)
                    .unwrap();
            let flat_fast: Vec<_> = cl_fast.into_iter().flat_map(|c| c.sites).collect();
            assert_eq!(stats.emitted_sites, flat_fast.len());
            assert_eq!(streamed.sites.len(), flat_fast.len());
            for (a, b) in streamed.sites.iter().zip(flat_fast.iter()) {
                assert_eq!(a.pos, b.pos);
                assert_eq!(a.hap_alleles, b.hap_alleles);
                assert_eq!(a.dosages, b.dosages);
            }
        }
    }

    #[test]
    fn fused_vcf_streaming_l2_tiled_and_split_clusters_match_single_site_byte_for_byte() {
        use crate::imp::imp_ls_baum::ImpLS;
        use crate::core::{
            ChromIds, Config, GeneticMap, HaplotypeMatrix, MarkerIndices, MarkerTable, RefPanel,
            RefRecord, SampleTable, Window,
        };
        use crate::io::{VcfImputedWriter, bgzip::open_maybe_gzip};
        use std::io::Read;
        use std::sync::Arc;
        use tempfile::tempdir;

        let dir = tempdir().unwrap();
        let mut chrom_ids = ChromIds::new();
        let c0 = chrom_ids.get_or_insert("1").unwrap();

        // Build 150 markers spanning multiple clusters (> 128 markers in gap cluster -> tests cluster splitting)
        // plus monomorphic, multiallelic, imputed, and target markers across 620 samples (> 2 * FUSED_S_TILE = 512).
        let mut ref_mt = MarkerTable::new();
        let mut is_targ = Vec::with_capacity(150);
        let mut recs = Vec::with_capacity(150);
        let n_ref_samples = 8usize;
        let n_ref_haps = n_ref_samples * 2;
        let ref_ids: Vec<String> = (0..n_ref_samples).map(|i| format!("R{i}")).collect();
        let ref_samples = Arc::new(SampleTable::all_diploid(ref_ids).unwrap());

        for i in 0..150usize {
            let pos = if i == 0 {
                10_000u32
            } else if i < 145 {
                // Keep 144 markers within cluster 0 (10_000..=154_000? Wait: 100 bp apart keeps them in 1 cluster)
                10_000 + (i as u32) * 20
            } else {
                // Cluster 1 and cluster 2 far apart (> 0.05 cM)
                500_000 + ((i - 145) as u32) * 100_000
            };
            if i == 5 {
                // Monomorphic ALT="."
                ref_mt.push(c0, pos, -1, &format!("m{i}"), "A", &[], None).unwrap();
                recs.push(RefRecord::dense_from_alleles(1, &vec![0u8; n_ref_haps]));
            } else if i == 17 {
                // Multiallelic 3-allele marker
                ref_mt.push(c0, pos, -1, &format!("m{i}"), "A", &["G", "T"], None).unwrap();
                let mut v = vec![0u8; n_ref_haps];
                for (h, slot) in v.iter_mut().enumerate() {
                    *slot = ((h + i) % 3) as u8;
                }
                recs.push(RefRecord::dense_from_alleles(3, &v));
            } else {
                ref_mt.push(c0, pos, -1, &format!("m{i}"), "A", &["G"], None).unwrap();
                let mut v = vec![0u8; n_ref_haps];
                for (h, slot) in v.iter_mut().enumerate() {
                    if (h + i) % 5 == 0 {
                        *slot = 1;
                    }
                }
                recs.push(RefRecord::dense_from_alleles(2, &v));
            }
            is_targ.push(matches!(i, 0 | 145 | 148));
        }

        let ref_panel = RefPanel::new(Arc::new(ref_mt), ref_samples, recs).unwrap();
        let targ_idxs: Vec<usize> = is_targ
            .iter()
            .enumerate()
            .filter_map(|(i, &t)| t.then_some(i))
            .collect();
        let targ_markers = Arc::new(ref_panel.markers().restrict(&targ_idxs).unwrap());
        let n_targ_samples = 620usize; // exercises 2 full tiles (256+256) + remainder (108)
        let targ_ids: Vec<String> = (0..n_targ_samples).map(|i| format!("T{i}")).collect();
        let targ_samples = Arc::new(SampleTable::all_diploid(targ_ids).unwrap());
        let mut targ_alleles = vec![0u8; targ_idxs.len() * 2 * n_targ_samples];
        for tm in 0..targ_idxs.len() {
            for s in 0..n_targ_samples {
                if (s + tm) % 7 == 0 {
                    targ_alleles[tm * 2 * n_targ_samples + 2 * s + 1] = 1;
                }
                if (s + tm) % 19 == 0 {
                    targ_alleles[tm * 2 * n_targ_samples + 2 * s] = 1;
                }
            }
        }
        let phased_targ =
            HaplotypeMatrix::from_phased_alleles(targ_markers, targ_samples, &targ_alleles)
                .unwrap();
        let mi = MarkerIndices::new(&is_targ, 0, 150).unwrap();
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

        let cfg = Config {
            exact: false,
            imp_states: 16,
            imp_segment: 0.05,
            cluster: 0.05,
            nthreads: 4,
            ..Config::default()
        };
        let imp_data = ImpData::new(&cfg, &window, &phased_targ).unwrap();
        let state_probs = ImpLS::state_probs(&imp_data);

        for (min_dr2, min_maf, ext) in [
            (0.0_f32, 0.0_f32, "vcf.gz"),
            (0.2_f32, 0.05_f32, "vcf.gz"),
            (0.0_f32, 0.0_f32, "vcf"),
        ] {
            let opt = EmitOptions {
                include_ds: true,
                include_ap: false,
                include_gp: false,
                min_dr2,
                min_maf,
                exact: false,
            };

            let ref_path = dir.path().join(format!("ref_{min_dr2}_{min_maf}.{ext}"));
            let mut ref_writer =
                VcfImputedWriter::with_options(&ref_path, true, false, false, min_dr2, min_maf, 2);
            ref_writer
                .write_header(imp_data.targ_samples(), &chrom_ids)
                .unwrap();
            let clusters =
                emit_window_clusters(&imp_data, &state_probs, &chrom_ids, 0, 150, opt);
            let mut ref_stats = EmitStats::default();
            for c in &clusters {
                ref_stats.merge(&c.stats);
                for site in &c.sites {
                    ref_writer.write_site(site).unwrap();
                }
            }
            ref_writer.finish().unwrap();

            let fused_path = dir.path().join(format!("fused_{min_dr2}_{min_maf}.{ext}"));
            let mut fused_writer =
                VcfImputedWriter::with_options(&fused_path, true, false, false, min_dr2, min_maf, 4);
            fused_writer
                .write_header(imp_data.targ_samples(), &chrom_ids)
                .unwrap();
            let fused_stats = stream_imputed_window(
                &imp_data,
                &state_probs,
                &chrom_ids,
                0,
                150,
                opt,
                &mut fused_writer,
            )
            .unwrap();
            fused_writer.finish().unwrap();

            assert_eq!(fused_stats, ref_stats);
            assert_eq!(fused_writer.written_sites(), ref_writer.written_sites());
            assert_eq!(fused_writer.skipped_qc(), ref_writer.skipped_qc());

            let mut ref_txt = String::new();
            open_maybe_gzip(&ref_path)
                .unwrap()
                .read_to_string(&mut ref_txt)
                .unwrap();
            let mut fused_txt = String::new();
            open_maybe_gzip(&fused_path)
                .unwrap()
                .read_to_string(&mut fused_txt)
                .unwrap();
            assert_eq!(
                fused_txt, ref_txt,
                "byte-level mismatch for ext={ext}, min_dr2={min_dr2}, min_maf={min_maf}"
            );
        }
    }

    #[test]
    fn window_state_probs_cluster_major_matches_csr_byte_for_byte_and_releases_all_buckets() {
        use crate::core::{
            ChromIds, Config, GeneticMap, HaplotypeMatrix, MarkerIndices, MarkerTable, RefPanel,
            RefRecord, SampleTable, Window,
        };
        use crate::imp::imp_ls_baum::ImpLS;
        use crate::io::{BcfImputedWriter, VcfImputedWriter, bgzip::open_maybe_gzip};
        use std::io::Read;
        use std::sync::Arc;
        use tempfile::tempdir;

        let dir = tempdir().unwrap();
        let mut chrom_ids = ChromIds::new();
        let c0 = chrom_ids.get_or_insert("1").unwrap();

        // Build > 64 clusters (78 clusters) so WindowStateProbs creates 2 ClusterBuckets,
        // with cluster 5 holding 140 markers so fused mode splits it across 2 tasks (testing cached_cluster_haps),
        // and non-zero prev_splice/next_splice so active_clusters is a strict sub-range of 0..n_clusters.
        let mut ref_mt = MarkerTable::new();
        let mut is_targ = Vec::new();
        let mut recs = Vec::new();
        let n_ref_samples = 8usize;
        let n_ref_haps = n_ref_samples * 2;
        let ref_ids: Vec<String> = (0..n_ref_samples).map(|i| format!("R{i}")).collect();
        let ref_samples = Arc::new(SampleTable::all_diploid(ref_ids).unwrap());

        let mut pos_cursor = 10_000u32;
        for cl_idx in 0..78usize {
            let count_in_cl = if cl_idx == 5 { 140 } else { 1 };
            for k in 0..count_in_cl {
                let is_t = k == 0;
                let idx_global = recs.len();
                if cl_idx == 5 && k == 17 {
                    ref_mt
                        .push(c0, pos_cursor, -1, &format!("m_{idx_global}"), "A", &["G", "T"], None)
                        .unwrap();
                    let mut v = vec![0u8; n_ref_haps];
                    for (h, slot) in v.iter_mut().enumerate() {
                        *slot = ((h + idx_global) % 3) as u8;
                    }
                    recs.push(RefRecord::dense_from_alleles(3, &v));
                } else {
                    ref_mt
                        .push(c0, pos_cursor, -1, &format!("m_{idx_global}"), "A", &["G"], None)
                        .unwrap();
                    let mut v = vec![0u8; n_ref_haps];
                    for (h, slot) in v.iter_mut().enumerate() {
                        if (h + idx_global) % 5 == 0 {
                            *slot = 1;
                        }
                    }
                    recs.push(RefRecord::dense_from_alleles(2, &v));
                }
                is_targ.push(is_t);
                pos_cursor += 20;
            }
            pos_cursor += 100_000;
        }

        let n_ref_markers = recs.len();
        let ref_panel = RefPanel::new(Arc::new(ref_mt), ref_samples, recs).unwrap();
        let targ_idxs: Vec<usize> = is_targ
            .iter()
            .enumerate()
            .filter_map(|(i, &t)| t.then_some(i))
            .collect();
        let targ_markers = Arc::new(ref_panel.markers().restrict(&targ_idxs).unwrap());
        let n_targ_samples = 300usize; // > FUSED_S_TILE = 256 -> multiple bricks/tiles
        let targ_ids: Vec<String> = (0..n_targ_samples).map(|i| format!("T{i}")).collect();
        let targ_samples = Arc::new(SampleTable::all_diploid(targ_ids).unwrap());
        let mut targ_alleles = vec![0u8; targ_idxs.len() * 2 * n_targ_samples];
        for tm in 0..targ_idxs.len() {
            for s in 0..n_targ_samples {
                if (s + tm) % 7 == 0 {
                    targ_alleles[tm * 2 * n_targ_samples + 2 * s + 1] = 1;
                }
                if (s + tm) % 19 == 0 {
                    targ_alleles[tm * 2 * n_targ_samples + 2 * s] = 1;
                }
            }
        }
        let phased_targ =
            HaplotypeMatrix::from_phased_alleles(targ_markers, targ_samples, &targ_alleles)
                .unwrap();

        let prev_splice = 2usize;
        let next_splice = n_ref_markers - 3;
        let mi = MarkerIndices::new(&is_targ, prev_splice, next_splice).unwrap();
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

        for exact in [false, true] {
            let cfg = Config {
                exact,
                imp_states: 16,
                imp_segment: 0.05,
                cluster: 0.05,
                nthreads: 4,
                ..Config::default()
            };
            let imp_data = ImpData::new(&cfg, &window, &phased_targ).unwrap();
            let active = active_cluster_range(&imp_data, prev_splice, next_splice);
            assert!(active.start > 0 && active.end < imp_data.n_clusters());
            assert!(active.len() > 64);

            let csr_sp = ImpLS::state_probs(&imp_data);

            for &(min_dr2, min_maf) in &[(0.0_f32, 0.0_f32), (0.2_f32, 0.05_f32)] {
                let opt = EmitOptions {
                    include_ds: true,
                    include_ap: false,
                    include_gp: false,
                    min_dr2,
                    min_maf,
                    exact,
                };

                // 1. VCF byte-for-byte comparison
                let win_sp_vcf = ImpLS::window_state_probs(&imp_data, active.clone());
                assert!(win_sp_vcf.live_buckets() >= 2);
                let csr_vcf = dir.path().join(format!("csr_{exact}_{min_dr2}.vcf.gz"));
                let win_vcf = dir.path().join(format!("win_{exact}_{min_dr2}.vcf.gz"));
                let mut w_csr =
                    VcfImputedWriter::with_options(&csr_vcf, true, false, false, min_dr2, min_maf, 2);
                w_csr
                    .write_header(imp_data.targ_samples(), &chrom_ids)
                    .unwrap();
                let st_csr = stream_imputed_window(
                    &imp_data,
                    &csr_sp,
                    &chrom_ids,
                    prev_splice,
                    next_splice,
                    opt,
                    &mut w_csr,
                )
                .unwrap();
                w_csr.finish().unwrap();

                let mut w_win =
                    VcfImputedWriter::with_options(&win_vcf, true, false, false, min_dr2, min_maf, 2);
                w_win
                    .write_header(imp_data.targ_samples(), &chrom_ids)
                    .unwrap();
                let st_win = stream_imputed_window(
                    &imp_data,
                    &win_sp_vcf,
                    &chrom_ids,
                    prev_splice,
                    next_splice,
                    opt,
                    &mut w_win,
                )
                .unwrap();
                w_win.finish().unwrap();

                assert_eq!(win_sp_vcf.live_buckets(), 0);
                assert_eq!(st_win, st_csr);
                let mut csr_txt = Vec::new();
                open_maybe_gzip(&csr_vcf).unwrap().read_to_end(&mut csr_txt).unwrap();
                let mut win_txt = Vec::new();
                open_maybe_gzip(&win_vcf).unwrap().read_to_end(&mut win_txt).unwrap();
                assert_eq!(win_txt, csr_txt, "VCF mismatch exact={exact}, dr2={min_dr2}");

                // 2. BCF byte-for-byte comparison
                let win_sp_bcf = ImpLS::window_state_probs(&imp_data, active.clone());
                let csr_bcf = dir.path().join(format!("csr_{exact}_{min_dr2}.bcf"));
                let win_bcf = dir.path().join(format!("win_{exact}_{min_dr2}.bcf"));
                let mut b_csr = BcfImputedWriter::with_options(
                    &csr_bcf, true, false, false, min_dr2, min_maf, 2,
                );
                b_csr
                    .write_header(imp_data.targ_samples(), &chrom_ids)
                    .unwrap();
                stream_imputed_window(
                    &imp_data,
                    &csr_sp,
                    &chrom_ids,
                    prev_splice,
                    next_splice,
                    opt,
                    &mut b_csr,
                )
                .unwrap();
                b_csr.finish().unwrap();

                let mut b_win = BcfImputedWriter::with_options(
                    &win_bcf, true, false, false, min_dr2, min_maf, 2,
                );
                b_win
                    .write_header(imp_data.targ_samples(), &chrom_ids)
                    .unwrap();
                stream_imputed_window(
                    &imp_data,
                    &win_sp_bcf,
                    &chrom_ids,
                    prev_splice,
                    next_splice,
                    opt,
                    &mut b_win,
                )
                .unwrap();
                b_win.finish().unwrap();

                assert_eq!(win_sp_bcf.live_buckets(), 0);
                let mut csr_bcf_bytes = Vec::new();
                open_maybe_gzip(&csr_bcf)
                    .unwrap()
                    .read_to_end(&mut csr_bcf_bytes)
                    .unwrap();
                let mut win_bcf_bytes = Vec::new();
                open_maybe_gzip(&win_bcf)
                    .unwrap()
                    .read_to_end(&mut win_bcf_bytes)
                    .unwrap();
                assert_eq!(win_bcf_bytes, csr_bcf_bytes, "BCF mismatch exact={exact}, dr2={min_dr2}");
            }
        }
    }
}
