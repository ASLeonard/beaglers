//! Reference haplotype sequence hashing (`RefHapHash`), per-site posterior statistics
//! (`DS`, `AP`, `GP`, `AF`, `DR2`), inline QC filtering (`--min-dr2`, `--min-maf`), and
//! bounded ordered streaming to `crate::io::ImputedWriter`, matching
//! `beagle5/imp/{RefHapHash,ImputedVcfWriter,ImputedRecBuilder}.java`.

use crate::imp::imp_data::ImpData;
use crate::imp::state_probs::CsrStateProbs;
use anyhow::Result;
use crate::core::{
    ChromIds, Config, JavaRng, OutFormat, RefPanel, RefRecord, genotype_index, n_genotypes,
    profiler,
};
use crate::io::{ImputedSiteSummary, ImputedWriter};
use crossbeam_channel::bounded;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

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
    /// and skipping `DS` allocation for hardcall-only `Bed` / `PgenHardcall` outputs).
    pub fn from_config(cfg: &Config) -> Self {
        Self {
            include_ds: matches!(cfg.out_format, OutFormat::Vcf | OutFormat::Pgen),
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

        let n_words = n_ref_haps.div_ceil(64);
        self.hap_seen_words.clear();
        self.hap_seen_words.resize(n_words, 0);

        for sp in state_probs {
            sp.for_each_hap(targ_cluster, |hap| {
                let h = hap as usize;
                self.hap_seen_words[h >> 6] |= 1u64 << (h & 63);
            });
        }

        self.i2hap.clear();
        for (w_idx, &word_val) in self.hap_seen_words.iter().enumerate() {
            let mut w = word_val;
            let base = (w_idx << 6) as u32;
            while w != 0 {
                let tz = w.trailing_zeros();
                let hap = base + tz;
                let idx = self.i2hap.len() as u32;
                self.i2hap.push(hap);
                self.hap_to_idx[hap as usize] = idx;
                w &= w - 1;
            }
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

/// Computes all sites in `targ_cluster` within `[win_ref_start, win_ref_end)` and applies
/// `--min-dr2` / `--min-maf` QC filtering inline before materializing output `ImputedSiteSummary` buffers.
#[allow(clippy::too_many_arguments)]
pub fn emit_cluster(
    imp_data: &ImpData<'_>,
    state_probs: &[CsrStateProbs],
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

    let n_m = ref_end - ref_start;
    let ref_gt = imp_data.ref_gt();
    let ref_markers = ref_gt.markers();
    let targ_gt = imp_data.targ_gt();
    let marker_to_targ = &imp_data.marker_indices().marker_to_targ;
    let targ_samples = imp_data.targ_samples();
    let n_samples = imp_data.n_targ_samples();
    let n_haps = 2 * n_samples;
    let n_input_targ_haps = imp_data.n_input_targ_haps() as f32;

    scratch
        .rhh
        .rebuild(state_probs, targ_cluster, ref_gt, ref_start, ref_end);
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
    let can_use_sparse_emit = can_use_sparse_qc && !options.include_ap && !options.include_gp;
    let clust_rel_end = clust_end - ref_start;
    let track_sparse = profiler::is_enabled();
    let mut stats = EmitStats {
        total_sites: n_m,
        emitted_sites: 0,
        filtered_dr2: 0,
        filtered_maf: 0,
    };

    if has_qc {
        // Pass 1: accumulate only sum_al_probs and sum_al_probs2 (zero output payload allocations)
        if can_use_sparse_qc {
            scratch.a1_probs[..total_al].fill(0.0);
            scratch.a2_probs[..total_al].fill(0.0);
            let mut visited_cells = 0u64;
            for s in 0..n_samples {
                let h = s << 1;
                let stamp = next_marker_stamp(&mut scratch.marker_gen, &mut scratch.cur_marker_gen, &mut scratch.dirty_markers, n_m);
                let (tot1, tot1_p1) = set_hap_al_probs_sparse(
                    imp_data,
                    &state_probs[h],
                    targ_cluster,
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
                    &state_probs[h + 1],
                    targ_cluster,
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
                    &state_probs[h],
                    targ_cluster,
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
                        &state_probs[h + 1],
                        targ_cluster,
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
                    &state_probs[h],
                    targ_cluster,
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
                    &state_probs[h + 1],
                    targ_cluster,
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
                    &state_probs[h],
                    targ_cluster,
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
                        &state_probs[h + 1],
                        targ_cluster,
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
                    &state_probs[h],
                    targ_cluster,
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
                    &state_probs[h + 1],
                    targ_cluster,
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
                    &state_probs[h],
                    targ_cluster,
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
                        &state_probs[h + 1],
                        targ_cluster,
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
pub fn emit_window_clusters(
    imp_data: &ImpData<'_>,
    state_probs: &[CsrStateProbs],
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
    const TARGET_BATCH_BYTES: usize = 512 * 1024 * 1024;
    let max_batch = (n_threads * 2).max(4);
    let bytes_per_site_sample = 2usize
        + if options.include_ds { 4 } else { 0 }
        + if options.include_ap { 8 } else { 0 }
        + if options.include_gp { 12 } else { 0 };
    let avg_sites = n_sites_win.div_ceil(n_clusters.max(1)).max(1);
    let bytes_per_cluster = avg_sites
        .saturating_mul(n_samples.max(1))
        .saturating_mul(bytes_per_site_sample)
        .max(1);
    let budget_batch = (TARGET_BATCH_BYTES / bytes_per_cluster).max(1);
    max_batch.min(budget_batch).max(1)
}

/// Computes clusters in bounded parallel batches (`O(threads)` output RAM, capped by a
/// 512 MiB sample-site byte budget) and streams ordered `ImputedSiteSummary` records
/// into `writer` via a bounded async emit->write pipeline so emission and output
/// compression/disk I/O overlap across batches.
pub fn stream_imputed_window(
    imp_data: &ImpData<'_>,
    state_probs: &[CsrStateProbs],
    chrom_ids: &ChromIds,
    win_ref_start: usize,
    win_ref_end: usize,
    options: EmitOptions,
    writer: &mut dyn ImputedWriter,
) -> Result<EmitStats> {
    let _wall = profiler::guard_emit_write_wall();
    let n_clusters = imp_data.n_clusters();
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

/// Computes all sites in `targ_cluster` within `[win_ref_start, win_ref_end)` without
/// inline QC filtering, returning per-site payloads and additive allele-probability sums
/// (`sum_al_probs`, `sum_al_probs2`) for chunked `--sample-chunk` aggregation.
#[allow(clippy::too_many_arguments)]
pub fn emit_cluster_raw(
    imp_data: &ImpData<'_>,
    state_probs: &[CsrStateProbs],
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
pub fn stream_imputed_window_raw<F>(
    imp_data: &ImpData<'_>,
    state_probs: &[CsrStateProbs],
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
    sp: &CsrStateProbs,
    targ_cluster: usize,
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

    sp.for_each_state(targ_cluster, |hap, val, val_p1| {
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
    sp: &CsrStateProbs,
    targ_cluster: usize,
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
            sp,
            targ_cluster,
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
            sp,
            targ_cluster,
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
    sp: &CsrStateProbs,
    targ_cluster: usize,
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
        sp,
        targ_cluster,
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
    sp: &CsrStateProbs,
    targ_cluster: usize,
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

    sp.for_each_state(targ_cluster, |hap, val, val_p1| {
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
    sp: &CsrStateProbs,
    targ_cluster: usize,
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

    sp.for_each_state(targ_cluster, |hap, val, val_p1| {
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
        assert_eq!(small, 192);

        // 800k samples, 40 sites/cluster, DS included (~6 B/sample/site -> ~192 MB/cluster): bounded to ~2 clusters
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
        assert!((1..=4).contains(&hpc_ds), "hpc_ds={hpc_ds}");

        // Hardcall-only (no DS: 2 B/sample/site -> ~64 MB/cluster): ~8 clusters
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
        assert!(hpc_gt <= 16 && hpc_gt > hpc_ds, "hpc_gt={hpc_gt}");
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
}
