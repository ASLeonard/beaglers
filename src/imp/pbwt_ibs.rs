//! Reference-only bidirectional PBWT FM-index and exact longest-match neighbor
//! selector for Stage 2 imputation (`--imp-ibs pbwt`).

use crate::imp::imp_data::ImpData;
use crate::imp::imp_states::ImpStates;
use crate::phase::pbwt::PbwtDivUpdater;
use std::cmp::Ordering;

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Rank-index layer storing the PBWT reference ordering BEFORE advancing across a marker.
#[derive(Debug, Clone)]
enum RankLayer {
    Biallelic {
        bits: Box<[u64]>,
        prefix_ones: Box<[u32]>,
        total_zeros: u32,
        n_haps: usize,
    },
    Multi {
        alleles: Box<[u8]>,
        offsets: Box<[u32]>,
        block_counts: Box<[u32]>,
        n_alleles: u16,
    },
}

impl RankLayer {
    fn from_order(a: &[u32], raw_alleles: &[u8], n_alleles: usize) -> Self {
        let n_haps = a.len();
        let n_words = n_haps.div_ceil(64);
        if n_alleles <= 2 {
            let mut bits = vec![0u64; n_words].into_boxed_slice();
            let mut prefix_ones = vec![0u32; n_words].into_boxed_slice();
            let mut ones = 0u32;
            for w in 0..n_words {
                prefix_ones[w] = ones;
                let base = w << 6;
                let end = (base + 64).min(n_haps);
                let mut word = 0u64;
                for (bit, &hap) in a[base..end].iter().enumerate() {
                    if raw_alleles[hap as usize] != 0 {
                        word |= 1u64 << bit;
                    }
                }
                bits[w] = word;
                ones += word.count_ones();
            }
            Self::Biallelic {
                bits,
                prefix_ones,
                total_zeros: (n_haps as u32) - ones,
                n_haps,
            }
        } else {
            let na = n_alleles;
            let mut alleles = Vec::with_capacity(n_haps);
            let mut block_counts = vec![0u32; n_words * na].into_boxed_slice();
            let mut running = vec![0u32; na];
            for w in 0..n_words {
                let dst = &mut block_counts[w * na..(w + 1) * na];
                dst.copy_from_slice(&running);
                let base = w << 6;
                let end = (base + 64).min(n_haps);
                for &hap in &a[base..end] {
                    let al = raw_alleles[hap as usize];
                    alleles.push(al);
                    running[al as usize] += 1;
                }
            }
            let mut offsets = vec![0u32; na].into_boxed_slice();
            let mut acc = 0u32;
            for (dst, &cnt) in offsets.iter_mut().zip(running.iter()) {
                *dst = acc;
                acc += cnt;
            }
            Self::Multi {
                alleles: alleles.into_boxed_slice(),
                offsets,
                block_counts,
                n_alleles: na as u16,
            }
        }
    }

    #[inline(always)]
    fn advance(&self, allele: u8, p: usize) -> usize {
        match self {
            Self::Biallelic {
                bits,
                prefix_ones,
                total_zeros,
                n_haps,
            } => {
                if allele >= 2 {
                    return *n_haps;
                }
                let r1 = if p == 0 {
                    0u32
                } else if p >= *n_haps {
                    (*n_haps as u32) - *total_zeros
                } else {
                    let w = p >> 6;
                    let bit = p & 63;
                    let partial = if bit == 0 {
                        0
                    } else {
                        (bits[w] & ((1u64 << bit) - 1)).count_ones()
                    };
                    prefix_ones[w] + partial
                };
                if allele == 0 {
                    p.min(*n_haps) - (r1 as usize)
                } else {
                    (*total_zeros + r1) as usize
                }
            }
            Self::Multi {
                alleles,
                offsets,
                block_counts,
                n_alleles,
            } => {
                let na = *n_alleles as usize;
                let al = allele as usize;
                let n_haps = alleles.len();
                if al >= na {
                    return n_haps;
                }
                if p == 0 {
                    return offsets[al] as usize;
                }
                if p >= n_haps {
                    return if al + 1 < na {
                        offsets[al + 1] as usize
                    } else {
                        n_haps
                    };
                }
                let w = p >> 6;
                let start = w << 6;
                let mut cnt = block_counts[w * na + al];
                for &x in &alleles[start..p] {
                    if x == allele {
                        cnt += 1;
                    }
                }
                (offsets[al] + cnt) as usize
            }
        }
    }
}

#[derive(Debug, Clone)]
struct PbwtCheckpoint {
    a: Box<[u32]>,
    d: Box<[i32]>,
}

/// Reusable per-worker scratch buffers for [`RefPbwtIbs`] queries (zero heap allocations
/// across target haplotypes).
#[derive(Default)]
pub struct PbwtQueryScratch {
    targ_alleles: Vec<u8>,
    targ_bits: Vec<u64>,
    targ_multi_mask: Vec<u64>,
    fwd_pos: Vec<usize>,
    bwd_pos: Vec<usize>,
    tie_haps: Vec<u32>,
    fwd_picked: Vec<u32>,
    eligible: Vec<u32>,
    tie_scored: Vec<(i32, u64, u32)>,
}

/// Reference-only bidirectional PBWT FM-index and checkpointed divergence arrays for
/// Stage 2 imputation state selection.
pub struct RefPbwtIbs {
    n_ref_haps: usize,
    n_targ_markers: usize,
    n_words: usize,
    last_word_mask: u64,
    n_haps_per_step: usize,
    seed: i64,
    step_cluster_starts: Vec<usize>,
    step_m_start: Vec<usize>,
    step_m_end: Vec<usize>,
    ref_hap_bits: Vec<u64>,
    multi_mask: Vec<u64>,
    multi_slot: Vec<u32>,
    multi_ref_alleles: Vec<Box<[u8]>>,
    fwd_ranks: Vec<RankLayer>,
    bwd_ranks: Vec<RankLayer>,
    fwd_ckpts: Vec<PbwtCheckpoint>,
    bwd_ckpts: Vec<PbwtCheckpoint>,
}

impl RefPbwtIbs {
    /// Builds forward and backward PBWT FM-index layers and step checkpoints strictly
    /// from the reference panel restricted to typed target markers.
    pub fn new(imp_data: &ImpData<'_>) -> Self {
        let cfg = imp_data.config();
        let n_ref_haps = imp_data.n_ref_haps();
        let n_targ_markers = imp_data.targ_gt().n_markers();
        let n_clusters = imp_data.n_clusters();
        let n_words = n_targ_markers.div_ceil(64);
        let rem_bits = n_targ_markers & 63;
        let last_word_mask = if rem_bits == 0 {
            !0u64
        } else {
            (1u64 << rem_bits) - 1
        };

        const MIN_STEP_CLUSTERS: usize = 8;
        let step_cluster_starts =
            compute_step_cluster_starts(imp_data.positions(), cfg.imp_step as f64, MIN_STEP_CLUSTERS);
        let n_steps = step_cluster_starts.len();
        let span_cm = imp_data.positions().last().copied().unwrap_or(0.0)
            - imp_data.positions().first().copied().unwrap_or(0.0);
        let actual_step_cm = if n_steps > 1 && span_cm > 0.0 {
            (span_cm / ((n_steps - 1) as f64)).max(cfg.imp_step as f64)
        } else {
            cfg.imp_step as f64
        };
        let n_steps_per_segment = ((cfg.imp_segment as f64 / actual_step_cm).round() as usize)
            .max(1)
            .min(n_steps.max(1));
        let n_haps_per_step = (cfg.imp_states / n_steps_per_segment)
            .max(1)
            .min(n_ref_haps);
        let mut step_m_start = Vec::with_capacity(n_steps);
        let mut step_m_end = Vec::with_capacity(n_steps);
        for s in 0..n_steps {
            let cs = step_cluster_starts[s];
            let ce = if s + 1 < n_steps {
                step_cluster_starts[s + 1]
            } else {
                n_clusters
            };
            step_m_start.push(imp_data.targ_cluster_start(cs));
            step_m_end.push(if ce < n_clusters {
                imp_data.targ_cluster_start(ce)
            } else {
                n_targ_markers
            });
        }

        let ref_gt = imp_data.ref_gt();
        let ref_markers = ref_gt.markers();
        let targ_to_ref = &imp_data.marker_indices().targ_to_marker;

        let mut raw_marker_alleles: Vec<Box<[u8]>> = Vec::with_capacity(n_targ_markers);
        let mut n_alleles_per_m: Vec<u16> = Vec::with_capacity(n_targ_markers);
        let mut ref_hap_bits = vec![0u64; n_ref_haps * n_words];
        let mut multi_mask = vec![0u64; n_words];
        let mut multi_slot = vec![u32::MAX; n_targ_markers];
        let mut multi_ref_alleles: Vec<Box<[u8]>> = Vec::new();
        let mut buf = vec![0u8; n_ref_haps];

        for tm in 0..n_targ_markers {
            let rm = targ_to_ref[tm];
            let na = ref_markers.n_alleles(rm).max(1);
            ref_gt.record(rm).fill_alleles(&mut buf);
            n_alleles_per_m.push(na);
            let boxed = buf.clone().into_boxed_slice();
            let w = tm >> 6;
            let bit = 1u64 << (tm & 63);
            if na <= 2 {
                for (h, &al) in boxed.iter().enumerate() {
                    if al != 0 {
                        ref_hap_bits[h * n_words + w] |= bit;
                    }
                }
            } else {
                multi_mask[w] |= bit;
                multi_slot[tm] = multi_ref_alleles.len() as u32;
                multi_ref_alleles.push(boxed.clone());
                for (h, &al) in boxed.iter().enumerate() {
                    if al == 1 {
                        ref_hap_bits[h * n_words + w] |= bit;
                    }
                }
            }
            raw_marker_alleles.push(boxed);
        }

        let (
            (fwd_ranks, fwd_ckpts),
            (bwd_ranks, bwd_ckpts),
        ) = rayon::join(
            || {
                build_fwd_index(
                    n_ref_haps,
                    n_targ_markers,
                    &raw_marker_alleles,
                    &n_alleles_per_m,
                    &step_m_end,
                )
            },
            || {
                build_bwd_index(
                    n_ref_haps,
                    n_targ_markers,
                    &raw_marker_alleles,
                    &n_alleles_per_m,
                    &step_m_start,
                )
            },
        );

        Self {
            n_ref_haps,
            n_targ_markers,
            n_words,
            last_word_mask,
            n_haps_per_step,
            seed: cfg.seed,
            step_cluster_starts,
            step_m_start,
            step_m_end,
            ref_hap_bits,
            multi_mask,
            multi_slot,
            multi_ref_alleles,
            fwd_ranks,
            bwd_ranks,
            fwd_ckpts,
            bwd_ckpts,
        }
    }

    #[inline]
    pub fn n_steps(&self) -> usize {
        self.step_cluster_starts.len()
    }

    #[inline]
    pub fn step_cluster_starts(&self) -> &[usize] {
        &self.step_cluster_starts
    }

    /// Queries the forward/backward PBWT checkpoints across all steps for `targ_hap` and feeds
    /// the longest-matching reference haplotypes into `states`.
    pub fn populate_states_for_hap(
        &self,
        imp_data: &ImpData<'_>,
        targ_hap: usize,
        states: &mut ImpStates,
        scratch: &mut PbwtQueryScratch,
    ) {
        let m_tot = self.n_targ_markers;
        let n_steps = self.step_cluster_starts.len();
        if m_tot == 0 || self.n_ref_haps == 0 || n_steps == 0 {
            return;
        }

        scratch.targ_alleles.clear();
        scratch.targ_alleles.resize(m_tot, 0);
        scratch.targ_bits.clear();
        scratch.targ_bits.resize(self.n_words, 0);
        scratch.targ_multi_mask.clear();
        scratch.targ_multi_mask.resize(self.n_words, 0);
        scratch.fwd_pos.clear();
        scratch.fwd_pos.resize(n_steps, 0);
        scratch.bwd_pos.clear();
        scratch.bwd_pos.resize(n_steps, 0);

        let targ_gt = imp_data.targ_gt();
        for tm in 0..m_tot {
            let al = targ_gt.allele(tm, targ_hap);
            scratch.targ_alleles[tm] = al;
            let w = tm >> 6;
            let bit = 1u64 << (tm & 63);
            if al == 1 {
                scratch.targ_bits[w] |= bit;
            } else if al >= 2 {
                scratch.targ_multi_mask[w] |= bit;
            }
        }
        for w in 0..self.n_words {
            scratch.targ_multi_mask[w] |= self.multi_mask[w];
        }

        // Forward cursor walk
        let mut pf = 0usize;
        let mut s_f = 0usize;
        for tm in 0..m_tot {
            pf = self.fwd_ranks[tm].advance(scratch.targ_alleles[tm], pf);
            if s_f < n_steps && tm + 1 == self.step_m_end[s_f] {
                scratch.fwd_pos[s_f] = pf;
                s_f += 1;
            }
        }

        // Backward cursor walk
        let mut pb = 0usize;
        let mut s_b = n_steps;
        for tm in (0..m_tot).rev() {
            pb = self.bwd_ranks[tm].advance(scratch.targ_alleles[tm], pb);
            if s_b > 0 && tm == self.step_m_start[s_b - 1] {
                s_b -= 1;
                scratch.bwd_pos[s_b] = pb;
            }
        }

        for s in 0..n_steps {
            let fwd_quota = (self.n_haps_per_step / 2) + ((self.n_haps_per_step & 1) & (s ^ 1));
            let bwd_quota = self.n_haps_per_step - fwd_quota;
            let tm_start = self.step_m_start[s];
            let tm_end = self.step_m_end[s] - 1;
            let step_len = self.step_m_end[s] - tm_start;
            let min_match_len = if step_len >= 4 { step_len / 2 } else { 1 };

            scratch.fwd_picked.clear();
            if fwd_quota > 0 {
                let p = scratch.fwd_pos[s];
                let ckpt = &self.fwd_ckpts[s];
                let u_div = if p > 0 {
                    self.exact_fwd_match_start(
                        tm_end,
                        &scratch.targ_alleles,
                        &scratch.targ_bits,
                        &scratch.targ_multi_mask,
                        ckpt.a[p - 1],
                    )
                } else {
                    i32::MAX
                };
                let v_div = if p < self.n_ref_haps {
                    self.exact_fwd_match_start(
                        tm_end,
                        &scratch.targ_alleles,
                        &scratch.targ_bits,
                        &scratch.targ_multi_mask,
                        ckpt.a[p],
                    )
                } else {
                    i32::MAX
                };
                select_neighbors::<true>(
                    ckpt,
                    p,
                    u_div,
                    v_div,
                    tm_end as i32,
                    min_match_len,
                    fwd_quota,
                    self.seed,
                    s,
                    &[],
                    |hap| {
                        let opp_start = tm_end + 1;
                        if opp_start >= self.n_targ_markers {
                            0
                        } else {
                            let end_inc = self.exact_bwd_match_end(
                                opp_start,
                                &scratch.targ_alleles,
                                &scratch.targ_bits,
                                &scratch.targ_multi_mask,
                                hap,
                            );
                            (end_inc - (tm_end as i32)).max(0)
                        }
                    },
                    &mut scratch.eligible,
                    &mut scratch.tie_scored,
                    &mut scratch.fwd_picked,
                );
                for &hap in &scratch.fwd_picked {
                    states.update_step_hap(hap, s, &self.step_cluster_starts);
                }
            }

            if bwd_quota > 0 {
                let p = scratch.bwd_pos[s];
                let ckpt = &self.bwd_ckpts[s];
                let u_div = if p > 0 {
                    self.exact_bwd_match_end(
                        tm_start,
                        &scratch.targ_alleles,
                        &scratch.targ_bits,
                        &scratch.targ_multi_mask,
                        ckpt.a[p - 1],
                    )
                } else {
                    i32::MIN
                };
                let v_div = if p < self.n_ref_haps {
                    self.exact_bwd_match_end(
                        tm_start,
                        &scratch.targ_alleles,
                        &scratch.targ_bits,
                        &scratch.targ_multi_mask,
                        ckpt.a[p],
                    )
                } else {
                    i32::MIN
                };
                select_neighbors::<false>(
                    ckpt,
                    p,
                    u_div,
                    v_div,
                    tm_start as i32,
                    min_match_len,
                    bwd_quota,
                    self.seed,
                    s,
                    &scratch.fwd_picked,
                    |hap| {
                        if tm_start == 0 {
                            0
                        } else {
                            let start_inc = self.exact_fwd_match_start(
                                tm_start - 1,
                                &scratch.targ_alleles,
                                &scratch.targ_bits,
                                &scratch.targ_multi_mask,
                                hap,
                            );
                            ((tm_start as i32) - start_inc).max(0)
                        }
                    },
                    &mut scratch.eligible,
                    &mut scratch.tie_scored,
                    &mut scratch.tie_haps,
                );
                for &hap in &scratch.tie_haps {
                    states.update_step_hap(hap, s, &self.step_cluster_starts);
                }
            }
        }
    }

    #[inline]
    fn ref_allele_at(&self, tm: usize, hap: usize) -> u8 {
        let slot = self.multi_slot[tm];
        if slot == u32::MAX {
            let w = tm >> 6;
            let bit = 1u64 << (tm & 63);
            u8::from((self.ref_hap_bits[hap * self.n_words + w] & bit) != 0)
        } else {
            self.multi_ref_alleles[slot as usize][hap]
        }
    }

    /// Returns smallest `start in 0..=tm_end+1` such that `ref_hap` matches target on `start..=tm_end`.
    fn exact_fwd_match_start(
        &self,
        tm_end: usize,
        targ_alleles: &[u8],
        targ_bits: &[u64],
        targ_multi_mask: &[u64],
        ref_hap: u32,
    ) -> i32 {
        let h = ref_hap as usize;
        let ref_bits = &self.ref_hap_bits[h * self.n_words..(h + 1) * self.n_words];
        let mut w = tm_end >> 6;
        let mut mask = !0u64 >> (63 - (tm_end & 63));
        loop {
            let mut diff = ((targ_bits[w] ^ ref_bits[w]) | targ_multi_mask[w]) & mask;
            while diff != 0 {
                let top_bit = 63 - (diff.leading_zeros() as usize);
                let tm = (w << 6) + top_bit;
                let al_bit = 1u64 << top_bit;
                let ref_al = if (targ_multi_mask[w] & al_bit) == 0 {
                    u8::from((ref_bits[w] & al_bit) != 0)
                } else {
                    self.ref_allele_at(tm, h)
                };
                if targ_alleles[tm] != ref_al {
                    return (tm + 1) as i32;
                }
                diff &= !al_bit;
            }
            if w == 0 {
                break;
            }
            w -= 1;
            mask = !0u64;
        }
        0
    }

    /// Returns largest `end_inc in tm_start-1..=n_targ_markers-1` such that `ref_hap` matches
    /// target on `tm_start..=end_inc`.
    fn exact_bwd_match_end(
        &self,
        tm_start: usize,
        targ_alleles: &[u8],
        targ_bits: &[u64],
        targ_multi_mask: &[u64],
        ref_hap: u32,
    ) -> i32 {
        let h = ref_hap as usize;
        let ref_bits = &self.ref_hap_bits[h * self.n_words..(h + 1) * self.n_words];
        let start_w = tm_start >> 6;
        let mut mask = !0u64 << (tm_start & 63);
        for w in start_w..self.n_words {
            if w + 1 == self.n_words {
                mask &= self.last_word_mask;
            }
            let mut diff = ((targ_bits[w] ^ ref_bits[w]) | targ_multi_mask[w]) & mask;
            while diff != 0 {
                let bot_bit = diff.trailing_zeros() as usize;
                let tm = (w << 6) + bot_bit;
                let al_bit = 1u64 << bot_bit;
                let ref_al = if (targ_multi_mask[w] & al_bit) == 0 {
                    u8::from((ref_bits[w] & al_bit) != 0)
                } else {
                    self.ref_allele_at(tm, h)
                };
                if targ_alleles[tm] != ref_al {
                    return (tm as i32) - 1;
                }
                diff &= diff - 1;
            }
            mask = !0u64;
        }
        (self.n_targ_markers as i32) - 1
    }
}

#[inline(always)]
fn better_cmp<const FWD: bool>(a: i32, b: i32) -> Ordering {
    if FWD { a.cmp(&b) } else { b.cmp(&a) }
}

#[inline(always)]
fn combine_div<const FWD: bool>(cur: i32, edge: i32) -> i32 {
    if FWD { cur.max(edge) } else { cur.min(edge) }
}

/// Emits up to `quota` haplotypes from `ckpt` around insertion position `p` in strictly
/// non-increasing match-length order while skipping `skip` and stopping once match length
/// drops below `min_match_len`. Tied plateaus larger than remaining quota sample up to 64
/// strided candidates and rank them by opposite-direction match length to prefer two-sided IBD.
#[allow(clippy::too_many_arguments)]
fn select_neighbors<const FWD: bool>(
    ckpt: &PbwtCheckpoint,
    p: usize,
    u_div: i32,
    v_div: i32,
    ckpt_marker: i32,
    min_match_len: usize,
    quota: usize,
    seed: i64,
    step: usize,
    skip: &[u32],
    score_opp: impl Fn(u32) -> i32,
    eligible: &mut Vec<u32>,
    tie_scored: &mut Vec<(i32, u64, u32)>,
    out: &mut Vec<u32>,
) {
    const TIE_SCORE_CAP: usize = 64;
    out.clear();
    let n_haps = ckpt.a.len();
    if quota == 0 || n_haps == 0 {
        return;
    }
    let a = &ckpt.a;
    let d = &ckpt.d;
    let mut u = (p as isize) - 1;
    let mut v = p;
    let mut cur_u = u_div;
    let mut cur_v = v_div;

    while out.len() < quota && (u >= 0 || v < n_haps) {
        let best_d = match (u >= 0, v < n_haps) {
            (true, true) => {
                if better_cmp::<FWD>(cur_u, cur_v) != Ordering::Greater {
                    cur_u
                } else {
                    cur_v
                }
            }
            (true, false) => cur_u,
            (false, true) => cur_v,
            (false, false) => unreachable!(),
        };

        let match_len = if FWD {
            (ckpt_marker + 1 - best_d).max(0) as usize
        } else {
            (best_d - ckpt_marker + 1).max(0) as usize
        };
        if match_len < min_match_len {
            break;
        }

        let u_end = (u + 1) as usize;
        while u >= 0 && cur_u == best_d {
            let ui = u as usize;
            u -= 1;
            if u >= 0 {
                cur_u = combine_div::<FWD>(cur_u, d[ui]);
            }
        }
        let u_start = (u + 1) as usize;

        let v_start = v;
        while v < n_haps && cur_v == best_d {
            v += 1;
            if v < n_haps {
                cur_v = combine_div::<FWD>(cur_v, d[v]);
            }
        }
        let v_end = v;

        let remaining = quota - out.len();
        eligible.clear();
        if skip.is_empty() {
            eligible.extend_from_slice(&a[u_start..u_end]);
            eligible.extend_from_slice(&a[v_start..v_end]);
        } else {
            for &h in &a[u_start..u_end] {
                if !skip.contains(&h) {
                    eligible.push(h);
                }
            }
            for &h in &a[v_start..v_end] {
                if !skip.contains(&h) {
                    eligible.push(h);
                }
            }
        }
        let block_len = eligible.len();
        if block_len == 0 {
            continue;
        }
        if block_len <= remaining {
            out.extend_from_slice(eligible);
        } else {
            let n_cands = block_len.min(TIE_SCORE_CAP.max(remaining));
            let offset = plateau_offset(seed, step, p, best_d, !FWD, block_len);
            tie_scored.clear();
            for k in 0..n_cands {
                let idx = (offset + (k * block_len) / n_cands) % block_len;
                let h = eligible[idx];
                let opp = score_opp(h);
                let tie_h = splitmix64((seed as u64) ^ ((step as u64) << 32) ^ (h as u64));
                tie_scored.push((opp, tie_h, h));
            }
            tie_scored.sort_unstable_by(|x, y| {
                y.0.cmp(&x.0)
                    .then_with(|| x.1.cmp(&y.1))
                    .then_with(|| x.2.cmp(&y.2))
            });
            for &(_, _, h) in tie_scored.iter().take(remaining) {
                out.push(h);
            }
            break;
        }
    }
}

#[inline]
fn plateau_offset(
    seed: i64,
    step: usize,
    p: usize,
    best_d: i32,
    is_bwd: bool,
    block_len: usize,
) -> usize {
    let h = splitmix64(
        (seed as u64)
            ^ ((step as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ ((p as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
            ^ (((best_d as i64) as u64).wrapping_mul(0x94d0_49bb_1331_11eb))
            ^ u64::from(is_bwd),
    );
    (h as usize) % block_len
}

fn compute_step_cluster_starts(
    pos: &[f64],
    step: f64,
    min_step_clusters: usize,
) -> Vec<usize> {
    let mut indices = Vec::with_capacity((pos.len() / 10).max(1));
    indices.push(0usize);
    if pos.is_empty() {
        return indices;
    }
    let max_step_cm = 0.5_f64.max(step);
    let min_first = if min_step_clusters > 0 {
        min_step_clusters.div_ceil(2)
    } else {
        0
    };
    let mut next_pos = pos[0] + step * 0.5;
    let mut index = next_index_bounded(pos, 0, next_pos, min_first, max_step_cm);
    while index < pos.len() {
        indices.push(index);
        next_pos = pos[index] + step;
        index = next_index_bounded(pos, index, next_pos, min_step_clusters, max_step_cm);
    }
    indices
}

#[inline]
fn next_index_bounded(
    pos: &[f64],
    start: usize,
    target_pos: f64,
    min_step_clusters: usize,
    max_step_cm: f64,
) -> usize {
    let rel = pos[start..].partition_point(|&p| p < target_pos);
    let mut step_rel = rel.max(1);
    if min_step_clusters > step_rel {
        let cap_rel = pos[start..].partition_point(|&p| p <= pos[start] + max_step_cm).max(1);
        step_rel = step_rel.max(min_step_clusters.min(cap_rel));
    }
    (start + step_rel).min(pos.len())
}

fn build_fwd_index(
    n_ref_haps: usize,
    n_targ_markers: usize,
    raw_marker_alleles: &[Box<[u8]>],
    n_alleles_per_m: &[u16],
    step_m_end: &[usize],
) -> (Vec<RankLayer>, Vec<PbwtCheckpoint>) {
    let mut ranks = Vec::with_capacity(n_targ_markers);
    let mut ckpts = Vec::with_capacity(step_m_end.len());
    let mut pbwt = PbwtDivUpdater::new(n_ref_haps);
    let mut a: Vec<u32> = (0..n_ref_haps as u32).collect();
    let mut d: Vec<i32> = vec![0; n_ref_haps + 1];
    let mut raw_u32 = vec![0u32; n_ref_haps];
    let mut step_cur = 0usize;

    for tm in 0..n_targ_markers {
        let raw = &raw_marker_alleles[tm];
        let na = n_alleles_per_m[tm] as usize;
        ranks.push(RankLayer::from_order(&a, raw, na));
        for (dst, &src) in raw_u32.iter_mut().zip(raw.iter()) {
            *dst = src as u32;
        }
        pbwt.fwd_update(&raw_u32, na, tm as i32, &mut a, &mut d);
        if step_cur < step_m_end.len() && tm + 1 == step_m_end[step_cur] {
            ckpts.push(PbwtCheckpoint {
                a: a.clone().into_boxed_slice(),
                d: d[..n_ref_haps].to_vec().into_boxed_slice(),
            });
            step_cur += 1;
        }
    }
    (ranks, ckpts)
}

fn build_bwd_index(
    n_ref_haps: usize,
    n_targ_markers: usize,
    raw_marker_alleles: &[Box<[u8]>],
    n_alleles_per_m: &[u16],
    step_m_start: &[usize],
) -> (Vec<RankLayer>, Vec<PbwtCheckpoint>) {
    let mut ranks = vec![
        RankLayer::Biallelic {
            bits: Box::new([]),
            prefix_ones: Box::new([]),
            total_zeros: 0,
            n_haps: 0,
        };
        n_targ_markers
    ];
    let mut ckpts: Vec<Option<PbwtCheckpoint>> = vec![None; step_m_start.len()];
    let mut pbwt = PbwtDivUpdater::new(n_ref_haps);
    let mut a: Vec<u32> = (0..n_ref_haps as u32).collect();
    let d_init = if n_targ_markers > 0 {
        (n_targ_markers as i32) - 1
    } else {
        0
    };
    let mut d: Vec<i32> = vec![d_init; n_ref_haps + 1];
    let mut raw_u32 = vec![0u32; n_ref_haps];
    let mut step_cur = step_m_start.len();

    for tm in (0..n_targ_markers).rev() {
        let raw = &raw_marker_alleles[tm];
        let na = n_alleles_per_m[tm] as usize;
        ranks[tm] = RankLayer::from_order(&a, raw, na);
        for (dst, &src) in raw_u32.iter_mut().zip(raw.iter()) {
            *dst = src as u32;
        }
        pbwt.bwd_update(&raw_u32, na, tm as i32, &mut a, &mut d);
        if step_cur > 0 && tm == step_m_start[step_cur - 1] {
            step_cur -= 1;
            ckpts[step_cur] = Some(PbwtCheckpoint {
                a: a.clone().into_boxed_slice(),
                d: d[..n_ref_haps].to_vec().into_boxed_slice(),
            });
        }
    }
    let ckpts = ckpts
        .into_iter()
        .map(|c| c.expect("backward checkpoint initialized"))
        .collect();
    (ranks, ckpts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imp::imp_ibs::ImpIbs;
    use crate::core::{
        BeagleRng, ChromIds, Config, GeneticMap, HaplotypeMatrix, ImpIbsMode, MarkerIndices,
        MarkerTable, RefPanel, RefRecord, SampleTable, Window,
    };
    use std::sync::Arc;

    #[test]
    fn fm_index_cursor_matches_bruteforce_pbwt_order_biallelic_and_multiallelic() {
        let mut rng = BeagleRng::new(12345);
        let n_ref = 150;
        let n_markers = 135; // spans multiple 64-marker words + tail
        let mut ref_alleles = Vec::with_capacity(n_markers);
        let mut n_alleles = Vec::with_capacity(n_markers);
        for m in 0..n_markers {
            let na = if m % 17 == 5 {
                4
            } else if m % 29 == 3 {
                3
            } else {
                2
            };
            n_alleles.push(na as u16);
            let col: Vec<u8> = (0..n_ref).map(|_| rng.next_usize(na) as u8).collect();
            ref_alleles.push(col.into_boxed_slice());
        }

        let step_ends = [30, 75, n_markers];
        let step_starts = [0, 30, 75];
        let (fwd_ranks, fwd_ckpts) =
            build_fwd_index(n_ref, n_markers, &ref_alleles, &n_alleles, &step_ends);
        let (bwd_ranks, bwd_ckpts) =
            build_bwd_index(n_ref, n_markers, &ref_alleles, &n_alleles, &step_starts);

        for trial in 0..12 {
            let targ: Vec<u8> = (0..n_markers)
                .map(|m| {
                    if trial % 3 == 0 && m % 23 == 0 {
                        n_alleles[m] as u8 // unseen out-of-range allele
                    } else {
                        rng.next_usize(n_alleles[m] as usize) as u8
                    }
                })
                .collect();

            // Brute-force reversed prefix key comparison against every ref hap after m = 74
            let mut pf = 0usize;
            for tm in 0..75 {
                pf = fwd_ranks[tm].advance(targ[tm], pf);
            }
            let ck_f = &fwd_ckpts[1];
            let cmp_fwd = |h: u32| -> bool {
                for m in (0..75).rev() {
                    let ra = ref_alleles[m][h as usize];
                    let ta = targ[m];
                    if ra != ta {
                        return ra < ta;
                    }
                }
                true
            };
            for (i, &h) in ck_f.a.iter().enumerate() {
                assert_eq!(cmp_fwd(h), i < pf, "fwd mismatch trial={trial} pos={i} pf={pf}");
            }

            // Brute-force suffix key comparison against every ref hap at m = 30..n_markers
            let mut pb = 0usize;
            for tm in (30..n_markers).rev() {
                pb = bwd_ranks[tm].advance(targ[tm], pb);
            }
            let ck_b = &bwd_ckpts[1];
            let cmp_bwd = |h: u32| -> bool {
                for m in 30..n_markers {
                    let ra = ref_alleles[m][h as usize];
                    let ta = targ[m];
                    if ra != ta {
                        return ra < ta;
                    }
                }
                true
            };
            for (i, &h) in ck_b.a.iter().enumerate() {
                assert_eq!(cmp_bwd(h), i < pb, "bwd mismatch trial={trial} pos={i} pb={pb}");
            }
        }
    }

    fn build_error_bridge_fixture(n_extra_targs: usize) -> (Config, Window, HaplotypeMatrix, usize) {
        let mut cids = ChromIds::new();
        let chr = cids.get_or_insert("1").unwrap();
        let n_markers = 200usize;
        let mut markers = MarkerTable::new();
        for m in 0..n_markers {
            // 200 markers spaced by 1500 bp = 0.0015 cM => 0.30 cM total (~3 steps of 0.1 cM)
            markers
                .push(chr, ((m + 1) * 1_500) as u32, -1, &format!("m{m}"), "A", &["G"], None)
                .unwrap();
        }
        let markers = Arc::new(markers);

        // 40 reference haplotypes (20 samples): haps 0..38 differ from target; hap 39 is true IBD donor
        // with a single genotyping error at marker 100 (right in the middle of step 1).
        let n_ref_samples = 20usize;
        let n_ref_haps = n_ref_samples * 2;
        let true_donor = 39usize;
        let mut rng = BeagleRng::new(77);
        let targ0_alleles: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
        let mut records = Vec::with_capacity(n_markers);
        for (m, &t0) in targ0_alleles.iter().enumerate() {
            let mut col: Vec<u8> = (0..n_ref_haps).map(|_| rng.next_usize(2) as u8).collect();
            col[true_donor] = if m == 100 { 1 - t0 } else { t0 };
            records.push(RefRecord::dense_from_alleles(2, &col));
        }

        let ref_samples = Arc::new(
            SampleTable::all_diploid((0..n_ref_samples).map(|i| format!("R{i}")).collect())
                .unwrap(),
        );
        let ref_gt = RefPanel::new(markers.clone(), ref_samples, records).unwrap();

        let n_targ_samples = 1 + n_extra_targs;
        let targ_samples = Arc::new(
            SampleTable::all_diploid((0..n_targ_samples).map(|i| format!("T{i}")).collect())
                .unwrap(),
        );
        let mut flat_targ = Vec::with_capacity(n_markers * n_targ_samples * 2);
        for &t0 in &targ0_alleles {
            flat_targ.push(t0);
            flat_targ.push(1 - t0);
            for _ in 1..n_targ_samples {
                flat_targ.push(rng.next_usize(2) as u8);
                flat_targ.push(rng.next_usize(2) as u8);
            }
        }
        let phased_targ =
            HaplotypeMatrix::from_phased_alleles(markers, targ_samples, &flat_targ).unwrap();
        let in_targ = vec![true; n_markers];
        let indices = MarkerIndices::new(&in_targ, n_markers, 0).unwrap();
        let window = Window::new(
            Arc::new(GeneticMap::default()),
            0,
            true,
            indices,
            None,
            None,
            Some(ref_gt),
        )
        .unwrap();
        let cfg = Config {
            imp_ibs_mode: ImpIbsMode::Pbwt,
            imp_states: 8, // 4 steps -> n_haps_per_step = 2 (tight quota: 1 fwd + 1 bwd)
            imp_segment: 6.0,
            imp_step: 0.1,
            seed: -99999,
            ..Default::default()
        };
        (cfg, window, phased_targ, true_donor)
    }

    #[test]
    fn pbwt_neighbor_selection_recovers_longest_matches_across_genotyping_error() {
        let (cfg, window, targ, true_donor) = build_error_bridge_fixture(0);
        let imp_data = ImpData::new(&cfg, &window, &targ).unwrap();
        let ibs = ImpIbs::new(&imp_data);
        let n_clusters = imp_data.n_clusters();
        let mut states = ImpStates::new(4);
        let mut match_bits = Vec::new();
        let n_states = states.ibs_states_bits_range(
            &imp_data,
            &ibs,
            0,
            0..n_clusters,
            &mut match_bits,
        );
        assert!((1..=4).contains(&n_states));

        // Short-window (< imp_segment) scaling: verify a 0.30 cM window (4 steps: 0, 0.05, 0.15, 0.25 cM)
        // with imp_states=24 uses n_haps_per_step = 24/4 = 6 rather than 24/60 = 1.
        let mut short_cfg = cfg.clone();
        short_cfg.imp_states = 24;
        let short_imp = ImpData::new(&short_cfg, &window, &targ).unwrap();
        let short_pbwt = RefPbwtIbs::new(&short_imp);
        assert_eq!(short_pbwt.n_steps(), 4);
        assert_eq!(short_pbwt.n_haps_per_step, 6);

        states.reset_segment_cursor(n_states);
        let mut donor_covered = 0usize;
        for m in 0..n_clusters {
            states.advance_to_cluster(m, n_states);
            if states.active_haps(n_states).contains(&(true_donor as u32)) {
                donor_covered += 1;
            }
        }
        assert_eq!(
            donor_covered, n_clusters,
            "true IBD donor with a single mid-step error must cover the full window"
        );
    }

    #[test]
    fn pbwt_state_selection_is_batch_invariant() {
        let (cfg1, w1, targ1, _) = build_error_bridge_fixture(0);
        let imp1 = ImpData::new(&cfg1, &w1, &targ1).unwrap();
        let ibs1 = ImpIbs::new(&imp1);
        let mut st1 = ImpStates::new(8);
        let mut bits1 = Vec::new();
        let ns1 = st1.ibs_states_bits_range(&imp1, &ibs1, 0, 0..imp1.n_clusters(), &mut bits1);

        let (cfg2, w2, targ2, _) = build_error_bridge_fixture(19);
        let imp2 = ImpData::new(&cfg2, &w2, &targ2).unwrap();
        let ibs2 = ImpIbs::new(&imp2);
        let mut st2 = ImpStates::new(8);
        let mut bits2 = Vec::new();
        let ns2 = st2.ibs_states_bits_range(&imp2, &ibs2, 0, 0..imp2.n_clusters(), &mut bits2);

        assert_eq!(ns1, ns2);
        assert_eq!(bits1, bits2);
        st1.reset_segment_cursor(ns1);
        st2.reset_segment_cursor(ns2);
        for m in 0..imp1.n_clusters() {
            st1.advance_to_cluster(m, ns1);
            st2.advance_to_cluster(m, ns2);
            assert_eq!(st1.active_haps(ns1), st2.active_haps(ns2));
        }
    }

    #[test]
    fn pbwt_dedup_and_boundary_error_resilience() {
        let mut cids = ChromIds::new();
        let chr = cids.get_or_insert("1").unwrap();
        let n_markers = 200usize;
        let mut markers = MarkerTable::new();
        for m in 0..n_markers {
            markers
                .push(chr, ((m + 1) * 1_500) as u32, -1, &format!("m{m}"), "A", &["G"], None)
                .unwrap();
        }
        let markers = Arc::new(markers);

        // 16 ref haps (8 samples):
        // - donor 14 matches target everywhere EXCEPT at step 0's forward checkpoint tm_end!
        // - donor 15 matches target everywhere cleanly
        // - haps 0..13 have opposite alleles everywhere EXCEPT matching at tm_end (1-SNP distractor!)
        let mut rng = BeagleRng::new(91);
        let targ0: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
        let mut records = Vec::with_capacity(n_markers);
        let tmp_cfg = Config {
            imp_ibs_mode: ImpIbsMode::Pbwt,
            imp_states: 120,
            ..Default::default()
        };
        let n_ref_haps = 16usize;
        // Identify tm_end of step 0 (~34 markers for 0.05 cM at 0.0015 cM/marker)
        let boundary_m = 33usize;
        for (m, &t0) in targ0.iter().enumerate() {
            let mut col = vec![if m == boundary_m { t0 } else { 1 - t0 }; n_ref_haps];
            col[15] = t0;
            col[14] = if m == boundary_m { 1 - t0 } else { t0 };
            records.push(RefRecord::dense_from_alleles(2, &col));
        }
        let ref_samples = Arc::new(
            SampleTable::all_diploid((0..8).map(|i| format!("R{i}")).collect()).unwrap(),
        );
        let ref_gt = RefPanel::new(markers.clone(), ref_samples, records).unwrap();
        let targ_samples = Arc::new(SampleTable::all_diploid(vec!["T0".into()]).unwrap());
        let mut flat_targ = Vec::with_capacity(n_markers * 2);
        for &t0 in &targ0 {
            flat_targ.push(t0);
            flat_targ.push(1 - t0);
        }
        let phased_targ =
            HaplotypeMatrix::from_phased_alleles(markers, targ_samples, &flat_targ).unwrap();
        let indices = MarkerIndices::new(&vec![true; n_markers], n_markers, 0).unwrap();
        let window = Window::new(
            Arc::new(GeneticMap::default()),
            0,
            true,
            indices,
            None,
            None,
            Some(ref_gt),
        )
        .unwrap();

        let imp_data = ImpData::new(&tmp_cfg, &window, &phased_targ).unwrap();
        let pbwt = RefPbwtIbs::new(&imp_data);

        // (a) Check min_match_len guard: at step 0 fwd checkpoint (tm_end == boundary_m),
        // random 1-SNP distractors (0..14) must NOT be admitted, leaving only clean donor 15.
        let tm_end0 = pbwt.step_m_end[0] - 1;
        assert_eq!(tm_end0, boundary_m);
        let mut out_fwd = Vec::new();
        let mut elig = Vec::new();
        let ck_f = &pbwt.fwd_ckpts[0];
        let mut pf = 0usize;
        for (tm, &al) in targ0.iter().enumerate().take(tm_end0 + 1) {
            pf = pbwt.fwd_ranks[tm].advance(al, pf);
        }
        let mut tb = vec![0u64; pbwt.n_words];
        for (tm, &al) in targ0.iter().enumerate() {
            if al == 1 {
                tb[tm >> 6] |= 1u64 << (tm & 63);
            }
        }
        let tmm = vec![0u64; pbwt.n_words];
        let u_div = pbwt.exact_fwd_match_start(tm_end0, &targ0, &tb, &tmm, ck_f.a[pf - 1]);
        let v_div = if pf < n_ref_haps {
            pbwt.exact_fwd_match_start(tm_end0, &targ0, &tb, &tmm, ck_f.a[pf])
        } else {
            i32::MAX
        };
        let step0_len = pbwt.step_m_end[0] - pbwt.step_m_start[0];
        let mut tie_scored = Vec::new();
        select_neighbors::<true>(
            ck_f,
            pf,
            u_div,
            v_div,
            tm_end0 as i32,
            step0_len / 2,
            4,
            -99999,
            0,
            &[],
            |_| 0,
            &mut elig,
            &mut tie_scored,
            &mut out_fwd,
        );
        assert_eq!(out_fwd, vec![15]);

        // (b) Check deduplication between fwd and bwd: when both haps 14 and 15 match across
        // step 1 cleanly and fwd picks [14] (quota=1), bwd with skip=[14] must pick 15 rather than 14.
        let mut out_bwd = Vec::new();
        let ck_b1 = &pbwt.bwd_ckpts[1];
        let mut pb = 0usize;
        for tm in (pbwt.step_m_start[1]..n_markers).rev() {
            pb = pbwt.bwd_ranks[tm].advance(targ0[tm], pb);
        }
        let u_b = pbwt.exact_bwd_match_end(pbwt.step_m_start[1], &targ0, &tb, &tmm, ck_b1.a[pb - 1]);
        let v_b = if pb < n_ref_haps {
            pbwt.exact_bwd_match_end(pbwt.step_m_start[1], &targ0, &tb, &tmm, ck_b1.a[pb])
        } else {
            i32::MIN
        };
        select_neighbors::<false>(
            ck_b1,
            pb,
            u_b,
            v_b,
            pbwt.step_m_start[1] as i32,
            1,
            1,
            -99999,
            1,
            &[15],
            |_| 0,
            &mut elig,
            &mut tie_scored,
            &mut out_bwd,
        );
        assert_eq!(out_bwd, vec![14]);

        // (c) Verify bidirectional tie-breaking selects candidates with longer opposite-direction match.
        let mut tied_out = Vec::new();
        let ck_tie = PbwtCheckpoint {
            a: vec![10, 11, 12, 13, 14, 15].into_boxed_slice(),
            d: vec![0, 0, 0, 0, 0, 0].into_boxed_slice(),
        };
        select_neighbors::<true>(
            &ck_tie,
            3,
            0,
            0,
            10,
            1,
            2,
            -99999,
            0,
            &[],
            |h| match h {
                10 => 25,
                14 => 40,
                _ => 2,
            },
            &mut elig,
            &mut tie_scored,
            &mut tied_out,
        );
        assert_eq!(tied_out, vec![14, 10]);

        // (d) Density-aware step floor matches standard spacing on dense regions and enforces bounded floor on sparse steps.
        let dense_pos: Vec<f64> = (0..40).map(|i| i as f64 * 0.01).collect();
        let dense_starts = compute_step_cluster_starts(&dense_pos, 0.1, 8);
        assert_eq!(dense_starts, compute_step_cluster_starts(&dense_pos, 0.1, 0));

        let sparse_pos: Vec<f64> = (0..30).map(|i| i as f64 * 0.04).collect();
        let sparse_starts = compute_step_cluster_starts(&sparse_pos, 0.1, 8);
        // First step min_first=4 -> idx 4 (0.16 cM), then +8 -> idx 12 (0.48 cM), +8 -> idx 20, +8 -> idx 28.
        assert_eq!(sparse_starts, vec![0, 4, 12, 20, 28]);

        let ultra_sparse: Vec<f64> = (0..10).map(|i| i as f64 * 0.25).collect();
        let ultra_starts = compute_step_cluster_starts(&ultra_sparse, 0.1, 8);
        // Bounded by <= pos[start] + 0.5 cM -> advances to first cluster > +0.5 cM (+3 indices = 0.75 cM).
        assert_eq!(ultra_starts, vec![0, 3, 6, 9]);
    }
}
