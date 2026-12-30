//! Zero-allocation PBWT prefix/divergence updaters and PBWT initial phasers,
//! matching `beagle5/beagleutil/{PbwtDivUpdater,PbwtUpdater}.java` and
//! `beagle5/phase/{PbwtRecPhaser,RevPbwtPhaser,FwdPbwtPhaser,PbwtPhaser}.java`.

use crate::phase::fixed_phase_data::FixedPhaseData;
use crate::phase::phase_data::SamplePhase;
use crate::core::{BitArray, TargetGT, TargetRow};
use rayon::prelude::*;

const SMALL_ALPHABET_LIMIT: usize = 16;

pub(crate) trait AlleleCode: Copy {
    fn as_usize(self) -> usize;
}

impl AlleleCode for u16 {
    #[inline(always)]
    fn as_usize(self) -> usize {
        self as usize
    }
}

impl AlleleCode for u32 {
    #[inline(always)]
    fn as_usize(self) -> usize {
        self as usize
    }
}

/// Zero-allocation forward/backward PBWT prefix and divergence array updater
/// (`beagle5/beagleutil/PbwtDivUpdater.java`).
///
/// Uses specialized 1- and 2-allele register paths, stack `p[..16]` for `n_alleles <= 16`,
/// and an $O(n_{\text{haps}})$ monotonic-stack + 2-pass counting scatter for large
/// step-sequence alphabets (`n_alleles > 16`), preserving bit-exact output.
#[inline(always)]
fn prefetch_read<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_prefetch` is a pure hardware hint; valid pointer comes from a live slice element.
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `prfm pldl1keep` is a pure hardware read-prefetch hint on a valid slice pointer.
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{p}]",
            p = in(reg) ptr,
            options(nostack, readonly, preserves_flags),
        );
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = ptr;
}

#[derive(Debug, Clone)]
pub struct PbwtDivUpdater {
    n_haps: usize,
    a: Vec<Vec<u32>>,
    d: Vec<Vec<i32>>,
    a1_buf: Vec<u32>,
    d1_buf: Vec<i32>,
    // Large-alphabet O(n_haps) scratch buffers (allocated lazily only if n_alleles > 16)
    last_seen: Vec<i32>,
    counts: Vec<u32>,
    tmp_al: Vec<u32>,
    tmp_d: Vec<i32>,
    out_a: Vec<u32>,
    out_d: Vec<i32>,
    stack: Vec<(i32, i32)>,
}

#[inline(always)]
fn div_ext<const FWD: bool>(a: i32, b: i32) -> i32 {
    if FWD { a.max(b) } else { a.min(b) }
}

impl PbwtDivUpdater {
    pub fn new(n_haps: usize) -> Self {
        let init_alleles = 4usize;
        let cap = (n_haps / 2).max(16);
        Self {
            n_haps,
            a: (0..init_alleles).map(|_| Vec::with_capacity(cap)).collect(),
            d: (0..init_alleles).map(|_| Vec::with_capacity(cap)).collect(),
            a1_buf: vec![0u32; n_haps],
            d1_buf: vec![0i32; n_haps],
            last_seen: Vec::new(),
            counts: Vec::new(),
            tmp_al: Vec::new(),
            tmp_d: Vec::new(),
            out_a: Vec::new(),
            out_d: Vec::new(),
            stack: Vec::new(),
        }
    }

    #[inline]
    pub fn n_haps(&self) -> usize {
        self.n_haps
    }

    fn ensure_small_capacity(&mut self, n_alleles: usize) {
        assert!(n_alleles >= 1, "n_alleles must be >= 1");
        if n_alleles > self.a.len() {
            let cap = (self.n_haps / 4).max(16);
            while self.a.len() < n_alleles {
                self.a.push(Vec::with_capacity(cap));
                self.d.push(Vec::with_capacity(cap));
            }
        }
    }

    fn ensure_large_capacity(&mut self, n_alleles: usize) {
        if self.last_seen.len() < n_alleles {
            self.last_seen.resize(n_alleles, -1);
            self.counts.resize(n_alleles, 0);
        }
        if self.tmp_d.len() < self.n_haps {
            self.tmp_al.resize(self.n_haps, 0);
            self.tmp_d.resize(self.n_haps, 0);
            self.out_a.resize(self.n_haps, 0);
            self.out_d.resize(self.n_haps, 0);
        }
    }

    /// Forward PBWT update using pre-allocated internal scratch buffers (zero heap allocations).
    pub fn fwd_update(
        &mut self,
        rec: &[u32],
        n_alleles: usize,
        marker: i32,
        prefix: &mut [u32],
        div: &mut [i32],
    ) {
        self.update_codes::<true, _>(rec, n_alleles, marker, prefix, div);
    }

    #[inline]
    pub(crate) fn fwd_update_u16(
        &mut self,
        rec: &[u16],
        n_alleles: usize,
        marker: i32,
        prefix: &mut [u32],
        div: &mut [i32],
    ) {
        self.update_codes::<true, _>(rec, n_alleles, marker, prefix, div);
    }

    /// Backward PBWT update using pre-allocated internal scratch buffers (zero heap allocations).
    pub fn bwd_update(
        &mut self,
        rec: &[u32],
        n_alleles: usize,
        marker: i32,
        prefix: &mut [u32],
        div: &mut [i32],
    ) {
        self.update_codes::<false, _>(rec, n_alleles, marker, prefix, div);
    }

    #[inline]
    pub(crate) fn bwd_update_u16(
        &mut self,
        rec: &[u16],
        n_alleles: usize,
        marker: i32,
        prefix: &mut [u32],
        div: &mut [i32],
    ) {
        self.update_codes::<false, _>(rec, n_alleles, marker, prefix, div);
    }

    fn update_codes<const FWD: bool, T: AlleleCode>(
        &mut self,
        rec: &[T],
        n_alleles: usize,
        marker: i32,
        prefix: &mut [u32],
        div: &mut [i32],
    ) {
        debug_assert_eq!(rec.len(), self.n_haps);
        debug_assert_eq!(prefix.len(), self.n_haps);
        debug_assert!(div.len() >= self.n_haps);
        assert!(n_alleles >= 1, "n_alleles must be >= 1");

        if self.n_haps == 0 {
            return;
        }
        let init = if FWD { marker + 1 } else { marker - 1 };
        if n_alleles == 1 {
            div[0] = div_ext::<FWD>(div[0], init);
            return;
        }
        let reset = if FWD { i32::MIN } else { i32::MAX };
        const PREFETCH_DIST: usize = 24;
        if n_alleles == 2 {
            let mut p0 = init;
            let mut p1 = init;
            let mut c0 = 0usize;
            let mut c1 = 0usize;
            let n = self.n_haps;
            let a1 = &mut self.a1_buf[..n];
            let d1 = &mut self.d1_buf[..n];
            for i in 0..n {
                if i + PREFETCH_DIST < n {
                    // SAFETY: `prefix[i + PREFETCH_DIST]` is a valid haplotype index in `rec`.
                    let pf_hap = prefix[i + PREFETCH_DIST] as usize;
                    prefetch_read(&rec[pf_hap]);
                }
                let hap = prefix[i];
                let allele = rec[hap as usize].as_usize();
                debug_assert!(allele < 2);
                let di = div[i];
                p0 = div_ext::<FWD>(p0, di);
                p1 = div_ext::<FWD>(p1, di);
                if allele == 0 {
                    prefix[c0] = hap;
                    div[c0] = p0;
                    c0 += 1;
                    p0 = reset;
                } else {
                    a1[c1] = hap;
                    d1[c1] = p1;
                    c1 += 1;
                    p1 = reset;
                }
            }
            debug_assert_eq!(c0 + c1, n);
            if c1 > 0 {
                prefix[c0..n].copy_from_slice(&a1[..c1]);
                div[c0..n].copy_from_slice(&d1[..c1]);
            }
            return;
        }
        if n_alleles <= 4 {
            self.update_small_k::<FWD, T, 4>(rec, n_alleles, init, reset, prefix, div);
        } else if n_alleles <= 8 {
            self.update_small_k::<FWD, T, 8>(rec, n_alleles, init, reset, prefix, div);
        } else if n_alleles <= SMALL_ALPHABET_LIMIT {
            self.update_small_k::<FWD, T, SMALL_ALPHABET_LIMIT>(
                rec, n_alleles, init, reset, prefix, div,
            );
        } else {
            self.update_large::<FWD, T>(rec, n_alleles, marker, prefix, div);
        }
    }

    fn update_small_k<const FWD: bool, T: AlleleCode, const K: usize>(
        &mut self,
        rec: &[T],
        n_alleles: usize,
        init: i32,
        reset: i32,
        prefix: &mut [u32],
        div: &mut [i32],
    ) {
        const PREFETCH_DIST: usize = 24;
        self.ensure_small_capacity(n_alleles);
        let mut p = [init; K];
        let mut c0 = 0usize;
        let n = self.n_haps;
        for i in 0..n {
            if i + PREFETCH_DIST < n {
                let pf_hap = prefix[i + PREFETCH_DIST] as usize;
                prefetch_read(&rec[pf_hap]);
            }
            let hap = prefix[i];
            let allele = rec[hap as usize].as_usize();
            debug_assert!(allele < n_alleles);
            let di = div[i];
            for pj in &mut p {
                *pj = div_ext::<FWD>(*pj, di);
            }
            let pa = p[allele];
            p[allele] = reset;
            if allele == 0 {
                prefix[c0] = hap;
                div[c0] = pa;
                c0 += 1;
            } else {
                self.a[allele].push(hap);
                self.d[allele].push(pa);
            }
        }
        let mut start = c0;
        for al in 1..n_alleles {
            let size = self.a[al].len();
            if size > 0 {
                prefix[start..start + size].copy_from_slice(&self.a[al]);
                div[start..start + size].copy_from_slice(&self.d[al]);
                start += size;
                self.a[al].clear();
                self.d[al].clear();
            }
        }
        debug_assert_eq!(start, n);
    }

    fn update_large<const FWD: bool, T: AlleleCode>(
        &mut self,
        rec: &[T],
        n_alleles: usize,
        marker: i32,
        prefix: &mut [u32],
        div: &mut [i32],
    ) {
        self.ensure_large_capacity(n_alleles);
        self.last_seen[..n_alleles].fill(-1);
        self.counts[..n_alleles].fill(0);
        self.stack.clear();

        let mut global_ext = if FWD { marker + 1 } else { marker - 1 };
        for i in 0..self.n_haps {
            let hap = prefix[i];
            let allele = rec[hap as usize].as_usize();
            debug_assert!(allele < n_alleles);
            self.tmp_al[i] = allele as u32;
            let di = div[i];
            global_ext = div_ext::<FWD>(global_ext, di);
            while let Some(&(_, sd)) = self.stack.last() {
                if if FWD { sd <= di } else { sd >= di } {
                    self.stack.pop();
                } else {
                    break;
                }
            }
            self.stack.push((i as i32, di));

            let last = self.last_seen[allele];
            let val = if last < 0 {
                global_ext
            } else if self.stack.len() >= 2 && self.stack[self.stack.len() - 2].0 <= last {
                di
            } else {
                let pos = self.stack.partition_point(|&(k, _)| k <= last);
                self.stack[pos].1
            };
            self.last_seen[allele] = i as i32;
            self.tmp_d[i] = val;
            self.counts[allele] += 1;
        }

        let mut acc = 0u32;
        for c in &mut self.counts[..n_alleles] {
            let n = *c;
            *c = acc;
            acc += n;
        }
        debug_assert_eq!(acc as usize, self.n_haps);

        for i in 0..self.n_haps {
            let hap = prefix[i];
            let allele = self.tmp_al[i] as usize;
            let pos = self.counts[allele] as usize;
            self.counts[allele] = (pos + 1) as u32;
            self.out_a[pos] = hap;
            self.out_d[pos] = self.tmp_d[i];
        }
        prefix.copy_from_slice(&self.out_a[..self.n_haps]);
        div[..self.n_haps].copy_from_slice(&self.out_d[..self.n_haps]);
    }

}

/// Zero-allocation PBWT prefix-array updater (`beagle5/beagleutil/PbwtUpdater.java`).
#[derive(Debug, Clone)]
pub struct PbwtUpdater {
    n_haps: usize,
    a: Vec<Vec<u32>>,
    a1_buf: Vec<u32>,
}

impl PbwtUpdater {
    pub fn new(n_haps: usize) -> Self {
        let init_alleles = 4usize;
        let cap = (n_haps / 2).max(16);
        Self {
            n_haps,
            a: (0..init_alleles).map(|_| Vec::with_capacity(cap)).collect(),
            a1_buf: vec![0u32; n_haps],
        }
    }

    fn ensure_capacity(&mut self, n_alleles: usize) {
        assert!(n_alleles >= 1, "n_alleles must be >= 1");
        if n_alleles > self.a.len() {
            let cap = (self.n_haps / 4).max(16);
            while self.a.len() < n_alleles {
                self.a.push(Vec::with_capacity(cap));
            }
        }
    }

    pub fn update(&mut self, alleles: &[i32], n_alleles: usize, prefix: &mut [u32]) {
        debug_assert_eq!(alleles.len(), self.n_haps);
        debug_assert_eq!(prefix.len(), self.n_haps);
        assert!(n_alleles >= 1, "n_alleles must be >= 1");
        if n_alleles == 1 {
            return;
        }
        if n_alleles == 2 {
            let n = self.n_haps;
            let a1 = &mut self.a1_buf[..n];
            let mut c0 = 0usize;
            let mut c1 = 0usize;
            for i in 0..n {
                let h = prefix[i];
                let allele = alleles[h as usize];
                debug_assert!(allele == 0 || allele == 1);
                if allele == 0 {
                    prefix[c0] = h;
                    c0 += 1;
                } else {
                    a1[c1] = h;
                    c1 += 1;
                }
            }
            debug_assert_eq!(c0 + c1, n);
            if c1 > 0 {
                prefix[c0..n].copy_from_slice(&a1[..c1]);
            }
            return;
        }
        self.ensure_capacity(n_alleles);
        for &h in prefix.iter() {
            let allele = alleles[h as usize] as usize;
            debug_assert!(allele < n_alleles);
            self.a[allele].push(h);
        }
        let mut start = 0usize;
        for bucket in &mut self.a[..n_alleles] {
            let size = bucket.len();
            if size > 0 {
                prefix[start..start + size].copy_from_slice(bucket);
                start += size;
                bucket.clear();
            }
        }
        debug_assert_eq!(start, self.n_haps);
    }
}

/// Partial PBWT phaser/imputer for single-marker steps (`beagle5/phase/PbwtRecPhaser.java`).
pub struct PbwtRecPhaser<'a> {
    fpd: &'a FixedPhaseData,
    phased_overlap: usize,
    n_targ_haps: usize,
    n_targ_samples: usize,
    n_haps: usize,
    a: Vec<u32>,
    inv_a: Vec<usize>,
    active: Vec<u32>,
    next_active: Vec<u32>,
    pbwt: PbwtUpdater,
}

impl<'a> PbwtRecPhaser<'a> {
    pub fn new(fpd: &'a FixedPhaseData) -> Self {
        let targ_gt = &fpd.stage1_targ_gt;
        let n_targ_haps = targ_gt.n_haps();
        let n_targ_samples = targ_gt.n_samples();
        let n_haps = n_targ_haps + fpd.stage1_ref_gt.as_ref().map_or(0, |r| r.n_haps());
        Self {
            fpd,
            phased_overlap: fpd.stage1_overlap,
            n_targ_haps,
            n_targ_samples,
            n_haps,
            a: (0..n_haps as u32).collect(),
            inv_a: (0..n_haps).collect(),
            active: Vec::with_capacity((n_targ_samples / 2).max(16)),
            next_active: Vec::with_capacity((n_targ_samples / 2).max(16)),
            pbwt: PbwtUpdater::new(n_haps),
        }
    }

    pub fn phase(
        &mut self,
        current_mkr: Option<usize>,
        alleles: &mut [i32],
        next_mkr: usize,
        missing: &mut [bool],
        unph_het: &mut [bool],
        al_cdf: &mut Vec<u32>,
    ) {
        debug_assert_eq!(alleles.len(), self.n_haps);
        debug_assert_eq!(missing.len(), self.n_targ_samples);
        debug_assert_eq!(unph_het.len(), self.n_targ_samples);

        if let Some(cm) = current_mkr {
            let n_al = self.fpd.stage1_targ_gt.markers().n_alleles(cm) as usize;
            self.pbwt.update(alleles, n_al, &mut self.a);
        }
        self.set_alleles(next_mkr, alleles, unph_het, missing, al_cdf);
        if next_mkr >= self.phased_overlap && !self.active.is_empty() {
            self.phase_current(next_mkr, alleles, unph_het);
        }
    }

    fn phase_current(&mut self, marker: usize, alleles: &mut [i32], unph_het: &mut [bool]) {
        for (j, &h) in self.a.iter().enumerate() {
            self.inv_a[h as usize] = j;
        }
        let is_m_haploid = self.fpd.is_stage1_marker_haploid(marker);
        let is_m_fa = self.fpd.is_stage1_marker_female_absent(marker);
        let is_m_all_1n = self.fpd.is_stage1_marker_all_1n(marker);
        let samples = self.fpd.stage1_targ_gt.samples();
        let mut threshold: i32 = 2;
        let mut change_made = true;
        while (threshold > 0 || change_made) && !self.active.is_empty() {
            change_made = false;
            self.next_active.clear();
            let mut active = std::mem::take(&mut self.active);
            for &s_u32 in &active {
                let s = s_u32 as usize;
                let still_active = if unph_het[s] {
                    let phased = self.phase_sample(s, threshold, alleles, unph_het);
                    change_made |= phased;
                    unph_het[s]
                } else {
                    let h1 = s << 1;
                    let h2 = h1 | 1;
                    if is_m_fa && samples.is_female(s) {
                        alleles[h1] = 0;
                        alleles[h2] = 0;
                        false
                    } else if samples.is_site_hemizygous_all1n(s, is_m_haploid, is_m_fa, is_m_all_1n) {
                        if alleles[h1] == -1 || alleles[h2] == -1 {
                            let mut imp =
                                impute_from_neighbors(&self.a, alleles, unph_het, self.inv_a[h1]);
                            if imp < 0 {
                                imp = impute_from_neighbors(
                                    &self.a,
                                    alleles,
                                    unph_het,
                                    self.inv_a[h2],
                                );
                            }
                            if imp >= 0 {
                                alleles[h1] = imp;
                                alleles[h2] = imp;
                                change_made = true;
                            }
                        }
                        alleles[h1] == -1 || alleles[h2] == -1
                    } else {
                        if alleles[h1] == -1 {
                            alleles[h1] =
                                impute_from_neighbors(&self.a, alleles, unph_het, self.inv_a[h1]);
                            change_made |= alleles[h1] >= 0;
                        }
                        if alleles[h2] == -1 {
                            alleles[h2] =
                                impute_from_neighbors(&self.a, alleles, unph_het, self.inv_a[h2]);
                            change_made |= alleles[h2] >= 0;
                        }
                        alleles[h1] == -1 || alleles[h2] == -1
                    }
                };
                if still_active {
                    self.next_active.push(s_u32);
                }
            }
            active.clear();
            self.active = std::mem::take(&mut self.next_active);
            self.next_active = active;
            if !change_made {
                threshold -= 1;
            }
        }
    }

    fn phase_sample(
        &self,
        s: usize,
        threshold: i32,
        alleles: &mut [i32],
        unph_het: &mut [bool],
    ) -> bool {
        let h1 = s << 1;
        let h2 = h1 | 1;
        let a1 = alleles[h1];
        let a2 = alleles[h2];
        debug_assert!(a1 >= 0 && a2 >= 0 && a1 != a2);
        let cnt1 = phase_cnt(&self.a, alleles, unph_het, self.inv_a[h1], a1, a2);
        let cnt2 = phase_cnt(&self.a, alleles, unph_het, self.inv_a[h2], a2, a1);
        let cnt = cnt1 + cnt2;
        if cnt >= threshold {
            unph_het[s] = false;
            return true;
        }
        if cnt <= -threshold {
            alleles[h1] = a2;
            alleles[h2] = a1;
            unph_het[s] = false;
            return true;
        }
        false
    }

    fn set_alleles(
        &mut self,
        m: usize,
        alleles: &mut [i32],
        unph_het: &mut [bool],
        missing: &mut [bool],
        al_cnts: &mut Vec<u32>,
    ) {
        let targ_gt = &self.fpd.stage1_targ_gt;
        let n_alleles = targ_gt.markers().n_alleles(m) as usize;
        let samples = targ_gt.samples();
        let is_m_fa = self.fpd.is_stage1_marker_female_absent(m);
        let is_m_all_1n = self.fpd.is_stage1_marker_all_1n(m);
        let is_m_haploid = self.fpd.is_stage1_marker_haploid(m)
            && (samples.any_hemizygous() || is_m_fa || is_m_all_1n);
        al_cnts.clear();
        al_cnts.resize(n_alleles, 0);
        self.active.clear();
        let can_phase = m >= self.phased_overlap;

        if m >= targ_gt.spliced_overlap_markers()
            && let TargetRow::PackedBed(bytes) = targ_gt.row(m)
        {
            const BED_GT: [(i32, i32); 4] = [(1, 1), (-1, -1), (0, 1), (0, 0)];
            let mut c0 = 0u32;
            let mut c1 = 0u32;
            let full_bytes = self.n_targ_samples >> 2;
            let rem = self.n_targ_samples & 3;
            for (byte_idx, &b) in bytes.iter().enumerate() {
                let count = if byte_idx < full_bytes { 4 } else { rem };
                let base_s = byte_idx << 2;
                let mut raw = b;
                for k in 0..count {
                    let s = base_s + k;
                    let h1 = s << 1;
                    let code = (raw & 0b11) as usize;
                    if is_m_fa && samples.is_female(s) {
                        alleles[h1] = 0;
                        alleles[h1 | 1] = 0;
                        unph_het[s] = false;
                        missing[s] = false;
                        raw >>= 2;
                        continue;
                    }
                    let (a1, a2) = BED_GT[code];
                    alleles[h1] = a1;
                    alleles[h1 | 1] = a2;
                    let is_miss = code == 0b01;
                    let is_het = can_phase && code == 0b10;
                    unph_het[s] = is_het;
                    missing[s] = is_miss;
                    if is_het || is_miss {
                        self.active.push(s as u32);
                    }
                    let wt = if samples.is_site_hemizygous_all1n(s, is_m_haploid, is_m_fa, is_m_all_1n) {
                        1
                    } else {
                        2
                    };
                    if code == 0b00 {
                        c1 += wt;
                    } else if code == 0b10 {
                        c0 += 1;
                        c1 += 1;
                    } else if code == 0b11 {
                        c0 += wt;
                    }
                    raw >>= 2;
                }
            }
            if n_alleles >= 1 {
                al_cnts[0] = c0;
            }
            if n_alleles >= 2 {
                al_cnts[1] = c1;
            }
        } else {
            for s in 0..self.n_targ_samples {
                let h1 = s << 1;
                let h2 = h1 | 1;
                if is_m_fa && samples.is_female(s) {
                    alleles[h1] = 0;
                    alleles[h2] = 0;
                    unph_het[s] = false;
                    missing[s] = false;
                    continue;
                }
                let a1 = targ_gt.allele(m, h1) as i32;
                let a2 = targ_gt.allele(m, h2) as i32;
                alleles[h1] = a1;
                alleles[h2] = a2;
                let is_miss = a1 < 0 || a2 < 0;
                let is_het = can_phase && !is_miss && a1 != a2;
                unph_het[s] = is_het;
                missing[s] = is_miss;
                if is_het || is_miss {
                    self.active.push(s as u32);
                }
                let hemi_m = samples.is_site_hemizygous_all1n(s, is_m_haploid, is_m_fa, is_m_all_1n);
                if a1 >= 0 {
                    al_cnts[a1 as usize] += 1;
                }
                if a2 >= 0 && !hemi_m {
                    al_cnts[a2 as usize] += 1;
                }
            }
        }

        if let Some(ref ref_gt) = self.fpd.stage1_ref_gt {
            for (ref_hap, h) in (self.n_targ_haps..self.n_haps).enumerate() {
                let a = ref_gt.allele(m, ref_hap) as i32;
                alleles[h] = a;
                al_cnts[a as usize] += 1;
            }
        }

        for j in 1..al_cnts.len() {
            al_cnts[j] += al_cnts[j - 1];
        }
    }
}

#[inline]
fn phase_cnt(
    a: &[u32],
    alleles: &[i32],
    unphased_het: &[bool],
    ai: usize,
    a1: i32,
    a2: i32,
) -> i32 {
    let mut cnt = 0i32;
    if ai > 0 {
        let h = a[ai - 1] as usize;
        let s = h >> 1;
        if s >= unphased_het.len() || !unphased_het[s] {
            cnt += cmp_allele(alleles[h], a1, a2);
        }
    }
    if ai + 1 < alleles.len() {
        let h = a[ai + 1] as usize;
        let s = h >> 1;
        if s >= unphased_het.len() || !unphased_het[s] {
            cnt += cmp_allele(alleles[h], a1, a2);
        }
    }
    cnt
}

#[inline]
fn cmp_allele(adj: i32, a1: i32, a2: i32) -> i32 {
    if adj == a1 {
        1
    } else if adj == a2 {
        -1
    } else {
        0
    }
}

#[inline]
fn impute_from_neighbors(
    a: &[u32],
    input_alleles: &[i32],
    unphased_het: &[bool],
    ai: usize,
) -> i32 {
    let mut prev = -1;
    let mut next = -1;
    if ai > 0 {
        let h = a[ai - 1] as usize;
        let s = h >> 1;
        if s >= unphased_het.len() || !unphased_het[s] {
            prev = input_alleles[h];
        }
    }
    if ai + 1 < a.len() {
        let h = a[ai + 1] as usize;
        let s = h >> 1;
        if s >= unphased_het.len() || !unphased_het[s] {
            next = input_alleles[h];
        }
    }
    if prev >= 0 && (prev == next || next < 0) {
        prev
    } else if prev < 0 && next >= 0 {
        next
    } else {
        -1
    }
}

fn store_phasing(targ_gt: &TargetGT, m: usize, alleles: &[i32]) -> BitArray {
    let n_targ_haps = targ_gt.n_haps();
    let bpa = targ_gt.markers().bits_per_allele(m) as usize;
    let mut bits = BitArray::new(n_targ_haps * bpa);
    let mut bit = 0usize;
    for &al in &alleles[..n_targ_haps] {
        let mut mask = 1i32;
        for _ in 0..bpa {
            if (al & mask) == mask {
                bits.set(bit);
            }
            bit += 1;
            mask <<= 1;
        }
    }
    bits
}

#[inline]
fn read_packed_allele(bits: &BitArray, hap: usize, bpa: usize) -> u8 {
    if bpa == 0 {
        return 0;
    }
    let b_start = hap * bpa;
    if bpa == 1 {
        return u8::from(bits.get(b_start));
    }
    if bpa == 8 {
        return bits.read_u8(b_start);
    }
    let mut allele = 0u8;
    for i in 0..bpa {
        if bits.get(b_start + i) {
            allele |= 1u8 << i;
        }
    }
    allele
}

#[inline]
fn impute_missing_pair(alleles: &mut [i32], h1: usize, h2: usize, mut fill: impl FnMut(usize) -> i32) {
    if alleles[h1] == -1 {
        alleles[h1] = fill(h1);
    }
    if alleles[h2] == -1 {
        alleles[h2] = fill(h2);
    }
}

/// Reverse-pass PBWT phaser (`beagle5/phase/RevPbwtPhaser.java`).
pub struct RevPbwtPhaser {
    start: usize,
    end: usize,
    bits_per_allele: Vec<u8>,
    marker_to_bits: Vec<BitArray>,
}

impl RevPbwtPhaser {
    pub fn new(fpd: &FixedPhaseData, start: usize, end: usize, seed: u64) -> Self {
        assert!(start < end && end <= fpd.stage1_targ_gt.n_markers());
        let targ_gt = &fpd.stage1_targ_gt;
        let bits_per_allele: Vec<u8> = (start..end)
            .map(|m| targ_gt.markers().bits_per_allele(m))
            .collect();
        let marker_to_bits = Self::run_phase(fpd, start, end, seed);
        Self {
            start,
            end,
            bits_per_allele,
            marker_to_bits,
        }
    }

    fn run_phase(fpd: &FixedPhaseData, start: usize, end: usize, seed: u64) -> Vec<BitArray> {
        let mut rng = fastrand::Rng::with_seed(seed);
        let overlap = fpd.stage1_overlap;
        let targ_gt = &fpd.stage1_targ_gt;
        let mut rec_phaser = PbwtRecPhaser::new(fpd);
        let mut missing_gt = vec![false; targ_gt.n_samples()];
        let mut unph_het = vec![false; targ_gt.n_samples()];
        let mut alleles = vec![0i32; fpd.n_haps];
        let mut al_cdf = Vec::with_capacity(4);
        let mut marker_to_bits: Vec<Option<BitArray>> = vec![None; end - start];
        let mut last_m: Option<usize> = None;

        for m in (start..end).rev() {
            rec_phaser.phase(last_m, &mut alleles, m, &mut missing_gt, &mut unph_het, &mut al_cdf);
            if m >= overlap {
                Self::finish_phasing(fpd, m, &mut alleles, &mut unph_het, &al_cdf, &mut rng);
            }
            marker_to_bits[m - start] = Some(store_phasing(targ_gt, m, &alleles));
            last_m = Some(m);
        }
        marker_to_bits.into_iter().map(|b| b.unwrap()).collect()
    }

    fn finish_phasing(
        fpd: &FixedPhaseData,
        m: usize,
        alleles: &mut [i32],
        unph_het: &mut [bool],
        allele_cdf: &[u32],
        rng: &mut fastrand::Rng,
    ) {
        let is_m_haploid = fpd.is_stage1_marker_haploid(m);
        let is_m_fa = fpd.is_stage1_marker_female_absent(m);
        let is_m_all_1n = fpd.is_stage1_marker_all_1n(m);
        let samples = fpd.stage1_targ_gt.samples();
        for (s, unph) in unph_het.iter_mut().enumerate() {
            let h1 = s << 1;
            let h2 = h1 | 1;
            if is_m_fa && samples.is_female(s) {
                alleles[h1] = 0;
                alleles[h2] = 0;
                *unph = false;
            } else if *unph {
                if rng.bool() {
                    alleles.swap(h1, h2);
                }
                *unph = false;
            } else if samples.is_site_hemizygous_all1n(s, is_m_haploid, is_m_fa, is_m_all_1n) {
                if alleles[h1] == -1 || alleles[h2] == -1 {
                    let imp = Self::impute_allele(allele_cdf, rng);
                    alleles[h1] = imp;
                    alleles[h2] = imp;
                }
            } else {
                impute_missing_pair(alleles, h1, h2, |_| Self::impute_allele(allele_cdf, rng));
            }
        }
    }

    fn impute_allele(allele_cdf: &[u32], rng: &mut fastrand::Rng) -> i32 {
        let bound = *allele_cdf.last().unwrap_or(&0);
        if bound == 0 {
            return 0;
        }
        let r = rng.u32(0..bound);
        let mut allele = 0usize;
        while r >= allele_cdf[allele] {
            allele += 1;
        }
        allele as i32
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
    pub fn bits_per_allele(&self, marker: usize) -> usize {
        self.bits_per_allele[marker - self.start] as usize
    }

    #[inline]
    pub fn allele(&self, marker: usize, hap: usize) -> u8 {
        let idx = marker - self.start;
        let bpa = self.bits_per_allele[idx] as usize;
        read_packed_allele(&self.marker_to_bits[idx], hap, bpa)
    }
}

/// Forward-pass PBWT phaser backed by `RevPbwtPhaser` (`beagle5/phase/FwdPbwtPhaser.java`).
pub struct FwdPbwtPhaser {
    start: usize,
    end: usize,
    bits_per_allele: Vec<u8>,
    marker_to_bits: Vec<BitArray>,
}

impl FwdPbwtPhaser {
    pub fn new(fpd: &FixedPhaseData, start: usize, end: usize, seed: u64) -> Self {
        assert!(start < end && end <= fpd.stage1_targ_gt.n_markers());
        let targ_gt = &fpd.stage1_targ_gt;
        let bits_per_allele: Vec<u8> = (start..end)
            .map(|m| targ_gt.markers().bits_per_allele(m))
            .collect();
        let marker_to_bits = Self::run_phase(fpd, start, end, seed);
        Self {
            start,
            end,
            bits_per_allele,
            marker_to_bits,
        }
    }

    fn run_phase(fpd: &FixedPhaseData, start: usize, end: usize, seed: u64) -> Vec<BitArray> {
        let overlap = fpd.stage1_overlap;
        let targ_gt = &fpd.stage1_targ_gt;
        let mut rec_phaser = PbwtRecPhaser::new(fpd);
        let rev_pbwt = RevPbwtPhaser::new(fpd, start, end, seed);
        let n_samples = targ_gt.n_samples();
        let mut missing_gt = vec![false; n_samples];
        let mut unph_het = vec![false; n_samples];
        let mut last_het: Vec<Option<usize>> = vec![None; n_samples];
        let mut alleles = vec![0i32; fpd.n_haps];
        let mut al_cdf = Vec::with_capacity(4);
        let mut mkr_to_bits = Vec::with_capacity(end - start);
        let mut last_m: Option<usize> = None;

        for m in start..end {
            rec_phaser.phase(last_m, &mut alleles, m, &mut missing_gt, &mut unph_het, &mut al_cdf);
            if m >= overlap {
                Self::finish_phasing(
                    fpd,
                    &mkr_to_bits,
                    &rev_pbwt,
                    start,
                    m,
                    &mut alleles,
                    &last_het,
                    &mut unph_het,
                );
            }
            mkr_to_bits.push(store_phasing(targ_gt, m, &alleles));
            Self::update_last_het(&alleles, &missing_gt, &mut last_het, m);
            last_m = Some(m);
        }
        mkr_to_bits
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_phasing(
        fpd: &FixedPhaseData,
        marker_to_bits: &[BitArray],
        rev_pbwt: &RevPbwtPhaser,
        start: usize,
        m: usize,
        alleles: &mut [i32],
        last_het: &[Option<usize>],
        unph_het: &mut [bool],
    ) {
        let is_m_haploid = fpd.is_stage1_marker_haploid(m);
        let is_m_fa = fpd.is_stage1_marker_female_absent(m);
        let is_m_all_1n = fpd.is_stage1_marker_all_1n(m);
        let samples = fpd.stage1_targ_gt.samples();
        for (s, unph) in unph_het.iter_mut().enumerate() {
            let h1 = s << 1;
            let h2 = h1 | 1;
            if is_m_fa && samples.is_female(s) {
                alleles[h1] = 0;
                alleles[h2] = 0;
                *unph = false;
            } else if *unph {
                if let Some(ph) = last_het[s] {
                    let a1 = rev_pbwt.allele(ph, h1);
                    let a2 = rev_pbwt.allele(ph, h2);
                    let b1 = rev_pbwt.allele(m, h1);
                    let b2 = rev_pbwt.allele(m, h2);
                    let rev_same_phase = (a1 < a2) == (b1 < b2);
                    let bpa = rev_pbwt.bits_per_allele(ph);
                    let c1 = read_packed_allele(&marker_to_bits[ph - start], h1, bpa);
                    let c2 = read_packed_allele(&marker_to_bits[ph - start], h2, bpa);
                    let fwd_same_phase = (c1 < c2) == (alleles[h1] < alleles[h2]);
                    if rev_same_phase != fwd_same_phase {
                        alleles.swap(h1, h2);
                    }
                }
                *unph = false;
            } else if samples.is_site_hemizygous_all1n(s, is_m_haploid, is_m_fa, is_m_all_1n) {
                if alleles[h1] == -1 || alleles[h2] == -1 {
                    let imp = Self::impute_allele(marker_to_bits, rev_pbwt, start, last_het[s], m, h1);
                    alleles[h1] = imp;
                    alleles[h2] = imp;
                }
            } else {
                impute_missing_pair(alleles, h1, h2, |hap| {
                    Self::impute_allele(marker_to_bits, rev_pbwt, start, last_het[s], m, hap)
                });
            }
        }
    }

    fn impute_allele(
        marker_to_bits: &[BitArray],
        rev_pbwt: &RevPbwtPhaser,
        start: usize,
        last_het: Option<usize>,
        m: usize,
        hap: usize,
    ) -> i32 {
        let Some(lh) = last_het else {
            return rev_pbwt.allele(m, hap) as i32;
        };
        let comp_hap = hap ^ 1;
        let a1 = rev_pbwt.allele(lh, hap);
        let a2 = rev_pbwt.allele(lh, comp_hap);
        let bpa = rev_pbwt.bits_per_allele(lh);
        let b1 = read_packed_allele(&marker_to_bits[lh - start], hap, bpa);
        let b2 = read_packed_allele(&marker_to_bits[lh - start], comp_hap, bpa);
        if (a1 < a2) == (b1 < b2) {
            rev_pbwt.allele(m, hap) as i32
        } else {
            rev_pbwt.allele(m, comp_hap) as i32
        }
    }

    fn update_last_het(alleles: &[i32], missing_gt: &[bool], last_het: &mut [Option<usize>], m: usize) {
        for (s, &is_miss) in missing_gt.iter().enumerate() {
            let h1 = s << 1;
            let h2 = h1 | 1;
            if !is_miss && alleles[h1] != alleles[h2] {
                last_het[s] = Some(m);
            }
        }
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
    pub fn allele(&self, marker: usize, hap: usize) -> u8 {
        let idx = marker - self.start;
        read_packed_allele(&self.marker_to_bits[idx], hap, self.bits_per_allele[idx] as usize)
    }
}

/// Parallel initial PBWT phaser for Stage 1 markers (`beagle5/phase/PbwtPhaser.java`).
pub struct PbwtPhaser {
    start: usize,
    end: usize,
    fwd_pbwt: FwdPbwtPhaser,
}

struct SampleIndices {
    miss_indices: Vec<usize>,
    het_indices: Vec<usize>,
}

impl PbwtPhaser {
    fn new(fpd: &FixedPhaseData, start: usize, end: usize, seed: u64) -> Self {
        let fwd_pbwt = FwdPbwtPhaser::new(fpd, start, end, seed);
        Self {
            start,
            end,
            fwd_pbwt,
        }
    }

    pub fn init_phase(fpd: &FixedPhaseData, seed: u64) -> Vec<SamplePhase> {
        let _prof = crate::core::profiler::guard_pbwt_init();
        let ppa = Self::pbwt_phasers(fpd, seed);
        let n_samples = fpd.stage1_targ_gt.n_samples();
        const SAMPLE_PHASE_BATCH: usize = 64;
        let step_size = SAMPLE_PHASE_BATCH.min(n_samples).max(1);
        let n_steps = n_samples.div_ceil(step_size);

        let batches: Vec<Vec<SamplePhase>> = (0..n_steps)
            .into_par_iter()
            .map(|step| Self::set_sample_phase_batch(fpd, &ppa, step, step_size))
            .collect();

        let mut phase = Vec::with_capacity(n_samples);
        for batch in batches {
            phase.extend(batch);
        }
        phase
    }

    fn set_sample_phase_batch(
        fpd: &FixedPhaseData,
        ppa: &[PbwtPhaser],
        step: usize,
        step_size: usize,
    ) -> Vec<SamplePhase> {
        let gt = &fpd.stage1_targ_gt;
        let n_markers = gt.n_markers();
        let s_start = step * step_size;
        let s_end = (s_start + step_size).min(gt.n_samples());
        let indices = Self::sample_indices(fpd, s_start, s_end);

        let mut overlap_end = 0usize;
        let mut haps = vec![vec![0u8; n_markers]; (s_end - s_start) << 1];
        ppa[0].copy_haps(&mut haps, &indices, overlap_end, s_start, s_end);
        for j in 1..ppa.len() {
            overlap_end = ppa[j - 1].end;
            ppa[j].copy_haps(&mut haps, &indices, overlap_end, s_start, s_end);
        }

        let mut out = Vec::with_capacity(s_end - s_start);
        for s in s_start..s_end {
            let ss = s - s_start;
            let hh1 = ss << 1;
            let hh2 = hh1 | 1;
            out.push(SamplePhase::new_with_region_masks(
                s,
                gt.markers_arc().clone(),
                fpd.stage1_map.gen_pos(),
                &haps[hh1],
                &haps[hh2],
                &indices[ss].het_indices,
                &indices[ss].miss_indices,
                fpd.stage1_haploid_mask.as_ref(),
                fpd.stage1_female_absent_mask.as_ref(),
            ));
        }
        out
    }

    fn copy_haps(
        &self,
        haps: &mut [Vec<u8>],
        indices: &[SampleIndices],
        overlap_end: usize,
        s_start: usize,
        s_end: usize,
    ) {
        let copy_start = self.start.midpoint(overlap_end);
        let mut flipped = vec![false; s_end - s_start];
        if self.start > 0 {
            for s in s_start..s_end {
                let ss = s - s_start;
                let hh1 = ss << 1;
                let hh2 = hh1 | 1;
                if let Some(align_het) = Self::alignment_het(
                    &indices[ss].het_indices,
                    self.start,
                    copy_start,
                    overlap_end,
                ) && self.switch_hap_labels(s, &haps[hh1], &haps[hh2], align_het)
                {
                    flipped[ss] = true;
                }
            }
        }
        for m in copy_start..self.end {
            for s in s_start..s_end {
                let ss = s - s_start;
                let h1 = s << 1;
                let h2 = h1 | 1;
                let hh1 = ss << 1;
                let hh2 = hh1 | 1;
                if flipped[ss] {
                    haps[hh1][m] = self.fwd_pbwt.allele(m, h2);
                    haps[hh2][m] = self.fwd_pbwt.allele(m, h1);
                } else {
                    haps[hh1][m] = self.fwd_pbwt.allele(m, h1);
                    haps[hh2][m] = self.fwd_pbwt.allele(m, h2);
                }
            }
        }
    }

    fn alignment_het(
        het_list: &[usize],
        start: usize,
        copy_start: usize,
        overlap_end: usize,
    ) -> Option<usize> {
        if het_list.is_empty() {
            return None;
        }
        let mut idx = het_list.partition_point(|&x| x < copy_start);
        if idx == het_list.len() || (het_list[idx] >= overlap_end && idx > 0) {
            idx -= 1;
        }
        let het = het_list[idx];
        if start <= het && het < overlap_end {
            Some(het)
        } else {
            None
        }
    }

    fn switch_hap_labels(&self, sample: usize, hap1: &[u8], hap2: &[u8], align_het: usize) -> bool {
        let h1 = sample << 1;
        let h2 = h1 | 1;
        let a1 = hap1[align_het];
        let a2 = hap2[align_het];
        let b1 = self.fwd_pbwt.allele(align_het, h1);
        let b2 = self.fwd_pbwt.allele(align_het, h2);
        a1 == b2 && a2 == b1
    }

    fn pbwt_phasers(fpd: &FixedPhaseData, seed: u64) -> Vec<PbwtPhaser> {
        let windows = Self::hi_freq_windows(fpd);
        windows
            .into_par_iter()
            .enumerate()
            .map(|(j, (start, end))| PbwtPhaser::new(fpd, start, end, seed.wrapping_add(j as u64)))
            .collect()
    }

    fn hi_freq_windows(fpd: &FixedPhaseData) -> Vec<(usize, usize)> {
        const OVERLAP_CM: f64 = 0.5;
        const ADVANCE_CM: f64 = 1.25;
        let gen_pos = fpd.stage1_map.gen_pos();
        let n_markers = gen_pos.len();
        let total_cm = gen_pos[n_markers - 1] - gen_pos[0];
        let est_windows = ((total_cm / ADVANCE_CM).ceil() as usize).max(1) + 1;
        let mut windows = Vec::with_capacity(est_windows);
        let mut from = 0usize;
        let mut to = gen_pos.partition_point(|&x| x <= gen_pos[from] + ADVANCE_CM);
        while to < n_markers {
            windows.push((from, to));
            from = gen_pos.partition_point(|&x| x < gen_pos[to] - OVERLAP_CM);
            to = gen_pos.partition_point(|&x| x <= gen_pos[to] + ADVANCE_CM);
        }
        debug_assert_eq!(to, n_markers);
        windows.push((from, to));
        windows
    }

    fn sample_indices(fpd: &FixedPhaseData, s_start: usize, s_end: usize) -> Vec<SampleIndices> {
        let gt = &fpd.stage1_targ_gt;
        let overlap = fpd.stage1_overlap;
        let n_markers = gt.n_markers();
        let len = s_end - s_start;
        let mut miss_indices = vec![Vec::new(); len];
        let mut het_indices = vec![Vec::new(); len];
        let is_mixed_hap = !fpd.stage1_all_haploid && fpd.stage1_haploid_mask.is_some();
        let mut not_first_het: Vec<bool> = (s_start..s_end)
            .map(|s| is_mixed_hap && gt.samples().is_hemizygous(s))
            .collect();

        for m in 0..n_markers {
            for s in s_start..s_end {
                let ss = s - s_start;
                let eff_ov = if fpd.unphase_hemi_stage1_overlap && gt.samples().is_hemizygous(s) {
                    0
                } else {
                    overlap
                };
                let h1 = s << 1;
                let a1 = gt.allele(m, h1);
                let a2 = gt.allele(m, h1 | 1);
                if a1 < 0 || a2 < 0 {
                    miss_indices[ss].push(m);
                } else if a1 != a2 {
                    if m >= eff_ov && not_first_het[ss] {
                        het_indices[ss].push(m);
                    } else {
                        not_first_het[ss] = true;
                    }
                }
            }
        }

        miss_indices
            .into_iter()
            .zip(het_indices)
            .map(|(miss_indices, het_indices)| SampleIndices {
                miss_indices,
                het_indices,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_div_update<const FWD: bool>(
        rec: &[u32],
        n_alleles: usize,
        marker: i32,
        prefix: &mut [u32],
        div: &mut [i32],
    ) {
        let mut a = vec![Vec::new(); n_alleles];
        let mut d = vec![Vec::new(); n_alleles];
        let mut p = vec![if FWD { marker + 1 } else { marker - 1 }; n_alleles];
        for i in 0..prefix.len() {
            let hap = prefix[i];
            let al = rec[hap as usize] as usize;
            let di = div[i];
            for pj in &mut p {
                if (FWD && di > *pj) || (!FWD && di < *pj) {
                    *pj = di;
                }
            }
            a[al].push(hap);
            d[al].push(p[al]);
            p[al] = if FWD { i32::MIN } else { i32::MAX };
        }
        let mut start = 0;
        for al in 0..n_alleles {
            let len = a[al].len();
            if len > 0 {
                prefix[start..start + len].copy_from_slice(&a[al]);
                div[start..start + len].copy_from_slice(&d[al]);
                start += len;
            }
        }
    }

    #[test]
    fn pbwt_div_updater_large_alphabet_matches_naive_bit_exact() {
        let n_haps = 250usize;
        let mut rng = fastrand::Rng::with_seed(4242);
        for &n_alleles in &[17usize, 64, 180] {
            let mut pbwt = PbwtDivUpdater::new(n_haps);
            let mut a_fast: Vec<u32> = (0..n_haps as u32).collect();
            let mut d_fast = vec![0i32; n_haps + 1];
            let mut a_ref = a_fast.clone();
            let mut d_ref = d_fast.clone();

            for step in 0..12 {
                let rec: Vec<u32> = (0..n_haps)
                    .map(|_| rng.usize(0..n_alleles) as u32)
                    .collect();
                pbwt.fwd_update(&rec, n_alleles, step, &mut a_fast, &mut d_fast);
                naive_div_update::<true>(&rec, n_alleles, step, &mut a_ref, &mut d_ref);
                assert_eq!(a_fast, a_ref, "fwd prefix mismatch n_alleles={n_alleles}");
                assert_eq!(d_fast, d_ref, "fwd div mismatch n_alleles={n_alleles}");
            }

            let mut b_fast: Vec<u32> = (0..n_haps as u32).collect();
            let mut bd_fast = vec![11i32; n_haps + 1];
            let mut b_ref = b_fast.clone();
            let mut bd_ref = bd_fast.clone();
            for step in (0..12).rev() {
                let rec: Vec<u32> = (0..n_haps)
                    .map(|_| rng.usize(0..n_alleles) as u32)
                    .collect();
                pbwt.bwd_update(&rec, n_alleles, step, &mut b_fast, &mut bd_fast);
                naive_div_update::<false>(&rec, n_alleles, step, &mut b_ref, &mut bd_ref);
                assert_eq!(b_fast, b_ref, "bwd prefix mismatch n_alleles={n_alleles}");
                assert_eq!(bd_fast, bd_ref, "bwd div mismatch n_alleles={n_alleles}");
            }
        }
    }

    #[test]
    fn pbwt_div_updater_all_alphabets_and_u16_match_naive_bit_exact() {
        let n_haps = 250usize;
        let mut rng = fastrand::Rng::with_seed(98765);
        for &n_alleles in &[1usize, 2, 5, 16, 32, 100] {
            let mut pbwt_u32 = PbwtDivUpdater::new(n_haps);
            let mut pbwt_u16 = PbwtDivUpdater::new(n_haps);
            let mut a32: Vec<u32> = (0..n_haps as u32).collect();
            let mut d32 = vec![0i32; n_haps + 1];
            let mut a16 = a32.clone();
            let mut d16 = d32.clone();
            let mut a_ref = a32.clone();
            let mut d_ref = d32.clone();

            for step in 0..10 {
                let rec_u32: Vec<u32> = (0..n_haps)
                    .map(|_| rng.usize(0..n_alleles) as u32)
                    .collect();
                let rec_u16: Vec<u16> = rec_u32.iter().map(|&v| v as u16).collect();
                pbwt_u32.fwd_update(&rec_u32, n_alleles, step, &mut a32, &mut d32);
                pbwt_u16.fwd_update_u16(&rec_u16, n_alleles, step, &mut a16, &mut d16);
                naive_div_update::<true>(&rec_u32, n_alleles, step, &mut a_ref, &mut d_ref);
                assert_eq!(a32, a_ref, "fwd u32 prefix n_alleles={n_alleles}");
                assert_eq!(d32, d_ref, "fwd u32 div n_alleles={n_alleles}");
                assert_eq!(a16, a_ref, "fwd u16 prefix n_alleles={n_alleles}");
                assert_eq!(d16, d_ref, "fwd u16 div n_alleles={n_alleles}");
            }

            let mut b32: Vec<u32> = (0..n_haps as u32).collect();
            let mut bd32 = vec![9i32; n_haps + 1];
            let mut b16 = b32.clone();
            let mut bd16 = bd32.clone();
            let mut b_ref = b32.clone();
            let mut bd_ref = bd32.clone();

            for step in (0..10).rev() {
                let rec_u32: Vec<u32> = (0..n_haps)
                    .map(|_| rng.usize(0..n_alleles) as u32)
                    .collect();
                let rec_u16: Vec<u16> = rec_u32.iter().map(|&v| v as u16).collect();
                pbwt_u32.bwd_update(&rec_u32, n_alleles, step, &mut b32, &mut bd32);
                pbwt_u16.bwd_update_u16(&rec_u16, n_alleles, step, &mut b16, &mut bd16);
                naive_div_update::<false>(&rec_u32, n_alleles, step, &mut b_ref, &mut bd_ref);
                assert_eq!(b32, b_ref, "bwd u32 prefix n_alleles={n_alleles}");
                assert_eq!(bd32, bd_ref, "bwd u32 div n_alleles={n_alleles}");
                assert_eq!(b16, b_ref, "bwd u16 prefix n_alleles={n_alleles}");
                assert_eq!(bd16, bd_ref, "bwd u16 div n_alleles={n_alleles}");
            }
        }
    }
}
