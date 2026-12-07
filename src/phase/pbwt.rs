//! Zero-allocation PBWT prefix/divergence updaters and PBWT initial phasers,
//! matching `beagle5/beagleutil/{PbwtDivUpdater,PbwtUpdater}.java` and
//! `beagle5/phase/{PbwtRecPhaser,RevPbwtPhaser,FwdPbwtPhaser,PbwtPhaser}.java`.

use crate::phase::fixed_phase_data::FixedPhaseData;
use crate::phase::phase_data::SamplePhase;
use crate::core::{BeagleRng, BitArray, TargetGT, TargetRow};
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
#[derive(Debug, Clone)]
pub struct PbwtDivUpdater {
    n_haps: usize,
    a: Vec<Vec<u32>>,
    d: Vec<Vec<i32>>,
    p: Vec<i32>,
    // Large-alphabet O(n_haps) scratch buffers (allocated lazily only if n_alleles > 16)
    last_seen: Vec<i32>,
    counts: Vec<u32>,
    tmp_al: Vec<u32>,
    tmp_d: Vec<i32>,
    out_a: Vec<u32>,
    out_d: Vec<i32>,
    stack: Vec<(i32, i32)>,
}

impl PbwtDivUpdater {
    pub fn new(n_haps: usize) -> Self {
        let init_alleles = 4usize;
        let cap = (n_haps / 2).max(16);
        Self {
            n_haps,
            a: (0..init_alleles).map(|_| Vec::with_capacity(cap)).collect(),
            d: (0..init_alleles).map(|_| Vec::with_capacity(cap)).collect(),
            p: vec![0; init_alleles],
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
            self.p.resize(n_alleles, 0);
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
        self.fwd_update_codes(rec, n_alleles, marker, prefix, div);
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
        self.fwd_update_codes(rec, n_alleles, marker, prefix, div);
    }

    fn fwd_update_codes<T: AlleleCode>(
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
        if n_alleles == 1 {
            div[0] = div[0].max(marker + 1);
            return;
        }
        if n_alleles == 2 {
            let mut p0 = marker + 1;
            let mut p1 = marker + 1;
            let (a0_s, a1_s) = self.a[..2].split_at_mut(1);
            let (d0_s, d1_s) = self.d[..2].split_at_mut(1);
            let a0 = &mut a0_s[0];
            let a1 = &mut a1_s[0];
            let d0 = &mut d0_s[0];
            let d1 = &mut d1_s[0];
            for i in 0..self.n_haps {
                let hap = prefix[i];
                let allele = rec[hap as usize].as_usize();
                debug_assert!(allele < 2);
                let di = div[i];
                p0 = p0.max(di);
                p1 = p1.max(di);
                if allele == 0 {
                    a0.push(hap);
                    d0.push(p0);
                    p0 = i32::MIN;
                } else {
                    a1.push(hap);
                    d1.push(p1);
                    p1 = i32::MIN;
                }
            }
            self.copy_back_and_clear(2, prefix, div);
            return;
        }
        if n_alleles <= SMALL_ALPHABET_LIMIT {
            self.ensure_small_capacity(n_alleles);
            let mut p = [marker + 1; SMALL_ALPHABET_LIMIT];

            for i in 0..self.n_haps {
                let hap = prefix[i];
                let allele = rec[hap as usize].as_usize();
                debug_assert!(allele < n_alleles);
                let di = div[i];
                for pj in &mut p[..n_alleles] {
                    if di > *pj {
                        *pj = di;
                    }
                }
                self.a[allele].push(hap);
                self.d[allele].push(p[allele]);
                p[allele] = i32::MIN;
            }
            self.copy_back_and_clear(n_alleles, prefix, div);
        } else {
            self.fwd_update_large(rec, n_alleles, marker, prefix, div);
        }
    }

    fn fwd_update_large<T: AlleleCode>(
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

        let mut global_max = marker + 1;
        for i in 0..self.n_haps {
            let hap = prefix[i];
            let allele = rec[hap as usize].as_usize();
            debug_assert!(allele < n_alleles);
            self.tmp_al[i] = allele as u32;
            let di = div[i];
            if di > global_max {
                global_max = di;
            }
            while let Some(&(_, sd)) = self.stack.last() {
                if sd <= di {
                    self.stack.pop();
                } else {
                    break;
                }
            }
            self.stack.push((i as i32, di));

            let last = self.last_seen[allele];
            let val = if last < 0 {
                global_max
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

    /// Backward PBWT update using pre-allocated internal scratch buffers (zero heap allocations).
    pub fn bwd_update(
        &mut self,
        rec: &[u32],
        n_alleles: usize,
        marker: i32,
        prefix: &mut [u32],
        div: &mut [i32],
    ) {
        self.bwd_update_codes(rec, n_alleles, marker, prefix, div);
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
        self.bwd_update_codes(rec, n_alleles, marker, prefix, div);
    }

    fn bwd_update_codes<T: AlleleCode>(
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
        if n_alleles == 1 {
            div[0] = div[0].min(marker - 1);
            return;
        }
        if n_alleles == 2 {
            let mut p0 = marker - 1;
            let mut p1 = marker - 1;
            let (a0_s, a1_s) = self.a[..2].split_at_mut(1);
            let (d0_s, d1_s) = self.d[..2].split_at_mut(1);
            let a0 = &mut a0_s[0];
            let a1 = &mut a1_s[0];
            let d0 = &mut d0_s[0];
            let d1 = &mut d1_s[0];
            for i in 0..self.n_haps {
                let hap = prefix[i];
                let allele = rec[hap as usize].as_usize();
                debug_assert!(allele < 2);
                let di = div[i];
                p0 = p0.min(di);
                p1 = p1.min(di);
                if allele == 0 {
                    a0.push(hap);
                    d0.push(p0);
                    p0 = i32::MAX;
                } else {
                    a1.push(hap);
                    d1.push(p1);
                    p1 = i32::MAX;
                }
            }
            self.copy_back_and_clear(2, prefix, div);
            return;
        }
        if n_alleles <= SMALL_ALPHABET_LIMIT {
            self.ensure_small_capacity(n_alleles);
            let mut p = [marker - 1; SMALL_ALPHABET_LIMIT];

            for i in 0..self.n_haps {
                let hap = prefix[i];
                let allele = rec[hap as usize].as_usize();
                debug_assert!(allele < n_alleles);
                let di = div[i];
                for pj in &mut p[..n_alleles] {
                    if di < *pj {
                        *pj = di;
                    }
                }
                self.a[allele].push(hap);
                self.d[allele].push(p[allele]);
                p[allele] = i32::MAX;
            }
            self.copy_back_and_clear(n_alleles, prefix, div);
        } else {
            self.bwd_update_large(rec, n_alleles, marker, prefix, div);
        }
    }

    fn bwd_update_large<T: AlleleCode>(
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

        let mut global_min = marker - 1;
        for i in 0..self.n_haps {
            let hap = prefix[i];
            let allele = rec[hap as usize].as_usize();
            debug_assert!(allele < n_alleles);
            self.tmp_al[i] = allele as u32;
            let di = div[i];
            if di < global_min {
                global_min = di;
            }
            while let Some(&(_, sd)) = self.stack.last() {
                if sd >= di {
                    self.stack.pop();
                } else {
                    break;
                }
            }
            self.stack.push((i as i32, di));

            let last = self.last_seen[allele];
            let val = if last < 0 {
                global_min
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

    #[inline]
    fn copy_back_and_clear(&mut self, n_alleles: usize, prefix: &mut [u32], div: &mut [i32]) {
        let mut start = 0usize;
        for al in 0..n_alleles {
            let size = self.a[al].len();
            if size > 0 {
                prefix[start..start + size].copy_from_slice(&self.a[al]);
                div[start..start + size].copy_from_slice(&self.d[al]);
                start += size;
                self.a[al].clear();
                self.d[al].clear();
            }
        }
        debug_assert_eq!(start, self.n_haps);
    }
}

/// Zero-allocation PBWT prefix-array updater (`beagle5/beagleutil/PbwtUpdater.java`).
#[derive(Debug, Clone)]
pub struct PbwtUpdater {
    n_haps: usize,
    a: Vec<Vec<u32>>,
}

impl PbwtUpdater {
    pub fn new(n_haps: usize) -> Self {
        let init_alleles = 4usize;
        let cap = (n_haps / 2).max(16);
        Self {
            n_haps,
            a: (0..init_alleles).map(|_| Vec::with_capacity(cap)).collect(),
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
            let (a0_s, a1_s) = self.a[..2].split_at_mut(1);
            let a0 = &mut a0_s[0];
            let a1 = &mut a1_s[0];
            for &h in prefix.iter() {
                let allele = alleles[h as usize];
                debug_assert!(allele == 0 || allele == 1);
                if allele == 0 {
                    a0.push(h);
                } else {
                    a1.push(h);
                }
            }
            let len0 = a0.len();
            if len0 > 0 {
                prefix[..len0].copy_from_slice(a0);
                a0.clear();
            }
            let len1 = a1.len();
            if len1 > 0 {
                prefix[len0..len0 + len1].copy_from_slice(a1);
                a1.clear();
            }
            debug_assert_eq!(len0 + len1, self.n_haps);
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
        al_cdf: &mut Vec<i32>,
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
            self.phase_current(alleles, unph_het);
        }
    }

    fn phase_current(&mut self, alleles: &mut [i32], unph_het: &mut [bool]) {
        for (j, &h) in self.a.iter().enumerate() {
            self.inv_a[h as usize] = j;
        }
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
        al_cnts: &mut Vec<i32>,
    ) {
        let targ_gt = &self.fpd.stage1_targ_gt;
        let n_alleles = targ_gt.markers().n_alleles(m) as usize;
        al_cnts.clear();
        al_cnts.resize(n_alleles, 0);
        self.active.clear();
        let can_phase = m >= self.phased_overlap;

        if m >= targ_gt.spliced_overlap_markers()
            && let TargetRow::PackedBed(bytes) = targ_gt.row(m)
        {
            const BED_GT: [(i32, i32); 4] = [(1, 1), (-1, -1), (0, 1), (0, 0)];
            let mut c0 = 0i32;
            let mut c1 = 0i32;
            let full_bytes = self.n_targ_samples >> 2;
            for (byte_idx, &b) in bytes[..full_bytes].iter().enumerate() {
                let base_s = byte_idx << 2;
                let mut raw = b;
                for k in 0..4usize {
                    let s = base_s + k;
                    let h1 = s << 1;
                    let code = (raw & 0b11) as usize;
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
                    if code == 0b00 {
                        c1 += 2;
                    } else if code == 0b10 {
                        c0 += 1;
                        c1 += 1;
                    } else if code == 0b11 {
                        c0 += 2;
                    }
                    raw >>= 2;
                }
            }
            let rem = self.n_targ_samples & 3;
            if rem > 0 {
                let base_s = full_bytes << 2;
                let mut raw = bytes[full_bytes];
                for k in 0..rem {
                    let s = base_s + k;
                    let h1 = s << 1;
                    let code = (raw & 0b11) as usize;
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
                    if code == 0b00 {
                        c1 += 2;
                    } else if code == 0b10 {
                        c0 += 1;
                        c1 += 1;
                    } else if code == 0b11 {
                        c0 += 2;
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
                if a1 >= 0 {
                    al_cnts[a1 as usize] += 1;
                }
                if a2 >= 0 {
                    al_cnts[a2 as usize] += 1;
                }
            }
        }

        if let Some(ref ref_gt) = self.fpd.stage1_ref_gt {
            let mut ref_hap = 0usize;
            let mut h1 = self.n_targ_haps;
            while h1 < self.n_haps {
                let h2 = h1 | 1;
                let a1 = ref_gt.allele(m, ref_hap) as i32;
                ref_hap += 1;
                let a2 = ref_gt.allele(m, ref_hap) as i32;
                ref_hap += 1;
                alleles[h1] = a1;
                alleles[h2] = a2;
                al_cnts[a1 as usize] += 1;
                al_cnts[a2 as usize] += 1;
                h1 += 2;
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
        return bits.get_as_int(b_start);
    }
    let mut allele = 0u8;
    for i in 0..bpa {
        if bits.get(b_start + i) {
            allele |= 1u8 << i;
        }
    }
    allele
}

/// Reverse-pass PBWT phaser (`beagle5/phase/RevPbwtPhaser.java`).
pub struct RevPbwtPhaser {
    start: usize,
    end: usize,
    bits_per_allele: Vec<u8>,
    marker_to_bits: Vec<BitArray>,
}

impl RevPbwtPhaser {
    pub fn new(fpd: &FixedPhaseData, start: usize, end: usize, seed: i64) -> Self {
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

    fn run_phase(fpd: &FixedPhaseData, start: usize, end: usize, seed: i64) -> Vec<BitArray> {
        let mut rng = BeagleRng::new(seed, fpd.config.use_java_rng());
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
                Self::finish_phasing(&mut alleles, &mut unph_het, &al_cdf, &mut rng);
            }
            marker_to_bits[m - start] = Some(store_phasing(targ_gt, m, &alleles));
            last_m = Some(m);
        }
        marker_to_bits.into_iter().map(|b| b.unwrap()).collect()
    }

    fn finish_phasing(
        alleles: &mut [i32],
        unph_het: &mut [bool],
        allele_cdf: &[i32],
        rng: &mut BeagleRng,
    ) {
        for (s, unph) in unph_het.iter_mut().enumerate() {
            let h1 = s << 1;
            let h2 = h1 | 1;
            if *unph {
                if rng.next_bool() {
                    alleles.swap(h1, h2);
                }
                *unph = false;
            } else {
                if alleles[h1] == -1 {
                    alleles[h1] = Self::impute_allele(allele_cdf, rng);
                }
                if alleles[h2] == -1 {
                    alleles[h2] = Self::impute_allele(allele_cdf, rng);
                }
            }
        }
    }

    fn impute_allele(allele_cdf: &[i32], rng: &mut BeagleRng) -> i32 {
        let bound = *allele_cdf.last().unwrap_or(&0);
        if bound == 0 {
            return 0;
        }
        let r = rng.next_int(bound);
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
    pub fn new(fpd: &FixedPhaseData, start: usize, end: usize, seed: i64) -> Self {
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

    fn run_phase(fpd: &FixedPhaseData, start: usize, end: usize, seed: i64) -> Vec<BitArray> {
        let overlap = fpd.stage1_overlap;
        let targ_gt = &fpd.stage1_targ_gt;
        let mut rec_phaser = PbwtRecPhaser::new(fpd);
        let rev_pbwt = RevPbwtPhaser::new(fpd, start, end, seed);
        let n_samples = targ_gt.n_samples();
        let mut missing_gt = vec![false; n_samples];
        let mut unph_het = vec![false; n_samples];
        let mut last_het = vec![-1i32; n_samples];
        let mut alleles = vec![0i32; fpd.n_haps];
        let mut al_cdf = Vec::with_capacity(4);
        let mut mkr_to_bits = Vec::with_capacity(end - start);
        let mut last_m: Option<usize> = None;

        for m in start..end {
            rec_phaser.phase(last_m, &mut alleles, m, &mut missing_gt, &mut unph_het, &mut al_cdf);
            if m >= overlap {
                Self::finish_phasing(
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

    fn finish_phasing(
        marker_to_bits: &[BitArray],
        rev_pbwt: &RevPbwtPhaser,
        start: usize,
        m: usize,
        alleles: &mut [i32],
        last_het: &[i32],
        unph_het: &mut [bool],
    ) {
        for (s, unph) in unph_het.iter_mut().enumerate() {
            let h1 = s << 1;
            let h2 = h1 | 1;
            if *unph {
                let prev_het = last_het[s];
                if prev_het >= 0 {
                    let ph = prev_het as usize;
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
            } else {
                if alleles[h1] == -1 {
                    alleles[h1] = Self::impute_allele(marker_to_bits, rev_pbwt, start, last_het[s], m, h1);
                }
                if alleles[h2] == -1 {
                    alleles[h2] = Self::impute_allele(marker_to_bits, rev_pbwt, start, last_het[s], m, h2);
                }
            }
        }
    }

    fn impute_allele(
        marker_to_bits: &[BitArray],
        rev_pbwt: &RevPbwtPhaser,
        start: usize,
        last_het: i32,
        m: usize,
        hap: usize,
    ) -> i32 {
        if last_het < 0 {
            return rev_pbwt.allele(m, hap) as i32;
        }
        let lh = last_het as usize;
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

    fn update_last_het(alleles: &[i32], missing_gt: &[bool], last_het: &mut [i32], m: usize) {
        for (s, &is_miss) in missing_gt.iter().enumerate() {
            let h1 = s << 1;
            let h2 = h1 | 1;
            if !is_miss && alleles[h1] != alleles[h2] {
                last_het[s] = m as i32;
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
    fn new(fpd: &FixedPhaseData, start: usize, end: usize, seed: i64) -> Self {
        let fwd_pbwt = FwdPbwtPhaser::new(fpd, start, end, seed);
        Self {
            start,
            end,
            fwd_pbwt,
        }
    }

    pub fn init_phase(fpd: &FixedPhaseData, seed: i64) -> Vec<SamplePhase> {
        let _prof = crate::core::profiler::guard_pbwt_init();
        let ppa = Self::pbwt_phasers(fpd, seed);
        let n_samples = fpd.stage1_targ_gt.n_samples();
        let n_threads = fpd.config.nthreads.max(1);
        let max_step_size = 128usize;
        let step_size = n_samples.div_ceil(n_threads).min(max_step_size).max(1);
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
            out.push(SamplePhase::new(
                s,
                gt.markers_arc().clone(),
                fpd.stage1_map.gen_pos(),
                &haps[hh1],
                &haps[hh2],
                &indices[ss].het_indices,
                &indices[ss].miss_indices,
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
        let copy_start = (self.start + overlap_end) >> 1;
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

    fn pbwt_phasers(fpd: &FixedPhaseData, seed: i64) -> Vec<PbwtPhaser> {
        let windows = Self::hi_freq_windows(fpd);
        windows
            .into_par_iter()
            .enumerate()
            .map(|(j, (start, end))| PbwtPhaser::new(fpd, start, end, seed.wrapping_add(j as i64)))
            .collect()
    }

    fn hi_freq_windows(fpd: &FixedPhaseData) -> Vec<(usize, usize)> {
        let gen_pos = fpd.stage1_map.gen_pos();
        let n_markers = gen_pos.len();
        let n_threads = fpd.config.nthreads.max(1);
        let total_cm = gen_pos[n_markers - 1] - gen_pos[0];
        let overlap_cm = 0.5f64;
        let advance_cm = (4.0 * overlap_cm).max(total_cm / (n_threads as f64));
        let mut windows = Vec::with_capacity(n_threads);
        let mut from = 0usize;
        let mut to = gen_pos.partition_point(|&x| x <= gen_pos[from] + advance_cm);
        while to < n_markers {
            windows.push((from, to));
            from = gen_pos.partition_point(|&x| x < gen_pos[to] - overlap_cm);
            to = gen_pos.partition_point(|&x| x <= gen_pos[to] + advance_cm);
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
        let mut not_first_het = vec![false; len];

        for m in 0..n_markers {
            for s in s_start..s_end {
                let ss = s - s_start;
                let h1 = s << 1;
                let a1 = gt.allele(m, h1);
                let a2 = gt.allele(m, h1 | 1);
                if a1 < 0 || a2 < 0 {
                    miss_indices[ss].push(m);
                } else if a1 != a2 {
                    if m >= overlap && not_first_het[ss] {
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
    use crate::core::JavaRng;

    fn naive_fwd_update(
        rec: &[u32],
        n_alleles: usize,
        marker: i32,
        prefix: &mut [u32],
        div: &mut [i32],
    ) {
        let mut a = vec![Vec::new(); n_alleles];
        let mut d = vec![Vec::new(); n_alleles];
        let mut p = vec![marker + 1; n_alleles];
        for i in 0..prefix.len() {
            let hap = prefix[i];
            let al = rec[hap as usize] as usize;
            let di = div[i];
            for pj in &mut p {
                if di > *pj {
                    *pj = di;
                }
            }
            a[al].push(hap);
            d[al].push(p[al]);
            p[al] = i32::MIN;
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

    fn naive_bwd_update(
        rec: &[u32],
        n_alleles: usize,
        marker: i32,
        prefix: &mut [u32],
        div: &mut [i32],
    ) {
        let mut a = vec![Vec::new(); n_alleles];
        let mut d = vec![Vec::new(); n_alleles];
        let mut p = vec![marker - 1; n_alleles];
        for i in 0..prefix.len() {
            let hap = prefix[i];
            let al = rec[hap as usize] as usize;
            let di = div[i];
            for pj in &mut p {
                if di < *pj {
                    *pj = di;
                }
            }
            a[al].push(hap);
            d[al].push(p[al]);
            p[al] = i32::MAX;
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
        let mut rng = JavaRng::new(4242);
        for &n_alleles in &[17usize, 64, 180] {
            let mut pbwt = PbwtDivUpdater::new(n_haps);
            let mut a_fast: Vec<u32> = (0..n_haps as u32).collect();
            let mut d_fast = vec![0i32; n_haps + 1];
            let mut a_ref = a_fast.clone();
            let mut d_ref = d_fast.clone();

            for step in 0..12 {
                let rec: Vec<u32> = (0..n_haps)
                    .map(|_| rng.next_int(n_alleles as i32) as u32)
                    .collect();
                pbwt.fwd_update(&rec, n_alleles, step, &mut a_fast, &mut d_fast);
                naive_fwd_update(&rec, n_alleles, step, &mut a_ref, &mut d_ref);
                assert_eq!(a_fast, a_ref, "fwd prefix mismatch n_alleles={n_alleles}");
                assert_eq!(d_fast, d_ref, "fwd div mismatch n_alleles={n_alleles}");
            }

            let mut b_fast: Vec<u32> = (0..n_haps as u32).collect();
            let mut bd_fast = vec![11i32; n_haps + 1];
            let mut b_ref = b_fast.clone();
            let mut bd_ref = bd_fast.clone();
            for step in (0..12).rev() {
                let rec: Vec<u32> = (0..n_haps)
                    .map(|_| rng.next_int(n_alleles as i32) as u32)
                    .collect();
                pbwt.bwd_update(&rec, n_alleles, step, &mut b_fast, &mut bd_fast);
                naive_bwd_update(&rec, n_alleles, step, &mut b_ref, &mut bd_ref);
                assert_eq!(b_fast, b_ref, "bwd prefix mismatch n_alleles={n_alleles}");
                assert_eq!(bd_fast, bd_ref, "bwd div mismatch n_alleles={n_alleles}");
            }
        }
    }

    #[test]
    fn pbwt_div_updater_all_alphabets_and_u16_match_naive_bit_exact() {
        let n_haps = 250usize;
        let mut rng = JavaRng::new(98765);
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
                    .map(|_| rng.next_int(n_alleles as i32) as u32)
                    .collect();
                let rec_u16: Vec<u16> = rec_u32.iter().map(|&v| v as u16).collect();
                pbwt_u32.fwd_update(&rec_u32, n_alleles, step, &mut a32, &mut d32);
                pbwt_u16.fwd_update_u16(&rec_u16, n_alleles, step, &mut a16, &mut d16);
                naive_fwd_update(&rec_u32, n_alleles, step, &mut a_ref, &mut d_ref);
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
                    .map(|_| rng.next_int(n_alleles as i32) as u32)
                    .collect();
                let rec_u16: Vec<u16> = rec_u32.iter().map(|&v| v as u16).collect();
                pbwt_u32.bwd_update(&rec_u32, n_alleles, step, &mut b32, &mut bd32);
                pbwt_u16.bwd_update_u16(&rec_u16, n_alleles, step, &mut b16, &mut bd16);
                naive_bwd_update(&rec_u32, n_alleles, step, &mut b_ref, &mut bd_ref);
                assert_eq!(b32, b_ref, "bwd u32 prefix n_alleles={n_alleles}");
                assert_eq!(bd32, bd_ref, "bwd u32 div n_alleles={n_alleles}");
                assert_eq!(b16, b_ref, "bwd u16 prefix n_alleles={n_alleles}");
                assert_eq!(bd16, bd_ref, "bwd u16 div n_alleles={n_alleles}");
            }
        }
    }
}
