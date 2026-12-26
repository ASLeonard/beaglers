//! Unified zero-allocation view over `GlMatrix` supporting overlap splicing
//! (`SplicedGL`), allele error rate (`FuzzyGL`), and marker order reversal (`RevGL`).

use crate::core::{BitArray, GlMatrix, HaplotypeMatrix};

/// Lightweight view over a `GlMatrix` supporting Beagle 4's `SplicedGL`,
/// `FuzzyGL`, `RevGL`, and sex-aware haploid/MSY regions without heap allocation.
#[derive(Debug, Clone, Copy)]
pub struct GlView<'a> {
    base: &'a GlMatrix,
    overlap: Option<&'a HaplotypeMatrix>,
    reversed: bool,
    fuzzy_err: Option<(f32, f32, f32)>, // (ee, ef, ff)
    raw_fuzzy_err: Option<f32>,
    haploid_mask: Option<&'a BitArray>,      // in forward marker coordinates
    all_haploid: bool,
    overlap_has_haploid: bool,
    female_absent_mask: Option<&'a BitArray>, // in forward marker coordinates
    all_female_absent: bool,
    all_1n_mask: Option<&'a BitArray>,        // in forward marker coordinates
    all_1n: bool,
    non_recomb_mask: Option<&'a BitArray>,    // in forward marker coordinates
}

impl<'a> GlView<'a> {
    /// Creates a direct view over `base`.
    #[inline]
    pub fn new(base: &'a GlMatrix) -> Self {
        Self {
            base,
            overlap: None,
            reversed: false,
            fuzzy_err: None,
            raw_fuzzy_err: None,
            haploid_mask: None,
            all_haploid: false,
            overlap_has_haploid: false,
            female_absent_mask: None,
            all_female_absent: false,
            all_1n_mask: None,
            all_1n: false,
            non_recomb_mask: None,
        }
    }

    #[inline]
    fn refresh_overlap_has_haploid(&mut self) {
        self.overlap_has_haploid = match (self.overlap, self.haploid_mask) {
            (Some(ov), Some(hm)) => {
                let len = ov.n_markers().min(self.base.n_markers());
                (0..len).any(|m| hm.get(m))
            }
            _ => false,
        };
    }

    /// Prepends phased overlap haplotypes at forward markers `0..overlap.n_markers()`.
    #[inline]
    pub fn with_overlap(mut self, overlap: Option<&'a HaplotypeMatrix>) -> Self {
        if let Some(ov) = overlap {
            assert_eq!(ov.n_samples(), self.base.n_samples());
            assert!(ov.n_markers() < self.base.n_markers());
        }
        self.overlap = overlap;
        self.refresh_overlap_has_haploid();
        self
    }

    /// Reverses marker order (`m -> n_markers - 1 - m`).
    #[inline]
    pub fn with_reversed(mut self, reversed: bool) -> Self {
        self.reversed = reversed;
        self
    }

    /// Applies `FuzzyGL` allele miscall rate `err` to known genotypes (`GT` / overlap).
    #[inline]
    pub fn with_fuzzy_err(mut self, err: f32) -> Self {
        assert!(err.is_finite() && (0.0..1.0).contains(&err));
        let f = 1.0 - err;
        self.fuzzy_err = Some((err * err, err * f, f * f));
        self.raw_fuzzy_err = Some(err);
        self
    }

    /// Attaches a forward-order haploid marker mask `(mask, all_haploid)`.
    #[inline]
    pub fn with_haploid_mask(mut self, mask: Option<&'a (BitArray, bool)>) -> Self {
        match mask {
            Some((bits, all_hap)) => {
                debug_assert_eq!(bits.len(), self.base.n_markers());
                self.haploid_mask = Some(bits);
                self.all_haploid = *all_hap;
            }
            None => {
                self.haploid_mask = None;
                self.all_haploid = false;
            }
        }
        self.refresh_overlap_has_haploid();
        self
    }

    /// Attaches forward-order haploid, female-absent (MSY), all-1n (MT), and non-recombinant marker masks.
    #[inline]
    pub fn with_region_masks(mut self, masks: &'a crate::core::HaploidMarkerMasks) -> Self {
        self = self.with_haploid_mask(masks.haploid.as_ref());
        match masks.female_absent.as_ref() {
            Some((bits, all_fa)) => {
                debug_assert_eq!(bits.len(), self.base.n_markers());
                self.female_absent_mask = Some(bits);
                self.all_female_absent = *all_fa;
            }
            None => {
                self.female_absent_mask = None;
                self.all_female_absent = false;
            }
        }
        match masks.all_1n.as_ref() {
            Some((bits, is_all)) => {
                debug_assert_eq!(bits.len(), self.base.n_markers());
                self.all_1n_mask = Some(bits);
                self.all_1n = *is_all;
            }
            None => {
                self.all_1n_mask = None;
                self.all_1n = false;
            }
        }
        self.non_recomb_mask = masks.non_recombinant.as_ref().map(|(bits, _)| bits);
        self
    }

    #[inline]
    pub fn is_all_haploid(&self) -> bool {
        self.all_haploid
    }

    #[inline]
    pub fn is_all_female_absent(&self) -> bool {
        self.all_female_absent
    }

    #[inline]
    pub fn is_all_1n(&self) -> bool {
        self.all_1n
    }

    #[inline]
    pub fn is_marker_all_1n(&self, marker: usize) -> bool {
        if self.all_1n {
            return true;
        }
        let pm = self.phys_marker(marker);
        self.all_1n_mask.is_some_and(|mask| mask.get(pm))
    }

    #[inline]
    pub fn non_recomb_mask(&self) -> Option<&'a BitArray> {
        self.non_recomb_mask
    }

    #[inline]
    pub fn is_marker_haploid(&self, marker: usize) -> bool {
        if self.all_haploid {
            return true;
        }
        let pm = self.phys_marker(marker);
        self.haploid_mask.is_some_and(|mask| mask.get(pm))
    }

    #[inline]
    pub fn is_marker_female_absent(&self, marker: usize) -> bool {
        if self.all_female_absent {
            return true;
        }
        let pm = self.phys_marker(marker);
        self.female_absent_mask.is_some_and(|mask| mask.get(pm))
    }

    #[inline]
    pub fn is_absent(&self, marker: usize, sample: usize) -> bool {
        self.is_marker_female_absent(marker) && self.base.samples().is_female(sample)
    }

    #[inline]
    pub fn sample_is_absent_all(&self, sample: usize) -> bool {
        self.all_female_absent && self.base.samples().is_female(sample)
    }

    #[inline]
    pub fn is_hemi_haploid(&self, marker: usize, sample: usize) -> bool {
        self.base.samples().is_site_hemizygous_all1n(
            sample,
            self.is_marker_haploid(marker),
            self.is_marker_female_absent(marker),
            self.is_marker_all_1n(marker),
        )
    }

    #[inline]
    pub fn sample_all_haploid(&self, sample: usize) -> bool {
        self.all_haploid
            && self
                .base
                .samples()
                .is_site_hemizygous_all1n(sample, true, self.all_female_absent, self.all_1n)
    }

    #[inline]
    pub fn sample_any_haploid(&self, sample: usize) -> bool {
        self.haploid_mask.is_some()
            && (self.all_1n_mask.is_some()
                || self.base.samples().is_hemizygous(sample)
                || (self.female_absent_mask.is_some() && !self.base.samples().is_female(sample)))
    }

    #[inline]
    pub fn base(&self) -> &'a GlMatrix {
        self.base
    }

    #[inline]
    pub fn is_reversed(&self) -> bool {
        self.reversed
    }

    #[inline]
    pub fn n_markers(&self) -> usize {
        self.base.n_markers()
    }

    #[inline]
    pub fn n_samples(&self) -> usize {
        self.base.n_samples()
    }

    #[inline]
    pub fn n_haps(&self) -> usize {
        self.base.n_haps()
    }

    #[inline]
    pub fn phys_marker(&self, marker: usize) -> usize {
        if self.reversed {
            self.base.n_markers() - 1 - marker
        } else {
            marker
        }
    }

    #[inline]
    pub fn n_alleles(&self, marker: usize) -> usize {
        self.base.markers().n_alleles(self.phys_marker(marker)) as usize
    }

    #[inline]
    pub fn n_genotypes(&self, marker: usize) -> usize {
        self.base.markers().n_genotypes(self.phys_marker(marker)) as usize
    }

    #[inline]
    pub fn total_genotypes(&self) -> usize {
        self.base.markers().total_genotypes() as usize
    }

    /// Linear 1-chromosome emission likelihood `P(data | allele)` for a hemizygous sample.
    #[inline]
    pub fn haploid_gl(&self, marker: usize, sample: usize, allele: usize) -> f32 {
        let pm = self.phys_marker(marker);
        if let Some(ov) = self.overlap
            && pm < ov.n_markers()
        {
            let obs1 = ov.allele(pm, sample << 1);
            let obs2 = ov.allele(pm, (sample << 1) | 1);
            if obs1 == obs2 {
                let matched = obs1 as usize == allele;
                return if let Some(err) = self.raw_fuzzy_err {
                    if matched { 1.0 - err } else { err }
                } else if matched {
                    1.0
                } else {
                    0.0
                };
            }
        }
        self.base.gl(pm, sample, allele, allele)
    }

    #[inline]
    pub fn gl(&self, marker: usize, sample: usize, a1: usize, a2: usize) -> f32 {
        if self.is_absent(marker, sample) {
            return 1.0;
        }
        if self.is_hemi_haploid(marker, sample) {
            return self.haploid_gl(marker, sample, a1);
        }
        let pm = self.phys_marker(marker);
        if let Some(ov) = self.overlap
            && pm < ov.n_markers()
        {
            let o1 = ov.allele(pm, sample << 1) as usize;
            let o2 = ov.allele(pm, (sample << 1) | 1) as usize;
            let unpinned_par_male = !self.overlap_has_haploid
                && self.haploid_mask.is_some()
                && !self.is_marker_haploid(marker)
                && self.base.samples().is_hemizygous(sample);
            if let Some((ee, ef, ff)) = self.fuzzy_err {
                let ord = if o1 == a1 {
                    if o2 == a2 { ff } else { ef }
                } else if o2 == a2 {
                    ef
                } else {
                    ee
                };
                if unpinned_par_male {
                    let swp = if o1 == a2 {
                        if o2 == a1 { ff } else { ef }
                    } else if o2 == a1 {
                        ef
                    } else {
                        ee
                    };
                    return ord.max(swp);
                }
                return ord;
            }
            return if (o1 == a1 && o2 == a2) || (unpinned_par_male && o1 == a2 && o2 == a1) {
                1.0
            } else {
                0.0
            };
        }
        self.base.gl(pm, sample, a1, a2)
    }

    /// Fast path returning `[gl(0,0), gl(0,1), gl(1,0), gl(1,1)]` for dense biallelic
    /// `PL` sites outside the overlap prefix.
    #[inline]
    pub fn biallelic_gl_4(&self, marker: usize, sample: usize) -> Option<[f32; 4]> {
        if self.is_absent(marker, sample) || self.is_hemi_haploid(marker, sample) {
            return None;
        }
        let pm = self.phys_marker(marker);
        if self.overlap.is_some_and(|ov| pm < ov.n_markers()) {
            return None;
        }
        self.base.biallelic_gl_4(pm, sample)
    }
}
