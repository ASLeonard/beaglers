//! Unified zero-allocation view over `GlMatrix` supporting overlap splicing
//! (`SplicedGL`), allele error rate (`FuzzyGL`), and marker order reversal (`RevGL`).

use crate::core::{BitArray, GlMatrix, HaplotypeMatrix};

/// Lightweight view over a `GlMatrix` supporting Beagle 4's `SplicedGL`,
/// `FuzzyGL`, `RevGL`, and sex-aware haploid regions without heap allocation.
#[derive(Debug, Clone, Copy)]
pub struct GlView<'a> {
    base: &'a GlMatrix,
    overlap: Option<&'a HaplotypeMatrix>,
    reversed: bool,
    fuzzy_err: Option<(f32, f32, f32)>, // (ee, ef, ff)
    raw_fuzzy_err: Option<f32>,
    haploid_mask: Option<&'a BitArray>, // in forward marker coordinates
    all_haploid: bool,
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
        }
    }

    /// Prepends phased overlap haplotypes at forward markers `0..overlap.n_markers()`.
    #[inline]
    pub fn with_overlap(mut self, overlap: Option<&'a HaplotypeMatrix>) -> Self {
        if let Some(ov) = overlap {
            assert_eq!(ov.n_samples(), self.base.n_samples());
            assert!(ov.n_markers() < self.base.n_markers());
        }
        self.overlap = overlap;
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
        self
    }

    #[inline]
    pub fn is_all_haploid(&self) -> bool {
        self.all_haploid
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
    pub fn is_hemi_haploid(&self, marker: usize, sample: usize) -> bool {
        self.is_marker_haploid(marker) && self.base.samples().is_hemizygous(sample)
    }

    #[inline]
    pub fn sample_all_haploid(&self, sample: usize) -> bool {
        self.all_haploid && self.base.samples().is_hemizygous(sample)
    }

    #[inline]
    pub fn sample_any_haploid(&self, sample: usize) -> bool {
        self.haploid_mask.is_some() && self.base.samples().is_hemizygous(sample)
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
        if self.is_hemi_haploid(marker, sample) {
            return self.haploid_gl(marker, sample, a1);
        }
        let pm = self.phys_marker(marker);
        if let Some(ov) = self.overlap
            && pm < ov.n_markers()
        {
            let o1 = ov.allele(pm, sample << 1) as usize;
            let o2 = ov.allele(pm, (sample << 1) | 1) as usize;
            if let Some((ee, ef, ff)) = self.fuzzy_err {
                return if o1 == a1 {
                    if o2 == a2 { ff } else { ef }
                } else if o2 == a2 {
                    ef
                } else {
                    ee
                };
            }
            return if o1 == a1 && o2 == a2 { 1.0 } else { 0.0 };
        }
        self.base.gl(pm, sample, a1, a2)
    }

    /// Fast path returning `[gl(0,0), gl(0,1), gl(1,0), gl(1,1)]` for dense biallelic
    /// `PL` sites outside the overlap prefix.
    #[inline]
    pub fn biallelic_gl_4(&self, marker: usize, sample: usize) -> Option<[f32; 4]> {
        if self.is_hemi_haploid(marker, sample) {
            return None;
        }
        let pm = self.phys_marker(marker);
        if self.overlap.is_some_and(|ov| pm < ov.n_markers()) {
            return None;
        }
        self.base.biallelic_gl_4(pm, sample)
    }
}
