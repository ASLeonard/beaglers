//! Quantized Phred `GlMatrix` and `genotype_index(a1, a2)` matching
//! `beagle4/vcf/{BasicGL,VcfRecord}.java`.

use crate::core::marker::MarkerTable;
use crate::core::sample::SampleTable;
use anyhow::{Result, bail};
use std::sync::Arc;

/// Unordered diploid genotype index matching `beagle4/vcf/BasicGL.java:genotype`:
/// `(a2*(a2+1))/2 + a1` for `a1 <= a2`.
#[inline]
pub fn genotype_index(a1: usize, a2: usize) -> usize {
    if a1 <= a2 {
        (a2 * (a2 + 1)) / 2 + a1
    } else {
        (a1 * (a1 + 1)) / 2 + a2
    }
}

/// 256-entry `f32` lookup table: `lut[pl] = 10^(-pl/10)` for `pl < 255`, and `lut[255] = 0.0`.
pub static PL_TO_LIKE_LUT: [f32; 256] = {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 255 {
        lut[i] = const_pow10_neg_tenth(i);
        i += 1;
    }
    lut[255] = 0.0;
    lut
};

const fn const_pow10_neg_tenth(pl: usize) -> f32 {
    // 10^(-pl / 10) = 0.1^(pl / 10) * 10^(-(pl % 10)/10)
    // Exact precomputed 10^(-r/10) for r = 0..9 in f64
    const FRAC: [f64; 10] = [
        1.0,
        0.7943282347242815,
        0.6309573444801932,
        0.5011872336272722,
        0.3981071705534972,
        0.31622776601683794,
        0.251188643150958,
        0.19952623149688797,
        0.15848931924611134,
        0.12589254117941673,
    ];
    let dec = pl / 10;
    let rem = pl % 10;
    let mut v = FRAC[rem];
    let mut k = 0;
    while k < dec {
        v *= 0.1;
        k += 1;
    }
    v as f32
}

/// Quantizes raw linear genotype likelihoods into `u8` Phred scores `[0..=255]`:
/// 1. Rescales so `max_g like[g] == 1.0` (if all <= 0.0, all become `0` => `1.0`).
/// 2. Clamps likelihood ratios smaller than `1.0 / maxlr` to `255` (`0.0`).
/// 3. Encodes remaining values as `round(-10 * log10(like)).clamp(0, 254)`.
pub fn quantize_likelihoods(raw_likes: &[f64], maxlr: f32, out_pls: &mut [u8]) {
    debug_assert_eq!(raw_likes.len(), out_pls.len());
    let max_val = raw_likes.iter().copied().fold(0.0_f64, f64::max);
    if max_val <= 0.0 || !max_val.is_finite() {
        out_pls.fill(0);
        return;
    }
    let min_lr = 1.0_f64 / (maxlr as f64);
    for (dst, &raw) in out_pls.iter_mut().zip(raw_likes.iter()) {
        let norm = raw / max_val;
        if norm < min_lr || norm <= 0.0 || !norm.is_finite() {
            *dst = 255;
        } else {
            let pl = (-10.0 * norm.log10()).round();
            *dst = pl.clamp(0.0, 254.0) as u8;
        }
    }
}

fn quantize_with_likes<T: Copy>(
    vals: &[T],
    maxlr: f32,
    out_pls: &mut [u8],
    to_like: impl Fn(T) -> f64,
) {
    if vals.len() <= 16 {
        let mut likes = [0.0f64; 16];
        for (dst, &v) in likes.iter_mut().zip(vals.iter()) {
            *dst = to_like(v);
        }
        quantize_likelihoods(&likes[..vals.len()], maxlr, out_pls);
    } else {
        let likes: Vec<f64> = vals.iter().map(|&v| to_like(v)).collect();
        quantize_likelihoods(&likes, maxlr, out_pls);
    }
}

/// Converts log10 genotype likelihoods (`GL` tag) to quantized `u8` Phred scores.
pub fn quantize_gl_values(gl_vals: &[f64], maxlr: f32, out_pls: &mut [u8]) {
    quantize_with_likes(gl_vals, maxlr, out_pls, |g| 10.0_f64.powf(g));
}

/// Converts integer Phred-scaled likelihoods (`PL` tag) to quantized `u8` Phred scores.
pub fn quantize_pl_values(pl_vals: &[i32], maxlr: f32, out_pls: &mut [u8]) {
    quantize_with_likes(pl_vals, maxlr, out_pls, |p| {
        10.0_f64.powf(-(p as f64) / 10.0)
    });
}

/// Precomputed table/log-difference quantizer avoiding `powf`/`log10` calls in hot `PL`/`GL` loops.
#[derive(Debug, Clone)]
pub struct PlQuantizer {
    maxlr: f32,
    max_diff_log10: f64,
    min_lr: f64,
    diff_lut: [u8; 512],
}

impl PlQuantizer {
    pub fn new(maxlr: f32) -> Self {
        let min_lr = 1.0_f64 / (maxlr as f64);
        let max_diff_log10 = (maxlr as f64).log10();
        let diff_lut = std::array::from_fn(|d| {
            let norm = 10.0_f64.powf(-(d as f64) / 10.0);
            if norm < min_lr || norm <= 0.0 || !norm.is_finite() {
                255
            } else {
                (-10.0 * norm.log10()).round().clamp(0.0, 254.0) as u8
            }
        });
        Self {
            maxlr,
            max_diff_log10,
            min_lr,
            diff_lut,
        }
    }

    /// Quantizes integer Phred-scaled `PL` values equivalently to `quantize_pl_values`.
    #[inline]
    pub fn quantize_pls(&self, pls: &[i32], out_pls: &mut [u8]) {
        debug_assert_eq!(pls.len(), out_pls.len());
        if pls.is_empty() {
            return;
        }
        let min_p = pls.iter().copied().min().unwrap_or(0);
        if (-3000..=3000).contains(&min_p) {
            for (dst, &p) in out_pls.iter_mut().zip(pls.iter()) {
                let diff = (p as i64) - (min_p as i64);
                if diff < self.diff_lut.len() as i64 {
                    *dst = self.diff_lut[diff.max(0) as usize];
                } else if self.min_lr >= 1e-50 {
                    *dst = 255;
                } else {
                    quantize_pl_values(pls, self.maxlr, out_pls);
                    return;
                }
            }
        } else {
            quantize_pl_values(pls, self.maxlr, out_pls);
        }
    }

    /// Quantizes log10 `GL` values equivalently to `quantize_gl_values`.
    #[inline]
    pub fn quantize_gls(&self, gls: &[f64], out_pls: &mut [u8]) {
        debug_assert_eq!(gls.len(), out_pls.len());
        if gls.is_empty() {
            return;
        }
        let mut max_g = f64::NEG_INFINITY;
        for &g in gls {
            if g.is_nan() || g == f64::INFINITY {
                quantize_gl_values(gls, self.maxlr, out_pls);
                return;
            }
            if g > max_g {
                max_g = g;
            }
        }
        if !(-300.0..=300.0).contains(&max_g) {
            quantize_gl_values(gls, self.maxlr, out_pls);
            return;
        }
        for (dst, &g) in out_pls.iter_mut().zip(gls.iter()) {
            if !g.is_finite() {
                *dst = 255;
                continue;
            }
            let diff = max_g - g;
            if diff > self.max_diff_log10 + 1e-12 {
                *dst = 255;
            } else if diff < self.max_diff_log10 - 1e-12 {
                *dst = (10.0 * diff).round().clamp(0.0, 254.0) as u8;
            } else {
                let norm = 10.0_f64.powf(-diff);
                if norm < self.min_lr || norm <= 0.0 || !norm.is_finite() {
                    *dst = 255;
                } else {
                    *dst = (-10.0 * norm.log10()).round().clamp(0.0, 254.0) as u8;
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MarkerSlot {
    Biallelic(usize),
    Sidecar(usize),
}

/// Quantized genotype likelihood matrix (`GlMatrix`) supporting biallelic inline storage
/// (3 bytes/sample) and sidecar multiallelic storage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlMatrix {
    markers: Arc<MarkerTable>,
    samples: Arc<SampleTable>,
    marker_slots: Vec<MarkerSlot>,
    biallelic_pls: Vec<u8>,
    sidecar_pls: Vec<u8>,
}

impl GlMatrix {
    /// Builder helper to construct a `GlMatrix` marker-by-marker.
    pub fn builder(markers: Arc<MarkerTable>, samples: Arc<SampleTable>) -> GlMatrixBuilder {
        let n_markers = markers.len();
        GlMatrixBuilder {
            markers,
            samples,
            marker_slots: Vec::with_capacity(n_markers),
            biallelic_pls: Vec::new(),
            sidecar_pls: Vec::new(),
        }
    }

    #[inline]
    pub fn n_markers(&self) -> usize {
        self.markers.len()
    }

    #[inline]
    pub fn n_samples(&self) -> usize {
        self.samples.len()
    }

    #[inline]
    pub fn n_haps(&self) -> usize {
        2 * self.samples.len()
    }

    #[inline]
    pub fn markers(&self) -> &MarkerTable {
        &self.markers
    }

    #[inline]
    pub fn markers_arc(&self) -> &Arc<MarkerTable> {
        &self.markers
    }

    #[inline]
    pub fn samples(&self) -> &SampleTable {
        &self.samples
    }

    #[inline]
    pub fn samples_arc(&self) -> &Arc<SampleTable> {
        &self.samples
    }

    /// Returns the genotype likelihood `P(data | ordered genotype (a1, a2))` matching
    /// `beagle4/vcf/VcfRecord.java:gl`.
    #[inline]
    pub fn gl(&self, marker: usize, sample: usize, a1: usize, a2: usize) -> f32 {
        let n_alleles = self.markers.n_alleles(marker) as usize;
        debug_assert!(a1 < n_alleles && a2 < n_alleles);
        let gt_idx = genotype_index(a1, a2);
        let pl = match self.marker_slots[marker] {
            MarkerSlot::Biallelic(slot) => {
                let base = slot * 3 * self.samples.len() + sample * 3;
                self.biallelic_pls[base + gt_idx]
            }
            MarkerSlot::Sidecar(off) => {
                let n_gt = self.markers.n_genotypes(marker) as usize;
                let base = off + sample * n_gt;
                self.sidecar_pls[base + gt_idx]
            }
        };
        PL_TO_LIKE_LUT[pl as usize]
    }

    /// Fast path returning `[gl(0,0), gl(0,1), gl(1,0), gl(1,1)]` for dense biallelic
    /// `PL` markers.
    #[inline]
    pub fn biallelic_gl_4(&self, marker: usize, sample: usize) -> Option<[f32; 4]> {
        if let MarkerSlot::Biallelic(slot) = self.marker_slots[marker] {
            let base = slot * 3 * self.samples.len() + sample * 3;
            let pls = &self.biallelic_pls[base..base + 3];
            let g00 = PL_TO_LIKE_LUT[pls[0] as usize];
            let g01 = PL_TO_LIKE_LUT[pls[1] as usize];
            let g11 = PL_TO_LIKE_LUT[pls[2] as usize];
            Some([g00, g01, g01, g11])
        } else {
            None
        }
    }
}

/// Incremental builder for `GlMatrix`.
pub struct GlMatrixBuilder {
    markers: Arc<MarkerTable>,
    samples: Arc<SampleTable>,
    marker_slots: Vec<MarkerSlot>,
    biallelic_pls: Vec<u8>,
    sidecar_pls: Vec<u8>,
}

impl GlMatrixBuilder {
    /// Pre-allocates biallelic and multiallelic sidecar PL buffers.
    pub fn reserve_pls(&mut self, biallelic_bytes: usize, sidecar_bytes: usize) {
        self.biallelic_pls.reserve(biallelic_bytes);
        self.sidecar_pls.reserve(sidecar_bytes);
    }

    /// Pushes quantized PL bytes for the next marker (`n_samples * n_genotypes` bytes).
    pub fn push_marker_pls(&mut self, pls: &[u8]) -> Result<()> {
        let m = self.marker_slots.len();
        if m >= self.markers.len() {
            bail!("pushed more markers than MarkerTable length");
        }
        let n_samples = self.samples.len();
        let n_gt = self.markers.n_genotypes(m) as usize;
        if pls.len() != n_samples * n_gt {
            bail!(
                "marker {m}: expected {} PL bytes, got {}",
                n_samples * n_gt,
                pls.len()
            );
        }
        if self.markers.n_alleles(m) == 2 {
            let slot = if n_samples == 0 {
                0
            } else {
                self.biallelic_pls.len() / (3 * n_samples)
            };
            self.biallelic_pls.extend_from_slice(pls);
            self.marker_slots.push(MarkerSlot::Biallelic(slot));
        } else {
            let off = self.sidecar_pls.len();
            self.sidecar_pls.extend_from_slice(pls);
            self.marker_slots.push(MarkerSlot::Sidecar(off));
        }
        Ok(())
    }

    pub fn build(self) -> Result<GlMatrix> {
        if self.marker_slots.len() != self.markers.len() {
            bail!(
                "GlMatrixBuilder incomplete: {} of {} markers pushed",
                self.marker_slots.len(),
                self.markers.len()
            );
        }
        Ok(GlMatrix {
            markers: self.markers,
            samples: self.samples,
            marker_slots: self.marker_slots,
            biallelic_pls: self.biallelic_pls,
            sidecar_pls: self.sidecar_pls,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn genotype_index_matches_vcf_spec() {
        // 0/0 -> 0, 0/1 -> 1, 1/1 -> 2, 0/2 -> 3, 1/2 -> 4, 2/2 -> 5
        assert_eq!(genotype_index(0, 0), 0);
        assert_eq!(genotype_index(0, 1), 1);
        assert_eq!(genotype_index(1, 0), 1);
        assert_eq!(genotype_index(1, 1), 2);
        assert_eq!(genotype_index(0, 2), 3);
        assert_eq!(genotype_index(2, 0), 3);
        assert_eq!(genotype_index(1, 2), 4);
        assert_eq!(genotype_index(2, 2), 5);
    }

    #[test]
    fn gl_matrix_quantization_biallelic_and_multiallelic() {
        let mut mt = MarkerTable::new();
        mt.push(0, 100, -1, "g0", "A", &["G"], None).unwrap(); // biallelic
        mt.push(0, 200, -1, "g1", "C", &["T", "A"], None).unwrap(); // triallelic
        let markers = Arc::new(mt);
        let samples = Arc::new(SampleTable::all_diploid(vec!["S1".into()]).unwrap());

        let mut builder = GlMatrix::builder(markers, samples);

        // Marker 0: PL = [0, 10, 50] -> 10^-5 < 1/5000 (0.0002), so PL[2] clamped to 255 (0.0)
        let mut pl0 = [0u8; 3];
        quantize_pl_values(&[0, 10, 50], 5000.0, &mut pl0);
        assert_eq!(pl0, [0, 10, 255]);
        builder.push_marker_pls(&pl0).unwrap();

        // Marker 1: triallelic (6 genotypes), GL
        let mut pl1 = [0u8; 6];
        quantize_gl_values(&[-2.0, -0.3, -1.0, 0.0, -3.0, -5.0], 5000.0, &mut pl1);
        builder.push_marker_pls(&pl1).unwrap();

        let mat = builder.build().unwrap();
        // Marker 0 uses inline biallelic quantized PL
        assert_eq!(mat.gl(0, 0, 0, 0), 1.0);
        assert!((mat.gl(0, 0, 0, 1) - 0.1).abs() < 1e-6);
        assert_eq!(mat.gl(0, 0, 1, 1), 0.0);
        // Marker 1 uses sidecar quantized PL
        assert!((mat.gl(1, 0, 0, 2) - 1.0).abs() < 1e-6);
        assert!((mat.gl(1, 0, 0, 1) - 10f32.powf(-0.3)).abs() < 0.01);
        assert_eq!(mat.gl(1, 0, 2, 2), 0.0); // 10^-5 clamped
    }

    #[test]
    fn pl_quantizer_matches_reference_functions() {
        let q = PlQuantizer::new(5000.0);
        let pl_cases = [
            vec![0, 10, 50],
            vec![25, 30, 80],
            vec![0, 3, 37, 38, 100, 300],
            vec![4000, 4010, 4050],
        ];
        for pls in &pl_cases {
            let mut expected = vec![0u8; pls.len()];
            let mut got = vec![0u8; pls.len()];
            quantize_pl_values(pls, 5000.0, &mut expected);
            q.quantize_pls(pls, &mut got);
            assert_eq!(got, expected, "PL mismatch for {pls:?}");
        }

        let gl_cases = [
            vec![-2.0, -0.3, -1.0, 0.0, -3.0, -5.0],
            vec![-4.2, -4.2, -7.898970004336019],
            vec![-1.0, f64::NEG_INFINITY, -1.5],
            vec![f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY],
            vec![-400.0, -400.3, -405.0],
        ];
        for gls in &gl_cases {
            let mut expected = vec![0u8; gls.len()];
            let mut got = vec![0u8; gls.len()];
            quantize_gl_values(gls, 5000.0, &mut expected);
            q.quantize_gls(gls, &mut got);
            assert_eq!(got, expected, "GL mismatch for {gls:?}");
        }
    }
}
