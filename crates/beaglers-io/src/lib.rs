//! Format-agnostic I/O traits for `beaglers` (`TargetReader`, `RefReader`,
//! `GlReader`, `ImputedWriter`, and `ImputedSiteSummary`).

use anyhow::Result;
use beaglers_core::{
    ChromIds, GeneticMap, GlMatrix, Pedigree, RefPanel, SampleTable, TargetGT,
};

/// Summary and per-sample posterior/genotype payload for a single output site.
#[derive(Debug, Clone)]
pub struct ImputedSiteSummary {
    pub chrom_idx: u16,
    pub chrom: String,
    pub pos: u32,
    pub id: String,
    pub ref_allele: String,
    pub alt_alleles: Vec<String>,
    /// Alternate allele frequencies (`len == alt_alleles.len()`).
    pub af: Vec<f32>,
    /// Beagle dosage R^2 (`DR2`) across target samples.
    pub dr2: f32,
    /// `true` if site was imputed from reference panel (`IMP`), `false` if genotyped.
    pub imputed: bool,
    /// Per-haplotype called alleles (`len == 2 * n_samples`, `0` = REF, `1..` = ALT).
    pub hap_alleles: Vec<u8>,
    /// Optional per-sample diploid dosage (`DS`) for the first ALT allele (`len == n_samples`).
    pub dosages: Option<Vec<f32>>,
    /// Optional per-haplotype allele probabilities flattened `(hap * n_alleles + al)`.
    pub hap_allele_probs: Option<Vec<f32>>,
    /// Optional per-sample posterior genotype probabilities (`GP`), flattened `(sample * n_gt + gt)`.
    pub genotype_probs: Option<Vec<f32>>,
}

/// Reader for target hard-called genotypes (`.bed/.bim/.fam` or `.vcf/.vcf.gz`).
pub trait TargetReader: Send {
    fn samples(&self) -> &SampleTable;

    fn pedigree(&self) -> Option<&Pedigree> {
        None
    }

    fn read_next_window(
        &mut self,
        gen_map: &GeneticMap,
        window_cm: f32,
        window_markers: usize,
        overlap_cm: f32,
    ) -> Result<Option<TargetGT>>;
}

/// Reader for phased, non-missing reference panels (`.bref3`, `.vcf/.vcf.gz`, `.bcf`).
pub trait RefReader: Send {
    fn samples(&self) -> &SampleTable;

    fn read_next_window(
        &mut self,
        gen_map: &GeneticMap,
        window_cm: f32,
        window_markers: usize,
        overlap_cm: f32,
    ) -> Result<Option<RefPanel>>;
}

/// Reader for target genotype likelihoods (`GL`/`PL`, or `gtgl=` mode from VCF/BCF).
pub trait GlReader: Send {
    fn samples(&self) -> &SampleTable;

    fn pedigree(&self) -> Option<&Pedigree> {
        None
    }

    fn read_next_window(&mut self, max_markers: usize, overlap_markers: usize)
        -> Result<Option<GlMatrix>>;
}

/// Format-agnostic streaming writer for phased/imputed output (`.bed`, `.vcf.gz`, `.pgen`).
pub trait ImputedWriter: Send {
    fn write_header(&mut self, samples: &SampleTable, chrom_ids: &ChromIds) -> Result<()>;

    fn write_site(&mut self, site: &ImputedSiteSummary) -> Result<()>;

    fn finish(&mut self) -> Result<()>;
}
