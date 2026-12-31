<p align="center">
  <img src="assets/logo.svg" alt="beaglers logo" width="760">
</p>

<h1 align="center">beaglers</h1>

<p align="center">
  High-throughput, low-memory Rust reimplementation of <strong>Beagle 5.5</strong> (<code>GT</code> phasing &amp; imputation) and <strong>Beagle 4.1</strong> (<code>GL</code>/<code>PL</code> genotype calling &amp; phasing) with native binary genotype I/O.
</p>

---

## Overview

`beaglers` is a pure-Rust reimplementation and unification of the phasing, genotype-calling, and imputation pipelines from **Beagle 5.5** and **Beagle 4.1**. It is designed to eliminate JVM memory overhead, garbage-collection headroom, and `.vcf.gz` conversion bottlenecks in large-cohort genomics workflows.

## Project Scope

### Core Capabilities

- **Hard-Call (`GT`) Phasing & Imputation (Beagle 5.5 Engine)**
  - Two-stage PBWT + Li & Stephens phasing (`PhaseBaum2` / `Stage2Baum`) and `ImpLS` imputation.
  - Accepts `VCF` / `VCF.GZ` / `BCF` (`--gt`) as well as native PLINK1 `.bed`/`.bim`/`.fam` (`--bed`), with configurable `--ne` (effective population size) for non-human / livestock cohorts.
- **Genotype-Likelihood (`GL` / `PL`) Calling & Phasing (Beagle 4.1 Front-End)**
  - Localized haplotype-cluster DAG phasing and genotype calling (`MergeableDag` + `SingleBaum` / `RecombSingleBaum`) from `VCF` / `VCF.GZ` / `BCF` (`--gl`).
  - Supports `--gl-ref-dag` for reference-guided DAG construction and feeds directly into the Beagle 5.5 `ImpLS` imputation engine.
- **Sex-Aware Haploid / Hemizygous Regions (`X` / `Y` / `MT` + PAR / MSY)**
  - Applies mammalian/human chromosome defaults without hardcoding human bp PAR coordinates (`X`/`chrX`: `2n` female / `1n` male recombining; `Y`/`chrY`: `0n` female / `1n` male non-recombinant MSY; `M`/`MT`/`chrM`/`chrMT`: `1n` in both sexes, non-recombinant — needs no `--sex-map` on pure `MT` runs). Configured with just two flags: `--haploid-contigs <SPEC|FILE>` (contig names, 1-based intervals with optional `:MODE` / `::MODE` overrides including `:par` diploid carve-outs and `:1n` / `all-haploid` / `uniparental`, or 3–5 column region files `CHROM START END [REGION] [RECOMB]`, bare path or `@path`) and `--sex-map <PATH>` (one or more sex-map / `.fam` / `.ped` files matched across target and `--ref`, comma-separated or repeatable; column 5 `SEX` in `--ped`/`.fam` also works directly).
  - Preserves single-file unsplit CLI input/output while enforcing internal hard `0`-overlap window boundaries whenever region properties (`PAR1` | `non-PAR X` | `PAR2` | `MSY` | `MT`) change — making every window region-pure, protecting against split-and-concatenated public `--ref` panels and chimeric male `Y-PAR` tracks, and auto-detecting 1-allele haploid (`0`/`1`) male reference GTs alongside diploid `PAR` GTs. Strictly rejects `SampleSex::Unknown` (`SEX=0` or unmatched in `--sex-map`) on sex-differential regions (`non-PAR X`, `MSY`), while allowing `PAR` and `MT` without sample sex metadata. Masks `0n` females on MSY to missing (`./.` and `.` for `DS`/`AP1`/`AP2`/`GP`, `0b01` in `.bed`, `0b11` + `0xFFFF` in `.pgen`), compacts `RefPanel` to biological copies (`1n` males on `non-PAR X`/`MSY`, `0n` females on `MSY`, `1n` in both sexes on `MT`/`:1n`), excludes `1n`/`0n` samples from diploid `IBS2` wildcard banning, scales `non-PAR X` coalescent recombination by $N_{e,X} = \frac{3}{4} N_e$, skips redundant odd-slot `1n` HMM work, keeps non-recombinant contigs (`Y`/`MSY`, `MT`) as single unsplit clonal windows with intact templates (exempt from `--map` entries and cM window splits), and applies sex-specific pedigree weights in GL DAG construction. Keeps VCF/BCF/PLINK files diploid-compliant (`0|0`/`1|1`, `GP(a1 != a2) == 0.0`, `DS` in `[0, 2]`, `AP1 = AP2`, biological `AF`/`MAF`/`DR2`).
- **Reference Panels & Output Formats**
  - **Reference inputs (`--ref` / `-r`):** Native `.bref3`, `.vcf`, `.vcf.gz`, and `.bcf`.
  - **Outputs (`--out-format` / `-F`):** BGZF-compressed `.vcf.gz` and `.bcf` (pure-Rust `sirocco`, with on-the-fly `.tbi`/`.csi` indexing), native PLINK1 `.bed`/`.bim`/`.fam` (with `REF`/`ALT` allele reconciliation, optional `--allow-strand-flip`, `--bed-multiallelic <skip|split>`, `--hardcall-thresh`, and `<out>.dr2.tsv` QC sidecar), and PLINK2 `.pgen` (`pgen` hardcall-only mode `0x02`, or `pgen-dosages` mode `0x10`).
  - **Inline QC filtering:** Filter variants on `--min-dr2` and `--min-maf` prior to serialization.
- **Optional metadata propagation (`--keep-info` / `--propagate-info`):** Preserves upstream `ID`, `QUAL`, `FILTER`, and non-misleading `INFO` annotations (e.g., `SVTYPE`, `SVLEN`, `HOMLEN`, `HOMSEQ`, `IMPRECISE`, `END`, `AQ`) across `.vcf`/`.vcf.gz`, `.bcf`, and 8-column `.pvar` outputs. Strips stale cohort-count/distribution tags (`AC`, `AN`, `NS`, `F_MISSING`, `MAF`, `AC_Hom`, `AC_Het`, `AC_Hemi`, `HWE`, `ExcHet`), keeps downstream recomputed `AF`/`DR2`/`IMP`/`END`, and prefixes upstream panel tags/conflicts with `Panel_` (`Panel_AF`, `Panel_DR2`, `Panel_AR2`, `Panel_ID`, `Panel_END`, `Panel_<KEY>`). Note that `.bref3` panels store only `ID` and `END`; use `.vcf.gz`/`.bcf` panels to propagate full variant metadata.
- **Memory & Throughput Engineering**
  - Deterministic memory lifecycle (`mimalloc` global allocator), Structure-of-Arrays `MarkerTable`, flat CSR `StateProbs`, quantized `u8` `GlMatrix`, persistent `rayon` thread pool, SIMD-accelerated HMM kernels, bounded-RSS `--sample-chunk` streaming, and Lustre-friendly `--direct-io`.

### Non-Goals (v1)

- **No Beagle 4 refined IBD (`ibd/`):** Focuses strictly on phasing, genotype calling, and imputation.
- **No legacy `.bref` v1/v2 readers:** Reference binary input supports `.bref3` only.
- **No general-purpose PLINK replacement:** Native `.bed`/`.bim`/`.fam` and `.pgen` support is scoped to phasing/imputation I/O.
- **No arbitrary non-core VCF `INFO`/`FORMAT` preservation by default:** Output emission focuses on core phasing and imputation tags (`GT`, `DS`, `AP1`/`AP2`, `GP`, `DR2`, `AF`, `IMP`, `END`); opt in to variant-level `ID`/`QUAL`/`FILTER`/`INFO` propagation with `--keep-info` (alias `--propagate-info`). Per-sample non-core `FORMAT` tags are not carried through.

## Module Structure

| Module | Responsibility | Upstream Counterpart |
| :--- | :--- | :--- |
| [`src/core`](src/core) | `MarkerTable`, `SampleTable`, `Pedigree`, `GeneticMap`, bit-packed `HaplotypeMatrix`, `RefPanel`, quantized `GlMatrix`, `Config` | `beagle5/vcf`, `beagle5/blbutil`, `beagle5/main`, `beagle4/vcf` |
| [`src/io`](src/io) | `.bref3` reader, `&[u8]` VCF + `sirocco` parallel BGZF/gzip, BCF (`noodles-bcf` reader + direct writer), native PLINK1 BED & PLINK2 PGEN I/O, sliding windows | `beagle5/bref`, `beagle5/vcf`, `beagle5/main/WindowWriter` |
| [`src/phase`](src/phase) | Two-stage PBWT + Li & Stephens phasing (`PhaseBaum2`, `Stage2Baum`, EM updates) | `beagle5/phase`, `beagle5/beagleutil` |
| [`src/gl`](src/gl) | Arena-flattened haplotype-cluster DAG, `SingleBaum`, `RecombSingleBaum`, consensus phasing & genotype calling | `beagle4/dag`, `beagle4/sample`, `beagle4/main` |
| [`src/imp`](src/imp) | `ImpLS` imputation (`ImpIbs`, `ImpStates`, `ImpLSBaum`), CSR `StateProbs`, streaming QC emission | `beagle5/imp` |
| [`src/cli`](src/cli) | `beaglers` CLI binary (`clap` v4 derive parser) and `--sample-chunk` orchestration | `beagle5/main/Main`, `beagle4/main/Par` |

## Building & Basic Usage

Build or install the release binary with Cargo (Rust Edition 2024, `rustc` 1.100+):

```bash
cargo build --release
# or: cargo install --path .
```

Run `target/release/beaglers --help` for the grouped option list:

```bash
# 1. Hard-call VCF phasing & imputation against a .bref3 reference panel
target/release/beaglers --gt target.vcf.gz --ref panel.bref3 --map genetic_map.txt --out imputed --threads 8

# 2. Native PLINK1 BED input to PLINK2 hardcall PGEN with cattle Ne and Lustre O_DIRECT I/O
target/release/beaglers --bed cohort --ref panel.bref3 --map genetic_map.txt --out imputed_hc --out-format pgen --ne 500 --direct-io --threads 8

# 3. Low-coverage sequencing (GL/PL) calling, phasing, and reference imputation
target/release/beaglers --gl lowcov.vcf.gz --ref panel.bref3 --map genetic_map.txt --out called_imputed --gl-ref-dag --threads 8

# 4. Sex-aware X/Y phasing & imputation with PAR boundaries (or pass a 3-5 col region file to --haploid-contigs)
target/release/beaglers --gt chrX.vcf.gz --ref refX.vcf.gz --map chrX.map --haploid-contigs X:2781480-155701382 --sex-map samples.sex,ref.sex --out chrX_imp --gp --threads 8
```

## Credits & Citations

`beaglers` is an independent Rust reimplementation derived from the statistical methods and GPLv3 Java reference implementations of **Beagle**, developed by **Brian L. Browning** (University of Washington) and collaborators (**Sharon R. Browning**, **Ying Zhou**, and **Xiaowen Tian**):

- **Beagle 5.5** (`beagle.27Feb25.75f.jar`, Copyright © 2014–2024 Brian L. Browning)
- **Beagle 4.1** (`beagle.27Jan18.7e1.jar`, Copyright © 2014–2015 Brian L. Browning)
- Official Beagle website: [https://faculty.washington.edu/browning/beagle/beagle.html](https://faculty.washington.edu/browning/beagle/beagle.html)

If you use `beaglers` in published research, please cite the original Beagle publications corresponding to the methods used:

- **Genotype phasing (Beagle 5.2+ / two-stage PBWT phasing):**
  Browning, B. L., Tian, X., Zhou, Y., & Browning, S. R. (2021). Fast two-stage phasing of large-scale sequence data. *The American Journal of Human Genetics*, 108(10), 1880–1890.
- **Genotype imputation (Beagle 5.0+):**
  Browning, B. L., Zhou, Y., & Browning, S. R. (2018). A one-penny imputed genome from next-generation reference panels. *The American Journal of Human Genetics*, 103(3), 338–348.
- **Genotype calling and phasing from genotype likelihoods (Beagle 4.1):**
  Browning, B. L., & Browning, S. R. (2016). Genotype imputation with millions of reference samples. *The American Journal of Human Genetics*, 98(1), 116–126.
  Browning, S. R., & Browning, B. L. (2007). Rapid and accurate haplotype phasing and missing-data inference for whole-genome association studies by use of localized haplotype clustering. *The American Journal of Human Genetics*, 81(5), 1084–1097.

## License

This project is licensed under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`), matching the upstream Beagle license. See [LICENSE](LICENSE) for full details.
