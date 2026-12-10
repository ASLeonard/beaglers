# Accuracy Validation, Upstream Beagle Bugs & Triage Guide

When validating `beaglers` against Java **Beagle 5.5** (`beagle.27Feb25.75f.jar`) and **Beagle 4.1** (`beagle.27Jan18.7e1.jar`), output differences can come from three distinct sources:

1. **Bugs or numerical limitations in upstream Java Beagle** (where `beaglers` is intentionally fixed or more accurate).
2. **Expected Monte Carlo variance** between independent stochastic runs (`fastrand` vs `java.util.Random`, or two seeds of the exact same binary).
3. **Actual accuracy regressions in `beaglers`** caused by approximations (quantization, pruning, chunking, EM stopping, underflow).

Because `--exact` parity mode has been retired, **Java Beagle should be treated as a reference baseline—not infallible ground truth.** Whenever possible, benchmark both tools against **held-out / masked truth genotypes** and include same-tool seed controls.

---

## 1. Verified Bugs & Numerical Hazards in Upstream Java Beagle

The following issues were verified directly in the upstream Java sources under `beagle4/` and `beagle5/`:

### 1.1 Beagle 5.5 EM Early-Stopping Loop Is Dead Code
- **Upstream location:** `beagle5/phase/PhaseLS.java:133-138` and `beagle5/phase/HmmParamData.java:98-117`
- **Upstream defect:** `HmmParamData.addEstimationData()` explicitly documents *"The generated data is not cleared"*, yet resets all accumulators including `this.sumSwitchProb = 0.0;` after every single sample. Because `PhaseLS.getParamEst` tests `hpd.sumSwitchProbs() < maxSum`, the early-exit condition `maxSum = 20000.0 / nThreads` **never triggers**. Java Beagle always processes all `maxSamplesToAnalyze = 500` samples regardless of window length or thread count.
- **In `beaglers` ([src/phase/em.rs](src/phase/em.rs#L378-L387)):** Workers accumulate `worker_switch_sum += hpd.sum_switch_probs()` monotonically before clearing `hpd` for aggregation, activating the intended `20,000 / n_threads` stopping rule.
- **Observational impact:** On large windows with dense markers, `beaglers` stops EM parameter estimation earlier than Java Beagle, yielding slightly different learned `p_mismatch` / `recomb_intensity` values (and therefore slightly different Phase 1 HMM transitions). Neither is inherently wrong; both can be verified against held-out switch error rates.

### 1.2 Beagle 5.5 `f32` `DR2` Catastrophic Cancellation at Biobank Scale
- **Upstream location:** `beagle5/imp/ImputedRecBuilder.java:317-329`
- **Upstream defect:** `sumAlProbs`, `sumAlProbs2`, `meanTerm = sum*sum/(nInputTargHaps)`, `num = sum2 - meanTerm`, and `den = sum - meanTerm` are all computed in **32-bit `float`** (`24` bits of significand, `~7` decimal digits).
  - For a cohort of $N = 250\text{k}$–$500\text{k}$ samples ($2N = 5\times 10^5$–$10^6$ haplotypes) at a site with `AF = 0.5`, `sum ~ 5e5` and `sum*sum ~ 2.5e11` ($\approx 2^{38}$), losing 14+ bits of precision when subtracted from `sum2`. Worse, at ultra-rare sites where posterior uncertainty is tiny, `sum2 - meanTerm` and `sum - meanTerm` both suffer severe cancellation in `f32`.
- **In `beaglers` ([src/imp/emitter.rs](src/imp/emitter.rs#L2737-L2749)):** `sum_al_probs`, `sum_al_probs2`, `mean_term`, `num`, and `den` are accumulated and evaluated in **`f64`** (`53`-bit significand). Any `DR2` divergence between `beaglers` and Beagle 5.5 on $N > 50\text{k}$ biobank cohorts should first be checked for Java `f32` cancellation.

### 1.3 Beagle 5.5 `PlinkGenMap` Bounds & Telomere Overflow Bugs
- **Upstream location:** `beagle5/vcf/PlinkGenMap.java:286,294-295` and `388-393`
- **Upstream defect:**
  1. `closestIndex()` asserts `basePos.length >= 2` and checks `insPt == basePos.length`, indexing by chromosome count (`basePos.length`) instead of map points on that chromosome (`basePos[chrom].length`).
  2. `basePos()` throws `IllegalArgumentException` if window extrapolation past a flat telomere exceeds `Integer.MAX_VALUE` (seen on livestock/bovine maps).
- **In `beaglers` ([src/core/genmap.rs](src/core/genmap.rs#L259)):** Validates per-chromosome point counts properly and clamps extrapolated base positions to `[i32::MIN, i32::MAX]`.

### 1.4 Beagle 4.1 `SingleBaumLevel` Division-by-Zero / `NaN` Under Zero-Reachability
- **Upstream location:** `beagle4/sample/SingleBaumLevel.java:150-154,198,224`
- **Upstream defect:** When no outgoing `(edge1, edge2)` pair has emission `ep > 0.0` (e.g., inconsistent genotypes or strict reference DAGs under `--gl-ref-dag`), `valueSum == 0` triggers an `AssertionError` or divides `fwdValues` by zero (`NaN`), and similarly `bwdValueSum == 0` / `gtProbsSum == 0` yield `NaN` genotype probabilities.
- **In `beaglers` ([src/gl/single_baum.rs](src/gl/single_baum.rs#L444-L472,L512-L516,L562-L570)):** Falls back to emission-agnostic DAG transition priors when `edges1.is_empty()` and uniform genotype posteriors when `bwd_sum <= 0.0` or `gt_probs_sum <= 0.0`.

### 1.5 Beagle 4.1 `R2Estimator` Singleton Instability & Small-$N$ Calibration Bias
- **Upstream location:** `beagle4/vcf/R2Estimator.java:144-152` (matched in [src/cli/mod.rs](src/cli/mod.rs#L782-L844))
- **Mathematical behavior:**
  $$\mathrm{DR2} = \frac{\sum_i d_i^2 - \frac{1}{N}\left(\sum_i d_i\right)^2}{\sum_i \mathbb{E}[G_i^2] - \frac{1}{N}\left(\sum_i d_i\right)^2}$$
  For a site with $N - 1$ confident `0/0` samples ($d_i \approx 0$) and **one** uncertain carrier ($P(0/1) = p$, $P(1/1) = 0$, so $d_k = \mathbb{E}[G_k^2] = p$):
  $$\mathrm{DR2} = \frac{p^2 - p^2/N}{p - p^2/N} = \frac{p(1 - 1/N)}{1 - p/N} \approx p$$
  Because Beagle 4.1 runs only 5 burn-in + 5 phasing iterations with `nsamples=4` haplotypes sampled per iteration, noisy low-coverage singletons either retain a sampled carrier (`DR2 ≈ 0.5–0.96`) or collapse to monomorphic (`DR2 = 0.00`).
- Additionally, at small $N$ (`N=40` fixtures), Beagle 4.1's model-based `DR2` systematically overestimates empirical $R^2$ against true genotypes by `+0.03` to `+0.05` in both Java-faithful (`1092e9c`) and current `beaglers` (`HEAD`).

---

## 2. Empirical Case Study: Diagnosing the W5 / W6 Low `DR2` Pearson $r$

During laptop parity validation (`n_ref=500, n_targ=500, n_markers=2000`, `gl_cov=3.0` and `1.0`), `W5` (reference-free GL) and `W6` (`ref + gl`) showed `genotype_concordance = 0.994–0.997` and `ds_dosage_r2 = 0.989–0.996` against the pre-refactor `JavaRng` Beagle 4.1 port (`1092e9c`), yet `DR2` Pearson $r$ appeared low (`0.86–0.95` on W5, `0.94–0.986` on W6).

Controlled experiments isolating (a) seed variance within `1092e9c`, (b) Waves 1–4 structural refactors (`c1a57a3` vs `HEAD`), (c) thread-count determinism, and (d) ground-truth calibration established that **there was no bug in `beaglers`**:

| Comparison (`n=500` samples, `3x` GL unless noted) | All Sites `DR2 r` / `MAE` / `bias` | `MAF ≥ 0.005` `DR2 r` / `MAE` / `bias` |
|---|---|---|
| **W5 3x:** `1092e9c` seed 42 vs seed 43 *(same-binary noise floor)* | `0.9669` / `0.00476` / `-0.00068` | `0.7437` / `0.00184` / `-0.00012` |
| **W5 3x:** `HEAD` seed 42 vs seed 43 *(same-binary noise floor)* | `0.9436` / `0.00610` / `+0.00206` | `0.7051` / `0.00217` / `-0.00012` |
| **W5 3x:** `HEAD` seed 42 vs `1092e9c` seed 42 *(cross-version)* | `0.8621` / `0.00916` / `-0.00036` | `0.7321` / `0.00191` / `+0.00010` |
| **W6 3x:** `1092e9c` seed 42 vs seed 43 *(same-binary noise floor)* | `0.9779` / `0.00719` / `-0.00176` | `0.9980` / `0.00324` / `-0.00036` |
| **W6 3x:** `HEAD` seed 42 vs seed 43 *(same-binary noise floor)* | `0.9827` / `0.00669` / `+0.00039` | `0.9980` / `0.00321` / `-0.00033` |
| **W6 3x:** `HEAD` seed 42 vs `1092e9c` seed 42 *(cross-version)* | `0.9861` / `0.00577` / `+0.00054` | **`0.9983` / `0.00291` / `-0.00001`** |
| **W5 1x:** `HEAD` seed 42 vs seed 43 vs `HEAD` vs `1092e9c` | `0.9245` (`0.03390`) vs `0.9298` (`0.03356`) | `0.8245` vs `0.8310` |
| **W6 1x:** `HEAD` seed 42 vs seed 43 vs `HEAD` vs `1092e9c` | `0.9551` (`0.01886`) vs `0.9552` (`0.01935`) | `0.9240` vs `0.9306` |

1. **Same-binary seed variance equals cross-version variance:** `1092e9c` compared against *itself* with another seed exhibits `DR2 r = 0.7437` on `MAF ≥ 0.005` in W5 `3x`.
2. **Range compression:** In W5 `3x`, `95%` of markers lie inside `DR2 ∈ [0.97, 1.00]` (`std ≈ 0.006`), quantized to `0.01` VCF steps. An `MAE` of `0.0019` (< 1/5th of one VCF rounding step) drops Pearson $r$ mechanically to `~0.73` while true error is negligible. When W6 imputed sites span `[0.02, 1.00]`, common-site `DR2 r` is **`0.9983`** (`MAE = 0.0029`, `bias = -0.00001`).
3. **Ground-truth evaluation ([tests/fixtures/targ_chr22_truth.vcf.gz](tests/fixtures/targ_chr22_truth.vcf.gz)):**
   - **W5:** `HEAD` achieved **`0.9575` concordance / `0.9340` DS $R^2$** vs `1092e9c`'s `0.9502 / 0.9243`, with slightly better calibration (`MAE 0.0589–0.0640` vs `0.0631–0.0704`).
   - **W6:** `HEAD` achieved `0.9233 / 0.8511` vs `1092e9c`'s `0.9248 / 0.8532` (noise floor).
4. **Zero concurrency leakage:** `HEAD` `--nthreads 1` vs `--nthreads 10` on both W5 and W6 produced `1.000000` genotype concordance, `0` switch errors, and `1.000000` `DR2 r` (`MAE = 0.000000`).

---

## 3. Potential `beaglers` Risk Areas to Watch

Because `beaglers` intentionally uses tighter pruning, quantization, chunking, and fixed EM stopping than Java Beagle, monitor these specific mechanisms for real accuracy regressions on HPC cohorts:

| Mechanism | Potential Risk Scenario | How to Detect & Isolate |
|---|---|---|
| **GL Beam Pruning (`BEAM_REL_CUTOFF = 1e-6`, [src/gl/single_baum.rs](src/gl/single_baum.rs#L14))** & **`EMPTY_IBS_FALLBACK_CAP = 32` ([src/gl/recomb_baum.rs](src/gl/recomb_baum.rs#L18))** | Diverse multi-ancestry cohorts, multiallelic GL sites, or ultra-low coverage (`< 0.5x–1x`) where true paths temporarily drop below `1e-6 * max` | Compare `GT` concordance & `DS R^2` against Java Beagle 4.1 stratified by ancestry, coverage, and biallelic vs multiallelic |
| **`CsrStateProbs` `u16` Quantization (`1/65535 ≈ 1.5e-5` step, [src/imp/state_probs.rs](src/imp/state_probs.rs))** & **`--max-state-probs`** | If `--max-state-probs` is set aggressively low (e.g., `< 64`) or at ultra-rare variants (`MAF < 1e-4`), subtle probability truncation can slightly shift `DS`/`DR2` | Compare uncapped default (`None`) vs `--max-state-probs` and stratify `DS R^2` / `DR2` bias at `MAF < 1e-3` |
| **`--sample-chunk` (default `100_000`, [src/cli/chunked.rs](src/cli/chunked.rs))** | Chunking breaks cross-chunk target-target haplotype sharing during phasing. Negligible with large reference panels (`chunk=2500` gave `0.99918` GT conc, `0.99946` `DR2 r`, `0.00094` `DR2` MAE on `5000` samples), but harmful if reference panel is small or absent (target-only phasing) | Re-run suspicious region with `--sample-chunk 0` (disables chunking); compare switch error rate vs chunked run |
| **`--gl-ref-dag` ([src/gl/gl_pipeline.rs](src/gl/gl_pipeline.rs))** | Builds DAG strictly from `--ref` haplotypes; target-private haplotypes or variants missing/divergent in `--ref` lose DAG edge support | Compare default GL+ref mode (`MergeableDag` from consensus + ref) vs `--gl-ref-dag` on target-enriched variants |
| **Fixed EM Early-Stop (`20,000 / nthreads`, [src/phase/em.rs](src/phase/em.rs#L378))** | On heterogeneous/admixed cohorts or very sparse arrays, early-stopping may stop slightly before Java's 500-sample sweep converges | Check `--profile` EM values or test `--no-em` / switch error rate sensitivity on sparse arrays |
| **`PhaseBaum2` Lazy Backward Scaling & `ImpLSBaum` Checkpointing** | Long monomorphic / zero-cM intervals at high state counts causing `f32` dynamic range loss | Check `DR2` bias and switch error rate specifically inside long LD blocks / centromeres / zero-cM stretches |

---

## 4. HPC Pre-v1.0 Validation & Triage Protocol

### Required Benchmark Controls
For every HPC workload comparing `beaglers` vs Java Beagle 5.5 / 4.1:
1. **Include a Same-Tool Seed Control:** Always run `Java Beagle seed=A` vs `Java Beagle seed=B` (and `beaglers seed=A` vs `beaglers seed=B`) to measure the stochastic variance floor before flagging `beaglers` differences.
2. **Score Against Masked / WGS Ground Truth:** Hold out ~1–5% of array markers before imputation (or compare low-coverage GL calls against high-depth WGS truth) so `beaglers` and Java Beagle are both evaluated objectively.
3. **Verify Thread-Count Determinism:** Spot-check `--nthreads 1` vs `--nthreads 96` (same `--seed`) using `fast_parity`; concordance, switch errors, `DS`, and `DR2` must remain `1.000000` / `0` / `0.000000` MAE.

### Recommended Metric Suite (Stratify by Truth/Ref MAF)
Compute all metrics overall **and** in MAF strata (`< 0.001`, `0.001–0.01`, `0.01–0.05`, `≥ 0.05`):
- **Phasing:** Switch error rate (SER) and flip error rate against phased truth (or trio-phased offspring).
- **Genotype / Imputation Accuracy:** Non-reference genotype concordance and **empirical dosage $R^2$ (`DS` vs truth)** per MAF bin.
- **INFO `DR2` Quality (instead of raw all-site Pearson $r$ alone):**
  - `DR2` **MAE** and **signed mean bias** (`mean(DR2_beaglers - DR2_beagle)`)
  - **`MAF ≥ 0.01` `DR2` Pearson $r$** (avoids singleton `0.0 ↔ 0.9` stochastic noise)
  - **`DR2` calibration curve:** `mean(DR2)` vs `mean(empirical R^2 against truth)` per `[0, 0.2, 0.4, 0.6, 0.8, 1.0]` bin (catches upstream `f32` cancellation too).

### Fast Triage Decision Tree When a Metric Looks Off
1. **Re-run `--nthreads 1` vs `--nthreads N` (same seed):**
   - Any mismatch ⇒ **threading / scratch-reuse bug in `beaglers`**.
2. **Compare `beaglers vs Beagle` delta to `Beagle seed A vs seed B` noise floor and check `DR2 MAE` + `MAF ≥ 0.01` stratification:**
   - Within noise floor / driven by `AF < 0.002` singletons or range compression (`std(DR2) < 0.02`) ⇒ **expected Monte Carlo variance, not a bug**.
3. **Compare both tools against masked ground truth (and check `beaglers` vs `Beagle` `DR2` at `N ≥ 50k`):**
   - If `beaglers` matches/beats Java Beagle on empirical $R^2$ / calibration while `DR2` differs at large $N$ ⇒ **upstream Java `f32` `DR2` cancellation or EM dead-code** (see §1.1–1.2).
   - If `beaglers` loses empirical $R^2$ or SER against truth ⇒ proceed to Step 4.
4. **Isolate the `beaglers` subsystem:**
   - Format round-trip parity (`fast_parity` across `.vcf.gz`, `.bcf`, `.bed`, `.pgen`) ⇒ checks I/O encoders.
   - Re-run with `--sample-chunk 0` ⇒ isolates chunking LD loss.
   - Re-run with `--no-em` (fixed params) ⇒ isolates EM estimation differences.
   - Compare GL default vs `--gl-ref-dag` ⇒ isolates DAG construction vs `SingleBaum`/`RecombSingleBaum` pruning.

---

## 5. Two-File Accuracy & Difference-Attribution Tool (`beaglers-parity`)

[`src/bin/beaglers-parity/main.rs`](../src/bin/beaglers-parity/main.rs) is a fast, streaming, parallel Rust validator shipped as a companion binary alongside `beaglers`. It takes one output file from Java Beagle (4.1 `gl=`/`gtgl=` or 5.5 `gt=`) and one output file from `beaglers` (`.vcf`, `.vcf.gz`, or `.bcf` via `bcftools`), quantifies agreement across every mode (`GT` phasing, `GT` imputation, `GL` calling, `GL`+`ref` imputation, biallelic & multiallelic), categorises every genotype and marker difference, and prints an attribution summary explaining *why* differences exist.

```bash
cargo build --release --bin beaglers-parity
./target/release/beaglers-parity ref.vcf.gz beaglers.vcf.gz \
    [--truth truth.vcf.gz] \
    [--markers-tsv markers.tsv] [--samples-tsv samples.tsv] [--json report.json]
```

### Genotype difference tiers (8 categories)
Every called `(marker, sample)` pair (plus `missing_mismatch` where one file is `./.`) is classified using every FORMAT field present in both files (`GT`, `DS`, `GP`, and phase-invariant `AP1`/`AP2`):

| Tier | Meaning |
| :--- | :--- |
| `exact` | Same unphased `GT`, all numeric fields identical (`<= 1e-6`) |
| `ulp_rounding` | Same `GT`, `GP`/`AP` within 1 printed ULP quantum (`0.01` auto-detected) and `DS` within `1×` (or `2×` when summed from two rounded terms) |
| `small_posterior` / `large_posterior` | Same `GT`, max numeric delta `<=` / `>` `--small-tol` (`0.05`) |
| `boundary_tie` | `GT` differs, both posteriors within `--tie-tol` (`0.05`) of the call boundary |
| `uncertain_flip` | `GT` differs, neither side confident (`max(GP) < --confident-gp`, default `0.90`) |
| `confident_flip` | `GT` differs with at least one confident call (split into `het<->hom` vs `0/0<->1/1`) |
| `missing_mismatch` | Called in one file, missing (`./.`) in the other |

### Marker attribution & numerical audit (9 categories)
Each matched marker is assigned a primary cause to separate numerical artifacts from statistical/model differences:

| Category | Diagnosis |
| :--- | :--- |
| `exact` | All genotypes `exact` and `INFO/DR2`, `INFO/AF` within half a printed quantum |
| `float_rounding_only` | Genotypes only in `exact`/`ulp_rounding`/`boundary_tie` and `INFO` within 1 quantum |
| `info_f32_precision` | Sample dosages match (`MAE <= quantum`, no confident flips), but `INFO/DR2` or `AF` diverges and the per-marker `f32`-vs-`f64` `AP`/`DS` audit or analytical `f32` ULP step flags `f32` accumulation/cancellation error (e.g. Beagle 5.5 §1.2) |
| `info_dr2_formula` | Sample dosages closely match, but `DR2` differs (`>= 0.02`) because one file emits diploid `R2Estimator(GP)` (Beagle 4.1) while the other emits hard-consensus `{0.00, 1.00}` or haploid `ImpLS` `DR2` |
| `imp_flag_mismatch` | Genotyped in one file and `IMP` in the other (e.g. sites dropped by PLINK allele reconciliation) |
| `rare_variant_noise` | `MAF < 0.005` or `<= 5` ALT copies (expected singleton Monte Carlo variance) |
| `systematic_dosage_bias` | `|mean dDS| >= --bias-tol` (`0.02`) and `|t| >= --marker-t` (`4.0`) |
| `confident_discordance` | Confident `GT` flip rate `>= --disc-tol` (`0.02`) or `>= 2` flips & `>= 1%` |
| `posterior_mc_jitter` | Remaining zero-mean posterior or uncertain-GT sampling variance |

The report also computes per-file FORMAT self-consistency checks (`GT != argmax(GP)`, `GP_sum != 1`, `DS != AP1+AP2`, `DS != GP_dose`), spatial clustering of divergent markers into haplotype segments, per-sample quantile concentration (`--samples-tsv`), `INFO/DR2` stratified at `MAF >= 0.01`, and optional `--truth` accuracy with `DR2` calibration bins.

### Performance
On a 10-core laptop, `beaglers-parity` compares a 1,000-sample × 40,000-marker `GT:DS:AP1:AP2:GP` pair (40M genotypes) in **0.53 s (~77 M genotypes/s) with ~451 MB peak RSS** including `--markers-tsv`, `--samples-tsv`, and `--json`.

> [!NOTE]
> Beagle 4.1 `gl=` + `ref=` emits only the GL markers, with unphased `GT`. `beaglers` also emits reference-only `IMP` markers through `ImpLS`. Those markers appear as `only in test` and are scored under `beaglers-all` when `--truth` is supplied.
