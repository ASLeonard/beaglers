# `beaglers`: Rust Reimplementation Plan (Beagle 5.5 GT + Beagle 4.1 GL + Native BED/PGEN)

## 1. Executive Summary & Goals

`beaglers` is an internal, high-throughput, low-memory Rust reimplementation combining **Beagle 5.5** (`beagle5/`, 135 files / 32,647 Java lines) for hard-called genotype (`GT`) phasing and imputation with **Beagle 4.1** (`beagle4/`, 166 files / 38,867 Java lines) for genotype-likelihood (`GL`/`PL`) calling and phasing. Its primary objective is eliminating JVM memory overhead and `.vcf.gz` conversion bottlenecks in massive-cohort imputation pipelines feeding a downstream Rust GCTA rewrite.

### Primary Workflows

1. **Array / Hard-Call Cohort Pipeline (Beagle 5 Engine):**
   `PLINK1 BED (.bed/.bim/.fam) -> GT Phasing (PBWT + PhaseBaum2) & Imputation (ImpLS) -> PLINK1 BED (or PGEN / VCF.GZ)`
2. **Low-Coverage Sequencing Pipeline (Beagle 4 GL Front-End + Beagle 5 Imputation):**
   `VCF/BCF (GL/PL) -> GL Calling & Phasing (MergeableDag + SingleBaum/RecombSingleBaum) -> ImpLS Imputation -> PLINK1 BED (or PGEN / VCF.GZ)`
3. **Reference Panel Inputs:**
   - `.bref3` (native pure-Rust reader matching `beagle5/bref/Bref3Reader.java`)
   - `.vcf` / `.vcf.gz` / `.bcf`
   - Optional `.pgen` in Milestone 5 via a shared thin `pgenlib` FFI crate (explicitly avoiding rewriting PLINK/`pgenlib`).

### Explicit Non-Goals (v1)

- **No PLINK/PGEN rewrite:** `.bed`/`.bim`/`.fam` is ~300–400 LOC in pure Rust; if `.pgen` input or compressed `.pgen` output is needed later, wrap `pgenlib` via FFI (or emit minimal uncompressed `.pgen` mode `0x02`/`0x10`).
- **No Beagle 4 refined IBD (`beagle4/ibd/`):** Focuses strictly on phasing, calling, and imputation.
- **No legacy `.bref` v1/v2 support:** Only `.bref3` (matching `beagle5/vcf/RefTargSlidingWindow.java`).
- **No exotic VCF INFO/FORMAT preservation beyond core phasing/imputation fields** (`GT`, `DS`, `AP1`/`AP2`, `GP`, `DR2`, `AF`, `IMP`, `END`).

---

## 2. Unified Pipeline Architecture & Crate Layout

Both Beagle 5 (`beagle5/main/Main.java`) and Beagle 4 (`beagle4/main/MainHelper.java`) already separate file I/O, sliding window orchestration, per-window phasing/imputation, and output emission. `beaglers` preserves this clean boundary behind format-agnostic Rust traits so `BED` and `VCF/BCF` inputs share the exact same `ImpLS` imputation engine and `ImputedWriter` backend.

### Dataflow Architecture

```text
  [Inputs]                                [Windowing & Core]                    [Outputs]

  PLINK1 .bed/.bim/.fam ──┐
                          ├──► TargetReader ──┐
  VCF / VCF.GZ (GT) ──────┘                   │
                                              ├──► SlidingWindow (cap = 1)
  VCF / BCF (GL / PL) ───────► GlReader ──────┤        │
                                              │        ├──► gt= mode ──► PhaseLS (beagle5)
  Bref3 / VCF.GZ / BCF ──────► RefReader ─────┘        │                 (PBWT + PhaseBaum2 + Stage2Baum)
                                                       │                        │
                                                       └──► gl= mode ──► GlPhase (beagle4)
                                                                         (Dag + SingleBaum/RecombSingleBaum)
                                                                                │
                                                                                ▼ (PhasedGT / RefPanel)
                                                                         ImpLS (beagle5)
                                                                         (ImpIbs + ImpLSBaum + CSR StateProbs)
                                                                                │
                                                                                ▼ (Inline DR2 / MAF / Hardcall QC)
                                                                         ImputedWriter ──► .bed/.bim/.fam (+ .dr2)
                                                                                       ──► .vcf.gz (libdeflate)
                                                                                       ──► .pgen (optional M5)
```

### Cargo Workspace Structure

| Crate | Responsibility | Java Source Counterparts |
| :--- | :--- | :--- |
| `beaglers-core` | SoA `MarkerTable` + string arena, `SampleTable` + `Pedigree`, `GeneticMap`, bit-packed `HaplotypeMatrix` (`XRefGT`), `RefPanel` (`SeqCoder3` + sparse low-MAF records), quantized `GlMatrix`, `SlidingWindow` | `beagle5/vcf/*`, `beagle5/blbutil/BitArray.java`, `beagle5/ints/*`, `beagle5/main/Pedigree.java`, `beagle4/vcf/BasicGL.java` |
| `beaglers-io` | `TargetReader`, `RefReader`, `ImputedWriter` traits; pure-Rust `.bed`/`.bim`/`.fam` (`memmap2`), `&[u8]` VCF + `libdeflate` BGZIP, `.bref3` reader, optional `noodles-bcf` & `pgenlib` FFI | `beagle5/bref/*`, `beagle5/vcf/VcfIt.java`, `beagle5/blbutil/BGZIPOutputStream.java`, `beagle5/main/WindowWriter.java` |
| `beaglers-phase` | Beagle 5.5 Stage 1 & Stage 2 phasing: `PbwtDivUpdater`, `PbwtPhaseIbs`, `BasicPhaseStates`, `PhaseBaum2`, `HmmUpdater`, `Stage2Baum`, `HmmParamData` EM updates | `beagle5/phase/*`, `beagle5/beagleutil/PbwtDivUpdater.java` |
| `beaglers-gl` | Beagle 4.1 GL front-end: arena-flattened `MergeableDag`/`ImmutableDag`, `LinkageEquilibriumDag`, `SingleBaum`, `RecombSingleBaum`, `ConsensusPhaser`, `GenotypeCorrection`, `GenotypeValues` | `beagle4/dag/*`, `beagle4/sample/*`, `beagle4/main/HapPairSampler.java`, `beagle4/main/MainHelper.java` |
| `beaglers-imp` | Beagle 5.5 imputation: `ImpData`, `ImpIbs`, `ImpStates`, `ImpLSBaum`, CSR `StateProbs`, streaming `ImputedClusterEmitter` with inline `DR2`/`AF` QC filtering | `beagle5/imp/*` |
| `beaglers-cli` | CLI binary supporting Beagle-style `key=val` or `--flag val` options (`--bed`, `--gt`, `--gl`, `--gtgl`, `--ref`, `--out`, `--out-format`, `--min-dr2`, `--min-maf`, `--hardcall-thresh`, `--sample-chunk`, `--java-rng`) | `beagle5/main/Main.java`, `beagle5/main/Par.java`, `beagle4/main/Par.java` |

> **Scaling Note on `beagle4` GL Mode for Massive Cohorts:**
> `beagle4/dag/MergeableDag.java` builds a single haplotype-cluster DAG across all samples in the window, which scales poorly past tens of thousands of samples. In `beaglers-gl`, when a reference panel is supplied (`ref=`), we can optionally build the DAG from the reference panel (or a fixed-size subsample) and evaluate target samples in independent `--sample-chunk` batches. If reference-free `gl=` scaling at 100k+ samples becomes a priority later, `beaglers-gl` is cleanly isolated enough to swap in a diploid Li & Stephens ($O(K^2)$ SIMD) kernel without touching I/O or `beaglers-imp`.

---

## 3. Memory Management & Massive-Cohort Scalability Plan

Beagle 5 already avoids boxed primitives where possible (`BitArray`, `LowMafDiallelicGTRec`, `SeqCoder3`), yet at biobank scale (50k–500k samples, millions of markers) HotSpot's object model and allocation patterns still create severe RSS pressure. Below are the specific bottlenecks inspected in `beagle5/` and `beagle4/` and their Rust replacements.

### Java Bottlenecks vs. Rust Replacements

| Component | Observed Bottleneck in Java Source | Rust Replacement Strategy | Expected Impact |
| :--- | :--- | :--- | :--- |
| **Runtime & Heap** | JVM requires 1.5×–2× live-set GC headroom; HPC users over-provision `-Xmx`. | Deterministic RAII `Drop` per window + `mimalloc`/`jemalloc` global allocator to avoid multi-thread arena bloat. | **1.5×–2× lower baseline RSS** |
| **`StateProbs`** | `beagle5/imp/StateProbsFactory.java` (`BasicStateProbs`, lines 136–148) stores `int[][]`, `float[][]`, `float[][]` = **3 separate heap arrays per marker per target hap** (16B JVM headers + 8B refs each). At 100k haps × 5k markers = 1.5B arrays. | **Flat CSR layout per haplotype:** `offsets: Vec<u32>`, `haps: Vec<u32>`, `probs: Vec<f32>`, `probs_p1: Vec<f32>`. Zero per-marker heap headers. | **3×–5× lower `StateProbs` RAM** |
| **`Marker` & `RefGT`** | `beagle5/vcf/RefGT.java` holds `RefGTRec[]`; `Marker.java` stores one `String fields` + object header per marker. | **SoA `MarkerTable`:** parallel `Vec<u16>` (`chrom_idx`), `Vec<i32>` (`pos`), `Vec<u16>` (`field_info`), `Vec<u32>` (`str_offsets`) indexing a single `Vec<u8>` arena. | **~2×–3× lower marker metadata RAM** |
| **Worker Scratch** | `PhaseBaum2.java` (`byte[3][nMarkers][maxStates]`), `Stage2Baum.java` (`int[2][nStage1][maxStates]`), `ImpLSBaum.java` (`boolean[nMarkers][maxStates]`) allocate ragged arrays per thread; `Stage2Baum.java:137` & `ImputedVcfWriter.java:152` allocate per-site/per-hap. | Reusable **WorkerScratch** struct per `rayon` thread using flat contiguous `Vec`s (`n_markers * max_states`), bit-packed `alleles_match`, and stack/reused `al_probs` buffers. | **Zero inner-loop heap allocations** |
| **GL Storage** | `beagle4/vcf/BasicGL.java` delegates per-marker `VcfEmission` objects; raw `f32` likelihoods take 12B/sample/marker (biallelic). | **Quantized `GlMatrix`:** `u8` Phred-scaled PLs (3 bytes/sample/biallelic marker) decoded via a 256-entry `f32` LUT; sparse exception list for confident hom-ref/missing calls; sidecar arena for multiallelics. | **4×+ lower GL storage RAM** |
| **Beagle 4 DAG & Baum** | `MergeableDag.java` & `SingleBaumLevel.java` chase heap objects and resize per-level arrays (`edges1`, `edges2`, `fwdValues`). | **Arena CSR DAG** (`Vec<u32>` node/edge spans) + retained `lowmem` $\sqrt{M}$ checkpointing (`ceil(sqrt(1 + 8*L)/2) + 1` levels, matching `SingleBaum.java:100-102`). | **3×–5× lower DAG/Baum RAM** |
| **Output Buffering** | `beagle5/main/WindowWriter.java:136-140` materializes `UnsignedByteArray[]` for **all** clusters in parallel before writing; `ImputedRecBuilder.java` keeps a `StringBuilder` per marker. | Bounded ordered streaming channel (`nthreads * 2` chunks): workers format/pack `.bed` or compress BGZIP blocks and flush sequentially as clusters complete. | **O(threads) output RAM** |

### Target Sample Chunking (`--sample-chunk`) for 100k–500k+ Cohorts

When imputing against a reference panel (or running reference-guided GL phasing), target haplotypes are independent given the reference panel (in `ImpLS` and Stage 2/reference-guided GL). Adding `--sample-chunk <N>` (e.g., 10,000–25,000 samples per pass):
- Bounds peak RSS to $O(N_{\text{ref}} + N_{\text{chunk}})$ rather than $O(N_{\text{ref}} + N_{\text{total}})$ by capping live `StateProbs` and `PhaseData` arrays.
- **BED output note:** Because PLINK `.bed` is variant-major (all samples for variant $m$ contiguous in `ceil(N_total / 4)` bytes), chunked imputation either:
  1. Streams single-chunk runs directly to `.bed` when all target samples fit in RAM (most cohorts up to ~100k samples fit comfortably in Rust once `StateProbs` is CSR-flattened), or
  2. Writes per-chunk temporary variant-major `.bed` shards and performs a fast sequential byte-interleave pass (bit-aligning non-multiple-of-4 chunk boundaries) at the end of each window.

---

## 4. Throughput & SIMD Optimization Plan

HotSpot C2 JIT already optimizes simple scalar loops well, so achieving **2×–4×+ end-to-end throughput gains** relies on removing JVM/I/O bottlenecks and enabling explicit vectorization:

1. **Persistent Thread Pool (`rayon`):**
   Replace per-iteration `Executors.newFixedThreadPool(nThreads)` creation in `beagle5/phase/PhaseLS.java:66` and `beagle5/imp/ImpLS.java:58` (and mixing with `ForkJoinPool.commonPool()`) with a single global `rayon::ThreadPool` initialized once at startup.
2. **Explicit SIMD + FMA in HMM Kernels (`wide` or `pulp`):**
   - In `beagle5/phase/HmmUpdater.java` (`fwdUpdate` / `bwdUpdate`) and `beagle5/imp/ImpLSBaum.java` (`setFwdValues` / `setBwdValue`), Java's indirect lookup `pMismatch[mismatch[k]]`, scalar ternary `allelesMatch[m][j] ? pNoErr : pErr`, and strict left-to-right float accumulation (`fwdSum += fwd[k]`) block C2 auto-vectorization.
   - Replace with SIMD mask-select (`simd_select` on 8-lane AVX2 / 16-lane AVX-512 / 4-lane NEON), FMA (`scale.mul_add(fwd[k], shift)`), and 4-to-8-lane independent accumulators for horizontal sums (same for the 4 dot products in `PhaseBaum2.java:331-336`).
3. **Word-Level Bitwise Mismatch Construction:**
   `BasicPhaseStates.java:286-305` compares `BitArray` ranges sequentially per state. In Rust, operating directly on `&[u64]` words (`(w1 ^ w2) & mask == 0`) constructs mismatch masks at memory-bandwidth speed.
4. **Zero-Allocation `PbwtDivUpdater`:**
   `beagle5/beagleutil/PbwtDivUpdater.java:181-182` calls `a[al].toArray()` and `d[al].toArray()` on every allele of every PBWT step (`IntList.toArray()` allocates via `Arrays.copyOf` only to immediately `System.arraycopy` and discard it), and accesses `rec.get(prefix[i])` through polymorphic `IntArray` virtual dispatch. In Rust, reuse pre-allocated scratch `Vec<i32>`/`Vec<u32>` slices with `copy_from_slice` and monomorphize over the compact allele storage variants.
5. **Fast I/O (`memmap2`, `&[u8]` Parsing, `libdeflate`):**
   - `BED` decoding/encoding via `memmap2` + 256-byte lookup tables (4 samples/byte at GB/s).
   - Zero-copy `&[u8]` VCF parsing (no per-line `String` allocations).
   - `libdeflate` (via `libdeflater`) replacing JDK's `Deflater` in `BGZIPOutputStream.java` (**2×–4× faster** BGZIP compression/decompression).
   - Inline `DR2` and `AF` filtering (`--min-dr2`, `--min-maf`) *before* formatting/compressing output bytes.

---

## 5. File Format Specifications & Edge Cases

### 5.1 PLINK1 BED / BIM / FAM (`--bed` / `--out-format bed`)

- **Reading `.bed` / `.bim` / `.fam`:**
  - Validate 3-byte magic `0x6C 0x1B 0x01` (SNP-major mode; reject or transpose rare individual-major `0x00`).
  - Map `.fam` columns 3–4 (`PAT`, `MAT`) directly into `Pedigree` (`beagle5/main/Pedigree.java`).
  - Use `.bim` column 3 (`cM`) as genetic position fallback when `--map` is not supplied (defaulting to physical-bp linear scaling only if all `cM == 0`).
- **Allele Reconciliation (`A1`/`A2` vs. Reference `REF`/`ALT`):**
  - PLINK `.bim` `A1`/`A2` does **not** guarantee `ALT`/`REF` orientation.
  - At every overlapping marker `(chrom, pos)`, match target `(A1, A2)` against reference `(REF, ALT)` for biallelic sites:
    1. Exact (`A1 == ALT && A2 == REF`) → keep.
    2. Swapped (`A1 == REF && A2 == ALT`) → flip target dosage (`0 <-> 2`, unphased `1` unchanged).
    3. Optional `--allow-strand-flip`: complement non-ambiguous SNPs (`A<->T`, `C<->G`), **dropping strand-ambiguous `A/T` and `C/G` SNPs** when strand flipping is enabled (or strict-dropping all mismatches by default, logging counts).
- **Writing Imputed `.bed` / `.bim` / `.fam` + `.dr2` Sidecar:**
  - **Multiallelic handling:** `.bed` is strictly biallelic. Default policy: `--bed-multiallelic skip` (drop multiallelic sites from `.bed` output and log summary counts) or `--bed-multiallelic split` (emit one biallelic pseudo-record per ALT allele `REF vs ALT_k`).
  - **Hard-call thresholding (`--hardcall-thresh`):** Given normalized haplotype allele probabilities $a_1, a_2$ (matching `ImputedRecBuilder.java`), derive diploid genotype probabilities $P(0/0), P(0/1), P(1/1)$ (for biallelic: $a_1[0]a_2[0]$, $a_1[0]a_2[1] + a_1[1]a_2[0]$, $a_1[1]a_2[1]$). If $\max_g P(g) < \text{thresh}$ (default e.g. `0.0` for pure best-guess or `0.9` for clean GCTA GRMs), emit BED missing `01`; otherwise encode `00` (`A1/A1`), `10` (`A1/A2`), or `11` (`A2/A2`).
  - **QC Sidecar (`<out>.dr2.tsv`):** Since `.bim` cannot store `DR2` or `AF`, emit a lightweight tabular sidecar (`CHROM POS ID REF ALT AF DR2 IMP`) alongside `.bed`/`.bim`/`.fam`, and apply `--min-dr2` / `--min-maf` inline before writing `.bed`/`.bim`.

### 5.2 VCF / VCF.GZ / BCF (`GL` / `PL` / `GT`)

- **Beagle 4 `GL`/`PL` Semantics (`beagle4/vcf/VcfRecGTParser.java`, `BasicGL.java`):**
  - Support both `GL` ($\log_{10}$ likelihoods) and `PL` (Phred-scaled integer likelihoods, $10^{-PL/10}$), plus `gtgl=` mode (prefer `GT` when non-missing, fall back to `GL`/`PL`).
  - Apply Beagle 4's `maxlr` likelihood-ratio clamping (`default = 5000.0` from `beagle4/main/Par.java:123`) so extreme likelihoods do not break `u8` quantization or cause numerical collapse in `SingleBaum`.
  - Normalize per-sample likelihoods so $\max_g L(g) = 1.0$, storing quantized Phred scores `0..255` in `GlMatrix` (where `255` = effectively impossible / $0.0$).

### 5.3 Bref3 (`beagle5/bref/`)

- Port `Bref3Header.java` and `Bref3Reader.java` in pure Rust:
  - Parse big-endian header, sample list, and `Bref3` block headers (`nRecs`, `chrom` UTF, `nSeq` `u16`, `hapToSeq` `u16[]`).
  - Handle both `flag == 0` (`HapRefGTRec` sequence-coded records) and `flag == 1` (`AlleleRefGTRec` / sparse minor-allele records), plus `Marker::readNonPosFields` (`SNV_PERMS` bit-packed SNVs vs. stored `fields` string).
  - Verify against real `.bref3` reference files generated by Java Beagle 5.5.

### 5.4 Optional PLINK2 PGEN (Milestone 5)

- **Never rewrite `pgenlib`.** If dosage-preserving `.pgen` output or `.pgen` reference input is required for the Rust GCTA rewrite:
  - **Option 1 (shared internal crate):** Thin `cc` + `bindgen` wrapper around Chris Chang's `pgenlib` (`chrchang/plink-ng`, LGPLv3 — compatible with GPLv3), exposing `PgenReader`/`PgenWriter` for `GT`, phase, and `DS`, shared directly between `beaglers` and your GCTA rewrite.
  - **Option 2 (pure-Rust uncompressed writer only):** ~400–600 LOC writing valid uncompressed PGEN mode `0x02` (hard calls) or `0x10` (2-bit `GT` + 16-bit `DS` dosage track), readable by `plink2` and `pgenlib` with zero C++ dependencies.

---

## 6. Phased Implementation Roadmap (Milestones 0–5)

### Milestone 0: Workspace & Oracle Test Harness `[x]`
- [x] Initialize Cargo workspace (`beaglers-core`, `beaglers-io`, `beaglers-phase`, `beaglers-gl`, `beaglers-imp`, `beaglers-cli`).
- [x] Curate small/medium test fixtures (e.g., 1000 Genomes chr22 subsets: phased `.vcf.gz`/`.bref3` ref, unphased `.bed`/`.bim`/`.fam` target, low-coverage `PL`/`GL` `.vcf.gz` target, genetic map, `.ped`).
- [x] Add automated test harness scripts invoking existing Java `beagle5/` and `beagle4/` JARs as ground-truth oracles for parity comparisons.

### Milestone 1: Core Data Structures & I/O Layer `[x]`
- [x] Implement `MarkerTable`, `SampleTable`, `Pedigree`, `GeneticMap`, `HaplotypeMatrix` (`BitArray` words), `RefPanel`, and `SlidingWindow` channel.
- [x] Implement pure-Rust `.bed`/`.bim`/`.fam` reader & writer (with allele reconciliation tests), `.bref3` reader (round-trip tested against Java Beagle 5), and `&[u8]` + `libdeflate` VCF/VCF.GZ reader & writer.
- [x] **Deliverable:** Round-trip `BED <-> VCF` and `.bref3` decoding tests passing with exact marker/genotype identity.

### Milestone 2: Beagle 5 Imputation Engine (`ImpLS`) `[x]`
- [x] Port `ImpData`, `ImpIbs` (+ `CodedSteps`), `ImpStates`, `ImpLSBaum`, CSR-flattened `StateProbs`, and streaming `ImputedClusterEmitter` (computing `DR2`, `AF`, `DS`, `GP` and writing `.bed`/`.bim`/`.fam` + `.dr2.tsv` or `.vcf.gz`).
- [x] Add inline `--min-dr2`, `--min-maf`, and `--hardcall-thresh` filtering.
- [x] **Deliverable:** Pre-phased target imputation parity validated against Java Beagle 5.5 on chr22 (`DR2` correlation and imputed dosage $r^2 > 0.999$).

### Milestone 3: Beagle 5 Phasing Engine (`PhaseLS` Stage 1 & 2) `[x]`
- [x] Port `PbwtDivUpdater` (zero-allocation), `PbwtPhaseIbs`, `BasicPhaseStates`, `PhaseBaum2`, `HmmUpdater`, `Stage2Baum`, `LowFreqPhaseIbs`, and `HmmParamData` EM updates.
- [x] Implement `Main` window overlap splicing (`phasedOverlap`).
- [x] **Deliverable:** Complete end-to-end `BED -> GT phase & impute -> BED` pipeline validated against Java Beagle 5.5 (`plink2 --vcf` conversion baseline) on switch error rate and imputation $r^2$.

### Milestone 4: Beagle 4 GL Front-End (`gl=`) `[x]`
- [x] Port quantized `GlMatrix`, arena-flattened `MergeableDag`/`ImmutableDag`, `LinkageEquilibriumDag`, `SingleBaum`, `RecombSingleBaum` (with `lowmem` $\sqrt{M}$ checkpointing), `ConsensusPhaser`, `GenotypeCorrection`, and `GenotypeValues`.
- [x] Wire GL-phased output directly into Milestone 2's `ImpLS` + BED/VCF writer (and support reference-free GL calling/phasing when `--ref` is omitted).
- [x] **Deliverable:** Complete `VCF (GL/PL) -> GL phase & impute -> BED` pipeline validated against Java Beagle 4.1 (`gl=` mode) on genotype concordance and $r^2$.

### Milestone 5: SIMD, Large-Cohort Scaling, BCF & Optional PGEN `[x]`
- [x] Vectorize `HmmUpdater`, `ImpLSBaum`, and `PhaseBaum2::phase_het` using `wide`/`pulp` (AVX2/AVX-512/NEON) + FMA.
- [x] Add `mimalloc`/`jemalloc`, `--sample-chunk` bounded-RSS execution + chunked BED assembly, binary BCF input (`noodles-bcf`), and optional `pgenlib` FFI (or pure-Rust uncompressed `.pgen` dosage writer) for direct GCTA ingestion.
- [x] **Deliverable:** Benchmark report at 1k / 10k / 100k+ samples showing peak RSS and wall-clock speedups vs. Java Beagle 4.1 & 5.5.

---

## 7. Verification, Parity & Benchmarking Plan

1. **Deterministic Unit & RNG Parity (`--java-rng`):**
   - Implement Java's 48-bit LCG (`(seed ^ 0x5DEECE66DL) & ((1L << 48) - 1)`) behind a `--java-rng` test flag so `PbwtPhaseIbs`, `ImpIbs`, `Stage2Baum`, `BasicPhaseStates`, and `SingleBaum` can be unit-tested step-by-step against Java outputs.
   - Verify exact floating-point tolerances (including denormal/underflow guards such as `MIN_VALUE = 100 * Float.MIN_VALUE` in `beagle4/sample/SingleBaumLevel.java:39`).
2. **Statistical Accuracy Parity:**
   - **GT Phasing:** Switch error rate on held-out trio-phased haplotypes (Rust vs. Beagle 5.5).
   - **Imputation:** Masked-array $r^2$ stratified by MAF bins (`<0.5%`, `0.5–5%`, `>5%`) and `DR2` calibration (Rust vs. Beagle 5.5).
   - **GL Mode:** Genotype concordance, non-reference discordance, and dosage $r^2$ on downsampled 1×–4× WGS data (Rust vs. Beagle 4.1).
3. **Downstream GCTA Interoperability:**
   - Validate emitted `.bed`/`.bim`/`.fam` (and `.pgen` if enabled) with `plink2 --freq --missing` and ingest directly into the Rust GCTA rewrite to verify GRM correlation ($r > 0.9999$) against the legacy `PLINK -> Java Beagle -> PLINK -> GCTA` pipeline.
4. **Performance & Memory Benchmarks:**
   - Matrix: `N = 1,000`, `10,000`, `100,000` target samples × `M_ref = 50,000` haplotypes across `1`, `8`, `32` threads.
   - Measure Peak RSS (`/usr/bin/time -v` / `heaptrack` / `dhat`) and phase-level wall time (Input I/O, PBWT/DAG, Phasing HMM, Imputation HMM, Output Formatting/Compression).

---

## 8. Risks, Mitigations & Open Decisions

### Key Risks & Mitigations

- **PLINK `A1`/`A2` vs. `REF`/`ALT` swaps & ambiguous SNPs:** Strict allele reconciliation at load time; refuse or explicitly log ambiguous `A/T`, `C/G` sites under `--allow-strand-flip`.
- **`MergeableDag` scaling on massive `gl=` cohorts:** Mitigate via reference-guided DAG construction + `--sample-chunk`, with a clean trait boundary in `beaglers-gl` to introduce a diploid Li & Stephens kernel if reference-free 100k+ GL cohorts are required.
- **BED variant-major layout under `--sample-chunk`:** Keep chunks large enough to fit 1 chunk in RAM cleanly, or write per-chunk `.bed` shards followed by a fast sequential bit-aligned merge per window.
- **Floating-point underflow in long HMM chains:** Mirror Beagle's normalization-per-marker scaling (`lastSum`, `fwdSum`) and `MIN_VALUE` clamping; test extreme windows (`>100k` markers) for `NaN`/`Inf`.
- **Licensing:** Both `beagle4/` and `beagle5/` are **GPLv3**, so `beaglers` (including any LGPLv3 `pgenlib` wrapper) must carry a GPLv3-compatible license if distributed.

### Locked Decisions (Before Milestone 1)

1. **Dosages vs. Hard Calls for GCTA (`--out-format bed|vcf|pgen`):** Support `.bed`/`.bim`/`.fam` (+ `.dr2.tsv` sidecar) and `.vcf.gz` in M1/M2, plus a pure-Rust uncompressed `.pgen` mode `0x02`/`0x10` writer in M5 via `--out-format bed|vcf|pgen`.
2. **`gl=` Reference Mode:** Support both reference-free cohort mode and `--ref` mode (`--impute false` for Beagle 4.1 GL calling/phasing parity, and `--impute true` for direct handoff into `ImpLS`), with optional `--gl-ref-dag` reference-guided DAG construction for large cohorts.
3. **Multiallelic BED Policy:** Support `--bed-multiallelic skip|split`, defaulting to `skip`.

---

## 9. Progress & Commit Log

- **Stage 0 (Milestone 0 — Workspace & Oracle Harness):** Initialized 6-crate Cargo workspace (`edition = "2024"`, offline dependencies pinned), GPLv3 `LICENSE`, `.gitignore`, complete unit-tested `crates/beaglers-core` (25 tests passing), `beaglers-io` traits + crate stubs, Java 27 oracle build script (`scripts/build_oracles.sh` -> `oracle_jars/{beagle5,bref3,unbref3,beagle4}.jar`), seeded chr22 fixture generator (`scripts/gen_fixtures.py` -> `tests/fixtures/`), and parity comparison tool (`scripts/compare_parity.py`).
- **Stage 1 (Milestone 1 — `beaglers-io`):** Implemented pure-Rust `memmap2` `.bed`/`.bim`/`.fam` reader/writer with allele reconciliation & `.dr2.tsv` sidecar (`plink_bed.rs`), big-endian `.bref3` reader (`bref3.rs`), zero-copy `&[u8]` VCF reader/writer + parallel `libdeflater` BGZIP (`vcf.rs`, `bgzip.rs`), and bounded `crossbeam-channel` sliding windows (`sliding_window.rs`). Workspace tests: 40 passed, 0 failed (25 `beaglers-core` unit + 10 `beaglers-io` unit + 5 `beaglers-io` integration tests verifying 600x240 `ref_chr22.bref3` vs `ref_chr22.vcf.gz` exact parity, `BED <-> VCF` round-trip & reconciliation, multi-window sliding windows, and `GL`/`PL`/`gtgl` + `.fam` pedigree). `beaglers-io` clippy clean (`-D warnings`).
- **Stage 2 (Milestone 2 — `beaglers-imp` + Pre-Phased CLI):** Merged `beaglers-imp` (`ImpData`, `CodedSteps`, `ImpIbs`, `ImpStates`, `ImpLSBaum`, `CsrStateProbs`, streaming `ImputedClusterEmitter` with inline `--min-dr2`/`--min-maf`/`--hardcall-thresh`) and wired `crates/beaglers-cli` (`gt=`/`--gt` and `bed=`/`--bed` + `ref=`/`--ref` pre-phased imputation via `RefTargSlidingWindow` and global `rayon` pool). Workspace tests (`--locked --offline`): 51 passed, 0 failed (25 core + 10 io unit + 5 io integration + 7 imp integration + 4 cli integration); `beaglers-imp` & `beaglers-cli` clippy clean (`-D warnings`). Parity vs Java Beagle 5.5 on `targ_chr22_phased.vcf.gz` + `ref_chr22.bref3`: 600/600 markers, DS `r^2 = 0.997925`, GT `r^2 = 0.994821`, genotype concordance `0.997458`, `DR2 r = 0.993998` (MAE `0.006062`), switch error `0.000000 (0/7971)`.
- **Stage 3 (Milestone 3 — `beaglers-phase` + Unphased CLI):** Merged `beaglers-phase` (`PbwtDivUpdater`, `PbwtPhaseIbs`, `BasicPhaseStates`, `PhaseBaum2`, `HmmUpdater`, `Stage2Baum`, `Ibs2`, `HmmParamData` EM) and wired `phase_window` + `phased_overlap` splicing into `crates/beaglers-cli` (end-to-end unphased `VCF`/`BED` -> PhaseLS -> `ImpLS` -> `BED`/`VCF`, plus reference-free phasing). Workspace tests (`--locked --offline`): 65 passed, 0 failed (25 core + 10 io unit + 5 io integration + 7 imp integration + 6 phase unit + 5 phase integration + 7 cli integration); `beaglers-phase` & `beaglers-cli` clippy clean (`-D warnings`). Multi-window (`window=1.5 overlap=0.4`) parity on `targ_chr22_unphased.vcf.gz` + `ref_chr22.bref3` + `plink_chr22.map`: vs Java Beagle 5.5 `600/600` markers, concordance `0.994708`, GT `r^2 = 0.988789`, DS `r^2 = 0.994827`, `DR2 r = 0.992004`; vs Truth SER `1.2794%` (`94/7347`) vs Java SER `1.3246%` (`97/7323`).
- **Stage 4 (Milestone 4 — `beaglers-gl` + GL CLI):** Merged `beaglers-gl` (`MergeableDag`/`ImmutableDag`, `LinkageEquilibriumDag`, `SingleBaum`, `RecombSingleBaum` with `lowmem` checkpointing, `ConsensusPhaser`, `GenotypeCorrection`, `GenotypeValues`, `--gl-ref-dag` + `--sample-chunk`) and wired `--gl`/`--gtgl` into `crates/beaglers-cli` (`GlSlidingWindow`, `RefGlSlidingWindow`, direct `ImpLS` handoff). Workspace tests (`--locked --offline`): 78 passed, 0 failed (25 core + 10 io unit + 5 io integration + 7 imp integration + 6 phase unit + 5 phase integration + 5 gl unit + 5 gl integration + 10 cli integration); `beaglers-gl` & `beaglers-cli` clippy clean (`-D warnings`). Parity on `targ_chr22_gl.vcf.gz`: ref-guided `--impute false` vs Java 4.1 (`250/250` markers) concordance `0.979100`, DS `r^2 = 0.970440` (vs Truth `0.976400`); ref-guided `--impute true` vs 2-step Java 4.1+5.5 (`600/600` markers) concordance `0.970583`, DS `r^2 = 0.955401`, SER `0.7838%` (vs Truth `0.924958`, DS `r^2 = 0.852277`).
- **Stage 5 (Milestone 5 — `perf(m5-scale)`):** Added `wide::f32x8` SIMD + FMA HMM kernels (`beaglers-phase` `hmm::{fwd_update,bwd_update,dot4}` and `beaglers-imp` `ImpLSBaum::{set_fwd_values,set_bwd_value}`), `mimalloc` global allocator, `--sample-chunk` bounded-RSS chunked execution & bit-aligned `.bed`/`.pgen`/`.vcf.gz` assembly (`chunked.rs`), `noodles-bcf` binary `.bcf` readers (`bcf.rs`), pure-Rust uncompressed `.pgen`/`.pvar`/`.psam` mode `0x02`/`0x10` writer (`plink_pgen.rs`), and fixed 4 minor pre-existing `beaglers-core` clippy lints. Workspace `cargo clippy --workspace --all-targets --no-deps --offline -- -D warnings`: 0 warnings. Workspace tests (`--locked --offline`): 86 passed, 0 failed (`25` core + `10` gl + `8` imp + `19` io + `12` phase + `12` cli). Spot-check (`targ_chr22_unphased.vcf.gz` + `ref_chr22.bref3`): VCF vs Java 5.5 `600/600` markers, concordance `0.996292`, DS `r^2 = 0.996941`, DR2 `r = 0.993874`, SER `0.002515`; `--out-format pgen` emitted valid `0x10` `.pgen` (`55,880` bytes) + `.pvar`/`.psam`; pre-phased `--sample-chunk 15` `.bed`/`.bim`/`.fam`/`.dr2.tsv` byte-identical to unchunked.
- **Stage 6 (Bit-Exact Parity & 10-Core Benchmark Harness):** Defaulted `java_rng: true`, added `--exact` (`exact: bool`, forces `java_rng=true`), added `JavaMinHeap<T: Ord>` matching `java.util.PriorityQueue` across `imp_states.rs`/`phase_states.rs`/`stage2.rs`, fixed unintentional divergences (per-ALT `allele_dr2` & full `[s * n_alt + (a - 1)]` `dosages`, `.round_ties_even()`, `r2_lut()`, `END=`, `FILTER=.` when no dosage, 1-based `0..window.window_index.max(1)` seeding, `/= sum` in `scale_probs`, `ImpData` seed parity), and added `--exact` scalar IEEE-754 HMM paths (`imp_ls_baum.rs`, `hmm.rs`, `phase_baum2.rs`, `em.rs`, `stage2.rs`). Differential verification vs `beagle5.jar`: **0 variant-line diffs** across Stage 2 (`nthreads=1,2`, single & multi-window, `--ap --gp`, `--sample-chunk 15`) and Stage 3 (`nthreads=1`, single & multi-window, `--ap --gp`, ref-free), enforced in `crates/beaglers-cli/tests/bit_exact_parity.rs`. Default SIMD (`nthreads=1`) parity vs `beagle5.jar`: Stage 2 `DS r^2 = 1.000000`, `DR2 r = 1.000000`; Stage 3 single/multi-window `DS r^2 = 0.999455` / `0.999361`, `DR2 r = 0.999911` / `0.999919`. Added `crates/beaglers-cli/src/bin/gen_synth_cohort.rs` and `scripts/run_10core_benchmark.py` (smoke-tested `--smoke` at `nthreads=2`). Workspace clippy (`--all-targets --no-deps --offline -- -D warnings`): 0 crate warnings; workspace tests (`--locked --offline`): 88 passed, 0 failed (`26` core + `10` gl + `8` imp + `19` io + `12` phase + `13` cli); `cargo build --release --offline --locked` clean.
- **Stage 7 (`perf(m7-baseline)`):** Added `--profile` / `profile=true` subsystem wall-clock profiler (`crates/beaglers-core/src/profiler.rs`, emitting `[PROFILE] {...}` JSON + summary across `beaglers-{cli,phase,imp,gl,io}`), added parallel BGZF block indexing/decompression (`beaglers-io/src/bgzip.rs`) + pure-Rust `fast_parity` binary (`crates/beaglers-cli/src/bin/fast_parity.rs`, `1.365 s` on S2 `10,000 × 49,077` = `490.77M` genotypes, matching `scripts/compare_parity.py`), added `.cargo/config.toml` (`target-cpu=x86-64-v3` for `x86_64` and `target-cpu=apple-m1` for `aarch64-apple-darwin`), and upgraded `scripts/run_10core_benchmark.py` (`--cache-dir`, `--reuse-oracle`, `--force-oracle`, `--clean-cache`, `--bin-dir`, streaming `bref3.jar`, `--profile` capture). Workspace `cargo clippy -j 10 --workspace --all-targets --no-deps --offline -- -D warnings`: 0 crate warnings; workspace tests (`--locked --offline`): 89 passed, 0 failed (`26` core + `10` gl + `8` imp + `20` io + `12` phase + `13` cli, including `bit_exact_parity`).
- **Stage 8 (`perf(m8-emit-io)`):** Implemented compact/bounded `CsrStateProbs` (`from_baum_buffers_mode(..., exact)` + `CompactQ16` `u16` probabilities, `0.005` primary filter top-64 / `threshold` top-32 fallback, preserving `from_baum_buffers` exact `f32` for `--exact`), O(1) `RefHapHash` (`hap_seen_words` bitset + `hap_to_idx` lookup) + sparse-ALT `set_hap_al_probs_fast` (`ImpData::weight_f32`), `ImputedWriter::write_sites_batch` (`VcfImputedWriter`, `PlinkBedWriter`, `PlinkPgenWriter`, batched in `stream_imputed_window`), 804-entry `([u8; 8], u8)` VCF `GT:DS` byte LUT + 4-samples-per-byte BED/PGEN/chunked fast paths + `wide::f32x8` `quantize_pgen_dosage_slice`, and fast biallelic diploid VCF `GT` input scanner (`SampleTable::is_all_diploid`). Workspace `cargo clippy -j 10 --workspace --all-targets --no-deps --offline -- -D warnings`: 0 errors (0 crate warnings); workspace tests (`--locked --offline`): 95 passed, 0 failed (`26` core + `10` gl + `10` imp + `24` io + `12` phase + `13` cli, including `bit_exact_parity_stage2_and_stage3_vs_beagle5`). Note: `S1`/`S2 --sample-chunk` Peak RSS dropped 53–62% (`17.6->7.9 GiB` / `17.6->6.7 GiB`) and remains ~6.7–7.9 GiB due to ~40.3 retained states/cluster in `CsrStateProbs` (`impute=false` uses `315 MiB`).
- **Stage 9 (`perf(m9-simd-hmm)`):** Implemented state-major bitplane `BasicPhaseStates` (`64x64` SWAR `comp_planes` + packed `u64` mismatch bitplanes for `PhaseBaum2` and `HmmParamData` EM) + `bwd12_equal_0`/`fwd12_equal_0` redundant-chain skipping in `PhaseBaum2`; zero-`hap_indices` `ImpStates` (`CsrStateProbs::from_imp_states_and_baum` walking mosaic segments directly), packed `alleles_match_bits` with hoisted `ClusterSeqs` dispatch, `wide::f32x8` candidate threshold scan in `CsrStateProbs`, `FALLBACK_COMPACT_CAP = 64`, and `StateHapIndices::U16` (`n_ref_haps <= 65536`); and multi-ISA hardware SIMD HMM kernels (`Zen 4` runtime `avx512f+avx512bw+avx512vl` dispatch, `Zen 2` `avx2+fma` without `PEXT`/`PDEP`, `aarch64` NEON 4x-unrolled, and portable `wide::f32x8` fallback) across `ImpLSBaum`, `beaglers_phase::hmm`, `HmmParamData::fwd_step`, and `Stage2` while leaving all `*_exact` scalar paths untouched. Workspace `cargo clippy -j 10 --workspace --all-targets --no-deps --offline -- -D warnings`: 0 errors (0 crate warnings); workspace tests (`--locked --offline`): 98 passed, 0 failed (`26` core + `10` gl + `11` imp + `24` io + `14` phase + `13` cli, including `bit_exact_parity_stage2_and_stage3_vs_beagle5`).
- **Stage 10 (`perf(m10-final)`):** Accelerated `beaglers-gl` (`ImmutableDag` precomputed `edge_prob`/`parent_prob`/`inv_parent_prob` replacing divisions in `RecombSingleBaumLevel` & `sampler.rs`; generation-stamped flat node-pair lookup tables in `SingleNodes`/`RecombSingleNodes` for `n_nodes <= 512`; `!exact` relative beam pruning `1e-6 * max_node_val` in `SingleBaumLevel::set_forward_values_mode` and top-32 DAG-edge empty-IBS fallback cap in `PermittedStates`/`RestrictedDag`, keeping `--exact` unpruned; cached `n_al <= 4` GL emissions and linear merge scan in `PermittedStates::set_marker`) and optimized residual GT/Imp hotspots (`O(n_haps)` monotonic-stack + counting-scatter `PbwtDivUpdater` for `n_alleles > 16`; `HaplotypeMatrix::combine_owned`; step-outer `CodedSteps` with thread-local maps + `u64`/`u128` keys; binary search + early exit in `Ibs2::are_ibs2_range`; flat generation-stamped lookups in `BasicPhaseStates`/`ImpStates`; `chains_equal` `mm1`/`mm2` skip; `CsrStateProbs` `RefCell` removal & vectorized fallback scan). Workspace `cargo clippy -j 10 --workspace --all-targets --no-deps --offline -- -D warnings`: 0 errors (0 crate warnings); workspace tests (`--locked --offline`): 100 passed, 0 failed (`26` core + `11` gl + `11` imp + `24` io + `15` phase + `13` cli, including `bit_exact_parity_stage2_and_stage3_vs_beagle5`). Removed `target/bench_cache/` after final verification.
- **Stage 10b (State-Cap Hardening & Pre-Deduplicated `RefHapHash`):** Removed the default 64-state truncation in `CsrStateProbs` (moved behind opt-in `--max-state-probs <N>`, default `None` uncapped `CompactQ16` preserving exact `threshold(n_states)` retention for founder/cattle panels with `u16` probs + `u16` hap IDs), pre-deduplicated retained reference haplotypes into dense `seq_id`s once per cluster in `RefHapHash::rebuild` (`hap_to_seq` + generation-stamped `set_hap_al_probs_fast` in `emitter.rs`), and switched `!exact` site `AF`/`DR2` accumulators (`sum_al_probs`, `sum_al_probs2`, `beagle_dr2_f64`) to `f64` in `emitter.rs` & `chunked.rs` (preventing `f32` precision loss at `N = 800k+` samples and guaranteeing associative `--sample-chunk` invariance). Workspace `cargo clippy -j 10 --workspace --all-targets --no-deps --offline -- -D warnings`: 0 crate warnings; workspace tests (`--locked --offline`): **102 passed, 0 failed** (`bit_exact_parity` = 0 diffs, both `sample_chunk_15` byte-identity tests passing, and 300-hap rare-variant preservation test passing). Release parity check (`1000 ref + 1000 targ × 5000 seq / 500 typed`, `nthreads=10`): default uncapped `CompactQ16` vs `--exact` achieved **`DS r^2 = 0.99999975`**, **`DR2 r = 0.99999985`** (`DR2 MAE = 0.000002`), `conc = 0.999990`, `0` switch errors in **`0.63 s` / `581.1 MiB`** (vs `--exact` `1.59 s` / `1,047.9 MiB`, and vs `--max-state-probs 64` `DS r^2 = 0.993189`, `DR2 r = 0.987525`, `0.61 s` / `405.7 MiB`).
- **Stage 10c (800k Cattle HPC Audit Fixes & Hardcalled PGEN `mode 0x02`):** Audited all crates for 800k-sample / 750k->30M-variant / 96-core / 200 GB Euler HPC execution:
  - **Hardcalled PGEN (`mode 0x02`):** Exposed `--out-format pgen-gt` (and `--pgen-hardcall`, `OutFormat::PgenHardcall`) wiring `PgenWriteMode::HardcallOnly` (direct sequential write with zero `NamedTempFile` body copy) across `beaglers-core`, `beaglers-cli/src/lib.rs`, and `beaglers-cli/src/chunked.rs`, skipping `dosages: Vec<f32>` allocation in `EmitOptions` for `Bed`/`PgenHardcall` (`has_dr2_stats` keeps typed-site `DR2` exact without `dosages`) and skipping DS shard I/O in `chunked.rs`.
  - **Target `PackedBed` 2-bit Storage & Overlap Drain (`gt.rs`, `plink_bed.rs`, `sliding_window.rs`):** Replaced per-marker `Vec<i16>` (`4.0 MB/marker` -> 144 GB multi-window risk at 800k samples) with 2-bit `TargetStorage::PackedBed` (`0.2 MB/marker`, 16x reduction, ~2.4 GB per 12k-marker window) + `BED_FLIP_LUT`, fast `slice_samples`/`restrict_markers` preserving packed bytes, and `drain(overlap_start..)` before `tx.send(Ok(window))` so full window records free immediately before channel prefetch.
  - **96-Core Batch Budget & HPC Scratch:** Bounded `stream_imputed_window` and `stream_imputed_window_raw` `batch_size` by a 512 MiB sample-site byte budget (`compute_emit_batch_size`, avoiding a ~36.9 GB buffer at `nthreads=96` × `800k` samples), added `--tmp-dir <dir>` for `--sample-chunk` shards (raised `MAX_OPEN_SHARDS` to `256`), and clamped `GeneticMap::base_pos` extrapolation to `[i32::MIN, i32::MAX]` for flat bovine telomeres.
  - **Verification:** Workspace `cargo clippy -j 10 --workspace --all-targets --no-deps --offline -- -D warnings`: 0 errors (0 crate warnings); workspace tests (`--locked --offline`): **105 passed, 0 failed** (`bit_exact_parity_stage2_and_stage3_vs_beagle5` = 0 diffs; new `packed_bed_target_gt_matches_dense_and_slices_cleanly`, `emit_batch_size_bounds_biobank_memory_and_keeps_small_cohort_parallelism`, and `pgen_hardcall_mode_02_direct_and_bed_chunked_tmp_dir_byte_identical` all passing).
- **Stage 10d (Lustre `O_DIRECT` / Zero-`mmap` I/O Layer):** Replaced `memmap2::Mmap` in `beaglers-io` with a 4 KiB-aligned direct/unbuffered I/O layer to prevent page-cache thrashing and Lustre I/O storms at 800k-sample scale:
  - **`direct_io.rs` & Zero-`mmap` `PlinkBedReader`:** Removed `memmap2` from `beaglers-io/Cargo.toml` and implemented `IoOptions`, 4 KiB-aligned `AlignedBuf`, `DirectBufReader` (`O_DIRECT` + `EINVAL`/`EOPNOTSUPP`/`EPERM` fallback + Linux `POSIX_FADV_SEQUENTIAL` / macOS `F_NOCACHE`), `DirectPositionalReader` (parallel `FileExt::read_at` across 4 KiB-aligned slabs up to `min(8 * buffer_bytes, 64 MiB)` using `std::thread::scope`), and `DirectBufWriter` (4 KiB-aligned direct block writes with unaligned tail flush via `fcntl(F_SETFL, flags & !O_DIRECT)` on finish/drop). `PlinkBedReader` uses `DirectPositionalReader` across full chromosome `hint_end` waves.
  - **End-to-End Wiring & CLI Flags (`--direct-io`, `--io-buffer-mb`):** Wired `IoOptions` through `bgzip.rs`, `bref3.rs`, `vcf.rs`, `bcf.rs`, `plink_bed.rs`, `plink_pgen.rs`, `beaglers-cli/src/lib.rs`, and `beaglers-cli/src/chunked.rs` (keeping intermediate `--sample-chunk` shard temp files buffered with `1 MiB` write / `256 KiB` merge buffers). Added `--direct-io` (default `false`) and `--io-buffer-mb <1..=256>` (default `4` MiB) to `Config`.
  - **Lustre Audit Hardening (`Stage 10e`):** Runtime OS page-size alignment via `direct_align()` (`sysconf(_SC_PAGESIZE)`), `IoOptions.io_threads` wired to `--nthreads`, `DirectPositionalReader` 1 MiB Lustre-stripe offset alignment & strict `max_slab_bytes` cap, `DirectBufWriter` buffer-multiple buffered fast path + `finish_into_file` `O_DIRECT` clear on page-aligned ends + unaligned-short-write fallback, `DirectBufReader` non-regular-file (FIFO) guard & `POSIX_FADV_DONTNEED` buffered page eviction, unified `EINVAL|EOPNOTSUPP|EPERM` fallback, zero-double-buffering `flate2::bufread::MultiGzDecoder` (`1 MiB` outer buffer), `PlinkPgenWriter::with_tmp_dir` (`$TMPDIR`) + `POSIX_FADV_DONTNEED` copy loop, and `1–16 MiB` `.psam`/`.fam`/`.bim`/`.pvar`/`.dr2.tsv` buffers.
  - **Verification:** Workspace `cargo clippy -j 10 --workspace --all-targets --no-deps --offline -- -D warnings`: 0 errors (0 crate warnings); workspace tests (`--locked --offline`): **109 passed, 0 failed** (including `direct_buf_writer_large_unaligned_chunks_and_followups`, `direct_positional_reader_parallel_pread_and_boundary_reads`, `direct_buf_writer_and_reader_roundtrip_unaligned_and_header_patch`, `direct_io_bed_to_pgen_gt_and_vcf_byte_identical_to_buffered`, and `bit_exact_parity_stage2_and_stage3_vs_beagle5`).
- **Stage 11 (`27e49f2`, `5dd8563`, `a1c7936` — Single-Package Flattening & Barrier-Free Fused L2-Tiled Emit -> VCF -> BGZF):** Flattened workspace into single `beaglers` crate (`src/{core,io,phase,gl,imp,cli}`, `examples/{fast_parity,gen_synth_cohort}.rs`); added sparse `imp_emit` + overlapped emit-write pipeline + expanded `--profile` telemetry (`27e49f2`); then fused L2-tiled (`FUSED_S_TILE = 256`) emission, VCF formatting, and BGZF compression across barrier-free workers with `ReorderCoordinator` + `AsyncStreamWriter` (`a1c7936`).
- **Euler HPC 24-Core Benchmark (`a1c7936`, pre-phased `CHR1`, `74,193` samples × `1,216,663` variants, `37,361` typed, 5 windows, `--bgzf-level 3 --direct-io`):** Completed in **`316.03 s` (`5m 16s`)** wall-clock, `93.6%` CPU util (`22.46/24` cores), `39.5 GiB` resident memory (`35.9 GiB` output, `14.61x` compression) vs reference 30-thread run (`5,416.99 s` / `1h 30m 17s`, `301.4 GiB` RSS) — **`17.1x` faster wall-clock, `18.2x` less CPU time, and `7.5x` lower RSS**.
- **Stage 12 (`b476041` — Indexing, Native BCF Output, Parallel BGZF Input, Multi-ISA SIMD & `WindowStateProbs`):** Added on-the-fly `.tbi`/`.csi` indexing (`src/io/index.rs`, `--csi`, `--no-index`, auto-upgrade above $2^{29}$), native binary BCF v2.2 output (`--out-format bcf` / `-o <prefix>.bcf`, fused `BcfFusedEncoder`, `.bcf.csi`, `--sample-chunk` support), `ParallelBgzfReader` (`src/io/bgzip.rs`, up to 8 threads with plain-gzip fallback) + `AsyncStreamWriter` `bounded(32)`, multi-ISA runtime SIMD (`AVX-512`/`AVX2`/`NEON`) in VCF `GT:DS`, BCF `GT`, and `collect_simd_above`, and cluster-major `WindowStateProbs` with progressive 64-cluster bucket deallocation and `OnceLock` cached unique-hap lookup across split sub-tasks. Verified `cargo clippy --all-targets --offline -- -D warnings` (0 warnings) and `cargo test --offline --locked` (128 tests passing, including `tabix` / `bcftools view` interoperability).
- **Stage 13 (Section 10.8 — Zero-Shard 800k-Sample Memory Scaling):** Replaced dense `TargetRecord` allele/phase vectors with per-marker bit-packed `TargetRow` (`PhasedBiallelic` 2-bit/sample, `Biallelic4Bit` 4-bit/sample, `PackedBed` 2-bit/sample, `Dense` fallback only for multiallelic sites) and streaming `BiallelicRowBuilder` (`Arc<TargetRow>` shared zero-copy with `TargetGT::from_rows` across VCF/BCF/PLINK BED readers), and added adaptive bucket-aligned flanked sub-window `ImpLS` streaming (`--imp-state-mem-gb`, default `32.0` GiB; zero-overhead single-pass when under budget or `--exact`, otherwise splitting `ImpLSBaum` + `WindowStateProbs` + fused emission across flanked sub-windows reusing `ImpData` and `ImpIbs`). Verified `cargo clippy --all-targets --offline -- -D warnings` (0 warnings) and `cargo test --offline --locked` (131 tests passing, including `bit_exact_parity_stage2_and_stage3_vs_beagle5` and VCF/BCF/CLI sub-window parity tests).
- **Stage 14 (Default Hardcall PGEN + `--pgen-dosages`, Fused L2-Tiled + Multi-ISA SIMD BED & PGEN, Spec-Exact Sparse Mode `0x10`):** Swapped PGEN CLI/Config default (`OutFormat::Pgen` / `--out-format pgen` / `--out foo.pgen`) to direct mode `0x02` hardcalls (`PgenWriteMode::HardcallOnly`), removed `--pgen-hardcall`/`pgen-gt`, and added `--pgen-dosages` / `-F pgen-dosages` (`pgen-dosage`, `pgen-ds`) for mode `0x10` dosages; fixed pre-existing `vrtype` (`0x40` dense / `0x20` difflist / `0x60` bitarray) and added spec-exact lossless sparse hardcall (`4`/`5`/`6`/`7`/`0`) + sparse dosage (`0x00`/`0x20`/`0x60`/`0x40`) compression with hardcall-dosage consistency repair (`compress_pgen_mode10_record`); fused `BedFusedEncoder` and `PgenFusedEncoder` onto `PreencodedChunk` + `AsyncStreamWriter` (`finish_into_file`); upgraded `encode_bed_row_biallelic_fast`, `encode_pgen_gt_row_fast`, and `quantize_pgen_dosage_slice` to multi-ISA runtime SIMD (`AVX-512`/`AVX2`/`NEON`, ties-away-from-zero); and added spec-validating `decode_pgen_file` + multi-block `> 65,536`-variant round-trip tests. Verified `cargo clippy -j 10 --all-targets --offline -- -D warnings` (0 warnings) and `cargo test -j 10 --offline --locked` (**135 passed, 0 failed**, including `bit_exact_parity_stage2_and_stage3_vs_beagle5`).

### Stage 7 Baseline 10-Core Results (`profiler-bench`, `/usr/bin/time -l`, macOS M-series 10-core)

| Run | Status | Wall (s) | Peak RSS (MiB) | Parity |
| --- | --- | ---: | ---: | --- |
| S1 Beagle 5.5 (t=1) | ERR (rc=1) | 256.55 | 12643.1 | - |
| S1 Beagle 5.5 (t=10) | OOM | 50.12 | 12646.2 | - |
| S1 beaglers VCF (t=1) | OK | 313.93 | 15970.5 | - |
| S1 beaglers VCF (t=10) | OK | 65.52 | 17685.9 | - |
| S1 beaglers BED->BED (t=10) | OK | 63.40 | 17686.2 | - |
| S1 beaglers BED->PGEN 0x10 (t=10) | OK | 61.86 | 18358.0 | - |
| S1 beaglers --exact VCF (t=10) | OK | 78.30 | 17575.2 | - |
| S2 Beagle 5.5 -Xmx14g (t=10) | OOM (>14 GiB) | 162.91 | 14741.2 | - |
| S2 beaglers VCF (t=10) | OK | 319.53 | 16778.8 | - |
| S2 beaglers BED->BED (t=10) | OK | 308.72 | 17046.0 | - |
| S2 beaglers BED->PGEN 0x10 (t=10) | OK | 313.88 | 16848.2 | - |
| S2 beaglers --sample-chunk 2000 BED->BED (t=10) | OK | 221.21 | 17620.2 | GT r2=0.9973, DR2 r=0.9993, conc=0.9988 |
| S3 Biobank --sample-chunk 5000 BED->BED (t=10) | OK | 561.95 | 17367.2 | - |
| S4 Beagle 4.1 GL -Xmx8g (t=10) | TIMEOUT (>240s) | 240.01 | - | - |
| S4 beaglers --gl-ref-dag --sample-chunk 250 (t=10) | OK | 105.05 | 585.8 | - |

### Subsystem Hotspot Breakdown (`--profile`, seconds)

| Run | Total | Read | Phase Init | PBWT IBS | EM | States | Baum | Stage2 | Imp Setup | Imp Baum | Imp Emit | Write | GL DAG | GL Baum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 beaglers VCF (t=1) | 312.81 | 0.12 | 1.26 | 5.47 | 2.58 | 109.18 | 26.67 | 0.00 | 0.10 | 89.02 | 72.62 | 5.50 | 0.00 | 0.00 |
| S1 beaglers VCF (t=10) | 65.42 | 0.11 | 0.28 | 0.93 | 0.41 | 17.55 | 4.52 | 0.00 | 0.02 | 17.73 | 18.76 | 2.25 | 0.00 | 0.00 |
| S1 beaglers BED->BED (t=10) | 63.30 | 0.02 | 0.29 | 0.98 | 0.47 | 18.47 | 4.76 | 0.00 | 0.02 | 17.71 | 18.46 | 0.13 | 0.00 | 0.00 |
| S1 beaglers BED->PGEN 0x10 (t=10) | 61.76 | 0.02 | 0.27 | 0.94 | 0.43 | 17.63 | 4.56 | 0.00 | 0.02 | 17.58 | 17.20 | 0.41 | 0.00 | 0.00 |
| S1 beaglers --exact VCF (t=10) | 78.19 | 0.12 | 0.28 | 0.99 | 0.51 | 17.31 | 13.93 | 0.00 | 0.02 | 21.08 | 19.01 | 2.18 | 0.00 | 0.00 |
| S2 beaglers VCF (t=10) | 319.37 | 0.56 | 1.55 | 9.24 | 1.07 | 76.61 | 19.64 | 0.00 | 0.07 | 63.26 | 130.64 | 10.55 | 0.00 | 0.00 |
| S2 beaglers BED->BED (t=10) | 308.56 | 0.12 | 1.58 | 9.38 | 1.08 | 79.52 | 20.45 | 0.00 | 0.07 | 62.33 | 127.46 | 0.60 | 0.00 | 0.00 |
| S2 beaglers BED->PGEN 0x10 (t=10) | 313.73 | 0.11 | 1.63 | 9.47 | 1.09 | 80.55 | 20.70 | 0.00 | 0.07 | 62.47 | 129.43 | 2.27 | 0.00 | 0.00 |
| S2 beaglers --sample-chunk 2000 BED->BED (t=10) | 220.78 | 0.11 | 2.74 | 6.83 | 5.91 | 80.19 | 20.41 | 0.00 | 0.12 | 61.20 | 41.93 | 0.72 | 0.00 | 0.00 |
| S3 Biobank --sample-chunk 5000 BED->BED (t=10) | 560.77 | 0.14 | 6.08 | 14.37 | 6.96 | 177.21 | 45.68 | 0.00 | 0.24 | 176.41 | 128.03 | 1.49 | 0.00 | 0.00 |
| S4 beaglers --gl-ref-dag --sample-chunk 250 (t=10) | 105.03 | 0.08 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.10 | 0.48 | 2.24 | 0.34 | 0.97 | 100.78 |

### Stage 8 vs Stage 7 Uncontended 10-Core Results (`opt-emit-io`, `/usr/bin/time -l`)

| Run | S7 Wall (s) | S8 Wall (s) | Speedup | S7 RSS (MiB) | S8 RSS (MiB) | S8 Parity |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| S1 beaglers VCF (t=10) | 65.47 | 44.23 | 1.48x | 17575.2 | 7883.8 | - |
| S1 beaglers VCF (t=1) | 312.88 | 246.07 | 1.27x | 17309.5 | 7536.9 | DS r2=0.9983, DR2 r=0.9993 |
| S1 beaglers BED->BED (t=10) | 63.36 | 42.36 | 1.50x | 17322.1 | 7899.2 | GT r2=0.9973, DR2 r=0.9996, conc=0.9988 |
| S1 beaglers BED->PGEN 0x10 (t=10) | 61.86 | 44.32 | 1.40x | 18358.0 | 7802.5 | - |
| S1 beaglers --exact VCF (t=10) | 78.30 | 73.86 | 1.06x | 17575.2 | 15657.4 | DS r2=0.9851, DR2 r=0.9722 |
| S2 beaglers VCF (t=10) | 319.53 | 181.11 | 1.76x | 16778.8 | 17182.5 | - |
| S2 beaglers BED->BED (t=10) | 308.72 | 174.95 | 1.76x | 17046.0 | 17215.1 | - |
| S2 beaglers BED->PGEN 0x10 (t=10) | 313.88 | 176.37 | 1.78x | 16848.2 | 17156.4 | - |
| S2 beaglers --sample-chunk 2000 BED->BED (t=10) | 221.21 | 175.62 | 1.26x | 17620.2 | 6686.4 | GT r2=0.9955, DR2 r=0.9976, conc=0.9980 |
| S3 Biobank --sample-chunk 5000 BED->BED (t=10) | 561.95 | 425.48 | 1.32x | 17367.2 | 8171.2 | - |
| S4 beaglers --gl-ref-dag --sample-chunk 250 (t=10) | 105.05 | 52.37 | 2.01x | 585.8 | 380.8 | - |

Stage 8 `--profile` (`Imp Emit` & `Write` vs Stage 7, seconds):
- `S1 VCF (t=10)`: Total 43.84 (was 65.42), Imp Emit **1.96** (was 18.76, **9.6x**), Write **0.75** (was 2.25, **3.0x**)
- `S1 VCF (t=1)`: Total 246.00 (was 312.81), Imp Emit **9.32** (was 72.62, **7.8x**), Write **4.68** (was 5.50)
- `S1 BED->BED (t=10)`: Total 42.28 (was 63.30), Imp Emit **1.94** (was 18.46, **9.5x**), Write **0.02** (was 0.13)
- `S1 BED->PGEN (t=10)`: Total 44.28 (was 61.76), Imp Emit **1.94** (was 17.20, **8.9x**), Write **0.10** (was 0.41, **4.1x**)
- `S2 VCF (t=10)`: Total 180.62 (was 319.37), Imp Emit **8.65** (was 130.64, **15.1x**), Write **3.35** (was 10.55, **3.1x**)
- `S2 BED->BED (t=10)`: Total 174.41 (was 308.56), Imp Emit **8.57** (was 127.46, **14.9x**), Write **0.08** (was 0.60, **7.5x**)
- `S2 BED->PGEN (t=10)`: Total 176.24 (was 313.73), Imp Emit **8.77** (was 129.43, **14.8x**), Write **0.69** (was 2.27, **3.3x**)
- `S2 --sample-chunk 2000 BED->BED (t=10)`: Total 175.56 (was 220.78), Imp Emit **6.11** (was 41.93, **6.9x**), Write **0.28** (was 0.72, **2.6x**)
- `S3 Biobank --sample-chunk 5000 (t=10)`: Total 425.42 (was 560.77), Imp Emit **15.99** (was 128.03, **8.0x**), Write **0.50** (was 1.49, **3.0x**)
- `S4 GL --sample-chunk 250 (t=10)`: Total 52.37 (was 105.03), Imp Emit **0.10** (was 2.24, **22.4x**), Write **0.04** (was 0.34, **8.5x**), GL Baum **51.27** (was 100.78)

### Stage 9 vs Stage 8 vs Stage 7 Uncontended 10-Core Results (`opt-simd-phase`, `/usr/bin/time -l`)

| Run | S7 Wall (s) | S8 Wall (s) | S9 Wall (s) | S9 vs S8 | S9 vs S7 | S8 RSS (MiB) | S9 RSS (MiB) | S9 Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| S1 beaglers VCF (t=10) | 65.47 | 44.23 | 15.59 | 2.84x | 4.20x | 7883.8 | 5317.7 | - |
| S1 beaglers VCF (t=1) | 312.88 | 246.07 | 78.05 | 3.15x | 4.01x | 7536.9 | 5143.6 | DS r2=0.9983, DR2 r=0.9993 |
| S1 beaglers BED->BED (t=10) | 63.36 | 42.36 | 14.01 | 3.02x | 4.52x | 7899.2 | 5308.0 | GT r2=0.9973, DR2 r=0.9997, conc=0.9988 |
| S1 beaglers BED->PGEN 0x10 (t=10) | 61.86 | 44.32 | 14.67 | 3.02x | 4.22x | 7802.5 | 5309.4 | - |
| S1 beaglers --exact VCF (t=10) | 78.30 | 73.86 | 51.54 | 1.43x | 1.52x | 15657.4 | 16175.9 | DS r2=0.9851, DR2 r=0.9723 |
| S2 beaglers VCF (t=10) | 319.53 | 181.11 | 68.24 | 2.65x | 4.68x | 17182.5 | 14803.2 | - |
| S2 beaglers BED->BED (t=10) | 308.72 | 174.95 | 63.31 | 2.76x | 4.88x | 17215.1 | 14789.1 | - |
| S2 beaglers BED->PGEN 0x10 (t=10) | 313.88 | 176.37 | 64.17 | 2.75x | 4.89x | 17156.4 | 14862.5 | - |
| S2 beaglers --sample-chunk 2000 BED->BED (t=10) | 221.21 | 175.62 | 62.34 | 2.82x | 3.55x | 6686.4 | 4597.5 | GT r2=0.9954, DR2 r=0.9977, conc=0.9980 |
| S3 Biobank --sample-chunk 5000 BED->BED (t=10) | 561.95 | 425.48 | 143.61 | 2.96x | 3.91x | 8171.2 | 6233.5 | - |
| S4 beaglers --gl-ref-dag --sample-chunk 250 (t=10) | 105.05 | 52.37 | 51.69 | 1.01x | 2.03x | 380.8 | 344.5 | - |

### Stage 9 Subsystem Breakdown (`--profile`, seconds)

| Run | Total | Read | Phase Init | PBWT IBS | EM | States | Baum | Stage2 | Imp Setup | Imp Baum | Imp Emit | Write | GL DAG | GL Baum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 VCF (t=10) | 15.23 | 0.12 | 0.30 | 0.94 | 0.15 | 0.86 | 3.66 | 0.00 | 0.02 | 6.56 | 1.86 | 0.75 | 0.00 | 0.00 |
| S1 VCF (t=1) | 78.02 | 0.10 | 1.32 | 5.51 | 0.73 | 4.61 | 21.11 | 0.00 | 0.10 | 31.07 | 8.79 | 4.67 | 0.00 | 0.00 |
| S1 BED->BED (t=10) | 13.96 | 0.02 | 0.29 | 0.91 | 0.14 | 0.83 | 3.51 | 0.00 | 0.02 | 6.41 | 1.80 | 0.02 | 0.00 | 0.00 |
| S1 BED->PGEN (t=10) | 14.61 | 0.02 | 0.30 | 0.94 | 0.14 | 0.89 | 3.78 | 0.00 | 0.02 | 6.60 | 1.81 | 0.11 | 0.00 | 0.00 |
| S1 --exact VCF (t=10) | 51.44 | 0.10 | 0.31 | 0.96 | 0.47 | 0.92 | 15.34 | 0.00 | 0.02 | 13.25 | 16.39 | 0.78 | 0.00 | 0.00 |
| S2 VCF (t=10) | 68.11 | 0.48 | 1.70 | 9.23 | 0.41 | 5.24 | 16.70 | 0.00 | 0.07 | 24.30 | 6.62 | 3.33 | 0.00 | 0.00 |
| S2 BED->BED (t=10) | 63.17 | 0.09 | 1.68 | 9.13 | 0.43 | 5.13 | 16.33 | 0.00 | 0.07 | 23.61 | 6.62 | 0.07 | 0.00 | 0.00 |
| S2 BED->PGEN (t=10) | 64.06 | 0.08 | 1.70 | 9.22 | 0.42 | 5.09 | 16.32 | 0.00 | 0.07 | 23.95 | 6.70 | 0.46 | 0.00 | 0.00 |
| S2 --sample-chunk 2000 BED->BED (t=10) | 62.31 | 0.08 | 2.22 | 6.51 | 1.95 | 4.74 | 16.02 | 0.00 | 0.12 | 24.41 | 5.91 | 0.28 | 0.00 | 0.00 |
| S3 Biobank --sample-chunk 5000 BED->BED (t=10) | 143.56 | 0.17 | 3.65 | 10.80 | 1.38 | 8.73 | 36.50 | 0.00 | 0.23 | 66.60 | 14.90 | 0.51 | 0.00 | 0.00 |
| S4 GL --sample-chunk 250 (t=10) | 51.69 | 0.06 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.14 | 0.09 | 0.04 | 0.54 | 50.79 |

### Stage 10 Final Uncontended 10-Core Results (`opt-gl-final`: Stage 7 -> Stage 8 -> Stage 9 -> Stage 10, `/usr/bin/time -l`)

| Run | S7 Wall (s) | S8 Wall (s) | S9 Wall (s) | S10 Wall (s) | S10 vs S9 | S10 vs S7 | S10 RSS (MiB) | S10 Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| S1 beaglers VCF (t=10) | 65.47 | 44.23 | 15.59 | 15.05 | 1.04x | 4.35x | 5318.5 | - |
| S1 beaglers VCF (t=1) | 312.88 | 246.07 | 78.05 | 77.25 | 1.01x | 4.05x | 5138.3 | DS r2=0.9983, DR2 r=0.9993 |
| S1 beaglers BED->BED (t=10) | 63.36 | 42.36 | 14.01 | 13.86 | 1.01x | 4.57x | 5279.8 | GT r2=0.9973, DR2 r=0.9997, conc=0.9988 |
| S1 beaglers BED->PGEN 0x10 (t=10) | 61.86 | 44.32 | 14.67 | 14.49 | 1.01x | 4.27x | 5302.6 | - |
| S1 beaglers --exact VCF (t=10) | 78.30 | 73.86 | 51.54 | 50.53 | 1.02x | 1.55x | 16225.8 | DS r2=0.9851, DR2 r=0.9723 |
| S2 beaglers VCF (t=10) | 319.53 | 181.11 | 68.24 | 63.61 | 1.07x | 5.02x | 14826.2 | - |
| S2 beaglers BED->BED (t=10) | 308.72 | 174.95 | 63.31 | 59.87 | 1.06x | 5.16x | 14770.8 | - |
| S2 beaglers BED->PGEN 0x10 (t=10) | 313.88 | 176.37 | 64.17 | 60.09 | 1.07x | 5.22x | 14780.0 | - |
| S2 beaglers --sample-chunk 2000 BED->BED (t=10) | 221.21 | 175.62 | 62.34 | 60.24 | 1.03x | 3.67x | 4603.7 | GT r2=0.9954, DR2 r=0.9977, conc=0.9980 |
| S3 Biobank --sample-chunk 5000 BED->BED (t=10) | 561.95 | 425.48 | 143.61 | 141.30 | 1.02x | 3.98x | 6256.3 | - |
| S4 beaglers --gl-ref-dag --sample-chunk 250 (t=10) | 105.05 | 52.37 | 51.69 | 20.85 | 2.48x | 5.04x | 313.4 | - |

### Stage 10 Subsystem Breakdown (`--profile`, seconds)

| Run | Total | Read | Phase Init | PBWT IBS | EM | States | Baum | Stage2 | Imp Setup | Imp Baum | Imp Emit | Write | GL DAG | GL Baum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 beaglers VCF (t=10) | 14.68 | 0.12 | 0.29 | 0.86 | 0.15 | 0.73 | 3.59 | 0.00 | 0.02 | 6.35 | 1.84 | 0.74 | 0.00 | 0.00 |
| S1 beaglers VCF (t=1) | 77.21 | 0.10 | 1.32 | 5.76 | 0.72 | 3.69 | 21.30 | 0.00 | 0.10 | 30.71 | 8.84 | 4.66 | 0.00 | 0.00 |
| S1 beaglers BED->BED (t=10) | 13.80 | 0.02 | 0.29 | 0.85 | 0.15 | 0.71 | 3.58 | 0.00 | 0.02 | 6.36 | 1.81 | 0.02 | 0.00 | 0.00 |
| S1 beaglers BED->PGEN 0x10 (t=10) | 14.44 | 0.02 | 0.30 | 0.89 | 0.14 | 0.76 | 3.80 | 0.00 | 0.02 | 6.58 | 1.82 | 0.11 | 0.00 | 0.00 |
| S1 beaglers --exact VCF (t=10) | 50.43 | 0.10 | 0.31 | 0.88 | 0.47 | 0.79 | 15.34 | 0.00 | 0.02 | 12.95 | 15.81 | 0.78 | 0.00 | 0.00 |
| S2 beaglers VCF (t=10) | 63.47 | 0.48 | 1.71 | 6.15 | 0.42 | 4.49 | 16.50 | 0.00 | 0.07 | 23.66 | 6.65 | 3.33 | 0.00 | 0.00 |
| S2 beaglers BED->BED (t=10) | 59.73 | 0.10 | 1.68 | 6.06 | 0.42 | 4.55 | 16.39 | 0.00 | 0.07 | 23.80 | 6.56 | 0.07 | 0.00 | 0.00 |
| S2 beaglers BED->PGEN 0x10 (t=10) | 60.00 | 0.08 | 1.68 | 6.11 | 0.42 | 4.49 | 16.35 | 0.00 | 0.07 | 23.62 | 6.67 | 0.45 | 0.00 | 0.00 |
| S2 beaglers --sample-chunk 2000 BED->BED (t=10) | 60.20 | 0.08 | 2.22 | 5.51 | 1.95 | 4.12 | 16.17 | 0.00 | 0.12 | 23.81 | 5.89 | 0.28 | 0.00 | 0.00 |
| S3 Biobank --sample-chunk 5000 BED->BED (t=10) | 141.31 | 0.18 | 3.69 | 9.83 | 1.40 | 7.44 | 36.82 | 0.00 | 0.23 | 66.20 | 14.91 | 0.51 | 0.00 | 0.00 |
| S4 beaglers --gl-ref-dag --sample-chunk 250 (t=10) | 20.85 | 0.07 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.14 | 0.10 | 0.03 | 0.56 | 19.93 |

### Benchmark & Parity Summary (`cli-perf`, `/usr/bin/time -l`, macOS M-series 10-core)

Ref: 500 samples × 2,000 markers (`.bref3`); target: 500 typed -> 2,000 imputed markers (GT+Imp) or 500 markers (GL).

| Workload | `beaglers` Wall | `beaglers` Peak RSS | Java Oracle Wall | Java Peak RSS |
|---|---:|---:|---:|---:|
| 500×2000 GT+Imp (VCF, t=1) | 8.53 s | 70.1 MiB | 14.59 s (`beagle5.jar`) | 164.5 MiB |
| 500×2000 GT+Imp (VCF, t=8) | 2.12 s | 105.7 MiB | 2.94 s (`beagle5.jar`) | 287.7 MiB |
| 2000×2000 GT+Imp (VCF, t=1) | 24.92 s | 253.6 MiB | 39.97 s (`beagle5.jar`) | 326.5 MiB |
| 2000×2000 GT+Imp (VCF, t=8) | 9.17 s | 275.6 MiB | 13.85 s (`beagle5.jar`) | 426.1 MiB |
| 2000×2000 `--sample-chunk 250` (VCF, t=8) | 8.75 s | 106.5 MiB | — | — |
| 2000×2000 `--sample-chunk 250` (BED, t=8) | 8.38 s | 116.8 MiB | — | — |
| 2000×2000 (PGEN `0x10`, t=8) | 6.37 s | 270.1 MiB | — | — |
| 200×500 GL `--gl-ref-dag --sample-chunk 100` (t=8) | 3.33 s | 111.0 MiB | 99.82 s (`beagle4.jar`) | 669.4 MiB |
| 500×500 GL `--gl-ref-dag --sample-chunk 250` (t=8) | 39.95 s | 144.5 MiB | >180 s (`beagle4.jar`) | — |

---

## 10. Remaining Untested & Unoptimized Paths (Next Priorities)

While pre-phased VCF+GT imputation and native BCF output now use the barrier-free L2-tiled `FusedEncoder` pipeline + `WindowStateProbs`, several major input/output modes remain unbenchmarked at HPC scale, untested on `x86_64`/external tools, or still on the legacy batched writer path:

### 10.1 PLINK1 BED Input (`--bed`) & Unphased Phasing (`PhaseLS`) at Scale
Euler HPC runs so far (`a1c7936`) only exercised pre-phased `.vcf.gz` (`phase_pbwt_ibs_s = 0`, `phase_baum_s = 0`). Untested or unbenchmarked at large-cohort / Lustre scale:
- [ ] Benchmark `PlinkBedReader` (`DirectPositionalReader` + `TargetStorage::PackedBed` + `--direct-io` on Lustre), including multi-GB exact `--chrom` BED seeking, `--exclude-samples`, and allele reconciliation (`--allow-strand-flip`, swaps, dropped ambiguous `A/T`/`C/G` SNPs).
- [ ] Profile and scale full unphased `PhaseLS` (`PbwtDivUpdater`, `EM`, `BasicPhaseStates`, `PhaseBaum2`, `Stage2Baum`) on 24–96 cores and 74k–800k samples.
- [ ] Note: standalone `reconcile_target_gt` (`src/io/plink_bed.rs`) still materializes dense `Vec<i16>` (whereas `RefTargSlidingWindow` reconciles directly into 2-bit `TargetStorage::PackedBed`).

### 10.2 PLINK1 BED Output (`--out-format bed`)
- [x] Fuse `PlinkBedWriter` onto `FusedEncoder::Bed` + `AsyncStreamWriter` (`PreencodedChunk` encoding L2-tiled `slab_hap` directly into 2-bit `.bed` + `.bim`/`.dr2.tsv` buffers in barrier-free workers).
- [x] Add multi-ISA runtime SIMD (`AVX-512`/`AVX2`/`NEON`) for 2-bit `.bed` packing (`encode_bed_row_biallelic_fast`, scalar fallback for `--hardcall-thresh` / multiallelic).
- [ ] Validate emitted `.bed`/`.bim`/`.fam` + `.dr2.tsv` with real `plink` / `plink2 --bfile ... --freq --missing` and downstream Rust GCTA GRM ingestion, and benchmark on Euler (24–96 cores) across `--bed-multiallelic skip|split`, `--hardcall-thresh`, and `--min-dr2`/`--min-maf`.

### 10.3 PLINK2 PGEN Output (`--out-format pgen` default Mode `0x02` & `--pgen-dosages` Mode `0x10`)
- [x] Swap `.pgen` / `--out-format pgen` default to direct mode `0x02` hardcalls (`PgenWriteMode::HardcallOnly`), add `--pgen-dosages` / `--out-format pgen-dosages` (`pgen-ds`), fix mode `0x10` `vrtype` (`0x40` dense / `0x20` difflist / `0x60` bitarray), and add spec-exact sparse hardcall (`4`/`5`/`6`/`7`/`0`) + sparse dosage (`0x00`/`0x20`/`0x60`/`0x40`) compression (`compress_pgen_mode10_record`, cutting sparse mode `0x10` sizes dramatically) alongside buffered `AsyncStreamWriter` staging and `16 MiB` copy + `POSIX_FADV_DONTNEED`. *(Remaining if needed later: direct header-reservation / zero-temp-copy `NamedTempFile` elimination.)*
- [x] Fuse `PlinkPgenWriter` (`mode 0x02` and `mode 0x10`) onto `FusedEncoder::Pgen` + `AsyncStreamWriter`.
- [x] Upgrade `quantize_pgen_dosage_slice` from `wide::f32x8` to multi-ISA runtime SIMD (`AVX-512`/`AVX2`/`NEON`, ties-away-from-zero) and vectorize `encode_pgen_gt_row_fast`.
- [x] Add automated internal spec-validating `decode_pgen_file` tests covering mode `0x02`, sparse/dense mode `0x10`, and **`> 65,536` variants** (`PGEN_BLOCK_VARIANTS + 64`) exercising multi-block offset tables.
- [ ] Add external `plink2 --pfile ... --freq --missing` / `--export vcf` interoperability validation for both mode `0x02` and sparse mode `0x10` plus Euler HPC benchmarks.

### 10.4 `x86_64` AVX-512/AVX2 Build, Native BCF I/O & Indexing on Euler HPC
- [ ] Compile and test `b476041` on `x86_64` (Euler) to verify all `#[cfg(target_arch = "x86_64")]` `AVX-512` and `AVX2` intrinsics (`format_biallelic_ds_avx512`/`avx2`, `encode_bcf_diploid_gt_int8_avx512`/`avx2`, `collect_simd_above_avx512`/`avx2`) that cannot be compiled locally on `aarch64-apple-darwin`.
- [ ] Benchmark `b476041` on Euler (`CHR1` 74k × 1.2M on 24 and 96 cores): compare `.vcf.gz` + `.tbi` vs `.bcf` + `.bcf.csi` wall-clock, RSS reduction from `WindowStateProbs`, and `ParallelBgzfReader` cold-start `window_read_s`.
- [ ] Stress-test and benchmark multi-GB `.bcf` **inputs** (`--gt`, `--ref`, `--gl` as `.bcf`) through `ParallelBgzfReader` + `noodles-bcf`.

### 10.5 `--sample-chunk` Multi-Level Coalescing & Large-Cohort Scaling
- [ ] Add integration tests exercising `> 256` chunks (`MAX_OPEN_SHARDS = 256`) to cover `coalesce_shards` (`src/cli/chunked.rs`) across all four `ChunkAssemblyWriter` variants (`Bed`, `Pgen`, `Vcf`, `Bcf`).
- [ ] Benchmark `--sample-chunk` + `--tmp-dir $TMPDIR` (node-local NVMe) vs Lustre at 74k–800k samples across BED, PGEN, VCF, and BCF outputs (profiling shard write and assembly overhead).

### 10.6 GL / GTGL Mode (`--gl`, `--gtgl`, `--gl-ref-dag`)
- [ ] Test and benchmark larger sequencing cohorts (2k–50k+ samples), multi-window splicing, `.bcf` GL inputs, and `.bcf`/`.bed`/`.pgen` outputs.
- [ ] Profile `GL Baum` (`~95%` of S4 runtime) for SIMD / memory-layout improvements and evaluate a diploid Li & Stephens fallback if reference-free large-cohort GL scaling is needed.

### 10.7 Cross-Cutting Edge-Case & Interop Coverage
- [ ] Mixed-ploidy / haploid (chrX non-PAR) end-to-end tests across fused VCF, fused BCF, BED, PGEN, and `.tbi`/`.csi` indexing.
- [ ] Unphased `.bed` -> phased `.bcf` / `.vcf.gz` / `.bed` / `.pgen` multi-window parity tests against Java Beagle 5.5.
- [ ] 96-core Euler thread-scaling benchmark verifying zero starvation across `WindowStateProbs`, `ReorderCoordinator`, and `AsyncStreamWriter` (`bounded(32)`).

### 10.8 Zero-Shard 800k-Sample Memory Scaling
Even though emission and VCF/BCF compression are tiled (`FUSED_S_TILE = 256`), whole-window target storage (VCF/BCF `--gt`) and whole-window `WindowStateProbs` still scale with $N_{\text{samples}}$ when `--sample-chunk` is not used (while `--sample-chunk` avoids fused encoding and writes large temporary VCF/BCF shards). Two targeted upgrades eliminate both bottlenecks:
- [x] **Bit-packed biallelic VCF/BCF `TargetRecord` / `TargetGT`** (`src/io/mod.rs`, `src/core/gt.rs`, `src/io/vcf.rs`, `src/io/bcf.rs`): store biallelic VCF/BCF target inputs in `TargetRow` (`PhasedBiallelic` 2-bit/sample or `Biallelic4Bit` 4-bit/sample, sharing `Arc<TargetRow>` zero-copy with `TargetGT::from_rows`) instead of dense `Vec<i16>`, shrinking 800k-sample × 10k-typed window memory from **~90–100 GiB to ~4.5–6 GiB** (matching `TargetRow::PackedBed` and shrinking `full_targ_gt` under `--sample-chunk` as well).
- [x] **Adaptive flanked sub-window bucket streaming in `ImpLS`** (`src/imp/imp_ls_baum.rs`, `src/imp/state_probs.rs`, `src/imp/imp_states.rs`, `src/imp/imp_data.rs`, `src/imp/mod.rs`, `src/core/config.rs`, `src/cli/cli.rs`): controlled by `--imp-state-mem-gb` (default `32.0` GiB, `0` = unlimited), stays single-pass with zero overhead when estimated `WindowStateProbs` fits budget or under `--exact`, and otherwise splits into bucket-aligned flanked sub-windows reusing `ImpData` and `ImpIbs` so `WindowStateProbs` + fused emission stream bounded memory across all 800k samples with zero `--sample-chunk` temporary disk shards and 100% fused `FusedEncoder` throughput.
