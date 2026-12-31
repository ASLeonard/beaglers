# Design Changes from Java Beagle (Beagle 4.1 & 5.5)

`beaglers` is a pure-Rust reimplementation and unification of **Beagle 5.5** (`beagle.27Feb25.75f.jar`, hard-call `GT` phasing & `ImpLS` imputation) and **Beagle 4.1** (`beagle.27Jan18.7e1.jar`, genotype-likelihood `GL`/`PL` haplotype-cluster DAG calling & phasing).

While the statistical models match the upstream Beagle papers and Java implementations, **`beaglers` deliberately diverges from Java Beagle's exact numerical quirks, data layouts, concurrency architecture, RNG stream, and I/O stack** whenever doing so improves numerical stability, algorithmic scaling, code clarity, or 96-core HPC throughput.

> **Pre-v1.0 Policy:** Bit-for-bit reproducibility against Java Beagle (`--exact` mode, `JavaRng`, `JavaMinHeap`, `bit_exact_parity`, and legacy CLI/compression clamping) has been removed. All interfaces and statistical paths move forward cleanly as idiomatic Rust until v1.0.

---

## 1. Architecture & Pipeline Unification

| Area | Upstream Java Beagle | `beaglers` | Source |
| :--- | :--- | :--- | :--- |
| **Binaries & Codebases** | Two separate codebases/JARs (Beagle 4.1 for `GL`/`PL`, Beagle 5.5 for `GT` phasing & imputation) | Single unified Rust crate + binary seamlessly feeding Beagle 4.1 GL calling/phasing into Beagle 5.5 `ImpLS` imputation | [src/cli/mod.rs](src/cli/mod.rs) |
| **Bit-Exact Parity Mode** | Reference baseline | Removed `--exact`, `JavaRng`, `JavaMinHeap`, and `1e-18` exact-parity heuristics | [src/core/config.rs](src/core/config.rs), [src/core/rng.rs](src/core/rng.rs) |
| **CLI Interface** | `key=value` Java argument parser (`Par.java`), requiring `.vcf.gz` conversion and Java `-Xmx` tuning | `clap` v4 derive CLI (`--flag value`), extension-inferred `--out-format`, grouped help, `--ne`, `--min-dr2`, `--min-maf`, `--profile` | [src/cli/cli.rs](src/cli/cli.rs) |
| **Memory Lifecycle** | JVM heap + stop-the-world GC headroom (commonly 30–50% RSS overhead) | Deterministic Rust ownership + `mimalloc` global allocator | [src/main.rs](src/main.rs) |
| **Scoped Non-Goals (v1)** | Refined IBD (`ibd/`), `.bref` v1/v2, hybrid `gtgl=` mode, per-sample non-core `FORMAT` pass-through | Focused on dedicated `--gt`/`--bed` or `--gl` inputs, phasing, GL calling, imputation, core VCF tags (`GT`, `DS`, `AP1`/`AP2`, `GP`, `DR2`, `AF`, `IMP`, `END`), opt-in `--keep-info` variant metadata propagation (`Panel_`-prefixed panel conflicts, stale cohort tags stripped), and native PLINK1/PLINK2/BCF/BREF3 I/O | [README.md](README.md) |

---

## 2. RNG & Monte Carlo Reproducibility

- **Native PRNG (`fastrand::Rng`):** Uses `fastrand::Rng` (`WyRand`) directly with `u64` seeds and a standalone `shuffle_prefix` helper in [src/core/rng.rs](src/core/rng.rs) instead of `java.util.Random` or any Java-style RNG adapter. By default, `Config::default()` draws a 64-bit random seed from OS/device entropy (`device_seed()` via `/dev/urandom` on Unix, falling back to `fastrand::u64(..)`), logged at startup (`seed=...`), and only fixes the seed when `--seed <UINT>` is explicitly provided.
- **Thread-Count Invariance:** Per-sample/per-window sub-seeds are derived deterministically from `--seed`, and persistent worker workspaces (`GlBaumPool` hosting `SingleSamplingState` / `RecombSamplingState` in [src/gl/sampler.rs](src/gl/sampler.rs)) reseed deterministically before every sample under LPT-sorted work scheduling. Output is invariant to `--threads` (alias `--nthreads`; `--threads 1` vs `--threads N` produces byte-identical `.bcf` and `0.000000` `DR2` MAE).
- **Expected Behavioral Effect:** Because `fastrand` draws a different pseudorandom sequence from `java.util.Random`, stochastic steps (PBWT EM sample selection, GL haplotype-cluster sampling, consensus tie-breaking) yield an independent realization from the same posterior distribution rather than bit-identical ties to Java Beagle.

---

## 3. Data Layouts & Biobank-Scale Memory Engineering

| Structure | Java Beagle | `beaglers` Design | Source |
| :--- | :--- | :--- | :--- |
| **Marker & Sample Metadata** | Array of `Marker` / `BasicMarker` objects | Structure-of-Arrays `MarkerTable` & `SampleTable` | [src/core/marker.rs](src/core/marker.rs), [src/core/sample.rs](src/core/sample.rs) |
| **Target Genotypes** | Object-wrapped genotype records | Bit-packed `HaplotypeMatrix` & compact `TargetRow` (`Dense` 2-bit / difflist sparse encodings) | [src/core/gt.rs](src/core/gt.rs) |
| **Genotype Likelihoods** | Per-marker float arrays | Quantized `u8` `GlMatrix` | [src/core/gl.rs](src/core/gl.rs) |
| **Imputation `StateProbs`** | Ragged per-haplotype `BasicStateProbs` (`int[][] haps`, `float[][] probs`, `float[][] probsP1`) | Flat CSR `CsrStateProbs` + cluster-major `WindowStateProbs`: stores `u16`-quantized probabilities (`encode_q16`/`decode_q16`, step `1/65535`) and `u16` ref-hap indices (`n_ref_haps <= 65536`), with 64-cluster `ClusterBucket` progressive deallocation & optional `--max-state-probs` cap | [src/imp/state_probs.rs](src/imp/state_probs.rs), [src/imp/imp_ls_baum.rs](src/imp/imp_ls_baum.rs) |
| **Sub-Window Memory Budget** | Fixed full-window `StateProbs` in heap | Adaptive sub-window `ImpLS` streaming (`--imp-state-mem-gb`, default `32.0` GiB) splits large windows dynamically with no temporary disk shards | [src/imp/mod.rs](src/imp/mod.rs) |
| **Cohort Sample Chunking** | All target samples held resident per window | `--sample-chunk` (default `DEFAULT_SAMPLE_CHUNK = 100_000`) powers all `GT`/`BED` and `GL` modes (reference-guided and reference-free) via a unified scoped assembly loop (`--tmp-dir`), reusing a single `PrebuiltRefDagModel` per window across chunks under `--gl-ref-dag` | [src/cli/chunked.rs](src/cli/chunked.rs), [src/core/config.rs](src/core/config.rs) |
| **`Ibs2` Pair Storage** | `Ibs2Sets` per-sample segment lists (`O(N^2)` clone pressure at biobank $N$) | Bucketed `Ibs2` hash table indexed by PBWT step | [src/phase/ibs2.rs](src/phase/ibs2.rs) |

---

## 4. Concurrency & Parallel Execution Model

- **Work-Stealing Pool (`rayon`):** Replaces Java's manual `ExecutorService` + `AtomicInteger` work loops across all stages with persistent `rayon` parallel iterators:
  - **Stage 1 Phasing (`src/phase/em.rs`):** Lock-free `par_iter_mut().with_min_len(64).fold(...).reduce(...)` reusing per-worker `PhaseBaum2` and `BasicPhaseStates` scratch.
  - **Stage 2 Rare-Variant Phasing (`src/phase/stage2.rs`):** Lock-free `par_iter_mut().map_init(...)` reusing `Stage2Baum` buffers.
  - **GL Calling & Phasing (`src/gl/dag.rs`, `src/gl/sampler.rs`, `src/gl/gl_pipeline.rs`):** Parallel chunked `MergeableDag` construction with LPT chunk scheduling and speculative two-pass parallel boundary stitching (plus concurrent forward/reverse `--gl-ref-dag` builds via `rayon::join`), feeding persistent `GlBaumPool` / `GlPipelineContext` workspaces with LPT-sorted `with_max_len(1)` sampling and lock-free `GtProbSink` accumulation into pre-sliced `GenotypeValues` chunks without `Mutex` contention.
  - **Bounded Async Output Flushing (`src/io/bgzip.rs`):** `AsyncStreamWriter` enforces a `128`-batch / `512 MiB` queued-byte budget so multi-window GL bursts overlap behind compute while bounding writer queue memory on biobank `ImpLS` runs.
- **Barrier-Free Fused Imputation Output (`src/imp/emitter.rs`):**
  - Instead of separate synchronized emit → format → compress barriers, worker threads run fused L2-tiled pipelines (HMM state emission → VCF/BCF/BED/PGEN record formatting → BGZF compression) and stream pre-compressed/encoded blocks to a bounded `AsyncStreamWriter`.

---

## 5. Algorithmic & Numerical Improvements

### Multi-ISA Runtime SIMD (`src/core/simd.rs`, `src/phase/hmm.rs`)
- Shared macro/adapter abstraction dispatching at runtime to **AVX-512F+BW+VL**, **AVX2+FMA**, **ARM NEON**, or portable `wide::f32x8` for:
  - Phasing 3-chain forward/backward HMM transitions and EM sufficient statistics (`PhaseBaum2`, `HmmParamData`).
  - Imputation `StateProbs` candidate thresholding (`collect_simd_above`) and backward selection.
  - VCF `GT:DS`, BCF `GT`, PLINK1 `.bed` 2-bit row packing, and PLINK2 `.pgen` dosage quantization.

### Phasing (`src/phase/`)
- **Const-Generic Fwd/Bwd Unification:** Forward and backward PBWT/phase passes share unified generic implementations (`PbwtPhaser`, `PbwtPhaseIbs`) instead of duplicated Java classes (`Fwd*` vs `Rev*`).
- **Large-Alphabet PBWT (`src/phase/pbwt.rs`):** $O(n_{\text{haps}})$ monotonic-stack + counting-scatter `PbwtDivUpdater` for step sequences with `n_alleles > 16`.
- **$O(\log C)$ Candidate Selection (`src/phase/phase_ibs.rs`):** Sample-major tiled `PbwtPhaseIbs` with binary-search window selection and word-column step coding.
- **Fused `PhaseBaum2` (`src/phase/phase_baum2.rs`):** Single-pass lazy backward scaling fused with 3-chain SIMD forward/backward updates and bit-packed allele-discordance planes (`mismatches_{0,1,2}_bits`).
- **EM Parameter Estimation (`src/phase/em.rs`):** Fixed Java's dead early-stop counter bug (see [ACCURACY_VALIDATION_AND_UPSTREAM_ISSUES.md](ACCURACY_VALIDATION_AND_UPSTREAM_ISSUES.md)) and executes Stage 1 EM reduction lock-free.

### Imputation (`src/imp/`)
- **Checkpointed `ImpLSBaum` (`src/imp/imp_ls_baum.rs`):** L2-cache-friendly forward checkpointing fused directly with backward candidate selection and `WindowStateProbs` emission.
- **64-Bit `DR2` & `AF` Accumulators (`src/imp/emitter.rs`):** Replaces Java's `float` (`f32`) `sumAlProbs` / `sumAlProbs2` accumulators in `ImputedRecBuilder.java` with `f64` sums (`beagle_dr2`), preventing catastrophic cancellation on large cohorts.
- **Rounding Mode:** Output formatting (`DS`, `AP1`/`AP2`, `GP`, `DR2` at 2 decimal places) uses IEEE 754 `.round_ties_even()` matching Java `Math.rint` / `BigDecimal` half-even semantics without decimal string round-trips.

### GL Calling & Phasing (`src/gl/`)
- **Parallel Chunked, Arena-Flattened DAG (`src/gl/dag.rs`):** Slot-direct `MergeableDagLevel` (`OutSlot`) construction runs in parallel across marker chunks with LPT cost scheduling, speculative two-pass parallel boundary stitching, and reciprocal-multiplied `similar()` scoring, then flattens into contiguous `ImmutableDag` CSR arenas with precomputed `edge_prob`, `parent_prob`, and `inv_parent_prob`.
- **Flat `ForwardTraceArena` & Generation-Stamped Node Tables (`src/gl/single_baum.rs`, `src/gl/recomb_baum.rs`):** Replaces Java's `lowmem` checkpointing (`--no-lowmem` removed; default `--gl-window` raised from `50_000` to `100_000`) with a contiguous per-worker trace arena (`8 B` `TraceState16` when `max_edges <= 65535`, `12 B` `TraceState` fallback) and `u32`-stamped `SingleNodes` / `RecombSingleNodes` (`FLAT_NODE_LIMIT = 256` with interleaved `8 B` `FlatCell` and linear-probing hash fallback above `256`).
- **Fused & Register-Unrolled HMM Kernels (`src/gl/single_baum.rs`, `src/gl/recomb_baum.rs`):** Single-pass fused normalization + child accumulation (`normalize_and_sum_update_trace`), zero-materialization 3-rectangle `PermittedStates` + sweep-line `HapSweepCursor` + factored forward transitions, level-fused backward sampling + GP pass, `n_copies == 4` register-unrolled backward sampling, and a dense `GlView::biallelic_gl_4` fast path.
- **Bounded Pruning & Underflow Guards:** `SingleBaum::forward_algorithm` applies relative beam pruning (`BEAM_REL_CUTOFF = 1e-6 * max_val`) when `nodes.size() > 1`; `RestrictedDag` caps empty-IBS fallback edges at `EMPTY_IBS_FALLBACK_CAP = 32` by edge probability; both kernels guard against zero reachable emissions (unmasked transition fallback) and `bwd_sum <= 0.0` / `gt_probs_sum <= 0.0` (uniform genotype fallback).
- **Reference-Guided DAG (`--gl-ref-dag`, `src/gl/gl_pipeline.rs`):** Builds forward/reverse `MergeableDag` / `RestrictedDag` structures concurrently purely from `--ref` haplotypes into a reusable `PrebuiltRefDagModel` per window and streams target GL chunks through `HapPairSampler` / `RecombHapPairSampler` with global sample-offset RNG seeding so `--sample-chunk` stays sample-invariant.
- **Preserved GL Posteriors in `ImpLS` (`src/gl/consensus.rs`, `src/imp/emitter.rs`):** Typed GL sites in `--gl --ref` imputation share `GenotypeValues::compute_marker_qc_stats` / `populate_site_summary` (`GvSiteScratch`) with ref-free/no-impute calling via `ImpData::with_targ_gv`, preserving continuous `DS`, `AP1`/`AP2`, `GP`, and Beagle 4.1 `R2Estimator` `DR2` (disabling diploid `fast_tiled`/`can_use_sparse_emit` shortcuts strictly when `targ_gv` is present so `--gt`/`--bed` overhead is unchanged).
- **Hybrid `gtgl=` Input Omitted:** Beagle 4.1's `gtgl=` hybrid hard-call + `GL`/`PL` input mode is intentionally omitted in favor of dedicated `--gt`/`--bed` or `--gl` inputs, removing `GlMatrix` hard-call sidecars, `GenotypeCorrection`, and `MaskedEndsGL` plumbing while keeping `--gl` overlap splicing (`GlView::with_overlap` + `with_fuzzy_err`) intact.
- **Multi-Chromosome & Upstream Merged VCF/BCF Hardening (`src/io/sliding_window.rs`, `src/io/vcf.rs`, `src/io/bcf.rs`):** `RefGlSlidingWindow` shares sliding-window infrastructure with `RefTargSlidingWindow` and `TargSlidingWindow` (gap-jumping, draining trailing ref telomere markers when `impute = true`, skipping unmatched chromosomes, and clearing overlap buffers across chromosomes). VCF/BCF readers tolerate upstream sex-aware and `bcftools merge` outputs via missing-safe `Option<bool>` diploid detection, haploid-to-diploid `a/a` promotion after PAR, and all-missing (`.,.,.`)/partially-missing/haploid-length `GL`/`PL` vectors (`PlQuantizer::quantize_opt_gls`/`quantize_opt_pls`).
- **Stage Telemetry (`--profile`):** Emits `[PROFILE_GL]` breaking down DAG (`flat`, `chunks`, `stitch`, `arena`, `rdag`) and Baum (`single`, `recomb`, `post`, `sample_max`) wall/CPU timings.

### Sex-Aware Haploid / Hemizygous Region Enforcement (`src/core/marker.rs`, `src/core/sample.rs`, `src/phase/`, `src/gl/`, `src/imp/`)
- **Problem in Java Beagle:** Beagle 4.1 and 5.5 reject mixed diploid/haploid VCFs or treat diploid-encoded hemizygous calls (`0/0`/`1/1` used for VCF/PLINK compliance on `Y` or non-PAR `X`) as two independent chromosomes — squaring genotype priors ($p^2$ instead of $p$), double-counting hemizygous samples in `AF`/`MAF`/`DR2`, failing on `0n` females on MSY or flat `0 cM` maps, double-weighting `1n` reference males, splicing clonal non-recombinant haplotypes, leaking male `hap_Y` PAR haplotypes across the PAB, and allowing heterozygous imputed genotypes or non-zero `GP(0/1)`.
- **Mammalian Defaults, Overrides & Species-Agnostic Boundaries:** `beaglers` applies mammalian/human chromosome defaults without hardcoding human bp PAR coordinates (`X`/`chrX`: `2n` female / `1n` male recombining; `Y`/`chrY`: `0n` female / `1n` male non-recombinant MSY; `M`/`MT`/`chrM`/`chrMT`: `1n` in both sexes, non-recombinant). The CLI exposes just two sex/haploid flags: `--haploid-contigs <SPEC|FILE>` (contig names, 1-based intervals with optional inline `:MODE`/`::MODE` overrides including `:par`/`diploid` carve-outs, or 3–5 column region files `CHROM START END [REGION] [RECOMB]` passed directly or as `@path`; modes `par`/`diploid`/`x`/`y`/`msy`/`mt`/`1n`/`all-haploid`/`uniparental`/`female-1n`/`recomb`/`nonrecomb`/`male-only`/`both-sexes`) and `--sex-map <PATH>` (one or more sex-map or `.fam`/`.ped` files matched against both target and `--ref` samples, comma-separated or repeatable; column 5 `SEX` in `--ped`/`.fam` is also read automatically and preserved in output `.fam`/`.psam`). A dedicated male-only ID-list flag is intentionally omitted so `0n` females on `Y`/MSY are never silently treated as unknown sex. Each `--sex-map` file must match at least one target or reference sample, named intervals resolve read-only against `ChromIds` per window so unused contigs never pollute `##contig` headers, non-PAR X `--ref` without matched sex metadata warns once, and sex-differential windows (`non-PAR X`, `MSY`) strictly reject `SampleSex::Unknown` (`SEX=0` or unmatched in `--sex-map`) in targets and partially matched reference panels (while exempting `PAR` `2n`/`2n` and `MT`/`:1n` `1n`/`1n`).
- **First-Principles Pipeline Coverage:**
  - **`0n` female MSY masking:** Known females on `female_absent` regions carry `0` biological copies in phasing, GL DAG/Baum, `ImpLS`, `INFO/AF`, `--min-maf`, and `INFO/DR2` (including all-female `--sample-chunk` chunks where `n_bio_haps == 0`), and emit exact missing representations: `./.` and `.` for `DS`/`AP1`/`AP2`/`GP` in VCF/BCF (no sNaN arithmetic or `NaN`-to-`0` clamping), `0b01` in `.bed`, and `0b11` + `0xFFFF` dosage in `.pgen`/`--pgen-dosages`.
  - **Reference `1n` deduplication, 1-allele haploid GT auto-detection & MSY readers:** `RefPanel::prepare_for_haploid` compacts `SeqCoded`/`AlleleCoded`/`DenseBits` to biological copies on region-pure windows (`1n` males on `non-PAR X`/`MSY`, `0n` females on `MSY`, and `1n` in both sexes on `MT`/`:1n`). `VcfRefReader`/`BcfRefReader` accept unphased homozygous `a/a` reference calls, tolerate `./.` on non-male MSY reference columns, auto-deduplicate non-female MSY reference samples as `1n`, and auto-detect 1-allele haploid `GT` (`0`/`1`) reference samples (`RefPanel::haploid_gt_samples`) so single-file `chrX` reference panels mixing diploid `0|1` (`PAR`) and haploid `0`/`1` (`non-PAR X`) parse cleanly and deduplicate males without requiring reference IDs in `--sex-map`.
  - **Internal hard `0`-overlap region boundaries, `IBS2` `1n`/`0n` exclusion, coalescent scaling & single-window clonal $r = 0$ contigs:** `SlidingWindow` (`TargSlidingWindow`, `RefTargSlidingWindow`, `GlSlidingWindow`, `RefGlSlidingWindow`) preserves single-file UX while flushing clean `0`-overlap region-pure windows whenever `HaploidRegionProps` changes (`PAR1` | `non-PAR X` | `PAR2` | `MSY` | `MT`) — protecting against split-and-concatenated public `--ref` panels and chimeric odd male `Y-PAR` tracks — and skips unanchored leading/trailing reference-only regions with `0` typed target markers. `FixedPhaseData` excludes `1n`/`0n` samples from diploid `Ibs2` wildcard banning (`Ibs2::new_for_steps_filtered`, short-circuiting to `Ibs2::empty` on `MSY`/`MT`), skips redundant odd `1n` HMM slots (`ImpLSBaum`, `Stage2Baum`, `HmmParamData`, `BasicPhaseStates`), and scales `non-PAR X` transitions by Wright-Fisher $N_{e,X} = \frac{3}{4} N_e$ over biological X haplotypes. Non-recombinant regions (`Y`/`MSY`, `MT`) zero `p_recomb`, skip EM recombination updates, suppress cM window splitting (`end_pos = i64::MAX`, exempt from `--map` entries) while using `PositionMap(1e-6)` for fine intra-window PBWT/cluster grids, accept flat `0 cM` genetic maps, and keep selected templates as intact single full-window segments without LRU midpoint splicing when `n_haps > max_states`.
  - **Hard-call phasing, GL calling, & pedigree weights:** Sanitizes contradictory hemizygous non-PAR heterozygotes to missing before phasing and uses biological `n_bio_haps` weights throughout Stage 1/2 phasing, `LinkageEquilibriumDag`, `SingleBaum::run_haploid_with_buffers`, `RecombSingleBaum::run_haploid_recomb_with_buffers`, and `compute_weights_for_gl` (MSY females `0.0`, MSY father-son `0.5`, X male mother-son `1/sqrt(2)`, diploid female rules on XX). `ImpLS` disables diploid-only fast shortcuts when hemizygous haploid or `female_absent` sites exist and emits diploid-compliant `0|0`/`1|1` (`k|k`), `DS = 2 * p`, `AP1 = AP2 = p`, `GP(a1 != a2) = 0.0`, and biological `INFO/AF` / `--min-maf` / `INFO/DR2`.

---

## 6. I/O, Compression & Output Formats

| Feature | Java Beagle | `beaglers` | Source |
| :--- | :--- | :--- | :--- |
| **BGZF Engine** | Single-stream Java `GZIPOutputStream` / HTSJDK blocks | Pure-Rust parallel BGZF powered by `sirocco` (`0.4.2`) + `crc32fast` (`1.5.6`), eliminating C `libdeflate-sys`; `--bgzf-level` uses `sirocco`'s native `u8` `1..=9` range (default `4`, Pareto sweet spot between `Fast` lvl 3 and `Greedy` lvl 4) | [src/io/bgzip.rs](src/io/bgzip.rs), [src/cli/cli.rs](src/cli/cli.rs) |
| **BGZF Reader** | Sequential buffered gzip reading | `ParallelBgzfReader` (parallel BGZF block decompression via `sirocco` with pure-Rust `MultiGzReader` fallback via `sirocco`, removing both `flate2` and `noodles-bgzf`) | [src/io/bgzip.rs](src/io/bgzip.rs) |
| **HPC Filesystem I/O** | Standard Java buffered streams / `mmap` caveats | Lustre-aware `DirectBufWriter` & parallel `pread` (`--direct-io`, `--io-buffer-mb`) bypassing page-cache thrashing | [src/io/direct_io.rs](src/io/direct_io.rs) |
| **On-the-Fly Indexing** | Requires external `tabix` / `bcftools index` | Built-in `StreamingIndexBuilder` writes `.tbi` or `.csi` (`--csi`, `--no-index`), auto-upgrading TBI to CSI above 512 MiB | [src/io/index.rs](src/io/index.rs) |
| **Native Binary Formats** | VCF.GZ only (read `.bref3`) | Reads `.vcf`, `.vcf.gz`, `.bcf`, `.bref3`, PLINK1 `.bed`/`.bim`/`.fam`; writes `.vcf`, `.vcf.gz`, `.bcf`, PLINK1 `.bed` + `.dr2.tsv`, PLINK2 `.pgen` mode `0x02` (hardcalls) and sparse mode `0x10` (dosages, `--out-format pgen-dosages`) | [src/io/bcf.rs](src/io/bcf.rs), [src/io/plink_bed.rs](src/io/plink_bed.rs), [src/io/plink_pgen.rs](src/io/plink_pgen.rs) |
| **Genetic Map Handling** | Throws on telomeric `int` overflow; buggy `closestIndex` bounds check | `PlinkGenMap::base_pos` clamps extrapolated `base_pos` to `[i32::MIN, i32::MAX]` with finite validation | [src/core/genmap.rs](src/core/genmap.rs) |
