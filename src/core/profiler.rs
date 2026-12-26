//! Lightweight atomic wall-clock subsystem profiler enabled by `--profile`.

use std::cell::Cell;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

static ENABLED: AtomicBool = AtomicBool::new(false);
static THREADS_HINT: AtomicUsize = AtomicUsize::new(1);

macro_rules! define_profiler_metrics {
    (
        mapped: {
            $($ctr:ident => $kind:ident $field:ident),* $(,)?
        },
        extra_counters: {
            $($extra_ctr:ident),* $(,)?
        }
    ) => {
        $(pub static $ctr: AtomicU64 = AtomicU64::new(0);)*
        $(pub static $extra_ctr: AtomicU64 = AtomicU64::new(0);)*

        /// Resets all subsystem accumulators to zero.
        pub fn reset() {
            $($ctr.store(0, Ordering::Relaxed);)*
            $($extra_ctr.store(0, Ordering::Relaxed);)*
        }

        /// Snapshot of accumulated subsystem wall-clock seconds and I/O/CPU telemetry.
        #[derive(Debug, Clone, Copy, Default)]
        pub struct ProfileSnapshot {
            $(pub $field: define_profiler_metrics!(@ty $kind),)*
            pub output_write_s: f64,
            pub nonpipe_output_write_s: f64,
            pub pipe_output_write_s: f64,
            pub total_s: f64,
            pub cpu_time_s: f64,
            pub avg_cores: f64,
            pub threads_hint: usize,
            pub peak_rss_mib: f64,
        }

        impl ProfileSnapshot {
            pub fn capture(total_ns: u64) -> Self {
                Self::capture_with_rusage(total_ns, 0, 0, THREADS_HINT.load(Ordering::Relaxed).max(1))
            }

            pub fn capture_with_rusage(
                total_ns: u64,
                cpu_ns: u64,
                peak_rss_bytes: u64,
                threads_hint: usize,
            ) -> Self {
                let to_s = |ns: u64| (ns as f64) * 1e-9;
                let nonpipe_output_write_s = to_s(OUTPUT_WRITE_NS.load(Ordering::Relaxed));
                let pipe_output_write_s = to_s(PIPE_OUTPUT_WRITE_NS.load(Ordering::Relaxed));
                let total_s = to_s(total_ns);
                let cpu_time_s = to_s(cpu_ns);
                let avg_cores = safe_div(cpu_time_s, total_s);
                Self {
                    $($field: define_profiler_metrics!(@load $kind $ctr to_s),)*
                    output_write_s: nonpipe_output_write_s + pipe_output_write_s,
                    nonpipe_output_write_s,
                    pipe_output_write_s,
                    total_s,
                    cpu_time_s,
                    avg_cores,
                    threads_hint: threads_hint.max(1),
                    peak_rss_mib: (peak_rss_bytes as f64) / (1024.0 * 1024.0),
                }
            }
        }
    };
    (@ty ns) => { f64 };
    (@ty count) => { u64 };
    (@load ns $ctr:ident $to_s:ident) => { $to_s($ctr.load(Ordering::Relaxed)) };
    (@load count $ctr:ident $to_s:ident) => { $ctr.load(Ordering::Relaxed) };
}

macro_rules! define_add_counters {
    (always: $($fn_a:ident => $ctr_a:ident),* $(,)?; nonzero: $($fn_nz:ident => $ctr_nz:ident),* $(,)?) => {
        $(
            #[inline(always)]
            pub fn $fn_a(val: u64) {
                if is_enabled() {
                    $ctr_a.fetch_add(val, Ordering::Relaxed);
                }
            }
        )*
        $(
            #[inline(always)]
            pub fn $fn_nz(val: u64) {
                if is_enabled() && val > 0 {
                    $ctr_nz.fetch_add(val, Ordering::Relaxed);
                }
            }
        )*
    };
}

macro_rules! define_profile_guards {
    ($($fn_name:ident => $counter:ident),* $(,)?) => {
        $(
            #[inline(always)]
            pub fn $fn_name() -> ProfileGuard {
                ProfileGuard::new(&$counter)
            }
        )*
    };
}

macro_rules! write_json_fields {
    ($out:expr, $key0:literal : $kind0:tt = $val0:expr $(, $key:literal : $kind:tt = $val:expr)* $(,)?) => {{
        write_json_fields!(@one $out, $key0, $kind0, $val0);
        $(
            $out.push(',');
            write_json_fields!(@one $out, $key, $kind, $val);
        )*
    }};
    (@one $out:expr, $key:literal, f6, $val:expr) => {
        let _ = write!($out, "\"{}\":{:.6}", $key, $val);
    };
    (@one $out:expr, $key:literal, f3, $val:expr) => {
        let _ = write!($out, "\"{}\":{:.3}", $key, $val);
    };
    (@one $out:expr, $key:literal, f2, $val:expr) => {
        let _ = write!($out, "\"{}\":{:.2}", $key, $val);
    };
    (@one $out:expr, $key:literal, u, $val:expr) => {
        let _ = write!($out, "\"{}\":{}", $key, $val);
    };
}

define_profiler_metrics!(
    mapped: {
        WINDOW_READ_NS => ns window_read_s,
        PHASE_INIT_NS => ns phase_init_s,
        PHASE_PBWT_IBS_NS => ns phase_pbwt_ibs_s,
        PHASE_EM_NS => ns phase_em_s,
        PHASE_STATES_NS => ns phase_states_s,
        PHASE_BAUM_NS => ns phase_baum_s,
        PHASE_STAGE2_NS => ns phase_stage2_s,
        IMP_SETUP_NS => ns imp_setup_s,
        IMP_BAUM_NS => ns imp_baum_s,
        IMP_EMIT_NS => ns imp_emit_s,
        GL_DAG_NS => ns gl_dag_s,
        GL_BAUM_NS => ns gl_baum_s,
        GL_DAG_CPU_NS => ns gl_dag_cpu_s,
        GL_BAUM_CPU_NS => ns gl_baum_cpu_s,
        GL_DAG_FLAT_NS => ns gl_dag_flat_s,
        GL_DAG_CHUNKS_NS => ns gl_dag_chunks_s,
        GL_DAG_CHUNK_MAX_NS => ns gl_dag_chunk_max_s,
        GL_DAG_STITCH_NS => ns gl_dag_stitch_s,
        GL_DAG_STITCH_LVLS => count gl_dag_stitch_lvls,
        GL_DAG_STITCH_CASCADES => count gl_dag_stitch_cascades,
        GL_DAG_ARENA_NS => ns gl_dag_arena_s,
        GL_DAG_RDAG_NS => ns gl_dag_rdag_s,
        GL_BAUM_SINGLE_NS => ns gl_baum_single_s,
        GL_BAUM_RECOMB_NS => ns gl_baum_recomb_s,
        GL_BAUM_POST_NS => ns gl_baum_post_s,
        GL_BAUM_SAMPLE_MAX_NS => ns gl_baum_sample_max_s,
        EMIT_WRITE_WALL_NS => ns emit_write_wall_s,
        EMIT_QUEUE_WAIT_NS => ns emit_wait_s,
        WRITER_IDLE_WAIT_NS => ns write_wait_s,
        VCF_FMT_BGZF_NS => ns vcf_fmt_bgzf_s,
        IO_WAIT_NS => ns io_wait_s,
        IO_THREAD_WRITE_NS => ns io_write_s,
        UNCOMPRESSED_BYTES_OUT => count uncomp_bytes_out,
        DISK_BYTES_OUT => count disk_bytes_out,
        EMIT_BATCHES => count emit_batches,
        EMIT_CLUSTERS => count emit_clusters,
        EMIT_SPARSE_VISITED => count sparse_visited,
        EMIT_SPARSE_TOTAL => count sparse_total,
        FUSED_EMIT_CPU_NS => ns fused_emit_cpu_s,
        FUSED_VCF_CPU_NS => ns fused_vcf_cpu_s,
        IBS2_BUILD_NS => ns ibs2_build_s,
        IBS2_SEGS_TOTAL => count ibs2_segs_total,
        IBS2_SAMPLES_TOTAL => count ibs2_samples_total,
        PBWT_INIT_NS => ns pbwt_init_s,
        PBWT_HAPS_NS => ns pbwt_haps_s,
        PBWT_CODE_NS => ns pbwt_code_s,
        PBWT_WARMUP_NS => ns pbwt_warmup_s,
        PBWT_UPDATE_NS => ns pbwt_update_s,
        PBWT_SELECT_NS => ns pbwt_select_s,
        PBWT_STEPS => count pbwt_steps,
        PBWT_STEPS_LUT => count pbwt_steps_lut,
        PBWT_STEPS_LARGE_AL => count pbwt_steps_large_al,
        PBWT_SEQS_SUM => count pbwt_seqs_sum,
        PBWT_SELECT_TARGETS => count pbwt_select_targets,
        PBWT_SELECT_PROBES => count pbwt_select_probes,
        PBWT_IBS2_QUERIES => count pbwt_ibs2_queries,
        PBWT_IBS2_REJECTS => count pbwt_ibs2_rejects,
        PBWT_IBS2_REF_SKIPS => count pbwt_ibs2_ref_skips,
        PBWT_IBS2_EMPTY_SKIPS => count pbwt_ibs2_empty_skips,
    },
    extra_counters: {
        OUTPUT_WRITE_NS,
        PIPE_OUTPUT_WRITE_NS,
    }
);

#[inline]
fn safe_div(num: f64, den: f64) -> f64 {
    if den > 0.0 { num / den } else { 0.0 }
}

#[inline]
fn safe_pct(num: u64, den: u64) -> f64 {
    if den > 0 {
        100.0 * (num as f64) / (den as f64)
    } else {
        0.0
    }
}

#[inline]
fn safe_ratio_u64(num: u64, den: u64) -> f64 {
    if den > 0 {
        (num as f64) / (den as f64)
    } else {
        0.0
    }
}

thread_local! {
    static WINDOW_READ_DEPTH: Cell<u32> = const { Cell::new(0) };
    static OUTPUT_WRITE_DEPTH: Cell<u32> = const { Cell::new(0) };
    static IN_PIPELINED_WRITE: Cell<bool> = const { Cell::new(false) };
}

/// Returns `true` when `--profile` is active.
#[inline(always)]
pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Enables or disables profiling globally for the current run.
pub fn set_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::Release);
}

define_add_counters!(
    always:
        add_phase_states_ns => PHASE_STATES_NS,
        add_phase_baum_ns => PHASE_BAUM_NS,
        add_pipe_output_write_ns => PIPE_OUTPUT_WRITE_NS,
        add_io_thread_write_ns => IO_THREAD_WRITE_NS,
        add_gl_dag_chunk_max_ns => GL_DAG_CHUNK_MAX_NS,
        add_gl_baum_sample_max_ns => GL_BAUM_SAMPLE_MAX_NS;
    nonzero:
        add_uncompressed_bytes_out => UNCOMPRESSED_BYTES_OUT,
        add_disk_bytes_out => DISK_BYTES_OUT,
        add_emit_queue_wait_ns => EMIT_QUEUE_WAIT_NS,
);

#[inline(always)]
pub fn add_gl_dag_stitch_stats(lvls: u64, cascades: u64) {
    if is_enabled() {
        if lvls > 0 {
            GL_DAG_STITCH_LVLS.fetch_add(lvls, Ordering::Relaxed);
        }
        if cascades > 0 {
            GL_DAG_STITCH_CASCADES.fetch_add(cascades, Ordering::Relaxed);
        }
    }
}

#[inline(always)]
pub fn add_emit_batch(clusters: usize) {
    if is_enabled() {
        EMIT_BATCHES.fetch_add(1, Ordering::Relaxed);
        EMIT_CLUSTERS.fetch_add(clusters as u64, Ordering::Relaxed);
    }
}

#[inline(always)]
pub fn add_emit_tasks(tasks: usize, clusters: usize) {
    if is_enabled() {
        EMIT_BATCHES.fetch_add(tasks as u64, Ordering::Relaxed);
        EMIT_CLUSTERS.fetch_add(clusters as u64, Ordering::Relaxed);
    }
}

#[inline(always)]
pub fn add_emit_sparse_counts(visited: u64, total: u64) {
    if is_enabled() {
        EMIT_SPARSE_VISITED.fetch_add(visited, Ordering::Relaxed);
        EMIT_SPARSE_TOTAL.fetch_add(total, Ordering::Relaxed);
    }
}

/// Records raw worker CPU nanoseconds and apportions the fused window's wall-clock duration
/// proportionally across `IMP_EMIT_NS`, `VCF_FMT_BGZF_NS`, and `PIPE_OUTPUT_WRITE_NS`.
#[inline]
pub fn record_fused_window_timings(wall_ns: u64, emit_cpu_ns: u64, vcf_cpu_ns: u64) {
    if !is_enabled() {
        return;
    }
    FUSED_EMIT_CPU_NS.fetch_add(emit_cpu_ns, Ordering::Relaxed);
    FUSED_VCF_CPU_NS.fetch_add(vcf_cpu_ns, Ordering::Relaxed);
    let tot_cpu = emit_cpu_ns.saturating_add(vcf_cpu_ns);
    let (emit_share, vcf_share) = if tot_cpu > 0 {
        let e = ((u128::from(wall_ns) * u128::from(emit_cpu_ns)) / u128::from(tot_cpu)) as u64;
        (e, wall_ns.saturating_sub(e))
    } else {
        (wall_ns, 0)
    };
    IMP_EMIT_NS.fetch_add(emit_share, Ordering::Relaxed);
    VCF_FMT_BGZF_NS.fetch_add(vcf_share, Ordering::Relaxed);
    PIPE_OUTPUT_WRITE_NS.fetch_add(vcf_share, Ordering::Relaxed);
}

define_profile_guards!(
    guard_ibs2_build => IBS2_BUILD_NS,
    guard_pbwt_init => PBWT_INIT_NS,
    guard_pbwt_haps => PBWT_HAPS_NS,
    guard_pbwt_code => PBWT_CODE_NS,
);

#[inline(always)]
pub fn record_ibs2_stats(n_samples: usize, n_segs: usize) {
    if is_enabled() {
        IBS2_SAMPLES_TOTAL.fetch_add(n_samples as u64, Ordering::Relaxed);
        IBS2_SEGS_TOTAL.fetch_add(n_segs as u64, Ordering::Relaxed);
    }
}

#[inline(always)]
pub fn record_coded_steps_stats(
    steps: u64,
    lut_steps: u64,
    large_al_steps: u64,
    seqs_sum: u64,
) {
    if is_enabled() {
        PBWT_STEPS.fetch_add(steps, Ordering::Relaxed);
        PBWT_STEPS_LUT.fetch_add(lut_steps, Ordering::Relaxed);
        PBWT_STEPS_LARGE_AL.fetch_add(large_al_steps, Ordering::Relaxed);
        PBWT_SEQS_SUM.fetch_add(seqs_sum, Ordering::Relaxed);
    }
}

/// Apportions `PbwtPhaseIbs::new` wall-clock duration proportionally across warmup,
/// PBWT divergence update, and IBS candidate selection using summed worker CPU timings.
#[inline]
pub fn record_pbwt_ibs_timings(
    wall_ns: u64,
    warmup_cpu_ns: u64,
    update_cpu_ns: u64,
    select_cpu_ns: u64,
) {
    if !is_enabled() {
        return;
    }
    let tot_cpu = warmup_cpu_ns
        .saturating_add(update_cpu_ns)
        .saturating_add(select_cpu_ns);
    if tot_cpu == 0 {
        return;
    }
    let w_share = ((u128::from(wall_ns) * u128::from(warmup_cpu_ns)) / u128::from(tot_cpu)) as u64;
    let u_share = ((u128::from(wall_ns) * u128::from(update_cpu_ns)) / u128::from(tot_cpu)) as u64;
    let s_share = wall_ns.saturating_sub(w_share.saturating_add(u_share));
    PBWT_WARMUP_NS.fetch_add(w_share, Ordering::Relaxed);
    PBWT_UPDATE_NS.fetch_add(u_share, Ordering::Relaxed);
    PBWT_SELECT_NS.fetch_add(s_share, Ordering::Relaxed);
}

#[inline(always)]
pub fn record_pbwt_select_stats(
    targets: u64,
    probes: u64,
    ibs2_queries: u64,
    ibs2_rejects: u64,
    ref_skips: u64,
    empty_skips: u64,
) {
    if is_enabled() {
        PBWT_SELECT_TARGETS.fetch_add(targets, Ordering::Relaxed);
        PBWT_SELECT_PROBES.fetch_add(probes, Ordering::Relaxed);
        PBWT_IBS2_QUERIES.fetch_add(ibs2_queries, Ordering::Relaxed);
        PBWT_IBS2_REJECTS.fetch_add(ibs2_rejects, Ordering::Relaxed);
        PBWT_IBS2_REF_SKIPS.fetch_add(ref_skips, Ordering::Relaxed);
        PBWT_IBS2_EMPTY_SKIPS.fetch_add(empty_skips, Ordering::Relaxed);
    }
}

/// Non-reentrant RAII scope timer adding elapsed nanoseconds to `slot` when profiling is enabled.
pub struct ProfileGuard {
    slot: &'static AtomicU64,
    start: Option<Instant>,
}

impl ProfileGuard {
    #[inline(always)]
    pub fn new(slot: &'static AtomicU64) -> Self {
        Self {
            slot,
            start: is_enabled().then(Instant::now),
        }
    }
}

impl Drop for ProfileGuard {
    #[inline(always)]
    fn drop(&mut self) {
        if let Some(t0) = self.start {
            self.slot
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
}

/// Reentrant RAII scope timer (prevents double-counting nested scopes on the same thread).
pub struct ReentrantProfileGuard {
    slot: &'static AtomicU64,
    depth_key: &'static std::thread::LocalKey<Cell<u32>>,
    start: Option<Instant>,
    entered: bool,
}

impl ReentrantProfileGuard {
    #[inline(always)]
    pub fn new(
        slot: &'static AtomicU64,
        depth_key: &'static std::thread::LocalKey<Cell<u32>>,
    ) -> Self {
        if !is_enabled() {
            return Self {
                slot,
                depth_key,
                start: None,
                entered: false,
            };
        }
        let prev = depth_key.with(|d| {
            let v = d.get();
            d.set(v + 1);
            v
        });
        let start = (prev == 0).then(Instant::now);
        Self {
            slot,
            depth_key,
            start,
            entered: true,
        }
    }
}

impl Drop for ReentrantProfileGuard {
    #[inline(always)]
    fn drop(&mut self) {
        if !self.entered {
            return;
        }
        self.depth_key.with(|d| {
            let v = d.get();
            if v > 0 {
                d.set(v - 1);
            }
        });
        if let Some(t0) = self.start {
            self.slot
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
}

#[inline(always)]
pub fn guard_window_read() -> ReentrantProfileGuard {
    ReentrantProfileGuard::new(&WINDOW_READ_NS, &WINDOW_READ_DEPTH)
}

/// RAII scope timer recording both wall nanoseconds and process CPU nanoseconds via `getrusage`.
pub struct CpuProfileGuard {
    wall_slot: &'static AtomicU64,
    cpu_slot: &'static AtomicU64,
    start: Option<(Instant, u64)>,
}

impl CpuProfileGuard {
    #[inline(always)]
    pub fn new(wall_slot: &'static AtomicU64, cpu_slot: &'static AtomicU64) -> Self {
        let start = if is_enabled() {
            let (cpu_ns, _) = process_rusage();
            Some((Instant::now(), cpu_ns))
        } else {
            None
        };
        Self {
            wall_slot,
            cpu_slot,
            start,
        }
    }
}

impl Drop for CpuProfileGuard {
    #[inline(always)]
    fn drop(&mut self) {
        if let Some((t0, start_cpu_ns)) = self.start {
            self.wall_slot
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            let (end_cpu_ns, _) = process_rusage();
            self.cpu_slot
                .fetch_add(end_cpu_ns.saturating_sub(start_cpu_ns), Ordering::Relaxed);
        }
    }
}

#[inline(always)]
pub fn guard_gl_dag() -> CpuProfileGuard {
    CpuProfileGuard::new(&GL_DAG_NS, &GL_DAG_CPU_NS)
}

#[inline(always)]
pub fn guard_gl_baum() -> CpuProfileGuard {
    CpuProfileGuard::new(&GL_BAUM_NS, &GL_BAUM_CPU_NS)
}

define_profile_guards!(
    guard_phase_init => PHASE_INIT_NS,
    guard_phase_pbwt_ibs => PHASE_PBWT_IBS_NS,
    guard_phase_em => PHASE_EM_NS,
    guard_phase_stage2 => PHASE_STAGE2_NS,
    guard_imp_setup => IMP_SETUP_NS,
    guard_imp_baum => IMP_BAUM_NS,
    guard_imp_emit => IMP_EMIT_NS,
    guard_emit_write_wall => EMIT_WRITE_WALL_NS,
    guard_emit_queue_wait => EMIT_QUEUE_WAIT_NS,
    guard_writer_idle_wait => WRITER_IDLE_WAIT_NS,
    guard_vcf_fmt_bgzf => VCF_FMT_BGZF_NS,
    guard_io_wait => IO_WAIT_NS,
    guard_gl_dag_flat => GL_DAG_FLAT_NS,
    guard_gl_dag_chunks => GL_DAG_CHUNKS_NS,
    guard_gl_dag_stitch => GL_DAG_STITCH_NS,
    guard_gl_dag_arena => GL_DAG_ARENA_NS,
    guard_gl_dag_rdag => GL_DAG_RDAG_NS,
    guard_gl_baum_single => GL_BAUM_SINGLE_NS,
    guard_gl_baum_recomb => GL_BAUM_RECOMB_NS,
    guard_gl_baum_post => GL_BAUM_POST_NS,
);

#[inline(always)]
pub fn guard_output_write() -> ReentrantProfileGuard {
    let slot = if IN_PIPELINED_WRITE.with(Cell::get) {
        &PIPE_OUTPUT_WRITE_NS
    } else {
        &OUTPUT_WRITE_NS
    };
    ReentrantProfileGuard::new(slot, &OUTPUT_WRITE_DEPTH)
}

/// Marks the current thread as executing inside the overlapped emit-write pipeline
/// so `guard_output_write()` records into `PIPE_OUTPUT_WRITE_NS` instead of double-counting
/// against `EMIT_WRITE_WALL_NS`.
pub struct PipelinedWriteGuard {
    prev: bool,
}

impl Drop for PipelinedWriteGuard {
    #[inline(always)]
    fn drop(&mut self) {
        IN_PIPELINED_WRITE.with(|f| f.set(self.prev));
    }
}

#[inline(always)]
pub fn guard_pipelined_write_scope() -> PipelinedWriteGuard {
    let prev = IN_PIPELINED_WRITE.with(|f| {
        let p = f.get();
        f.set(true);
        p
    });
    PipelinedWriteGuard { prev }
}

#[cfg(unix)]
fn process_rusage() -> (u64, u64) {
    let mut ru = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, ru.as_mut_ptr()) };
    if rc != 0 {
        return (0, 0);
    }
    let ru = unsafe { ru.assume_init() };
    let tv_to_ns = |tv: libc::timeval| -> u64 {
        (tv.tv_sec.max(0) as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add((tv.tv_usec.max(0) as u64).saturating_mul(1_000))
    };
    let cpu_ns = tv_to_ns(ru.ru_utime).saturating_add(tv_to_ns(ru.ru_stime));
    #[cfg(target_os = "macos")]
    let rss_bytes = ru.ru_maxrss.max(0) as u64;
    #[cfg(not(target_os = "macos"))]
    let rss_bytes = (ru.ru_maxrss.max(0) as u64).saturating_mul(1024);
    (cpu_ns, rss_bytes)
}

#[cfg(not(unix))]
fn process_rusage() -> (u64, u64) {
    (0, 0)
}

impl ProfileSnapshot {
    pub fn tracked_sum_s(&self) -> f64 {
        let base = self.window_read_s
            + self.phase_init_s
            + self.phase_pbwt_ibs_s
            + self.phase_em_s
            + self.phase_states_s
            + self.phase_baum_s
            + self.phase_stage2_s
            + self.imp_setup_s
            + self.imp_baum_s
            + self.gl_dag_s
            + self.gl_baum_s;
        if self.emit_write_wall_s > 0.0 {
            base + self.emit_write_wall_s + self.nonpipe_output_write_s
        } else {
            base + self.imp_emit_s + self.output_write_s
        }
    }

    /// Formats the `[PROFILE] {...}` JSON line.
    #[optimize(size)]
    pub fn to_json_line(&self) -> String {
        let other_s = (self.total_s - self.tracked_sum_s()).max(0.0);
        let mut out = String::with_capacity(1024);
        out.push_str("[PROFILE] {");
        write_json_fields!(
            out,
            "window_read_s": f6 = self.window_read_s,
            "phase_init_s": f6 = self.phase_init_s,
            "phase_pbwt_ibs_s": f6 = self.phase_pbwt_ibs_s,
            "phase_em_s": f6 = self.phase_em_s,
            "phase_states_s": f6 = self.phase_states_s,
            "phase_baum_s": f6 = self.phase_baum_s,
            "phase_stage2_s": f6 = self.phase_stage2_s,
            "imp_setup_s": f6 = self.imp_setup_s,
            "imp_baum_s": f6 = self.imp_baum_s,
            "imp_emit_s": f6 = self.imp_emit_s,
            "output_write_s": f6 = self.output_write_s,
            "gl_dag_s": f6 = self.gl_dag_s,
            "gl_baum_s": f6 = self.gl_baum_s,
            "gl_dag_cpu_s": f6 = self.gl_dag_cpu_s,
            "gl_baum_cpu_s": f6 = self.gl_baum_cpu_s,
            "gl_dag_flat_s": f6 = self.gl_dag_flat_s,
            "gl_dag_chunks_s": f6 = self.gl_dag_chunks_s,
            "gl_dag_chunk_max_s": f6 = self.gl_dag_chunk_max_s,
            "gl_dag_stitch_s": f6 = self.gl_dag_stitch_s,
            "gl_dag_stitch_lvls": u = self.gl_dag_stitch_lvls,
            "gl_dag_stitch_cascades": u = self.gl_dag_stitch_cascades,
            "gl_dag_arena_s": f6 = self.gl_dag_arena_s,
            "gl_dag_rdag_s": f6 = self.gl_dag_rdag_s,
            "gl_baum_single_s": f6 = self.gl_baum_single_s,
            "gl_baum_recomb_s": f6 = self.gl_baum_recomb_s,
            "gl_baum_post_s": f6 = self.gl_baum_post_s,
            "gl_baum_sample_max_s": f6 = self.gl_baum_sample_max_s,
            "other_s": f6 = other_s,
            "total_s": f6 = self.total_s,
            "emit_write_wall_s": f6 = self.emit_write_wall_s,
            "emit_wait_s": f6 = self.emit_wait_s,
            "write_wait_s": f6 = self.write_wait_s,
            "vcf_fmt_bgzf_s": f6 = self.vcf_fmt_bgzf_s,
            "io_wait_s": f6 = self.io_wait_s,
            "io_write_s": f6 = self.io_write_s,
            "uncomp_bytes_out": u = self.uncomp_bytes_out,
            "disk_bytes_out": u = self.disk_bytes_out,
            "emit_batches": u = self.emit_batches,
            "emit_clusters": u = self.emit_clusters,
            "sparse_visited": u = self.sparse_visited,
            "sparse_total": u = self.sparse_total,
            "fused_emit_cpu_s": f6 = self.fused_emit_cpu_s,
            "fused_vcf_cpu_s": f6 = self.fused_vcf_cpu_s,
            "cpu_time_s": f6 = self.cpu_time_s,
            "avg_cores": f3 = self.avg_cores,
            "peak_rss_mib": f2 = self.peak_rss_mib,
            "ibs2_build_s": f6 = self.ibs2_build_s,
            "ibs2_segs_total": u = self.ibs2_segs_total,
            "ibs2_samples_total": u = self.ibs2_samples_total,
            "pbwt_init_s": f6 = self.pbwt_init_s,
            "pbwt_haps_s": f6 = self.pbwt_haps_s,
            "pbwt_code_s": f6 = self.pbwt_code_s,
            "pbwt_warmup_s": f6 = self.pbwt_warmup_s,
            "pbwt_update_s": f6 = self.pbwt_update_s,
            "pbwt_select_s": f6 = self.pbwt_select_s,
            "pbwt_steps": u = self.pbwt_steps,
            "pbwt_steps_lut": u = self.pbwt_steps_lut,
            "pbwt_steps_large_al": u = self.pbwt_steps_large_al,
            "pbwt_seqs_sum": u = self.pbwt_seqs_sum,
            "pbwt_select_targets": u = self.pbwt_select_targets,
            "pbwt_select_probes": u = self.pbwt_select_probes,
            "pbwt_ibs2_queries": u = self.pbwt_ibs2_queries,
            "pbwt_ibs2_rejects": u = self.pbwt_ibs2_rejects,
            "pbwt_ibs2_ref_skips": u = self.pbwt_ibs2_ref_skips,
            "pbwt_ibs2_empty_skips": u = self.pbwt_ibs2_empty_skips,
        );
        out.push('}');
        out
    }

    /// Formats a human-readable summary line for `stderr`.
    #[optimize(size)]
    pub fn to_summary_line(&self) -> String {
        let tot = self.total_s.max(1e-9);
        let pct = |x: f64| 100.0 * x / tot;
        format!(
            "[PROFILE_SUMMARY] total={:.3}s | read={:.2}s ({:.1}%) | phase_init={:.2}s ({:.1}%) pbwt_ibs={:.2}s ({:.1}%) em={:.2}s ({:.1}%) states={:.2}s ({:.1}%) baum={:.2}s ({:.1}%) stage2={:.2}s ({:.1}%) | imp_setup={:.2}s ({:.1}%) imp_baum={:.2}s ({:.1}%) imp_emit={:.2}s ({:.1}%) | write={:.2}s ({:.1}%) | gl_dag={:.2}s ({:.1}%) gl_baum={:.2}s ({:.1}%)",
            self.total_s,
            self.window_read_s,
            pct(self.window_read_s),
            self.phase_init_s,
            pct(self.phase_init_s),
            self.phase_pbwt_ibs_s,
            pct(self.phase_pbwt_ibs_s),
            self.phase_em_s,
            pct(self.phase_em_s),
            self.phase_states_s,
            pct(self.phase_states_s),
            self.phase_baum_s,
            pct(self.phase_baum_s),
            self.phase_stage2_s,
            pct(self.phase_stage2_s),
            self.imp_setup_s,
            pct(self.imp_setup_s),
            self.imp_baum_s,
            pct(self.imp_baum_s),
            self.imp_emit_s,
            pct(self.imp_emit_s),
            self.output_write_s,
            pct(self.output_write_s),
            self.gl_dag_s,
            pct(self.gl_dag_s),
            self.gl_baum_s,
            pct(self.gl_baum_s),
        )
    }

    /// Formats detailed CPU utilization, pipeline overlap, VCF/BGZF throughput, and sparse emit stats.
    #[optimize(size)]
    pub fn to_detail_line(&self) -> String {
        let threads = self.threads_hint.max(1);
        let cpu_util_pct = 100.0 * self.avg_cores / (threads as f64);
        let uncomp_mib = (self.uncomp_bytes_out as f64) / (1024.0 * 1024.0);
        let disk_mib = (self.disk_bytes_out as f64) / (1024.0 * 1024.0);
        let uncomp_rate = safe_div(uncomp_mib, self.vcf_fmt_bgzf_s);
        let disk_rate = safe_div(disk_mib, self.io_write_s);
        let ratio = if self.uncomp_bytes_out > 0 {
            safe_ratio_u64(self.uncomp_bytes_out, self.disk_bytes_out)
        } else {
            0.0
        };
        let sparse_pct = safe_pct(self.sparse_visited, self.sparse_total);
        format!(
            "[PROFILE_DETAIL] cpu={:.2}s ({:.2}/{threads} cores, {:.1}% util) | peak_rss={:.1} MiB | pipe_wall={:.2}s emit={:.2}s pipe_write={:.2}s emit_cpu={:.2}s vcf_cpu={:.2}s emit_wait={:.2}s write_wait={:.2}s tasks={} clusters={} | vcf_bgzf={:.2}s ({:.1} MiB, {:.1} MiB/s) | io_wait={:.2}s io_write={:.2}s ({:.1} MiB, {:.1} MiB/s, ratio={:.2}x) | sparse_active={:.2}% ({}/{})",
            self.cpu_time_s,
            self.avg_cores,
            cpu_util_pct,
            self.peak_rss_mib,
            self.emit_write_wall_s,
            self.imp_emit_s,
            self.pipe_output_write_s,
            self.fused_emit_cpu_s,
            self.fused_vcf_cpu_s,
            self.emit_wait_s,
            self.write_wait_s,
            self.emit_batches,
            self.emit_clusters,
            self.vcf_fmt_bgzf_s,
            uncomp_mib,
            uncomp_rate,
            self.io_wait_s,
            self.io_write_s,
            disk_mib,
            disk_rate,
            ratio,
            sparse_pct,
            self.sparse_visited,
            self.sparse_total,
        )
    }

    /// Formats nested `phase_init` and `phase_pbwt_ibs` sub-stage telemetry when active.
    #[optimize(size)]
    pub fn to_phase_detail_line(&self) -> Option<String> {
        if self.phase_pbwt_ibs_s == 0.0 && self.ibs2_build_s == 0.0 && self.pbwt_init_s == 0.0 {
            return None;
        }
        let ibs_tot = self.phase_pbwt_ibs_s.max(1e-9);
        let pct_ibs = |x: f64| 100.0 * x / ibs_tot;
        let avg_segs = safe_ratio_u64(self.ibs2_segs_total, self.ibs2_samples_total);
        let lut_pct = safe_pct(self.pbwt_steps_lut, self.pbwt_steps);
        let large_al_pct = safe_pct(self.pbwt_steps_large_al, self.pbwt_steps);
        let avg_seqs = safe_ratio_u64(self.pbwt_seqs_sum, self.pbwt_steps);
        let probes_per_hap = safe_ratio_u64(self.pbwt_select_probes, self.pbwt_select_targets);
        let rej_pct = safe_pct(self.pbwt_ibs2_rejects, self.pbwt_ibs2_queries);
        let ref_skip_pct = safe_pct(self.pbwt_ibs2_ref_skips, self.pbwt_select_probes);
        let empty_skip_pct = safe_pct(self.pbwt_ibs2_empty_skips, self.pbwt_select_probes);
        Some(format!(
            "[PROFILE_PHASE] ibs2_build={:.2}s (avg_segs={:.1}/samp) pbwt_init={:.2}s | pbwt_ibs={:.2}s: haps={:.2}s ({:.1}%) code={:.2}s ({:.1}%) warmup={:.2}s ({:.1}%) update={:.2}s ({:.1}%) select={:.2}s ({:.1}%) | steps={} (lut={:.1}%, large_al={:.1}%, avg_seqs={:.1}) | probes={:.2}/hap (ibs2_q={}, rej={:.1}%, ref_skip={:.1}%, empty_skip={:.1}%)",
            self.ibs2_build_s,
            avg_segs,
            self.pbwt_init_s,
            self.phase_pbwt_ibs_s,
            self.pbwt_haps_s,
            pct_ibs(self.pbwt_haps_s),
            self.pbwt_code_s,
            pct_ibs(self.pbwt_code_s),
            self.pbwt_warmup_s,
            pct_ibs(self.pbwt_warmup_s),
            self.pbwt_update_s,
            pct_ibs(self.pbwt_update_s),
            self.pbwt_select_s,
            pct_ibs(self.pbwt_select_s),
            self.pbwt_steps,
            lut_pct,
            large_al_pct,
            avg_seqs,
            probes_per_hap,
            self.pbwt_ibs2_queries,
            rej_pct,
            ref_skip_pct,
            empty_skip_pct,
        ))
    }

    /// Formats nested GL DAG/HMM sub-phase wall, CPU utilization, and straggler telemetry when active.
    #[optimize(size)]
    pub fn to_gl_detail_line(&self) -> Option<String> {
        if self.gl_dag_s == 0.0 && self.gl_baum_s == 0.0 {
            return None;
        }
        let threads = self.threads_hint.max(1);
        let dag_cores = safe_div(self.gl_dag_cpu_s, self.gl_dag_s);
        let baum_cores = safe_div(self.gl_baum_cpu_s, self.gl_baum_s);
        Some(format!(
            "[PROFILE_GL] dag={:.2}s ({:.2}/{threads} cores) [flat={:.2}s chunks={:.2}s (max={:.2}s) stitch={:.2}s (lvls={} casc={}) arena={:.2}s rdag={:.2}s] | baum={:.2}s ({:.2}/{threads} cores) [single={:.2}s recomb={:.2}s post={:.2}s (sample_max={:.2}s)]",
            self.gl_dag_s,
            dag_cores,
            self.gl_dag_flat_s,
            self.gl_dag_chunks_s,
            self.gl_dag_chunk_max_s,
            self.gl_dag_stitch_s,
            self.gl_dag_stitch_lvls,
            self.gl_dag_stitch_cascades,
            self.gl_dag_arena_s,
            self.gl_dag_rdag_s,
            self.gl_baum_s,
            baum_cores,
            self.gl_baum_single_s,
            self.gl_baum_recomb_s,
            self.gl_baum_post_s,
            self.gl_baum_sample_max_s,
        ))
    }
}

/// RAII session guard that resets/enables the profiler and prints the `[PROFILE]` report on finish.
pub struct ProfileSession {
    active: bool,
    start: Option<Instant>,
    start_cpu_ns: u64,
    threads_hint: usize,
    reported: bool,
}

impl ProfileSession {
    pub fn start(enabled: bool) -> Self {
        Self::start_with_threads(enabled, 1)
    }

    pub fn start_with_threads(enabled: bool, threads: usize) -> Self {
        let threads = threads.max(1);
        THREADS_HINT.store(threads, Ordering::Relaxed);
        if enabled {
            reset();
            set_enabled(true);
            let (start_cpu_ns, _) = process_rusage();
            Self {
                active: true,
                start: Some(Instant::now()),
                start_cpu_ns,
                threads_hint: threads,
                reported: false,
            }
        } else {
            Self {
                active: false,
                start: None,
                start_cpu_ns: 0,
                threads_hint: threads,
                reported: true,
            }
        }
    }

    #[optimize(size)]
    pub fn finish(&mut self) {
        if self.active && !self.reported {
            let total_ns = self
                .start
                .map_or(0, |t0| t0.elapsed().as_nanos() as u64);
            let (end_cpu_ns, peak_rss_bytes) = process_rusage();
            let cpu_ns = end_cpu_ns.saturating_sub(self.start_cpu_ns);
            let snap = ProfileSnapshot::capture_with_rusage(
                total_ns,
                cpu_ns,
                peak_rss_bytes,
                self.threads_hint,
            );
            eprintln!("{}", snap.to_json_line());
            eprintln!("{}", snap.to_summary_line());
            eprintln!("{}", snap.to_detail_line());
            if let Some(phase_line) = snap.to_phase_detail_line() {
                eprintln!("{phase_line}");
            }
            if let Some(gl_line) = snap.to_gl_detail_line() {
                eprintln!("{gl_line}");
            }
            self.reported = true;
            set_enabled(false);
        }
    }
}

impl Drop for ProfileSession {
    fn drop(&mut self) {
        if self.active {
            set_enabled(false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static TEST_MUTEX: Mutex<()> = Mutex::new(());

    #[test]
    fn reset_and_snapshot_formats_telemetry_and_overlap_other_s() {
        let _guard = TEST_MUTEX.lock().unwrap();
        reset();
        set_enabled(true);

        {
            let _g = guard_pipelined_write_scope();
            let _w = guard_output_write();
            assert!(IN_PIPELINED_WRITE.with(Cell::get));
            let _ = _w;
        }
        assert!(!IN_PIPELINED_WRITE.with(Cell::get));

        IMP_EMIT_NS.store(80_000_000_000, Ordering::Relaxed);
        PIPE_OUTPUT_WRITE_NS.store(70_000_000_000, Ordering::Relaxed);
        OUTPUT_WRITE_NS.store(2_000_000_000, Ordering::Relaxed);
        EMIT_WRITE_WALL_NS.store(100_000_000_000, Ordering::Relaxed);
        add_emit_batch(12);
        add_emit_sparse_counts(250, 1000);
        add_uncompressed_bytes_out(10 * 1024 * 1024);
        add_disk_bytes_out(2 * 1024 * 1024);

        let snap = ProfileSnapshot::capture_with_rusage(
            110_000_000_000,
            440_000_000_000,
            512 * 1024 * 1024,
            8,
        );
        assert!((snap.output_write_s - 72.0).abs() < 1e-6);
        // Overlapped wall = 100s + non-pipelined write = 2s => 102s tracked, 8s other (not 0 from double count).
        assert!((snap.tracked_sum_s() - 102.0).abs() < 1e-6);

        let json = snap.to_json_line();
        assert!(json.contains("\"other_s\":8.000000"), "{json}");
        assert!(json.contains("\"emit_write_wall_s\":100.000000"), "{json}");
        assert!(json.contains("\"sparse_visited\":250"), "{json}");
        assert!(json.contains("\"peak_rss_mib\":512.00"), "{json}");

        let detail = snap.to_detail_line();
        assert!(detail.contains("[PROFILE_DETAIL]"), "{detail}");
        assert!(detail.contains("4.00/8 cores, 50.0% util"), "{detail}");
        assert!(detail.contains("ratio=5.00x"), "{detail}");
        assert!(detail.contains("sparse_active=25.00%"), "{detail}");

        reset();
        let zero = ProfileSnapshot::capture(0);
        assert_eq!(zero.emit_batches, 0);
        assert_eq!(zero.uncomp_bytes_out, 0);
        assert_eq!(zero.output_write_s, 0.0);
        assert!(zero.to_phase_detail_line().is_none());
        set_enabled(false);
    }

    #[test]
    fn phase_telemetry_records_and_formats_and_resets() {
        let _guard = TEST_MUTEX.lock().unwrap();
        reset();
        set_enabled(true);

        PHASE_INIT_NS.store(15_000_000_000, Ordering::Relaxed);
        IBS2_BUILD_NS.store(6_000_000_000, Ordering::Relaxed);
        PBWT_INIT_NS.store(7_000_000_000, Ordering::Relaxed);
        record_ibs2_stats(100, 1250);

        PHASE_PBWT_IBS_NS.store(40_000_000_000, Ordering::Relaxed);
        PBWT_HAPS_NS.store(4_000_000_000, Ordering::Relaxed);
        PBWT_CODE_NS.store(6_000_000_000, Ordering::Relaxed);
        record_coded_steps_stats(1000, 750, 200, 25_000);
        record_pbwt_ibs_timings(30_000_000_000, 3_000_000_000, 12_000_000_000, 15_000_000_000);
        record_pbwt_select_stats(1000, 2000, 1200, 300, 600, 200);

        let snap = ProfileSnapshot::capture_with_rusage(60_000_000_000, 0, 0, 4);
        // Nested phase counters must not double-count in tracked_sum_s (15 + 40 = 55s -> other_s = 5s).
        assert!((snap.tracked_sum_s() - 55.0).abs() < 1e-6);
        assert!((snap.pbwt_warmup_s - 3.0).abs() < 1e-6);
        assert!((snap.pbwt_update_s - 12.0).abs() < 1e-6);
        assert!((snap.pbwt_select_s - 15.0).abs() < 1e-6);

        let json = snap.to_json_line();
        assert!(json.contains("\"other_s\":5.000000"), "{json}");
        assert!(json.contains("\"ibs2_build_s\":6.000000"), "{json}");
        assert!(json.contains("\"ibs2_segs_total\":1250"), "{json}");
        assert!(json.contains("\"pbwt_update_s\":12.000000"), "{json}");
        assert!(json.contains("\"pbwt_ibs2_rejects\":300"), "{json}");

        let phase_line = snap.to_phase_detail_line().expect("expected [PROFILE_PHASE]");
        assert!(phase_line.contains("[PROFILE_PHASE]"), "{phase_line}");
        assert!(phase_line.contains("avg_segs=12.5/samp"), "{phase_line}");
        assert!(phase_line.contains("lut=75.0%, large_al=20.0%, avg_seqs=25.0"), "{phase_line}");
        assert!(
            phase_line.contains("probes=2.00/hap (ibs2_q=1200, rej=25.0%, ref_skip=30.0%, empty_skip=10.0%)"),
            "{phase_line}"
        );

        reset();
        let zero = ProfileSnapshot::capture(0);
        assert_eq!(zero.pbwt_steps, 0);
        assert_eq!(zero.ibs2_segs_total, 0);
        assert_eq!(zero.pbwt_ibs2_queries, 0);
        assert!(zero.to_phase_detail_line().is_none());
        assert!(zero.to_gl_detail_line().is_none());
        set_enabled(false);
    }

    #[test]
    fn gl_detail_line_formats_and_resets() {
        let _guard = TEST_MUTEX.lock().unwrap();
        reset();
        set_enabled(true);

        GL_DAG_NS.store(10_000_000_000, Ordering::Relaxed);
        GL_DAG_CPU_NS.store(80_000_000_000, Ordering::Relaxed);
        GL_DAG_FLAT_NS.store(1_000_000_000, Ordering::Relaxed);
        GL_DAG_CHUNKS_NS.store(6_000_000_000, Ordering::Relaxed);
        add_gl_dag_chunk_max_ns(2_500_000_000);
        GL_DAG_STITCH_NS.store(2_000_000_000, Ordering::Relaxed);
        add_gl_dag_stitch_stats(420, 3);
        GL_DAG_ARENA_NS.store(500_000_000, Ordering::Relaxed);
        GL_DAG_RDAG_NS.store(500_000_000, Ordering::Relaxed);

        GL_BAUM_NS.store(20_000_000_000, Ordering::Relaxed);
        GL_BAUM_CPU_NS.store(180_000_000_000, Ordering::Relaxed);
        GL_BAUM_SINGLE_NS.store(12_000_000_000, Ordering::Relaxed);
        GL_BAUM_RECOMB_NS.store(7_000_000_000, Ordering::Relaxed);
        GL_BAUM_POST_NS.store(1_000_000_000, Ordering::Relaxed);
        add_gl_baum_sample_max_ns(1_500_000_000);

        let snap = ProfileSnapshot::capture_with_rusage(30_000_000_000, 260_000_000_000, 0, 10);
        let gl_line = snap.to_gl_detail_line().expect("expected [PROFILE_GL]");
        assert!(gl_line.contains("[PROFILE_GL] dag=10.00s (8.00/10 cores)"), "{gl_line}");
        assert!(gl_line.contains("max=2.50s"), "{gl_line}");
        assert!(gl_line.contains("stitch=2.00s (lvls=420 casc=3)"), "{gl_line}");
        assert!(gl_line.contains("baum=20.00s (9.00/10 cores)"), "{gl_line}");
        assert!(gl_line.contains("sample_max=1.50s"), "{gl_line}");

        reset();
        let zero = ProfileSnapshot::capture(0);
        assert!(zero.to_gl_detail_line().is_none());
        set_enabled(false);
    }
}
