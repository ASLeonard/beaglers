//! Lightweight atomic wall-clock subsystem profiler enabled by `--profile`.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

static ENABLED: AtomicBool = AtomicBool::new(false);
static THREADS_HINT: AtomicUsize = AtomicUsize::new(1);

pub static WINDOW_READ_NS: AtomicU64 = AtomicU64::new(0);
pub static PHASE_INIT_NS: AtomicU64 = AtomicU64::new(0);
pub static PHASE_PBWT_IBS_NS: AtomicU64 = AtomicU64::new(0);
pub static PHASE_EM_NS: AtomicU64 = AtomicU64::new(0);
pub static PHASE_STATES_NS: AtomicU64 = AtomicU64::new(0);
pub static PHASE_BAUM_NS: AtomicU64 = AtomicU64::new(0);
pub static PHASE_STAGE2_NS: AtomicU64 = AtomicU64::new(0);
pub static IMP_SETUP_NS: AtomicU64 = AtomicU64::new(0);
pub static IMP_BAUM_NS: AtomicU64 = AtomicU64::new(0);
pub static IMP_EMIT_NS: AtomicU64 = AtomicU64::new(0);
pub static OUTPUT_WRITE_NS: AtomicU64 = AtomicU64::new(0);
pub static GL_DAG_NS: AtomicU64 = AtomicU64::new(0);
pub static GL_BAUM_NS: AtomicU64 = AtomicU64::new(0);

pub static EMIT_WRITE_WALL_NS: AtomicU64 = AtomicU64::new(0);
pub static PIPE_OUTPUT_WRITE_NS: AtomicU64 = AtomicU64::new(0);
pub static EMIT_QUEUE_WAIT_NS: AtomicU64 = AtomicU64::new(0);
pub static WRITER_IDLE_WAIT_NS: AtomicU64 = AtomicU64::new(0);
pub static VCF_FMT_BGZF_NS: AtomicU64 = AtomicU64::new(0);
pub static IO_WAIT_NS: AtomicU64 = AtomicU64::new(0);
pub static IO_THREAD_WRITE_NS: AtomicU64 = AtomicU64::new(0);
pub static UNCOMPRESSED_BYTES_OUT: AtomicU64 = AtomicU64::new(0);
pub static DISK_BYTES_OUT: AtomicU64 = AtomicU64::new(0);
pub static EMIT_BATCHES: AtomicU64 = AtomicU64::new(0);
pub static EMIT_CLUSTERS: AtomicU64 = AtomicU64::new(0);
pub static EMIT_SPARSE_VISITED: AtomicU64 = AtomicU64::new(0);
pub static EMIT_SPARSE_TOTAL: AtomicU64 = AtomicU64::new(0);
pub static FUSED_EMIT_CPU_NS: AtomicU64 = AtomicU64::new(0);
pub static FUSED_VCF_CPU_NS: AtomicU64 = AtomicU64::new(0);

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

/// Resets all subsystem accumulators to zero.
pub fn reset() {
    WINDOW_READ_NS.store(0, Ordering::Relaxed);
    PHASE_INIT_NS.store(0, Ordering::Relaxed);
    PHASE_PBWT_IBS_NS.store(0, Ordering::Relaxed);
    PHASE_EM_NS.store(0, Ordering::Relaxed);
    PHASE_STATES_NS.store(0, Ordering::Relaxed);
    PHASE_BAUM_NS.store(0, Ordering::Relaxed);
    PHASE_STAGE2_NS.store(0, Ordering::Relaxed);
    IMP_SETUP_NS.store(0, Ordering::Relaxed);
    IMP_BAUM_NS.store(0, Ordering::Relaxed);
    IMP_EMIT_NS.store(0, Ordering::Relaxed);
    OUTPUT_WRITE_NS.store(0, Ordering::Relaxed);
    GL_DAG_NS.store(0, Ordering::Relaxed);
    GL_BAUM_NS.store(0, Ordering::Relaxed);

    EMIT_WRITE_WALL_NS.store(0, Ordering::Relaxed);
    PIPE_OUTPUT_WRITE_NS.store(0, Ordering::Relaxed);
    EMIT_QUEUE_WAIT_NS.store(0, Ordering::Relaxed);
    WRITER_IDLE_WAIT_NS.store(0, Ordering::Relaxed);
    VCF_FMT_BGZF_NS.store(0, Ordering::Relaxed);
    IO_WAIT_NS.store(0, Ordering::Relaxed);
    IO_THREAD_WRITE_NS.store(0, Ordering::Relaxed);
    UNCOMPRESSED_BYTES_OUT.store(0, Ordering::Relaxed);
    DISK_BYTES_OUT.store(0, Ordering::Relaxed);
    EMIT_BATCHES.store(0, Ordering::Relaxed);
    EMIT_CLUSTERS.store(0, Ordering::Relaxed);
    EMIT_SPARSE_VISITED.store(0, Ordering::Relaxed);
    EMIT_SPARSE_TOTAL.store(0, Ordering::Relaxed);
    FUSED_EMIT_CPU_NS.store(0, Ordering::Relaxed);
    FUSED_VCF_CPU_NS.store(0, Ordering::Relaxed);
}

/// Enables or disables profiling globally for the current run.
pub fn set_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::Release);
}

#[inline(always)]
pub fn add_phase_states_ns(ns: u64) {
    PHASE_STATES_NS.fetch_add(ns, Ordering::Relaxed);
}

#[inline(always)]
pub fn add_phase_baum_ns(ns: u64) {
    PHASE_BAUM_NS.fetch_add(ns, Ordering::Relaxed);
}

#[inline(always)]
pub fn add_pipe_output_write_ns(ns: u64) {
    if is_enabled() {
        PIPE_OUTPUT_WRITE_NS.fetch_add(ns, Ordering::Relaxed);
    }
}

#[inline(always)]
pub fn add_io_thread_write_ns(ns: u64) {
    if is_enabled() {
        IO_THREAD_WRITE_NS.fetch_add(ns, Ordering::Relaxed);
    }
}

#[inline(always)]
pub fn add_uncompressed_bytes_out(bytes: u64) {
    if is_enabled() && bytes > 0 {
        UNCOMPRESSED_BYTES_OUT.fetch_add(bytes, Ordering::Relaxed);
    }
}

#[inline(always)]
pub fn add_disk_bytes_out(bytes: u64) {
    if is_enabled() && bytes > 0 {
        DISK_BYTES_OUT.fetch_add(bytes, Ordering::Relaxed);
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
pub fn add_emit_queue_wait_ns(ns: u64) {
    if is_enabled() && ns > 0 {
        EMIT_QUEUE_WAIT_NS.fetch_add(ns, Ordering::Relaxed);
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

/// Non-reentrant RAII scope timer adding elapsed nanoseconds to `slot` when profiling is enabled.
pub struct ProfileGuard {
    slot: &'static AtomicU64,
    start: Option<Instant>,
}

impl ProfileGuard {
    #[inline(always)]
    pub fn new(slot: &'static AtomicU64) -> Self {
        let start = if is_enabled() {
            Some(Instant::now())
        } else {
            None
        };
        Self { slot, start }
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
            };
        }
        let prev = depth_key.with(|d| {
            let v = d.get();
            d.set(v + 1);
            v
        });
        let start = if prev == 0 {
            Some(Instant::now())
        } else {
            None
        };
        Self {
            slot,
            depth_key,
            start,
        }
    }
}

impl Drop for ReentrantProfileGuard {
    #[inline(always)]
    fn drop(&mut self) {
        if !is_enabled() && self.start.is_none() {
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

#[inline(always)]
pub fn guard_phase_init() -> ProfileGuard {
    ProfileGuard::new(&PHASE_INIT_NS)
}

#[inline(always)]
pub fn guard_phase_pbwt_ibs() -> ProfileGuard {
    ProfileGuard::new(&PHASE_PBWT_IBS_NS)
}

#[inline(always)]
pub fn guard_phase_em() -> ProfileGuard {
    ProfileGuard::new(&PHASE_EM_NS)
}

#[inline(always)]
pub fn guard_phase_stage2() -> ProfileGuard {
    ProfileGuard::new(&PHASE_STAGE2_NS)
}

#[inline(always)]
pub fn guard_imp_setup() -> ProfileGuard {
    ProfileGuard::new(&IMP_SETUP_NS)
}

#[inline(always)]
pub fn guard_imp_baum() -> ProfileGuard {
    ProfileGuard::new(&IMP_BAUM_NS)
}

#[inline(always)]
pub fn guard_imp_emit() -> ProfileGuard {
    ProfileGuard::new(&IMP_EMIT_NS)
}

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

#[inline(always)]
pub fn guard_emit_write_wall() -> ProfileGuard {
    ProfileGuard::new(&EMIT_WRITE_WALL_NS)
}

#[inline(always)]
pub fn guard_emit_queue_wait() -> ProfileGuard {
    ProfileGuard::new(&EMIT_QUEUE_WAIT_NS)
}

#[inline(always)]
pub fn guard_writer_idle_wait() -> ProfileGuard {
    ProfileGuard::new(&WRITER_IDLE_WAIT_NS)
}

#[inline(always)]
pub fn guard_vcf_fmt_bgzf() -> ProfileGuard {
    ProfileGuard::new(&VCF_FMT_BGZF_NS)
}

#[inline(always)]
pub fn guard_io_wait() -> ProfileGuard {
    ProfileGuard::new(&IO_WAIT_NS)
}

#[inline(always)]
pub fn guard_gl_dag() -> ProfileGuard {
    ProfileGuard::new(&GL_DAG_NS)
}

#[inline(always)]
pub fn guard_gl_baum() -> ProfileGuard {
    ProfileGuard::new(&GL_BAUM_NS)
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

/// Snapshot of accumulated subsystem wall-clock seconds and I/O/CPU telemetry.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProfileSnapshot {
    pub window_read_s: f64,
    pub phase_init_s: f64,
    pub phase_pbwt_ibs_s: f64,
    pub phase_em_s: f64,
    pub phase_states_s: f64,
    pub phase_baum_s: f64,
    pub phase_stage2_s: f64,
    pub imp_setup_s: f64,
    pub imp_baum_s: f64,
    pub imp_emit_s: f64,
    pub output_write_s: f64,
    pub nonpipe_output_write_s: f64,
    pub pipe_output_write_s: f64,
    pub gl_dag_s: f64,
    pub gl_baum_s: f64,
    pub total_s: f64,

    pub emit_write_wall_s: f64,
    pub emit_wait_s: f64,
    pub write_wait_s: f64,
    pub vcf_fmt_bgzf_s: f64,
    pub io_wait_s: f64,
    pub io_write_s: f64,
    pub uncomp_bytes_out: u64,
    pub disk_bytes_out: u64,
    pub emit_batches: u64,
    pub emit_clusters: u64,
    pub sparse_visited: u64,
    pub sparse_total: u64,
    pub fused_emit_cpu_s: f64,
    pub fused_vcf_cpu_s: f64,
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
        let nonpipe_write_s = to_s(OUTPUT_WRITE_NS.load(Ordering::Relaxed));
        let pipe_write_s = to_s(PIPE_OUTPUT_WRITE_NS.load(Ordering::Relaxed));
        let total_s = to_s(total_ns);
        let cpu_time_s = to_s(cpu_ns);
        let avg_cores = if total_s > 0.0 {
            cpu_time_s / total_s
        } else {
            0.0
        };
        Self {
            window_read_s: to_s(WINDOW_READ_NS.load(Ordering::Relaxed)),
            phase_init_s: to_s(PHASE_INIT_NS.load(Ordering::Relaxed)),
            phase_pbwt_ibs_s: to_s(PHASE_PBWT_IBS_NS.load(Ordering::Relaxed)),
            phase_em_s: to_s(PHASE_EM_NS.load(Ordering::Relaxed)),
            phase_states_s: to_s(PHASE_STATES_NS.load(Ordering::Relaxed)),
            phase_baum_s: to_s(PHASE_BAUM_NS.load(Ordering::Relaxed)),
            phase_stage2_s: to_s(PHASE_STAGE2_NS.load(Ordering::Relaxed)),
            imp_setup_s: to_s(IMP_SETUP_NS.load(Ordering::Relaxed)),
            imp_baum_s: to_s(IMP_BAUM_NS.load(Ordering::Relaxed)),
            imp_emit_s: to_s(IMP_EMIT_NS.load(Ordering::Relaxed)),
            output_write_s: nonpipe_write_s + pipe_write_s,
            nonpipe_output_write_s: nonpipe_write_s,
            pipe_output_write_s: pipe_write_s,
            gl_dag_s: to_s(GL_DAG_NS.load(Ordering::Relaxed)),
            gl_baum_s: to_s(GL_BAUM_NS.load(Ordering::Relaxed)),
            total_s,

            emit_write_wall_s: to_s(EMIT_WRITE_WALL_NS.load(Ordering::Relaxed)),
            emit_wait_s: to_s(EMIT_QUEUE_WAIT_NS.load(Ordering::Relaxed)),
            write_wait_s: to_s(WRITER_IDLE_WAIT_NS.load(Ordering::Relaxed)),
            vcf_fmt_bgzf_s: to_s(VCF_FMT_BGZF_NS.load(Ordering::Relaxed)),
            io_wait_s: to_s(IO_WAIT_NS.load(Ordering::Relaxed)),
            io_write_s: to_s(IO_THREAD_WRITE_NS.load(Ordering::Relaxed)),
            uncomp_bytes_out: UNCOMPRESSED_BYTES_OUT.load(Ordering::Relaxed),
            disk_bytes_out: DISK_BYTES_OUT.load(Ordering::Relaxed),
            emit_batches: EMIT_BATCHES.load(Ordering::Relaxed),
            emit_clusters: EMIT_CLUSTERS.load(Ordering::Relaxed),
            sparse_visited: EMIT_SPARSE_VISITED.load(Ordering::Relaxed),
            sparse_total: EMIT_SPARSE_TOTAL.load(Ordering::Relaxed),
            fused_emit_cpu_s: to_s(FUSED_EMIT_CPU_NS.load(Ordering::Relaxed)),
            fused_vcf_cpu_s: to_s(FUSED_VCF_CPU_NS.load(Ordering::Relaxed)),
            cpu_time_s,
            avg_cores,
            threads_hint: threads_hint.max(1),
            peak_rss_mib: (peak_rss_bytes as f64) / (1024.0 * 1024.0),
        }
    }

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
    pub fn to_json_line(&self) -> String {
        let other_s = (self.total_s - self.tracked_sum_s()).max(0.0);
        format!(
            "[PROFILE] {{\"window_read_s\":{:.6},\"phase_init_s\":{:.6},\"phase_pbwt_ibs_s\":{:.6},\"phase_em_s\":{:.6},\"phase_states_s\":{:.6},\"phase_baum_s\":{:.6},\"phase_stage2_s\":{:.6},\"imp_setup_s\":{:.6},\"imp_baum_s\":{:.6},\"imp_emit_s\":{:.6},\"output_write_s\":{:.6},\"gl_dag_s\":{:.6},\"gl_baum_s\":{:.6},\"other_s\":{:.6},\"total_s\":{:.6},\"emit_write_wall_s\":{:.6},\"emit_wait_s\":{:.6},\"write_wait_s\":{:.6},\"vcf_fmt_bgzf_s\":{:.6},\"io_wait_s\":{:.6},\"io_write_s\":{:.6},\"uncomp_bytes_out\":{},\"disk_bytes_out\":{},\"emit_batches\":{},\"emit_clusters\":{},\"sparse_visited\":{},\"sparse_total\":{},\"fused_emit_cpu_s\":{:.6},\"fused_vcf_cpu_s\":{:.6},\"cpu_time_s\":{:.6},\"avg_cores\":{:.3},\"peak_rss_mib\":{:.2}}}",
            self.window_read_s,
            self.phase_init_s,
            self.phase_pbwt_ibs_s,
            self.phase_em_s,
            self.phase_states_s,
            self.phase_baum_s,
            self.phase_stage2_s,
            self.imp_setup_s,
            self.imp_baum_s,
            self.imp_emit_s,
            self.output_write_s,
            self.gl_dag_s,
            self.gl_baum_s,
            other_s,
            self.total_s,
            self.emit_write_wall_s,
            self.emit_wait_s,
            self.write_wait_s,
            self.vcf_fmt_bgzf_s,
            self.io_wait_s,
            self.io_write_s,
            self.uncomp_bytes_out,
            self.disk_bytes_out,
            self.emit_batches,
            self.emit_clusters,
            self.sparse_visited,
            self.sparse_total,
            self.fused_emit_cpu_s,
            self.fused_vcf_cpu_s,
            self.cpu_time_s,
            self.avg_cores,
            self.peak_rss_mib,
        )
    }

    /// Formats a human-readable summary line for `stderr`.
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
    pub fn to_detail_line(&self) -> String {
        let threads = self.threads_hint.max(1);
        let cpu_util_pct = if threads > 0 {
            100.0 * self.avg_cores / (threads as f64)
        } else {
            0.0
        };
        let uncomp_mib = (self.uncomp_bytes_out as f64) / (1024.0 * 1024.0);
        let disk_mib = (self.disk_bytes_out as f64) / (1024.0 * 1024.0);
        let uncomp_rate = if self.vcf_fmt_bgzf_s > 0.0 {
            uncomp_mib / self.vcf_fmt_bgzf_s
        } else {
            0.0
        };
        let disk_rate = if self.io_write_s > 0.0 {
            disk_mib / self.io_write_s
        } else {
            0.0
        };
        let ratio = if self.disk_bytes_out > 0 && self.uncomp_bytes_out > 0 {
            (self.uncomp_bytes_out as f64) / (self.disk_bytes_out as f64)
        } else {
            0.0
        };
        let sparse_pct = if self.sparse_total > 0 {
            100.0 * (self.sparse_visited as f64) / (self.sparse_total as f64)
        } else {
            0.0
        };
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

    pub fn start_with_threads(enabled: bool, nthreads: usize) -> Self {
        let threads = nthreads.max(1);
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
        set_enabled(false);
    }
}
