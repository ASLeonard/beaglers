//! Lightweight atomic wall-clock subsystem profiler enabled by `--profile` / `profile=true`.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

static ENABLED: AtomicBool = AtomicBool::new(false);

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

thread_local! {
    static WINDOW_READ_DEPTH: Cell<u32> = const { Cell::new(0) };
    static OUTPUT_WRITE_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// Returns `true` when `--profile` / `profile=true` is active.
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
    ReentrantProfileGuard::new(&OUTPUT_WRITE_NS, &OUTPUT_WRITE_DEPTH)
}

#[inline(always)]
pub fn guard_gl_dag() -> ProfileGuard {
    ProfileGuard::new(&GL_DAG_NS)
}

#[inline(always)]
pub fn guard_gl_baum() -> ProfileGuard {
    ProfileGuard::new(&GL_BAUM_NS)
}

/// Snapshot of accumulated subsystem wall-clock seconds.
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
    pub gl_dag_s: f64,
    pub gl_baum_s: f64,
    pub total_s: f64,
}

impl ProfileSnapshot {
    pub fn capture(total_ns: u64) -> Self {
        let to_s = |ns: u64| (ns as f64) * 1e-9;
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
            output_write_s: to_s(OUTPUT_WRITE_NS.load(Ordering::Relaxed)),
            gl_dag_s: to_s(GL_DAG_NS.load(Ordering::Relaxed)),
            gl_baum_s: to_s(GL_BAUM_NS.load(Ordering::Relaxed)),
            total_s: to_s(total_ns),
        }
    }

    pub fn tracked_sum_s(&self) -> f64 {
        self.window_read_s
            + self.phase_init_s
            + self.phase_pbwt_ibs_s
            + self.phase_em_s
            + self.phase_states_s
            + self.phase_baum_s
            + self.phase_stage2_s
            + self.imp_setup_s
            + self.imp_baum_s
            + self.imp_emit_s
            + self.output_write_s
            + self.gl_dag_s
            + self.gl_baum_s
    }

    /// Formats the `[PROFILE] {...}` JSON line.
    pub fn to_json_line(&self) -> String {
        let other_s = (self.total_s - self.tracked_sum_s()).max(0.0);
        format!(
            "[PROFILE] {{\"window_read_s\":{:.6},\"phase_init_s\":{:.6},\"phase_pbwt_ibs_s\":{:.6},\"phase_em_s\":{:.6},\"phase_states_s\":{:.6},\"phase_baum_s\":{:.6},\"phase_stage2_s\":{:.6},\"imp_setup_s\":{:.6},\"imp_baum_s\":{:.6},\"imp_emit_s\":{:.6},\"output_write_s\":{:.6},\"gl_dag_s\":{:.6},\"gl_baum_s\":{:.6},\"other_s\":{:.6},\"total_s\":{:.6}}}",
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
            self.total_s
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
}

/// RAII session guard that resets/enables the profiler and prints the `[PROFILE]` report on finish.
pub struct ProfileSession {
    active: bool,
    start: Option<Instant>,
    reported: bool,
}

impl ProfileSession {
    pub fn start(enabled: bool) -> Self {
        if enabled {
            reset();
            set_enabled(true);
            Self {
                active: true,
                start: Some(Instant::now()),
                reported: false,
            }
        } else {
            Self {
                active: false,
                start: None,
                reported: true,
            }
        }
    }

    pub fn finish(&mut self) {
        if self.active && !self.reported {
            let total_ns = self
                .start
                .map_or(0, |t0| t0.elapsed().as_nanos() as u64);
            let snap = ProfileSnapshot::capture(total_ns);
            eprintln!("{}", snap.to_json_line());
            eprintln!("{}", snap.to_summary_line());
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
