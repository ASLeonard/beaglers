//! Bounded-channel (`crossbeam_channel::bounded(0)`) sliding windows matching
//! `beagle5/vcf/{TargSlidingWindow,RefTargSlidingWindow}.java` and `beagle4/vcf/VcfWindow.java`.

use crate::io::bref3::find_overlap_start_pos;
use crate::io::plink_bed::{ReconcileStats, reconcile_biallelic_alleles};
use crate::io::{
    GlMarkerRecord, GlRecordIter, RefMarkerRecord, RefRecordIter, TargetRecord, TargetRecordIter,
    build_gl_matrix, build_ref_panel, build_target_gt,
};
use anyhow::{Result, bail};
use crate::core::{
    GeneticMap, MarkerIndices, Pedigree, SampleTable, Window, profiler,
};
use crossbeam_channel::{Receiver, bounded};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

pub(crate) fn validate_cm_window_params(
    window_cm: f32,
    overlap_cm: f32,
    window_markers: usize,
) -> Result<()> {
    if window_cm <= 0.0 || !window_cm.is_finite() {
        bail!("invalid window_cm: {window_cm}");
    }
    if overlap_cm < 0.0 || !overlap_cm.is_finite() {
        bail!("invalid overlap_cm: {overlap_cm}");
    }
    if window_markers == 0 {
        bail!("window_markers must be > 0");
    }
    Ok(())
}

pub(crate) struct WindowChannel<R = ()> {
    rx: Option<Receiver<Result<Window>>>,
    handle: Option<JoinHandle<R>>,
    finished: bool,
}

impl<R> WindowChannel<R> {
    pub(crate) fn new(rx: Receiver<Result<Window>>, handle: JoinHandle<R>) -> Self {
        Self {
            rx: Some(rx),
            handle: Some(handle),
            finished: false,
        }
    }

    pub(crate) fn is_finished(&self) -> bool {
        self.finished
    }

    pub(crate) fn recv_next(&mut self) -> Result<Option<Window>> {
        let _prof = profiler::guard_window_read();
        if self.finished {
            return Ok(None);
        }
        let Some(rx) = self.rx.as_ref() else {
            self.finished = true;
            return Ok(None);
        };
        match rx.recv() {
            Ok(Ok(w)) => {
                if w.last_window {
                    self.finished = true;
                }
                Ok(Some(w))
            }
            Ok(Err(e)) => {
                self.finished = true;
                Err(e)
            }
            Err(_) => {
                self.finished = true;
                Ok(None)
            }
        }
    }

    pub(crate) fn join_result(&mut self) -> Option<R> {
        self.handle.take().and_then(|h| h.join().ok())
    }
}

impl<R> Drop for WindowChannel<R> {
    fn drop(&mut self) {
        self.rx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Sliding window over target hard-called genotypes (`TargSlidingWindow.java`).
pub struct TargSlidingWindow {
    samples: Arc<SampleTable>,
    pedigree: Pedigree,
    gen_map: Arc<GeneticMap>,
    channel: WindowChannel,
    cum_targ_markers: usize,
}

impl TargSlidingWindow {
    /// Spawns a background reader thread pushing `Window`s into a bounded(0) channel.
    pub fn new<T: TargetRecordIter + 'static>(
        mut targ_it: T,
        gen_map: Arc<GeneticMap>,
        ped: Option<Pedigree>,
        window_cm: f32,
        window_markers: usize,
        overlap_cm: f32,
    ) -> Result<Self> {
        validate_cm_window_params(window_cm, overlap_cm, window_markers)?;
        let samples = Arc::clone(targ_it.samples());
        let pedigree = ped
            .or_else(|| targ_it.pedigree().cloned())
            .unwrap_or_else(|| Pedigree::unrelated(samples.len()));
        let (tx, rx) = bounded::<Result<Window>>(0);
        let gm = Arc::clone(&gen_map);
        let s_clone = Arc::clone(&samples);

        let handle = thread::Builder::new()
            .name("targ-sliding-window".into())
            .spawn(move || {
                let res = run_targ_loop(
                    &mut targ_it,
                    &s_clone,
                    &gm,
                    window_cm,
                    window_markers,
                    overlap_cm,
                    &tx,
                );
                if let Err(e) = res {
                    let _ = tx.send(Err(e));
                }
            })?;

        Ok(Self {
            samples,
            pedigree,
            gen_map,
            channel: WindowChannel::new(rx, handle),
            cum_targ_markers: 0,
        })
    }

    pub fn targ_samples(&self) -> &SampleTable {
        &self.samples
    }

    pub fn targ_samples_arc(&self) -> &Arc<SampleTable> {
        &self.samples
    }

    pub fn ped(&self) -> &Pedigree {
        &self.pedigree
    }

    pub fn gen_map(&self) -> &GeneticMap {
        &self.gen_map
    }

    pub fn cum_targ_markers(&self) -> usize {
        self.cum_targ_markers
    }

    pub fn cum_markers(&self) -> usize {
        self.cum_targ_markers
    }

    pub fn next_window(&mut self) -> Result<Option<Window>> {
        if let Some(w) = self.channel.recv_next()? {
            self.cum_targ_markers += w.indices.n_targ_markers() - w.indices.targ_overlap_end;
            Ok(Some(w))
        } else {
            Ok(None)
        }
    }
}

#[inline]
fn compute_cm_overlap_start<T>(
    recs: &[T],
    pos_fn: impl Fn(&T) -> u32,
    gen_map: &GeneticMap,
    (chrom_idx, ref_cm_pos, overlap_cm): (u16, u32, f32),
    overlap_markers: usize,
    overlap_end: usize,
) -> Result<usize> {
    let end_gen_pos = gen_map.gen_pos(chrom_idx, ref_cm_pos)?;
    let start_gen_pos = end_gen_pos - overlap_cm as f64;
    let key = gen_map.base_pos(chrom_idx, start_gen_pos)? as i64;
    let mut ov = find_overlap_start_pos(recs, pos_fn, key, overlap_markers);
    if ov <= overlap_end && recs.len() > overlap_end {
        ov = (overlap_end + 1).min(recs.len());
    }
    Ok(ov)
}

pub(crate) trait HasMarkerMeta {
    fn marker(&self) -> &crate::io::MarkerMeta;
}

impl HasMarkerMeta for TargetRecord {
    #[inline]
    fn marker(&self) -> &crate::io::MarkerMeta {
        &self.marker
    }
}

impl HasMarkerMeta for GlMarkerRecord {
    #[inline]
    fn marker(&self) -> &crate::io::MarkerMeta {
        &self.marker
    }
}

/// Synchronized reference + target/GL sliding-window driver shared by `RefTargSlidingWindow` and
/// `RefGlSlidingWindow`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_ref_synced_loop<R, TRec, Ctx>(
    ref_it: &mut R,
    mut next_targ_rec: impl FnMut() -> Result<Option<TRec>>,
    gen_map: &Arc<GeneticMap>,
    window_cm: f32,
    window_markers: usize,
    overlap_cm: f32,
    impute: bool,
    missing_msg: &str,
    tx: &crossbeam_channel::Sender<Result<Window>>,
    ctx: &mut Ctx,
    mut try_match: impl FnMut(&mut Ctx, &RefMarkerRecord, &TRec) -> Option<TRec>,
    mut on_missing_ref: impl FnMut(&mut Ctx, usize),
    mut on_unmatched_targs: impl FnMut(&mut Ctx, &[TRec], &[bool]),
    mut build_window: impl FnMut(
        usize,
        bool,
        MarkerIndices,
        &[TRec],
        &[RefMarkerRecord],
    ) -> Result<Window>,
) -> Result<()>
where
    R: RefRecordIter,
    TRec: HasMarkerMeta,
{
    let overlap_markers = (window_markers >> 2).max(1);
    let mut next_targ = next_targ_rec()?;
    let mut next_ref = ref_it.next_record()?;
    if next_targ.is_none() || next_ref.is_none() {
        bail!("{missing_msg}");
    }

    let mut targ_overlap: Vec<TRec> = Vec::new();
    let mut ref_overlap: Vec<RefMarkerRecord> = Vec::new();
    let mut in_targ_overlap: Vec<bool> = Vec::new();

    let mut targ_recs: Vec<TRec> = Vec::with_capacity(1024);
    let mut ref_recs: Vec<RefMarkerRecord> = Vec::with_capacity(4096);
    let mut in_targ: Vec<bool> = Vec::with_capacity(4096);

    let mut pos_ref_buf: Vec<RefMarkerRecord> = Vec::new();
    let mut pos_targ_buf: Vec<TRec> = Vec::new();
    let mut window_index = 0usize;

    while let Some(ref nt) = next_targ {
        let chrom_idx = nt.marker().chrom_idx;
        while let Some(ref nr) = next_ref
            && nr.marker.chrom_idx != chrom_idx
        {
            next_ref = ref_it.next_record()?;
        }
        let Some(ref nr) = next_ref else {
            break;
        };

        let next_cm = gen_map.gen_pos(chrom_idx, nr.marker.pos)?;
        let end_cm = if ref_overlap.is_empty() {
            next_cm + window_cm as f64
        } else {
            next_cm + (window_cm - overlap_cm) as f64
        };
        let end_pos = gen_map.base_pos(chrom_idx, end_cm)? as i64;

        let ref_overlap_end = ref_overlap.len();
        targ_recs.clear();
        ref_recs.clear();
        in_targ.clear();
        targ_recs.append(&mut targ_overlap);
        ref_recs.append(&mut ref_overlap);
        in_targ.append(&mut in_targ_overlap);

        while let Some(ref cur_t) = next_targ
            && cur_t.marker().chrom_idx == chrom_idx
            && (cur_t.marker().pos as i64) < end_pos
            && ref_recs.len() < window_markers
        {
            let targ_pos = cur_t.marker().pos;

            pos_targ_buf.clear();
            while let Some(ref ct) = next_targ
                && ct.marker().chrom_idx == chrom_idx
                && ct.marker().pos == targ_pos
            {
                pos_targ_buf.push(next_targ.take().unwrap());
                next_targ = next_targ_rec()?;
            }

            while let Some(ref cr) = next_ref
                && cr.marker.chrom_idx == chrom_idx
                && cr.marker.pos < targ_pos
            {
                let r = next_ref.take().unwrap();
                next_ref = ref_it.next_record()?;
                if impute {
                    ref_recs.push(r);
                    in_targ.push(false);
                }
            }

            pos_ref_buf.clear();
            while let Some(ref cr) = next_ref
                && cr.marker.chrom_idx == chrom_idx
                && cr.marker.pos == targ_pos
            {
                pos_ref_buf.push(next_ref.take().unwrap());
                next_ref = ref_it.next_record()?;
            }

            if pos_ref_buf.is_empty() {
                on_missing_ref(ctx, pos_targ_buf.len());
                continue;
            }

            let mut targ_used = vec![false; pos_targ_buf.len()];
            for r_rec in pos_ref_buf.drain(..) {
                let mut matched = false;
                for (ti, t_rec) in pos_targ_buf.iter().enumerate() {
                    if !targ_used[ti]
                        && let Some(adj_t) = try_match(ctx, &r_rec, t_rec)
                    {
                        targ_used[ti] = true;
                        targ_recs.push(adj_t);
                        matched = true;
                        break;
                    }
                }
                if matched {
                    ref_recs.push(r_rec);
                    in_targ.push(true);
                } else if impute {
                    ref_recs.push(r_rec);
                    in_targ.push(false);
                }
            }
            on_unmatched_targs(ctx, &pos_targ_buf, &targ_used);
        }

        if impute {
            while let Some(ref cr) = next_ref
                && cr.marker.chrom_idx == chrom_idx
                && (cr.marker.pos as i64) < end_pos
                && ref_recs.len() < window_markers
            {
                let r = next_ref.take().unwrap();
                next_ref = ref_it.next_record()?;
                ref_recs.push(r);
                in_targ.push(false);
            }
        }

        if targ_recs.is_empty() || ref_recs.is_empty() {
            bail!(
                "empty synchronized window at chrom_idx={chrom_idx}, end_pos={end_pos}: ref_recs={}, targ_recs={}",
                ref_recs.len(),
                targ_recs.len()
            );
        }

        window_index += 1;
        let last_window = next_targ.is_none() || next_ref.is_none();
        let chrom_end = last_window
            || next_ref
                .as_ref()
                .is_none_or(|nr| nr.marker.chrom_idx != chrom_idx);
        let ref_overlap_start = if chrom_end {
            ref_recs.len()
        } else {
            let end_ref_pos = (end_pos - 1).max(0) as u32;
            let last_pos = ref_recs.last().unwrap().marker.pos;
            compute_cm_overlap_start(
                &ref_recs,
                |r| r.marker.pos,
                gen_map,
                (chrom_idx, end_ref_pos.min(last_pos), overlap_cm),
                overlap_markers,
                ref_overlap_end,
            )?
        };

        let indices = MarkerIndices::new(&in_targ, ref_overlap_end, ref_overlap_start)?;
        let window = build_window(window_index, last_window, indices, &targ_recs, &ref_recs)?;
        let targ_ov_start = window.indices.targ_overlap_start;
        let ref_ov_start = window.indices.overlap_start;
        if tx.send(Ok(window)).is_err() {
            return Ok(());
        }
        targ_overlap.extend(targ_recs.drain(targ_ov_start..));
        targ_recs.clear();
        ref_overlap.extend(ref_recs.drain(ref_ov_start..));
        ref_recs.clear();
        in_targ_overlap.extend(in_targ.drain(ref_ov_start..));
        in_targ.clear();
    }

    Ok(())
}

fn run_targ_loop<T: TargetRecordIter>(
    targ_it: &mut T,
    samples: &Arc<SampleTable>,
    gen_map: &Arc<GeneticMap>,
    window_cm: f32,
    window_markers: usize,
    overlap_cm: f32,
    tx: &crossbeam_channel::Sender<Result<Window>>,
) -> Result<()> {
    let overlap_markers = (window_markers >> 2).max(1);
    let mut next_rec = targ_it.next_record()?;
    if next_rec.is_none() {
        bail!("no target genotype records found");
    }

    let mut overlap: Vec<TargetRecord> = Vec::new();
    let mut recs: Vec<TargetRecord> = Vec::with_capacity(1024);
    let mut window_index = 0usize;

    while let Some(ref cur) = next_rec {
        let chrom_idx = cur.marker.chrom_idx;
        let next_cm = gen_map.gen_pos(chrom_idx, cur.marker.pos)?;
        let end_cm = if overlap.is_empty() {
            next_cm + window_cm as f64
        } else {
            next_cm + (window_cm - overlap_cm) as f64
        };
        let end_pos = gen_map.base_pos(chrom_idx, end_cm)? as i64;

        let overlap_end = overlap.len();
        recs.clear();
        recs.append(&mut overlap);

        while let Some(ref c) = next_rec
            && c.marker.chrom_idx == chrom_idx
            && (c.marker.pos as i64) < end_pos
            && recs.len() < window_markers
        {
            recs.push(next_rec.take().unwrap());
            next_rec = targ_it.next_record()?;
        }

        window_index += 1;
        let last_window = next_rec.is_none();
        let chrom_end = next_rec
            .as_ref()
            .is_none_or(|n| n.marker.chrom_idx != chrom_idx);
        let overlap_start = if chrom_end {
            recs.len()
        } else {
            let last_pos = recs.last().unwrap().marker.pos;
            compute_cm_overlap_start(
                &recs,
                |r| r.marker.pos,
                gen_map,
                (chrom_idx, last_pos, overlap_cm),
                overlap_markers,
                overlap_end,
            )?
        };

        let targ_gt = build_target_gt(&recs, Arc::clone(samples))?;
        let indices = MarkerIndices::target_only(overlap_end, overlap_start, recs.len())?;
        let window = Window::new(
            Arc::clone(gen_map),
            window_index,
            last_window,
            indices,
            Some(targ_gt),
            None,
            None,
        )?;

        overlap.extend(recs.drain(overlap_start..));
        recs.clear();
        if tx.send(Ok(window)).is_err() {
            return Ok(());
        }
    }
    Ok(())
}

/// Sliding window over synchronized reference panel and target genotypes (`RefTargSlidingWindow.java`).
pub struct RefTargSlidingWindow {
    samples: Arc<SampleTable>,
    ref_samples: Arc<SampleTable>,
    pedigree: Pedigree,
    gen_map: Arc<GeneticMap>,
    channel: WindowChannel<Option<ReconcileStats>>,
    cum_targ_markers: usize,
    cum_ref_markers: usize,
    reconcile_stats: Option<ReconcileStats>,
}

impl RefTargSlidingWindow {
    /// Spawns a background reader thread synchronizing `ref_it` and `targ_it` into `Window`s.
    #[allow(clippy::too_many_arguments)]
    pub fn new<R: RefRecordIter + 'static, T: TargetRecordIter + 'static>(
        mut ref_it: R,
        mut targ_it: T,
        gen_map: Arc<GeneticMap>,
        ped: Option<Pedigree>,
        window_cm: f32,
        window_markers: usize,
        overlap_cm: f32,
        impute: bool,
        allow_strand_flip: bool,
    ) -> Result<Self> {
        validate_cm_window_params(window_cm, overlap_cm, window_markers)?;
        let samples = Arc::clone(targ_it.samples());
        let ref_samples = Arc::clone(ref_it.samples());
        let pedigree = ped
            .or_else(|| targ_it.pedigree().cloned())
            .unwrap_or_else(|| Pedigree::unrelated(samples.len()));
        let (tx, rx) = bounded::<Result<Window>>(0);
        let gm = Arc::clone(&gen_map);
        let targ_s = Arc::clone(&samples);
        let ref_s = Arc::clone(&ref_samples);

        let handle = thread::Builder::new()
            .name("ref-targ-sliding-window".into())
            .spawn(move || {
                match run_ref_targ_loop(
                    &mut ref_it,
                    &mut targ_it,
                    &ref_s,
                    &targ_s,
                    &gm,
                    window_cm,
                    window_markers,
                    overlap_cm,
                    impute,
                    allow_strand_flip,
                    &tx,
                ) {
                    Ok(stats) => stats,
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        None
                    }
                }
            })?;

        Ok(Self {
            samples,
            ref_samples,
            pedigree,
            gen_map,
            channel: WindowChannel::new(rx, handle),
            cum_targ_markers: 0,
            cum_ref_markers: 0,
            reconcile_stats: None,
        })
    }

    pub fn targ_samples(&self) -> &SampleTable {
        &self.samples
    }

    pub fn targ_samples_arc(&self) -> &Arc<SampleTable> {
        &self.samples
    }

    pub fn ref_samples(&self) -> &SampleTable {
        &self.ref_samples
    }

    pub fn ped(&self) -> &Pedigree {
        &self.pedigree
    }

    pub fn gen_map(&self) -> &GeneticMap {
        &self.gen_map
    }

    pub fn cum_targ_markers(&self) -> usize {
        self.cum_targ_markers
    }

    pub fn cum_markers(&self) -> usize {
        self.cum_ref_markers
    }

    pub fn reconcile_stats(&self) -> Option<ReconcileStats> {
        self.reconcile_stats
    }

    fn finish_reconcile_logging(&mut self) {
        if let Some(stats) = self.channel.join_result().flatten() {
            self.reconcile_stats = Some(stats);
            stats.log_summary();
        }
    }

    pub fn next_window(&mut self) -> Result<Option<Window>> {
        if self.channel.is_finished() {
            self.finish_reconcile_logging();
            return Ok(None);
        }
        if let Some(w) = self.channel.recv_next()? {
            self.cum_targ_markers += w.indices.n_targ_markers() - w.indices.targ_overlap_end;
            self.cum_ref_markers += w.indices.n_markers() - w.indices.overlap_end;
            Ok(Some(w))
        } else {
            self.finish_reconcile_logging();
            Ok(None)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_ref_targ_loop<R: RefRecordIter, T: TargetRecordIter>(
    ref_it: &mut R,
    targ_it: &mut T,
    ref_samples: &Arc<SampleTable>,
    targ_samples: &Arc<SampleTable>,
    gen_map: &Arc<GeneticMap>,
    window_cm: f32,
    window_markers: usize,
    overlap_cm: f32,
    impute: bool,
    allow_strand_flip: bool,
    tx: &crossbeam_channel::Sender<Result<Window>>,
) -> Result<Option<ReconcileStats>> {
    let is_plink = targ_it.is_plink_bed();
    let mut stats = ReconcileStats::default();
    let n_targ_samples = targ_samples.len();

    run_ref_synced_loop(
        ref_it,
        || targ_it.next_record(),
        gen_map,
        window_cm,
        window_markers,
        overlap_cm,
        impute,
        "missing reference or target genotype records",
        tx,
        &mut stats,
        |stats, r_ref, t_rec| {
            if is_plink {
                if r_ref.marker.n_alleles != 2 || t_rec.marker.n_alleles != 2 {
                    return None;
                }
                let m_res = reconcile_biallelic_alleles(
                    t_rec.marker.alt_raw(),
                    t_rec.marker.ref_allele(),
                    r_ref.marker.ref_allele(),
                    r_ref.marker.alt_raw(),
                    allow_strand_flip,
                );
                if m_res.is_kept() {
                    stats.record(m_res);
                    let mut adj_t = t_rec.clone();
                    adj_t.marker = r_ref.marker.clone();
                    if m_res.needs_dosage_flip() {
                        adj_t.row = Arc::new(t_rec.row.flip_biallelic(n_targ_samples));
                    }
                    Some(adj_t)
                } else {
                    None
                }
            } else if r_ref.marker.same_marker(&t_rec.marker) {
                Some(t_rec.clone())
            } else {
                None
            }
        },
        |stats, missing_cnt| {
            if is_plink {
                stats.dropped_not_in_ref += missing_cnt;
            }
        },
        |stats, pos_targ_buf, targ_used| {
            if is_plink {
                for (ti, &used) in targ_used.iter().enumerate() {
                    if !used {
                        let t_rec = &pos_targ_buf[ti];
                        if allow_strand_flip
                            && crate::io::plink_bed::is_strand_ambiguous_snp(
                                t_rec.marker.alt_raw(),
                                t_rec.marker.ref_allele(),
                            )
                        {
                            stats.dropped_ambiguous += 1;
                        } else {
                            stats.dropped_mismatch += 1;
                        }
                    }
                }
            }
        },
        |window_index, last_window, indices, targ_recs, ref_recs| {
            let ref_panel = build_ref_panel(ref_recs, Arc::clone(ref_samples))?;
            let targ_gt = build_target_gt(targ_recs, Arc::clone(targ_samples))?;
            Window::new(
                Arc::clone(gen_map),
                window_index,
                last_window,
                indices,
                Some(targ_gt),
                None,
                Some(ref_panel),
            )
        },
    )?;

    Ok(is_plink.then_some(stats))
}

/// Sliding window over genotype likelihoods (`beagle4/vcf/VcfWindow.java` marker-count mode
/// or Beagle 5 cM mode via `crossbeam_channel::bounded(0)`).
pub struct GlSlidingWindow {
    samples: Arc<SampleTable>,
    pedigree: Pedigree,
    gen_map: Arc<GeneticMap>,
    channel: WindowChannel,
    cum_markers: usize,
}

impl GlSlidingWindow {
    /// Creates a `GlSlidingWindow` using genetic distance `window_cm` (capped by `window_markers`)
    /// and `overlap_cm`, unified with `TargSlidingWindow` / `RefGlSlidingWindow`.
    pub fn new_cm<G: GlRecordIter + 'static>(
        mut gl_it: G,
        gen_map: Arc<GeneticMap>,
        ped: Option<Pedigree>,
        window_cm: f32,
        window_markers: usize,
        overlap_cm: f32,
    ) -> Result<Self> {
        validate_cm_window_params(window_cm, overlap_cm, window_markers)?;
        let samples = Arc::clone(gl_it.samples());
        let pedigree = ped
            .or_else(|| gl_it.pedigree().cloned())
            .unwrap_or_else(|| Pedigree::unrelated(samples.len()));
        let (tx, rx) = bounded::<Result<Window>>(0);
        let gm = Arc::clone(&gen_map);
        let s_clone = Arc::clone(&samples);

        let handle = thread::Builder::new()
            .name("gl-sliding-window-cm".into())
            .spawn(move || {
                let res = run_gl_cm_loop(
                    &mut gl_it,
                    &s_clone,
                    &gm,
                    window_cm,
                    window_markers,
                    overlap_cm,
                    &tx,
                );
                if let Err(e) = res {
                    let _ = tx.send(Err(e));
                }
            })?;

        Ok(Self {
            samples,
            pedigree,
            gen_map,
            channel: WindowChannel::new(rx, handle),
            cum_markers: 0,
        })
    }

    /// Creates a `GlSlidingWindow` using marker-count `max_markers` and `overlap_markers`
    /// (`beagle4/vcf/VcfWindow.java`, explicit override via `--gl-window` / `--gl-overlap`).
    pub fn new<G: GlRecordIter + 'static>(
        mut gl_it: G,
        gen_map: Arc<GeneticMap>,
        ped: Option<Pedigree>,
        max_markers: usize,
        overlap_markers: usize,
    ) -> Result<Self> {
        if max_markers == 0 || overlap_markers >= max_markers {
            bail!("invalid GlSlidingWindow sizes: max_markers={max_markers}, overlap_markers={overlap_markers}");
        }
        let samples = Arc::clone(gl_it.samples());
        let pedigree = ped
            .or_else(|| gl_it.pedigree().cloned())
            .unwrap_or_else(|| Pedigree::unrelated(samples.len()));
        let (tx, rx) = bounded::<Result<Window>>(0);
        let gm = Arc::clone(&gen_map);
        let s_clone = Arc::clone(&samples);

        let handle = thread::Builder::new()
            .name("gl-sliding-window".into())
            .spawn(move || {
                let res = run_gl_marker_loop(
                    &mut gl_it,
                    &s_clone,
                    &gm,
                    max_markers,
                    overlap_markers,
                    &tx,
                );
                if let Err(e) = res {
                    let _ = tx.send(Err(e));
                }
            })?;

        Ok(Self {
            samples,
            pedigree,
            gen_map,
            channel: WindowChannel::new(rx, handle),
            cum_markers: 0,
        })
    }

    pub fn targ_samples(&self) -> &SampleTable {
        &self.samples
    }

    pub fn targ_samples_arc(&self) -> &Arc<SampleTable> {
        &self.samples
    }

    pub fn ped(&self) -> &Pedigree {
        &self.pedigree
    }

    pub fn gen_map(&self) -> &GeneticMap {
        &self.gen_map
    }

    pub fn cum_markers(&self) -> usize {
        self.cum_markers
    }

    pub fn next_window(&mut self) -> Result<Option<Window>> {
        if let Some(w) = self.channel.recv_next()? {
            self.cum_markers += w.indices.n_targ_markers() - w.indices.targ_overlap_end;
            Ok(Some(w))
        } else {
            Ok(None)
        }
    }
}

fn run_gl_marker_loop<G: GlRecordIter>(
    gl_it: &mut G,
    samples: &Arc<SampleTable>,
    gen_map: &Arc<GeneticMap>,
    max_markers: usize,
    overlap_markers: usize,
    tx: &crossbeam_channel::Sender<Result<Window>>,
) -> Result<()> {
    let with_gt = gl_it.has_gt();
    let mut next_rec = gl_it.next_record()?;
    if next_rec.is_none() {
        bail!("no GL/PL records found");
    }
    let mut overlap: Vec<GlMarkerRecord> = Vec::new();
    let mut recs: Vec<GlMarkerRecord> = Vec::with_capacity(max_markers.min(8192));
    let mut window_index = 0usize;

    while next_rec.is_some() || !overlap.is_empty() {
        let chrom_idx = if let Some(first) = overlap.first() {
            first.marker.chrom_idx
        } else {
            next_rec.as_ref().unwrap().marker.chrom_idx
        };
        let overlap_end = overlap.len();
        recs.clear();
        recs.append(&mut overlap);

        while let Some(ref c) = next_rec
            && recs.len() < max_markers
            && c.marker.chrom_idx == chrom_idx
        {
            recs.push(next_rec.take().unwrap());
            next_rec = gl_it.next_record()?;
        }
        if let Some(last) = recs.last() {
            let last_pos = last.marker.pos;
            while let Some(ref c) = next_rec
                && c.marker.chrom_idx == chrom_idx
                && c.marker.pos == last_pos
            {
                recs.push(next_rec.take().unwrap());
                next_rec = gl_it.next_record()?;
            }
        }

        window_index += 1;
        let last_window = next_rec.is_none();
        let chrom_end = next_rec
            .as_ref()
            .is_none_or(|n| n.marker.chrom_idx != chrom_idx);
        let overlap_start = if chrom_end || overlap_markers == 0 {
            recs.len()
        } else {
            let mut idx = recs.len().saturating_sub(overlap_markers);
            let p = recs[idx].marker.pos;
            while idx > 0 && recs[idx - 1].marker.pos == p {
                idx -= 1;
            }
            if idx <= overlap_end && recs.len() > overlap_end {
                idx = (overlap_end + 1).min(recs.len());
            }
            idx
        };

        let gl_mat = build_gl_matrix(&recs, Arc::clone(samples), with_gt)?;
        let indices = MarkerIndices::target_only(overlap_end, overlap_start, recs.len())?;
        let window = Window::new(
            Arc::clone(gen_map),
            window_index,
            last_window,
            indices,
            None,
            Some(gl_mat),
            None,
        )?;

        if !chrom_end && overlap_start < recs.len() {
            overlap.extend(recs.drain(overlap_start..));
        }
        recs.clear();
        if tx.send(Ok(window)).is_err() {
            return Ok(());
        }
        if last_window {
            break;
        }
    }
    Ok(())
}

fn run_gl_cm_loop<G: GlRecordIter>(
    gl_it: &mut G,
    samples: &Arc<SampleTable>,
    gen_map: &Arc<GeneticMap>,
    window_cm: f32,
    window_markers: usize,
    overlap_cm: f32,
    tx: &crossbeam_channel::Sender<Result<Window>>,
) -> Result<()> {
    let with_gt = gl_it.has_gt();
    let overlap_markers = (window_markers >> 2).max(1);
    let mut next_rec = gl_it.next_record()?;
    if next_rec.is_none() {
        bail!("no GL/PL records found");
    }
    let mut overlap: Vec<GlMarkerRecord> = Vec::new();
    let mut recs: Vec<GlMarkerRecord> = Vec::with_capacity(window_markers.min(8192));
    let mut window_index = 0usize;

    while let Some(ref cur) = next_rec {
        let chrom_idx = cur.marker.chrom_idx;
        let next_cm = gen_map.gen_pos(chrom_idx, cur.marker.pos)?;
        let end_cm = if overlap.is_empty() {
            next_cm + window_cm as f64
        } else {
            next_cm + (window_cm - overlap_cm) as f64
        };
        let end_pos = gen_map.base_pos(chrom_idx, end_cm)? as i64;

        let overlap_end = overlap.len();
        recs.clear();
        recs.append(&mut overlap);

        while let Some(ref c) = next_rec
            && c.marker.chrom_idx == chrom_idx
            && (c.marker.pos as i64) < end_pos
            && recs.len() < window_markers
        {
            recs.push(next_rec.take().unwrap());
            next_rec = gl_it.next_record()?;
        }
        // Guarantee forward progress if window_cm is narrower than one marker step.
        if recs.len() == overlap_end
            && let Some(ref c) = next_rec
            && c.marker.chrom_idx == chrom_idx
        {
            recs.push(next_rec.take().unwrap());
            next_rec = gl_it.next_record()?;
        }
        // Keep co-located markers sharing the same (chrom_idx, pos) together in one window.
        if let Some(last) = recs.last() {
            let last_pos = last.marker.pos;
            while let Some(ref c) = next_rec
                && c.marker.chrom_idx == chrom_idx
                && c.marker.pos == last_pos
            {
                recs.push(next_rec.take().unwrap());
                next_rec = gl_it.next_record()?;
            }
        }

        window_index += 1;
        let last_window = next_rec.is_none();
        let chrom_end = next_rec
            .as_ref()
            .is_none_or(|n| n.marker.chrom_idx != chrom_idx);
        let overlap_start = if chrom_end || overlap_cm == 0.0 {
            recs.len()
        } else {
            let last_pos = recs.last().unwrap().marker.pos;
            let mut idx = compute_cm_overlap_start(
                &recs,
                |r| r.marker.pos,
                gen_map,
                (chrom_idx, last_pos, overlap_cm),
                overlap_markers,
                overlap_end,
            )?;
            if idx < recs.len() {
                let p = recs[idx].marker.pos;
                while idx > overlap_end + 1 && recs[idx - 1].marker.pos == p {
                    idx -= 1;
                }
            }
            idx
        };

        let gl_mat = build_gl_matrix(&recs, Arc::clone(samples), with_gt)?;
        let indices = MarkerIndices::target_only(overlap_end, overlap_start, recs.len())?;
        let window = Window::new(
            Arc::clone(gen_map),
            window_index,
            last_window,
            indices,
            None,
            Some(gl_mat),
            None,
        )?;

        if !chrom_end && overlap_start < recs.len() {
            overlap.extend(recs.drain(overlap_start..));
        }
        recs.clear();
        if tx.send(Ok(window)).is_err() {
            return Ok(());
        }
        if last_window {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::ChromIds;
    use crate::io::{GlMarkerRecord, MarkerMeta};

    struct VecGlIter {
        samples: Arc<SampleTable>,
        recs: std::collections::VecDeque<GlMarkerRecord>,
    }

    impl GlRecordIter for VecGlIter {
        fn samples(&self) -> &Arc<SampleTable> {
            &self.samples
        }

        fn chrom_ids(&self) -> &crate::io::SharedChromIds {
            unreachable!("unused in GlSlidingWindow::new_cm unit test")
        }

        fn has_gt(&self) -> bool {
            false
        }

        fn next_record(&mut self) -> Result<Option<GlMarkerRecord>> {
            Ok(self.recs.pop_front())
        }
    }

    #[test]
    fn gl_sliding_window_cm_splits_and_keeps_colocated_markers_together() {
        let mut chrom_ids = ChromIds::new();
        let c0 = chrom_ids.get_or_insert("1").unwrap();
        let samples = Arc::new(SampleTable::all_diploid(vec!["S0".into()]).unwrap());
        let mut recs = std::collections::VecDeque::new();
        // 10 positions from 0 to 9 Mb (0 to 9 cM under default 1 cM/Mb map), plus a duplicate
        // co-located site at 5_000_000 bp (exact window boundary if window_cm = 5.0).
        let positions = [
            1_000_000u32,
            2_000_000,
            3_000_000,
            4_000_000,
            5_000_000,
            5_000_000,
            6_000_000,
            7_000_000,
            8_000_000,
            9_000_000,
        ];
        for (i, &pos) in positions.iter().enumerate() {
            let alleles = if i == 5 { "A\tT" } else { "A\tG" };
            recs.push_back(GlMarkerRecord {
                marker: MarkerMeta {
                    chrom_idx: c0,
                    pos,
                    end_pos: -1,
                    id: format!("m{i}"),
                    alleles: alleles.into(),
                    n_alleles: 2,
                    meta: None,
                },
                pls: Some(vec![0, 20, 40]),
                gt_alleles: None,
                gt_phased: None,
            });
        }

        let it = VecGlIter {
            samples,
            recs,
        };
        let gen_map = Arc::new(GeneticMap::default());
        let mut sw = GlSlidingWindow::new_cm(it, gen_map, None, 4.5, 100_000, 1.5).unwrap();
        let mut wins = Vec::new();
        while let Some(w) = sw.next_window().unwrap() {
            wins.push(w);
        }
        assert_eq!(sw.cum_markers(), positions.len());
        assert!(wins.len() >= 2, "expected multiple cM windows, got {}", wins.len());
        // Co-located 5_000_000 pair must never be split across consecutive windows.
        for w in &wins {
            let mt = w.targ_gl.as_ref().unwrap().markers();
            let count_5m = (0..mt.len()).filter(|&m| mt.pos(m) == 5_000_000).count();
            assert!(count_5m == 0 || count_5m == 2);
        }
        assert!(wins[1].indices.overlap_end >= 1);
    }

    #[test]
    fn gl_sliding_window_cm_window2_spans_full_window_cm() {
        let mut chrom_ids = ChromIds::new();
        let c0 = chrom_ids.get_or_insert("1").unwrap();
        let samples = Arc::new(SampleTable::all_diploid(vec!["S0".into()]).unwrap());
        let mut recs = std::collections::VecDeque::new();
        // 0..=15 Mb at 0.5 Mb spacing (1 cM/Mb default map -> 0..=15 cM).
        // With window_cm = 6.0 and overlap_cm = 2.0:
        // - Window 1 starts at 0 cM -> ends < 6 cM (last marker 5.5 Mb), overlap ~[3.5..=5.5 Mb]
        // - Window 2 has next_rec at 6.0 Mb -> ends < 10 cM (last marker 9.5 Mb),
        //   so total span on window 2 is ~6.0 cM (NOT 4.0 cM from double-subtracting overlap_cm).
        for i in 0..=30u32 {
            let pos = i * 500_000;
            recs.push_back(GlMarkerRecord {
                marker: MarkerMeta {
                    chrom_idx: c0,
                    pos,
                    end_pos: -1,
                    id: format!("m{i}"),
                    alleles: "A\tG".into(),
                    n_alleles: 2,
                    meta: None,
                },
                pls: Some(vec![0, 20, 40]),
                gt_alleles: None,
                gt_phased: None,
            });
        }
        let it = VecGlIter { samples, recs };
        let gen_map = Arc::new(GeneticMap::default());
        let mut sw = GlSlidingWindow::new_cm(it, gen_map.clone(), None, 6.0, 100_000, 2.0).unwrap();
        let mut wins = Vec::new();
        while let Some(w) = sw.next_window().unwrap() {
            wins.push(w);
        }
        assert_eq!(sw.cum_markers(), 31);
        assert!(wins.len() >= 3, "expected >=3 windows, got {}", wins.len());
        let mt2 = wins[1].targ_gl.as_ref().unwrap().markers();
        let w2_start_cm = gen_map.gen_pos(c0, mt2.pos(0)).unwrap();
        let w2_end_cm = gen_map.gen_pos(c0, mt2.pos(mt2.len() - 1)).unwrap();
        let w2_span_cm = w2_end_cm - w2_start_cm;
        // Full 6.0 cM window minus at most one 0.5 cM marker step on each end (>= 5.0 cM).
        assert!(
            w2_span_cm >= 5.5,
            "window 2 span {w2_span_cm:.2} cM too narrow (expected full ~6.0 cM, start={w2_start_cm:.2}, end={w2_end_cm:.2})"
        );
        assert!(
            mt2.pos(mt2.len() - 1) >= 9_500_000,
            "window 2 ended too early at {} bp",
            mt2.pos(mt2.len() - 1)
        );
    }
}
