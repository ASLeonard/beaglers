//! Synchronized sliding window over reference panel (`RefRecordIter`) and
//! target genotype likelihoods (`GlRecordIter`).

use anyhow::{Result, bail};
use beaglers_core::{GeneticMap, MarkerIndices, Pedigree, SampleTable, Window, profiler};
use beaglers_io::{
    GlMarkerRecord, GlRecordIter, RefMarkerRecord, RefRecordIter, build_gl_matrix, build_ref_panel,
};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::{self, JoinHandle};

/// Sliding window synchronizing a phased `RefRecordIter` with a target `GlRecordIter`.
pub struct RefGlSlidingWindow {
    samples: Arc<SampleTable>,
    ref_samples: Arc<SampleTable>,
    pedigree: Pedigree,
    rx: Receiver<Result<Window>>,
    cum_targ_markers: usize,
    cum_ref_markers: usize,
    no_more_windows: bool,
    handle: Option<JoinHandle<()>>,
}

impl RefGlSlidingWindow {
    /// Spawns a background reader thread synchronizing `ref_it` and `gl_it` into `Window`s.
    #[allow(clippy::too_many_arguments)]
    pub fn new<R: RefRecordIter + 'static, G: GlRecordIter + 'static>(
        mut ref_it: R,
        mut gl_it: G,
        gen_map: Arc<GeneticMap>,
        ped: Option<Pedigree>,
        window_cm: f32,
        window_markers: usize,
        overlap_cm: f32,
        impute: bool,
    ) -> Result<Self> {
        if window_cm <= 0.0 || !window_cm.is_finite() {
            bail!("invalid window_cm: {window_cm}");
        }
        if overlap_cm < 0.0 || !overlap_cm.is_finite() {
            bail!("invalid overlap_cm: {overlap_cm}");
        }
        if window_markers == 0 {
            bail!("window_markers must be > 0");
        }
        let samples = Arc::clone(gl_it.samples());
        let ref_samples = Arc::clone(ref_it.samples());
        let pedigree = ped
            .or_else(|| gl_it.pedigree().cloned())
            .unwrap_or_else(|| Pedigree::unrelated(samples.len()));
        let (tx, rx) = sync_channel::<Result<Window>>(1);
        let gm = Arc::clone(&gen_map);
        let targ_s = Arc::clone(&samples);
        let ref_s = Arc::clone(&ref_samples);

        let handle = thread::Builder::new()
            .name("ref-gl-sliding-window".into())
            .spawn(move || {
                let res = run_ref_gl_loop(
                    &mut ref_it,
                    &mut gl_it,
                    &ref_s,
                    &targ_s,
                    &gm,
                    window_cm,
                    window_markers,
                    overlap_cm,
                    impute,
                    &tx,
                );
                if let Err(e) = res {
                    let _ = tx.send(Err(e));
                }
            })?;

        Ok(Self {
            samples,
            ref_samples,
            pedigree,
            rx,
            cum_targ_markers: 0,
            cum_ref_markers: 0,
            no_more_windows: false,
            handle: Some(handle),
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

    pub fn cum_targ_markers(&self) -> usize {
        self.cum_targ_markers
    }

    pub fn cum_markers(&self) -> usize {
        self.cum_ref_markers
    }

    pub fn next_window(&mut self) -> Result<Option<Window>> {
        let _prof = profiler::guard_window_read();
        if self.no_more_windows {
            return Ok(None);
        }
        match self.rx.recv() {
            Ok(Ok(w)) => {
                if w.last_window {
                    self.no_more_windows = true;
                }
                self.cum_targ_markers += w.indices.n_targ_markers() - w.indices.targ_overlap_end;
                self.cum_ref_markers += w.indices.n_markers() - w.indices.overlap_end;
                Ok(Some(w))
            }
            Ok(Err(e)) => {
                self.no_more_windows = true;
                Err(e)
            }
            Err(_) => {
                self.no_more_windows = true;
                Ok(None)
            }
        }
    }
}

impl Drop for RefGlSlidingWindow {
    fn drop(&mut self) {
        let (_, dummy_rx) = sync_channel(0);
        let old_rx = std::mem::replace(&mut self.rx, dummy_rx);
        drop(old_rx);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_ref_gl_loop<R: RefRecordIter, G: GlRecordIter>(
    ref_it: &mut R,
    gl_it: &mut G,
    ref_samples: &Arc<SampleTable>,
    targ_samples: &Arc<SampleTable>,
    gen_map: &Arc<GeneticMap>,
    window_cm: f32,
    window_markers: usize,
    overlap_cm: f32,
    impute: bool,
    tx: &SyncSender<Result<Window>>,
) -> Result<()> {
    let with_gt = gl_it.has_gt();
    let overlap_markers = (window_markers >> 2).max(1);
    let mut next_gl = gl_it.next_record()?;
    let mut next_ref = ref_it.next_record()?;
    if next_gl.is_none() || next_ref.is_none() {
        bail!("missing reference or target GL records");
    }

    let mut gl_overlap: Vec<GlMarkerRecord> = Vec::new();
    let mut ref_overlap: Vec<RefMarkerRecord> = Vec::new();
    let mut in_targ_overlap: Vec<bool> = Vec::new();

    let mut gl_recs: Vec<GlMarkerRecord> = Vec::with_capacity(1024);
    let mut ref_recs: Vec<RefMarkerRecord> = Vec::with_capacity(4096);
    let mut in_targ: Vec<bool> = Vec::with_capacity(4096);

    let mut pos_ref_buf: Vec<RefMarkerRecord> = Vec::new();
    let mut pos_gl_buf: Vec<GlMarkerRecord> = Vec::new();
    let mut window_index = 0usize;

    while let Some(ref ng) = next_gl {
        let chrom_idx = ng.marker.chrom_idx;
        while let Some(ref nr) = next_ref {
            if nr.marker.chrom_idx == chrom_idx {
                break;
            }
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
        gl_recs.clear();
        ref_recs.clear();
        in_targ.clear();
        gl_recs.append(&mut gl_overlap);
        ref_recs.append(&mut ref_overlap);
        in_targ.append(&mut in_targ_overlap);

        while let Some(ref cur_g) = next_gl {
            if cur_g.marker.chrom_idx != chrom_idx
                || (cur_g.marker.pos as i64) >= end_pos
                || ref_recs.len() >= window_markers
            {
                break;
            }
            let targ_pos = cur_g.marker.pos;

            pos_gl_buf.clear();
            while let Some(ref cg) = next_gl {
                if cg.marker.chrom_idx == chrom_idx && cg.marker.pos == targ_pos {
                    pos_gl_buf.push(next_gl.take().unwrap());
                    next_gl = gl_it.next_record()?;
                } else {
                    break;
                }
            }

            while let Some(ref cr) = next_ref {
                if cr.marker.chrom_idx == chrom_idx && cr.marker.pos < targ_pos {
                    let r = next_ref.take().unwrap();
                    next_ref = ref_it.next_record()?;
                    if impute {
                        ref_recs.push(r);
                        in_targ.push(false);
                    }
                } else {
                    break;
                }
            }

            pos_ref_buf.clear();
            while let Some(ref cr) = next_ref {
                if cr.marker.chrom_idx == chrom_idx && cr.marker.pos == targ_pos {
                    pos_ref_buf.push(next_ref.take().unwrap());
                    next_ref = ref_it.next_record()?;
                } else {
                    break;
                }
            }

            if pos_ref_buf.is_empty() {
                continue;
            }

            let mut gl_used = vec![false; pos_gl_buf.len()];
            for r_rec in pos_ref_buf.drain(..) {
                let mut matched = false;
                for (gi, g_rec) in pos_gl_buf.iter().enumerate() {
                    if !gl_used[gi] && r_rec.marker.same_marker(&g_rec.marker) {
                        gl_used[gi] = true;
                        gl_recs.push(g_rec.clone());
                        ref_recs.push(r_rec.clone());
                        in_targ.push(true);
                        matched = true;
                        break;
                    }
                }
                if !matched && impute {
                    ref_recs.push(r_rec);
                    in_targ.push(false);
                }
            }
        }

        if impute {
            while let Some(ref cr) = next_ref {
                if cr.marker.chrom_idx != chrom_idx
                    || (cr.marker.pos as i64) >= end_pos
                    || ref_recs.len() >= window_markers
                {
                    break;
                }
                let r = next_ref.take().unwrap();
                next_ref = ref_it.next_record()?;
                ref_recs.push(r);
                in_targ.push(false);
            }
        }

        if gl_recs.is_empty() || ref_recs.is_empty() {
            bail!(
                "empty GL/ref window at chrom_idx={chrom_idx}, end_pos={end_pos}: ref_recs={}, gl_recs={}",
                ref_recs.len(),
                gl_recs.len()
            );
        }

        window_index += 1;
        let last_window = next_gl.is_none() || next_ref.is_none();
        let chrom_end = last_window
            || next_ref
                .as_ref()
                .is_none_or(|nr| nr.marker.chrom_idx != chrom_idx);
        let ref_overlap_start = if chrom_end {
            ref_recs.len()
        } else {
            let end_ref_pos = (end_pos - 1).max(0) as u32;
            let last_pos = ref_recs.last().unwrap().marker.pos;
            let ref_cm_pos = end_ref_pos.min(last_pos);
            let end_gen_pos = gen_map.gen_pos(chrom_idx, ref_cm_pos)?;
            let start_gen_pos = end_gen_pos - overlap_cm as f64;
            let key = gen_map.base_pos(chrom_idx, start_gen_pos)? as i64;
            let mut ov =
                find_overlap_start_pos(&ref_recs, |r| r.marker.pos, key, overlap_markers);
            if ov <= ref_overlap_end && ref_recs.len() > ref_overlap_end {
                ov = (ref_overlap_end + 1).min(ref_recs.len());
            }
            ov
        };

        let indices = MarkerIndices::new(&in_targ, ref_overlap_end, ref_overlap_start)?;
        let ref_panel = build_ref_panel(&ref_recs, Arc::clone(ref_samples))?;
        let gl_matrix = build_gl_matrix(&gl_recs, Arc::clone(targ_samples), with_gt)?;
        let window = Window::new(
            Arc::clone(gen_map),
            window_index,
            last_window,
            indices,
            None,
            Some(gl_matrix),
            Some(ref_panel),
        )?;

        let gl_ov_start = window.indices.targ_overlap_start;
        let ref_ov_start = window.indices.overlap_start;
        if tx.send(Ok(window)).is_err() {
            return Ok(());
        }

        gl_overlap.extend(gl_recs[gl_ov_start..].iter().cloned());
        ref_overlap.extend(ref_recs[ref_ov_start..].iter().cloned());
        in_targ_overlap.extend(in_targ[ref_ov_start..].iter().copied());
    }

    Ok(())
}

fn find_overlap_start_pos<T, F: Fn(&T) -> u32>(
    recs: &[T],
    pos_fn: F,
    key: i64,
    overlap_markers: usize,
) -> usize {
    let n = recs.len();
    if n == 0 {
        return 0;
    }
    let mut low = n.saturating_sub(overlap_markers);
    let mut high = n - 1;
    let found = loop {
        if low > high {
            break high;
        }
        let mid = (low + high) >> 1;
        let mid_pos = pos_fn(&recs[mid]) as i64;
        if mid_pos < key {
            low = mid + 1;
        } else if mid_pos > key {
            if mid == 0 {
                break 0;
            }
            high = mid - 1;
        } else {
            break mid;
        }
    };
    let mut idx = found;
    let p = pos_fn(&recs[idx]);
    while idx > 0 && pos_fn(&recs[idx - 1]) == p {
        idx -= 1;
    }
    idx
}
