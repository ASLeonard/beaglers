//! Synchronized sliding window over reference panel (`RefRecordIter`) and
//! target genotype likelihoods (`GlRecordIter`).

use anyhow::Result;
use crate::core::{GeneticMap, Pedigree, SampleTable, Window};
use crate::io::sliding_window::{WindowChannel, run_ref_synced_loop, validate_cm_window_params};
use crate::io::{GlRecordIter, RefRecordIter, build_gl_matrix, build_ref_panel};
use crossbeam_channel::{Sender, bounded};
use std::sync::Arc;
use std::thread;

/// Sliding window synchronizing a phased `RefRecordIter` with a target `GlRecordIter`.
pub struct RefGlSlidingWindow {
    samples: Arc<SampleTable>,
    ref_samples: Arc<SampleTable>,
    pedigree: Pedigree,
    channel: WindowChannel,
    cum_targ_markers: usize,
    cum_ref_markers: usize,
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
        validate_cm_window_params(window_cm, overlap_cm, window_markers)?;
        let samples = Arc::clone(gl_it.samples());
        let ref_samples = Arc::clone(ref_it.samples());
        let pedigree = ped
            .or_else(|| gl_it.pedigree().cloned())
            .unwrap_or_else(|| Pedigree::unrelated(samples.len()));
        let (tx, rx) = bounded::<Result<Window>>(0);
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
            channel: WindowChannel::new(rx, handle),
            cum_targ_markers: 0,
            cum_ref_markers: 0,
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
        if let Some(w) = self.channel.recv_next()? {
            self.cum_targ_markers += w.indices.n_targ_markers() - w.indices.targ_overlap_end;
            self.cum_ref_markers += w.indices.n_markers() - w.indices.overlap_end;
            Ok(Some(w))
        } else {
            Ok(None)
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
    tx: &Sender<Result<Window>>,
) -> Result<()> {
    let with_gt = gl_it.has_gt();
    run_ref_synced_loop(
        ref_it,
        || gl_it.next_record(),
        gen_map,
        window_cm,
        window_markers,
        overlap_cm,
        impute,
        "missing reference or target GL records",
        tx,
        &mut (),
        |_, r_rec, g_rec| {
            r_rec
                .marker
                .same_marker(&g_rec.marker)
                .then(|| g_rec.clone())
        },
        |_, _| {},
        |_, _, _| {},
        |window_index, last_window, indices, gl_recs, ref_recs| {
            let ref_panel = build_ref_panel(ref_recs, Arc::clone(ref_samples))?;
            let gl_matrix = build_gl_matrix(gl_recs, Arc::clone(targ_samples), with_gt)?;
            Window::new(
                Arc::clone(gen_map),
                window_index,
                last_window,
                indices,
                None,
                Some(gl_matrix),
                Some(ref_panel),
            )
        },
    )
}
