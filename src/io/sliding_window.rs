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
    GeneticMap, HaploidRegionProps, HaploidRegions, MarkerIndices, Pedigree, SampleTable, Window,
    profiler,
};
use crate::io::SharedChromIds;
use crossbeam_channel::{Receiver, bounded};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

pub(crate) struct SlidingHaploidFilter {
    raw: HaploidRegions,
    chrom_ids: SharedChromIds,
    resolved: HaploidRegions,
    resolved_len: usize,
}

impl SlidingHaploidFilter {
    fn from_opt(ctx: Option<(HaploidRegions, SharedChromIds)>) -> Option<Self> {
        ctx.filter(|(r, _)| r.has_any_configured())
            .map(|(raw, chrom_ids)| Self {
                raw,
                chrom_ids,
                resolved: HaploidRegions::default(),
                resolved_len: 0,
            })
    }

    #[inline]
    fn props_at(&mut self, chrom_idx: u16, pos: u32) -> Option<HaploidRegionProps> {
        let len = self.chrom_ids.read().map(|ids| ids.len()).unwrap_or(0);
        if len != self.resolved_len
            && let Ok(ids) = self.chrom_ids.read()
        {
            self.resolved = self.raw.resolve_with_chrom_ids(&ids);
            self.resolved_len = ids.len();
        }
        self.resolved.props_at(chrom_idx, pos)
    }
}

#[inline]
fn opt_hap_props(
    filter: &mut Option<SlidingHaploidFilter>,
    chrom_idx: u16,
    pos: u32,
) -> Option<HaploidRegionProps> {
    filter.as_mut().and_then(|f| f.props_at(chrom_idx, pos))
}

#[inline]
fn marker_count_overlap_start<T>(
    recs: &[T],
    pos_fn: impl Fn(&T) -> u32,
    overlap_markers: usize,
    overlap_end: usize,
) -> usize {
    if overlap_markers == 0 {
        return recs.len();
    }
    let mut idx = recs.len().saturating_sub(overlap_markers);
    let p = pos_fn(&recs[idx]);
    while idx > 0 && pos_fn(&recs[idx - 1]) == p {
        idx -= 1;
    }
    if idx <= overlap_end && recs.len() > overlap_end {
        idx = (overlap_end + 1).min(recs.len());
    }
    idx
}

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
        targ_it: T,
        gen_map: Arc<GeneticMap>,
        ped: Option<Pedigree>,
        window_cm: f32,
        window_markers: usize,
        overlap_cm: f32,
    ) -> Result<Self> {
        Self::new_with_haploid(targ_it, gen_map, ped, window_cm, window_markers, overlap_cm, None)
    }

    /// Like [`Self::new`], enforcing hard `0`-overlap region boundaries across `haploid_ctx`
    /// and avoiding cM splits or `--map` lookups on non-recombinant regions (`Y`/`MSY`, `MT`).
    pub fn new_with_haploid<T: TargetRecordIter + 'static>(
        mut targ_it: T,
        gen_map: Arc<GeneticMap>,
        ped: Option<Pedigree>,
        window_cm: f32,
        window_markers: usize,
        overlap_cm: f32,
        haploid_ctx: Option<(HaploidRegions, SharedChromIds)>,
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
                    haploid_ctx,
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
    let first_gen_pos = recs
        .first()
        .map(|r| gen_map.gen_pos(chrom_idx, pos_fn(r)))
        .transpose()?;
    if first_gen_pos.is_some_and(|fg| (end_gen_pos - fg).abs() <= f64::EPSILON) {
        let ov = recs
            .len()
            .saturating_sub(overlap_markers)
            .max(overlap_end.saturating_add(1))
            .min(recs.len());
        return Ok(ov);
    }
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
    fn marker_mut(&mut self) -> &mut crate::io::MarkerMeta;
}

impl HasMarkerMeta for TargetRecord {
    #[inline]
    fn marker(&self) -> &crate::io::MarkerMeta {
        &self.marker
    }

    #[inline]
    fn marker_mut(&mut self) -> &mut crate::io::MarkerMeta {
        &mut self.marker
    }
}

impl HasMarkerMeta for GlMarkerRecord {
    #[inline]
    fn marker(&self) -> &crate::io::MarkerMeta {
        &self.marker
    }

    #[inline]
    fn marker_mut(&mut self) -> &mut crate::io::MarkerMeta {
        &mut self.marker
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
    haploid_ctx: Option<(HaploidRegions, SharedChromIds)>,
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
        &Arc<GeneticMap>,
    ) -> Result<Window>,
) -> Result<()>
where
    R: RefRecordIter,
    TRec: HasMarkerMeta,
{
    let overlap_markers = (window_markers >> 2).max(1);
    let mut hap_filter = SlidingHaploidFilter::from_opt(haploid_ctx);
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
        let nt_pos = nt.marker().pos;
        let win_props = opt_hap_props(&mut hap_filter, chrom_idx, nt_pos);
        let win_is_non_recomb = win_props.is_some_and(|p| !p.recombinant);
        let win_gen_map: Arc<GeneticMap> = if win_is_non_recomb {
            Arc::new(GeneticMap::default())
        } else {
            Arc::clone(gen_map)
        };

        while let Some(ref nr) = next_ref
            && nr.marker.chrom_idx != chrom_idx
        {
            next_ref = ref_it.next_record()?;
        }
        // Skip leading unanchored reference-only records belonging to a different region (e.g. PAR1 with 0 typed SNPs).
        while let Some(ref nr) = next_ref
            && nr.marker.chrom_idx == chrom_idx
            && nr.marker.pos < nt_pos
            && opt_hap_props(&mut hap_filter, chrom_idx, nr.marker.pos) != win_props
        {
            next_ref = ref_it.next_record()?;
        }
        let Some(ref nr) = next_ref else {
            break;
        };
        if nr.marker.chrom_idx != chrom_idx {
            while let Some(ref t2) = next_targ
                && t2.marker().chrom_idx == chrom_idx
            {
                next_targ = next_targ_rec()?;
            }
            continue;
        }

        let mut end_pos = if win_is_non_recomb {
            i64::MAX
        } else {
            let anchor_pos = if opt_hap_props(&mut hap_filter, chrom_idx, nr.marker.pos) == win_props
            {
                nr.marker.pos
            } else {
                nt_pos
            };
            let next_cm = gen_map.gen_pos(chrom_idx, anchor_pos)?;
            let end_cm = if ref_overlap.is_empty() {
                next_cm + window_cm as f64
            } else {
                next_cm + (window_cm - overlap_cm) as f64
            };
            gen_map.base_pos(chrom_idx, end_cm)? as i64
        };

        let ref_overlap_end = ref_overlap.len();
        targ_recs.clear();
        ref_recs.clear();
        in_targ.clear();
        targ_recs.append(&mut targ_overlap);
        ref_recs.append(&mut ref_overlap);
        in_targ.append(&mut in_targ_overlap);

        while let Some(ref cur_t) = next_targ
            && cur_t.marker().chrom_idx == chrom_idx
            && opt_hap_props(&mut hap_filter, chrom_idx, cur_t.marker().pos) == win_props
            && (targ_recs.is_empty() || (cur_t.marker().pos as i64) < end_pos)
            && (targ_recs.is_empty() || ref_recs.len() < window_markers)
        {
            let targ_pos = cur_t.marker().pos;
            if !win_is_non_recomb && targ_recs.is_empty() && (targ_pos as i64) >= end_pos {
                let cur_cm = gen_map.gen_pos(chrom_idx, targ_pos)?;
                end_pos = gen_map.base_pos(chrom_idx, cur_cm + window_cm as f64)? as i64;
                if impute && ref_recs.len() >= window_markers {
                    ref_recs.clear();
                    in_targ.clear();
                }
            }

            let mut crossed_other_ref_region = false;
            while let Some(ref cr) = next_ref
                && cr.marker.chrom_idx == chrom_idx
                && cr.marker.pos < targ_pos
            {
                let cr_props = opt_hap_props(&mut hap_filter, chrom_idx, cr.marker.pos);
                if cr_props != win_props {
                    if !targ_recs.is_empty() {
                        crossed_other_ref_region = true;
                        break;
                    }
                    let _ = next_ref.take();
                    next_ref = ref_it.next_record()?;
                    continue;
                }
                let mut r = next_ref.take().unwrap();
                next_ref = ref_it.next_record()?;
                if impute {
                    if targ_recs.is_empty() && ref_recs.len() >= window_markers {
                        ref_recs.clear();
                        in_targ.clear();
                    }
                    crate::io::vcf_meta::sanitize_panel_only_marker(&mut r.marker);
                    ref_recs.push(r);
                    in_targ.push(false);
                }
            }
            if crossed_other_ref_region {
                break;
            }

            pos_targ_buf.clear();
            while let Some(ref ct) = next_targ
                && ct.marker().chrom_idx == chrom_idx
                && ct.marker().pos == targ_pos
            {
                pos_targ_buf.push(next_targ.take().unwrap());
                next_targ = next_targ_rec()?;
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
            for mut r_rec in pos_ref_buf.drain(..) {
                let mut matched = false;
                for (ti, t_rec) in pos_targ_buf.iter().enumerate() {
                    if !targ_used[ti]
                        && let Some(mut adj_t) = try_match(ctx, &r_rec, t_rec)
                    {
                        targ_used[ti] = true;
                        crate::io::vcf_meta::merge_panel_and_target_marker(
                            &mut r_rec.marker,
                            adj_t.marker_mut(),
                        );
                        targ_recs.push(adj_t);
                        matched = true;
                        break;
                    }
                }
                if matched {
                    ref_recs.push(r_rec);
                    in_targ.push(true);
                } else if impute {
                    crate::io::vcf_meta::sanitize_panel_only_marker(&mut r_rec.marker);
                    ref_recs.push(r_rec);
                    in_targ.push(false);
                }
            }
            on_unmatched_targs(ctx, &pos_targ_buf, &targ_used);
        }

        let targ_chrom_end = next_targ
            .as_ref()
            .is_none_or(|nt| nt.marker().chrom_idx != chrom_idx);
        let targ_region_end = targ_chrom_end
            || next_targ.as_ref().is_some_and(|nt| {
                opt_hap_props(&mut hap_filter, chrom_idx, nt.marker().pos) != win_props
            })
            || next_ref.as_ref().is_some_and(|nr| {
                nr.marker.chrom_idx == chrom_idx
                    && opt_hap_props(&mut hap_filter, chrom_idx, nr.marker.pos) != win_props
            });

        if targ_recs.is_empty() {
            ref_recs.clear();
            in_targ.clear();
            if targ_chrom_end {
                while let Some(ref cr) = next_ref
                    && cr.marker.chrom_idx == chrom_idx
                {
                    next_ref = ref_it.next_record()?;
                }
            } else {
                while let Some(ref cr) = next_ref
                    && cr.marker.chrom_idx == chrom_idx
                    && opt_hap_props(&mut hap_filter, chrom_idx, cr.marker.pos) == win_props
                {
                    next_ref = ref_it.next_record()?;
                }
            }
            log::warn!(
                "Skipping region on chromosome idx={chrom_idx}: 0 target markers matched reference panel"
            );
            continue;
        }

        if impute {
            while let Some(ref cr) = next_ref
                && cr.marker.chrom_idx == chrom_idx
                && opt_hap_props(&mut hap_filter, chrom_idx, cr.marker.pos) == win_props
                && (targ_region_end || (cr.marker.pos as i64) < end_pos)
                && ref_recs.len() < window_markers
            {
                let mut r = next_ref.take().unwrap();
                next_ref = ref_it.next_record()?;
                crate::io::vcf_meta::sanitize_panel_only_marker(&mut r.marker);
                ref_recs.push(r);
                in_targ.push(false);
            }
        }
        if targ_chrom_end {
            while let Some(ref cr) = next_ref
                && cr.marker.chrom_idx == chrom_idx
            {
                next_ref = ref_it.next_record()?;
            }
        }

        window_index += 1;
        let last_window = next_targ.is_none() || next_ref.is_none();
        let region_end = last_window
            || targ_chrom_end
            || next_ref
                .as_ref()
                .is_none_or(|nr| nr.marker.chrom_idx != chrom_idx)
            || targ_region_end
            || next_ref.as_ref().is_some_and(|nr| {
                opt_hap_props(&mut hap_filter, chrom_idx, nr.marker.pos) != win_props
            });
        let ref_overlap_start = if region_end {
            ref_recs.len()
        } else if win_is_non_recomb {
            marker_count_overlap_start(&ref_recs, |r| r.marker.pos, overlap_markers, ref_overlap_end)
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
        let window = build_window(
            window_index,
            last_window,
            indices,
            &targ_recs,
            &ref_recs,
            &win_gen_map,
        )?;
        let targ_ov_start = window.indices.targ_overlap_start;
        let ref_ov_start = window.indices.overlap_start;
        if tx.send(Ok(window)).is_err() {
            return Ok(());
        }
        if region_end {
            targ_recs.clear();
            ref_recs.clear();
            in_targ.clear();
        } else {
            targ_overlap.extend(targ_recs.drain(targ_ov_start..));
            targ_recs.clear();
            ref_overlap.extend(ref_recs.drain(ref_ov_start..));
            ref_recs.clear();
            in_targ_overlap.extend(in_targ.drain(ref_ov_start..));
            in_targ.clear();
        }
    }

    if window_index == 0 {
        bail!("{missing_msg}: 0 target markers matched reference panel");
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_targ_loop<T: TargetRecordIter>(
    targ_it: &mut T,
    samples: &Arc<SampleTable>,
    gen_map: &Arc<GeneticMap>,
    window_cm: f32,
    window_markers: usize,
    overlap_cm: f32,
    haploid_ctx: Option<(HaploidRegions, SharedChromIds)>,
    tx: &crossbeam_channel::Sender<Result<Window>>,
) -> Result<()> {
    let overlap_markers = (window_markers >> 2).max(1);
    let mut hap_filter = SlidingHaploidFilter::from_opt(haploid_ctx);
    let mut next_rec = targ_it.next_record()?;
    if next_rec.is_none() {
        bail!("no target genotype records found");
    }

    let mut overlap: Vec<TargetRecord> = Vec::new();
    let mut recs: Vec<TargetRecord> = Vec::with_capacity(1024);
    let mut window_index = 0usize;

    while let Some(ref cur) = next_rec {
        let chrom_idx = cur.marker.chrom_idx;
        let win_props = opt_hap_props(&mut hap_filter, chrom_idx, cur.marker.pos);
        let win_is_non_recomb = win_props.is_some_and(|p| !p.recombinant);
        let win_gen_map: Arc<GeneticMap> = if win_is_non_recomb {
            Arc::new(GeneticMap::default())
        } else {
            Arc::clone(gen_map)
        };
        let end_pos = if win_is_non_recomb {
            i64::MAX
        } else {
            let next_cm = gen_map.gen_pos(chrom_idx, cur.marker.pos)?;
            let end_cm = if overlap.is_empty() {
                next_cm + window_cm as f64
            } else {
                next_cm + (window_cm - overlap_cm) as f64
            };
            gen_map.base_pos(chrom_idx, end_cm)? as i64
        };

        let overlap_end = overlap.len();
        recs.clear();
        recs.append(&mut overlap);

        while let Some(ref c) = next_rec
            && c.marker.chrom_idx == chrom_idx
            && opt_hap_props(&mut hap_filter, chrom_idx, c.marker.pos) == win_props
            && (recs.is_empty() || (c.marker.pos as i64) < end_pos)
            && recs.len() < window_markers
        {
            let mut r = next_rec.take().unwrap();
            crate::io::vcf_meta::sanitize_target_only_marker(r.marker_mut());
            recs.push(r);
            next_rec = targ_it.next_record()?;
        }
        if let Some(last) = recs.last() {
            let last_pos = last.marker.pos;
            while let Some(ref c) = next_rec
                && c.marker.chrom_idx == chrom_idx
                && c.marker.pos == last_pos
                && opt_hap_props(&mut hap_filter, chrom_idx, c.marker.pos) == win_props
            {
                let mut r = next_rec.take().unwrap();
                crate::io::vcf_meta::sanitize_target_only_marker(r.marker_mut());
                recs.push(r);
                next_rec = targ_it.next_record()?;
            }
        }

        window_index += 1;
        let last_window = next_rec.is_none();
        let region_end = next_rec.as_ref().is_none_or(|n| {
            n.marker.chrom_idx != chrom_idx
                || opt_hap_props(&mut hap_filter, chrom_idx, n.marker.pos) != win_props
        });
        let overlap_start = if region_end {
            recs.len()
        } else if win_is_non_recomb {
            marker_count_overlap_start(&recs, |r| r.marker.pos, overlap_markers, overlap_end)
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
            win_gen_map,
            window_index,
            last_window,
            indices,
            Some(targ_gt),
            None,
            None,
        )?;

        if !region_end && overlap_start < recs.len() {
            overlap.extend(recs.drain(overlap_start..));
        }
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
        ref_it: R,
        targ_it: T,
        gen_map: Arc<GeneticMap>,
        ped: Option<Pedigree>,
        window_cm: f32,
        window_markers: usize,
        overlap_cm: f32,
        impute: bool,
        allow_strand_flip: bool,
    ) -> Result<Self> {
        Self::new_with_haploid(
            ref_it,
            targ_it,
            gen_map,
            ped,
            window_cm,
            window_markers,
            overlap_cm,
            impute,
            allow_strand_flip,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_haploid<R: RefRecordIter + 'static, T: TargetRecordIter + 'static>(
        mut ref_it: R,
        mut targ_it: T,
        gen_map: Arc<GeneticMap>,
        ped: Option<Pedigree>,
        window_cm: f32,
        window_markers: usize,
        overlap_cm: f32,
        impute: bool,
        allow_strand_flip: bool,
        haploid_ctx: Option<(HaploidRegions, SharedChromIds)>,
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
                    haploid_ctx,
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
    haploid_ctx: Option<(HaploidRegions, SharedChromIds)>,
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
        haploid_ctx,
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
                    if r_ref.marker.meta.is_some() {
                        // Preserve PLINK .bim ID so merge_panel_and_target_marker records Panel_ID if differing.
                        adj_t.marker.id = t_rec.marker.id.clone();
                        adj_t.marker.meta = None;
                    }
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
        |window_index, last_window, indices, targ_recs, ref_recs, win_gm| {
            let ref_panel = build_ref_panel(ref_recs, Arc::clone(ref_samples))?;
            let targ_gt = build_target_gt(targ_recs, Arc::clone(targ_samples))?;
            Window::new(
                Arc::clone(win_gm),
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
    /// Creates a `GlSlidingWindow` using marker-count `max_markers` and `overlap_markers`
    /// (`beagle4/vcf/VcfWindow.java`, default `50_000` / `3_000`).
    pub fn new<G: GlRecordIter + 'static>(
        gl_it: G,
        gen_map: Arc<GeneticMap>,
        ped: Option<Pedigree>,
        max_markers: usize,
        overlap_markers: usize,
    ) -> Result<Self> {
        Self::new_with_haploid(gl_it, gen_map, ped, max_markers, overlap_markers, None)
    }

    pub fn new_with_haploid<G: GlRecordIter + 'static>(
        mut gl_it: G,
        gen_map: Arc<GeneticMap>,
        ped: Option<Pedigree>,
        max_markers: usize,
        overlap_markers: usize,
        haploid_ctx: Option<(HaploidRegions, SharedChromIds)>,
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
                    haploid_ctx,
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
    haploid_ctx: Option<(HaploidRegions, SharedChromIds)>,
    tx: &crossbeam_channel::Sender<Result<Window>>,
) -> Result<()> {
    let mut hap_filter = SlidingHaploidFilter::from_opt(haploid_ctx);
    let mut next_rec = gl_it.next_record()?;
    if next_rec.is_none() {
        bail!("no GL/PL records found");
    }
    let mut overlap: Vec<GlMarkerRecord> = Vec::new();
    let mut recs: Vec<GlMarkerRecord> = Vec::with_capacity(max_markers.min(8192));
    let mut window_index = 0usize;

    while next_rec.is_some() || !overlap.is_empty() {
        let (chrom_idx, first_pos) = if let Some(first) = overlap.first() {
            (first.marker.chrom_idx, first.marker.pos)
        } else {
            let nr = next_rec.as_ref().unwrap();
            (nr.marker.chrom_idx, nr.marker.pos)
        };
        let win_props = opt_hap_props(&mut hap_filter, chrom_idx, first_pos);
        let win_is_non_recomb = win_props.is_some_and(|p| !p.recombinant);
        let win_gen_map: Arc<GeneticMap> = if win_is_non_recomb {
            Arc::new(GeneticMap::default())
        } else {
            Arc::clone(gen_map)
        };
        let overlap_end = overlap.len();
        recs.clear();
        recs.append(&mut overlap);

        while let Some(ref c) = next_rec
            && recs.len() < max_markers
            && c.marker.chrom_idx == chrom_idx
            && opt_hap_props(&mut hap_filter, chrom_idx, c.marker.pos) == win_props
        {
            let mut r = next_rec.take().unwrap();
            crate::io::vcf_meta::sanitize_target_only_marker(r.marker_mut());
            recs.push(r);
            next_rec = gl_it.next_record()?;
        }
        if let Some(last) = recs.last() {
            let last_pos = last.marker.pos;
            while let Some(ref c) = next_rec
                && c.marker.chrom_idx == chrom_idx
                && c.marker.pos == last_pos
                && opt_hap_props(&mut hap_filter, chrom_idx, c.marker.pos) == win_props
            {
                let mut r = next_rec.take().unwrap();
                crate::io::vcf_meta::sanitize_target_only_marker(r.marker_mut());
                recs.push(r);
                next_rec = gl_it.next_record()?;
            }
        }

        window_index += 1;
        let last_window = next_rec.is_none();
        let region_end = next_rec.as_ref().is_none_or(|n| {
            n.marker.chrom_idx != chrom_idx
                || opt_hap_props(&mut hap_filter, chrom_idx, n.marker.pos) != win_props
        });
        let overlap_start = if region_end || overlap_markers == 0 {
            recs.len()
        } else {
            marker_count_overlap_start(&recs, |r| r.marker.pos, overlap_markers, overlap_end)
        };

        let gl_mat = build_gl_matrix(&recs, Arc::clone(samples))?;
        let indices = MarkerIndices::target_only(overlap_end, overlap_start, recs.len())?;
        let window = Window::new(
            win_gen_map,
            window_index,
            last_window,
            indices,
            None,
            Some(gl_mat),
            None,
        )?;

        if !region_end && overlap_start < recs.len() {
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
        ref_it: R,
        gl_it: G,
        gen_map: Arc<GeneticMap>,
        ped: Option<Pedigree>,
        window_cm: f32,
        window_markers: usize,
        overlap_cm: f32,
        impute: bool,
    ) -> Result<Self> {
        Self::new_with_haploid(
            ref_it,
            gl_it,
            gen_map,
            ped,
            window_cm,
            window_markers,
            overlap_cm,
            impute,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_haploid<R: RefRecordIter + 'static, G: GlRecordIter + 'static>(
        mut ref_it: R,
        mut gl_it: G,
        gen_map: Arc<GeneticMap>,
        ped: Option<Pedigree>,
        window_cm: f32,
        window_markers: usize,
        overlap_cm: f32,
        impute: bool,
        haploid_ctx: Option<(HaploidRegions, SharedChromIds)>,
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
                    haploid_ctx,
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
    haploid_ctx: Option<(HaploidRegions, SharedChromIds)>,
    tx: &crossbeam_channel::Sender<Result<Window>>,
) -> Result<()> {
    run_ref_synced_loop(
        ref_it,
        || gl_it.next_record(),
        gen_map,
        window_cm,
        window_markers,
        overlap_cm,
        impute,
        haploid_ctx,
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
        |window_index, last_window, indices, gl_recs, ref_recs, win_gm| {
            let ref_panel = build_ref_panel(ref_recs, Arc::clone(ref_samples))?;
            let gl_matrix = build_gl_matrix(gl_recs, Arc::clone(targ_samples))?;
            Window::new(
                Arc::clone(win_gm),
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
