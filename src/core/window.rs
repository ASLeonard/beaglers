//! `MarkerIndices` and `Window` matching `beagle5/vcf/{MarkerIndices,Window}.java`.

use crate::core::genmap::GeneticMap;
use crate::core::gl::GlMatrix;
use crate::core::gt::{RefPanel, TargetGT};
use anyhow::{Result, bail};
use std::sync::Arc;

/// Window overlap boundaries and bidirectional mapping between reference and target
/// marker indices (`beagle5/vcf/MarkerIndices.java`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarkerIndices {
    pub prev_splice: usize,
    pub overlap_end: usize,
    pub overlap_start: usize,
    pub next_splice: usize,
    pub targ_to_marker: Vec<usize>,
    pub marker_to_targ: Vec<i32>,
    pub targ_prev_splice: usize,
    pub targ_overlap_end: usize,
    pub targ_overlap_start: usize,
    pub targ_next_splice: usize,
}

impl MarkerIndices {
    /// Constructs `MarkerIndices` from target membership mask `in_targ`, `overlap_end`,
    /// and `overlap_start`.
    pub fn new(in_targ: &[bool], overlap_end: usize, overlap_start: usize) -> Result<Self> {
        let n_markers = in_targ.len();
        if overlap_end > n_markers || overlap_start > n_markers {
            bail!(
                "overlap bounds ({overlap_end}, {overlap_start}) exceed n_markers ({n_markers})"
            );
        }
        let prev_splice = overlap_end >> 1;
        let next_splice = n_markers.midpoint(overlap_start);

        let mut targ_to_marker = Vec::new();
        let mut marker_to_targ = vec![-1i32; n_markers];
        for (m, &present) in in_targ.iter().enumerate() {
            if present {
                marker_to_targ[m] = targ_to_marker.len() as i32;
                targ_to_marker.push(m);
            }
        }

        let targ_prev_splice = targ_to_marker.partition_point(|&m| m < prev_splice);
        let targ_overlap_end = targ_to_marker.partition_point(|&m| m < overlap_end);
        let targ_overlap_start = targ_to_marker.partition_point(|&m| m < overlap_start);
        let targ_next_splice = targ_to_marker.partition_point(|&m| m < next_splice);

        Ok(Self {
            prev_splice,
            overlap_end,
            overlap_start,
            next_splice,
            targ_to_marker,
            marker_to_targ,
            targ_prev_splice,
            targ_overlap_end,
            targ_overlap_start,
            targ_next_splice,
        })
    }

    /// Constructs identity `MarkerIndices` when there is no separate reference panel
    /// (`MarkerIndices(int overlapEnd, int overlapStart, int nMarkers)`).
    pub fn target_only(overlap_end: usize, overlap_start: usize, n_markers: usize) -> Result<Self> {
        if overlap_end > n_markers || overlap_start > n_markers {
            bail!(
                "overlap bounds ({overlap_end}, {overlap_start}) exceed n_markers ({n_markers})"
            );
        }
        let prev_splice = overlap_end >> 1;
        let next_splice = n_markers.midpoint(overlap_start);
        let targ_to_marker: Vec<usize> = (0..n_markers).collect();
        let marker_to_targ: Vec<i32> = (0..n_markers).map(|i| i as i32).collect();

        Ok(Self {
            prev_splice,
            overlap_end,
            overlap_start,
            next_splice,
            targ_to_marker,
            marker_to_targ,
            targ_prev_splice: prev_splice,
            targ_overlap_end: overlap_end,
            targ_overlap_start: overlap_start,
            targ_next_splice: next_splice,
        })
    }

    #[inline]
    pub fn n_markers(&self) -> usize {
        self.marker_to_targ.len()
    }

    #[inline]
    pub fn n_targ_markers(&self) -> usize {
        self.targ_to_marker.len()
    }
}

/// Sliding window payload holding target (`TargetGT` and/or `GlMatrix`) and optional
/// reference panel (`RefPanel`) data (`beagle5/vcf/Window.java`).
#[derive(Debug, Clone)]
pub struct Window {
    pub gen_map: Arc<GeneticMap>,
    pub window_index: usize,
    pub last_window: bool,
    pub indices: MarkerIndices,
    pub targ_gt: Option<TargetGT>,
    pub targ_gl: Option<GlMatrix>,
    pub ref_gt: Option<RefPanel>,
    pub restrict_ref_gt: Option<RefPanel>,
}

impl Window {
    /// Creates a `Window`, automatically computing `restrict_ref_gt` when `ref_gt`
    /// and a target dataset are supplied.
    pub fn new(
        gen_map: Arc<GeneticMap>,
        window_index: usize,
        last_window: bool,
        indices: MarkerIndices,
        targ_gt: Option<TargetGT>,
        targ_gl: Option<GlMatrix>,
        ref_gt: Option<RefPanel>,
    ) -> Result<Self> {
        let targ_markers_arc = if let Some(ref gt) = targ_gt {
            if gt.n_markers() != indices.n_targ_markers() {
                bail!(
                    "targ_gt.n_markers() ({}) != indices.n_targ_markers() ({})",
                    gt.n_markers(),
                    indices.n_targ_markers()
                );
            }
            Some(gt.markers_arc().clone())
        } else if let Some(ref gl) = targ_gl {
            if gl.n_markers() != indices.n_targ_markers() {
                bail!(
                    "targ_gl.n_markers() ({}) != indices.n_targ_markers() ({})",
                    gl.n_markers(),
                    indices.n_targ_markers()
                );
            }
            Some(gl.markers_arc().clone())
        } else {
            None
        };

        let restrict_ref_gt = match (&ref_gt, targ_markers_arc) {
            (Some(r), Some(t_markers)) => {
                if r.n_markers() != indices.n_markers() {
                    bail!(
                        "ref_gt.n_markers() ({}) != indices.n_markers() ({})",
                        r.n_markers(),
                        indices.n_markers()
                    );
                }
                Some(r.restrict(t_markers, &indices.targ_to_marker)?)
            }
            (Some(r), None) => {
                if r.n_markers() != indices.n_markers() {
                    bail!(
                        "ref_gt.n_markers() ({}) != indices.n_markers() ({})",
                        r.n_markers(),
                        indices.n_markers()
                    );
                }
                None
            }
            (None, _) => None,
        };

        Ok(Self {
            gen_map,
            window_index,
            last_window,
            indices,
            targ_gt,
            targ_gl,
            ref_gt,
            restrict_ref_gt,
        })
    }

    /// Aligns overlap splice points (`prev_splice`/`next_splice` and their `targ_*` counterparts)
    /// to any region-property / PAB boundary inside the overlap interval so neither window is forced
    /// to phase/impute markers from a short stub adjacent to a decoupled PAB boundary.
    pub fn align_pab_splices(&mut self, regions: &crate::core::marker::HaploidRegions) {
        if regions.is_empty() {
            return;
        }
        let markers = if let Some(ref r) = self.ref_gt {
            r.markers()
        } else if let Some(ref t) = self.targ_gt {
            t.markers()
        } else if let Some(ref g) = self.targ_gl {
            g.markers()
        } else {
            return;
        };
        if self.indices.overlap_end > 0 {
            let new_prev = overlap_pab_splice(
                markers,
                &self.indices.marker_to_targ,
                0,
                self.indices.overlap_end,
                regions,
            );
            self.indices.prev_splice = new_prev;
            self.indices.targ_prev_splice = self
                .indices
                .targ_to_marker
                .partition_point(|&m| m < new_prev);
        }
        if !self.last_window && self.indices.overlap_start < self.indices.n_markers() {
            let new_next = overlap_pab_splice(
                markers,
                &self.indices.marker_to_targ,
                self.indices.overlap_start,
                self.indices.n_markers(),
                regions,
            );
            self.indices.next_splice = new_next;
            self.indices.targ_next_splice = self
                .indices
                .targ_to_marker
                .partition_point(|&m| m < new_next);
        }
    }

    /// Prepares `ref_gt` (and `restrict_ref_gt`) for haploid/MSY reference haplotype deduplication
    /// and female exclusion. Idempotent across repeated calls.
    pub fn prepare_haploid_ref(&mut self, regions: &crate::core::marker::HaploidRegions) -> Result<()> {
        if !regions.has_any_configured() {
            return Ok(());
        }
        let Some(ref mut ref_gt) = self.ref_gt else {
            return Ok(());
        };
        if ref_gt.is_compacted() || !regions.has_any_configured() {
            return Ok(());
        }
        let was_skip_none = !ref_gt.has_haploid_skip_mask(false) && !ref_gt.has_haploid_skip_mask(true);
        ref_gt.prepare_for_haploid(regions)?;
        let changed = ref_gt.is_compacted()
            || (was_skip_none
                && (ref_gt.has_haploid_skip_mask(false) || ref_gt.has_haploid_skip_mask(true)));
        if changed && let Some(ref cur_restrict) = self.restrict_ref_gt {
            let t_markers = cur_restrict.markers_arc().clone();
            self.restrict_ref_gt = Some(ref_gt.restrict(t_markers, &self.indices.targ_to_marker)?);
        }
        Ok(())
    }
}

fn overlap_pab_splice(
    markers: &crate::core::marker::MarkerTable,
    marker_to_targ: &[i32],
    start: usize,
    end: usize,
    regions: &crate::core::marker::HaploidRegions,
) -> usize {
    let len = end.saturating_sub(start);
    let default_off = len >> 1;
    if len <= 1 {
        return start + default_off;
    }
    let mut best_off: Option<usize> = None;
    let mut best_dist = usize::MAX;
    let mut prev_props = regions.props_at(markers.chrom_idx(start), markers.pos(start));
    for off in 1..len {
        let idx = start + off;
        let cur_props = regions.props_at(markers.chrom_idx(idx), markers.pos(idx));
        if cur_props != prev_props {
            let ok = off <= default_off || (idx..end).any(|m| marker_to_targ[m] >= 0);
            if ok {
                let dist = off.abs_diff(default_off);
                if dist < best_dist {
                    best_dist = dist;
                    best_off = Some(off);
                }
            }
        }
        prev_props = cur_props;
    }
    start + best_off.unwrap_or(default_off)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::gt::{BitArray, RefRecord};
    use crate::core::marker::MarkerTable;
    use crate::core::sample::SampleTable;

    #[test]
    fn marker_indices_splice_and_mapping() {
        // 10 ref markers, targets at [1, 3, 4, 7, 9]
        let in_targ = [false, true, false, true, true, false, false, true, false, true];
        let mi = MarkerIndices::new(&in_targ, 4, 6).unwrap();
        assert_eq!(mi.prev_splice, 2);
        assert_eq!(mi.overlap_end, 4);
        assert_eq!(mi.overlap_start, 6);
        assert_eq!(mi.next_splice, 8);
        assert_eq!(mi.targ_to_marker, vec![1, 3, 4, 7, 9]);
        assert_eq!(mi.marker_to_targ[3], 1);
        assert_eq!(mi.marker_to_targ[2], -1);
        // first target marker >= 2 is index 1 (marker 3)
        assert_eq!(mi.targ_prev_splice, 1);
        // first target marker >= 4 is index 2 (marker 4)
        assert_eq!(mi.targ_overlap_end, 2);
        // first target marker >= 6 is index 3 (marker 7)
        assert_eq!(mi.targ_overlap_start, 3);
        // first target marker >= 8 is index 4 (marker 9)
        assert_eq!(mi.targ_next_splice, 4);
    }

    #[test]
    fn window_restricts_ref_panel() {
        let mut ref_mt = MarkerTable::new();
        ref_mt.push(0, 100, -1, "m0", "A", &["G"], None).unwrap();
        ref_mt.push(0, 200, -1, "m1", "C", &["T"], None).unwrap();
        ref_mt.push(0, 300, -1, "m2", "G", &["A"], None).unwrap();
        let ref_markers = Arc::new(ref_mt);
        let targ_markers = Arc::new(ref_markers.restrict(&[0, 2]).unwrap());
        let samples = Arc::new(SampleTable::all_diploid(vec!["S1".into()]).unwrap());

        let r0 = RefRecord::dense_from_alleles(2, &[0, 1]);
        let r1 = RefRecord::dense_from_alleles(2, &[1, 1]);
        let r2 = RefRecord::dense_from_alleles(2, &[1, 0]);
        let ref_panel = RefPanel::new(ref_markers, samples.clone(), vec![r0, r1, r2]).unwrap();

        let tgt = TargetGT::new(
            targ_markers,
            samples,
            vec![0, 1, 1, 0],
            BitArray::new(2),
        )
        .unwrap();

        let mi = MarkerIndices::new(&[true, false, true], 0, 3).unwrap();
        let win = Window::new(
            Arc::new(GeneticMap::default()),
            1,
            true,
            mi,
            Some(tgt),
            None,
            Some(ref_panel),
        )
        .unwrap();

        let rr = win.restrict_ref_gt.as_ref().unwrap();
        assert_eq!(rr.n_markers(), 2);
        assert_eq!(rr.allele(1, 0), 1);
        assert_eq!(rr.allele(1, 1), 0);
    }
}
