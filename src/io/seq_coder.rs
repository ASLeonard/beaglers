//! On-the-fly `SeqCoder3` haplotype-sequence block compression for VCF/BCF reference readers,
//! matching `beagle5/bref/SeqCoder3.java` and `beagle5/vcf/RefIt.java`.

use std::collections::VecDeque;
use std::sync::Arc;

use crate::core::{BitArray, RefRecord};
use crate::io::{MarkerMeta, RefMarkerRecord, SEQ_COMPRESS_FREQ_THRESHOLD, build_ref_record_from_haps};

const MAX_NALLELES: usize = 255;

enum PendingSlot {
    Ready(RefMarkerRecord),
    SeqCoded {
        marker: MarkerMeta,
        row_idx: usize,
        missing_samples: Option<Arc<BitArray>>,
        haploid_gt_samples: Option<Arc<BitArray>>,
    },
}

/// Streaming reference-panel `SeqCoder3` compressor emitting `RefRecord::SeqCoded` blocks
/// interleaved with low-MAF `RefRecord::AlleleCoded` (and high-diversity `DenseBits`) records.
pub(crate) struct RefSeqCoder {
    n_haps: usize,
    max_n_seq: usize,
    max_seq_coded_alleles: usize,
    max_seq_coding_major_cnt: usize,
    last_chrom: Option<u16>,
    next_block_id: u32,
    hap_to_seq: Vec<u16>,
    seq_to_cnt: Vec<u32>,
    block_alleles: Vec<u8>,
    n_block_recs: usize,
    pending: Vec<PendingSlot>,
    ready_queue: VecDeque<RefMarkerRecord>,
    minor_cnt: Vec<u32>,
    minor_new_seq: Vec<u16>,
    multi_map: Vec<Vec<(u8, u16)>>,
    seq_to_first_hap: Vec<usize>,
}

impl RefSeqCoder {
    /// Creates a new `RefSeqCoder` for `n_samples` using Beagle's default `max_n_seq(n_samples)`.
    pub(crate) fn new(n_samples: usize) -> Self {
        Self::with_max_n_seq(n_samples, Self::default_max_n_seq(n_samples))
    }

    /// Creates a new `RefSeqCoder` with an explicit `max_n_seq` bound (matching `SeqCoder3`).
    pub(crate) fn with_max_n_seq(n_samples: usize, max_n_seq: usize) -> Self {
        let n_haps = n_samples.saturating_mul(2);
        let max_n_seq = max_n_seq.clamp(1, u16::MAX as usize);
        let max_seq_coded_alleles = max_n_seq.min(MAX_NALLELES);
        let max_seq_coding_major_cnt = (((n_haps as f32) * (SEQ_COMPRESS_FREQ_THRESHOLD as f32)
            - 1.0_f32) as f64)
            .floor()
            .max(0.0) as usize;
        Self {
            n_haps,
            max_n_seq,
            max_seq_coded_alleles,
            max_seq_coding_major_cnt,
            last_chrom: None,
            next_block_id: 0,
            hap_to_seq: vec![0; n_haps],
            seq_to_cnt: vec![n_haps as u32],
            block_alleles: Vec::new(),
            n_block_recs: 0,
            pending: Vec::new(),
            ready_queue: VecDeque::new(),
            minor_cnt: vec![0; max_n_seq],
            minor_new_seq: vec![0; max_n_seq],
            multi_map: Vec::new(),
            seq_to_first_hap: Vec::with_capacity(max_n_seq),
        }
    }

    /// Exact port of `beagle5/bref/SeqCoder3.java:defaultMaxNSeq`.
    pub(crate) fn default_max_n_seq(n_samples: usize) -> usize {
        if n_samples <= 1 {
            return 3;
        }
        let exponent = 2.0 * (n_samples as f64).log10() + 1.0;
        let max_n_seq = 2.0_f64.powf(exponent).floor();
        if !max_n_seq.is_finite() || max_n_seq >= (u16::MAX as f64) {
            u16::MAX as usize
        } else {
            (max_n_seq as usize).max(3)
        }
    }

    #[inline]
    pub(crate) fn pop_ready(&mut self) -> Option<RefMarkerRecord> {
        self.ready_queue.pop_front()
    }

    /// Compresses or buffers one marker record, flushing the active block on chromosome changes
    /// or when adding the marker would exceed `max_n_seq` distinct haplotype sequences.
    #[cfg(test)]
    pub(crate) fn push_marker(&mut self, marker: MarkerMeta, counts: &[usize], haps: &[u8]) {
        self.push_marker_with_missing(marker, counts, haps, None);
    }

    /// Like [`Self::push_marker`], preserving optional MSY female/unknown missing sample flags.
    pub(crate) fn push_marker_with_flags(
        &mut self,
        marker: MarkerMeta,
        counts: &[usize],
        haps: &[u8],
        missing_samples: Option<Arc<BitArray>>,
        haploid_gt_samples: Option<Arc<BitArray>>,
    ) {
        debug_assert_eq!(haps.len(), self.n_haps);
        if self.last_chrom.is_some_and(|c| c != marker.chrom_idx) {
            self.flush();
        }
        self.last_chrom = Some(marker.chrom_idx);

        let n_alleles = counts.len();
        let mut major_allele = 0usize;
        for a in 1..n_alleles {
            if counts[a] > counts[major_allele] {
                major_allele = a;
            }
        }
        let major_cnt = counts[major_allele];

        if self.n_haps > 0
            && n_alleles >= 2
            && n_alleles <= self.max_seq_coded_alleles
            && major_cnt <= self.max_seq_coding_major_cnt
        {
            if !self.try_add(n_alleles, major_allele as u8, haps) {
                self.flush();
                let ok = self.try_add(n_alleles, major_allele as u8, haps);
                if !ok {
                    // Single marker alone somehow exceeded max_n_seq (can only happen if
                    // max_n_seq < n_alleles, guarded above, or defensive fallback).
                    let record = build_ref_record_from_haps(n_alleles, counts, haps);
                    self.push_ready_preserving_order(RefMarkerRecord {
                        marker,
                        record,
                        missing_samples,
                        haploid_gt_samples,
                    });
                    return;
                }
            }
            let row_idx = self.n_block_recs - 1;
            self.pending.push(PendingSlot::SeqCoded {
                marker,
                row_idx,
                missing_samples,
                haploid_gt_samples,
            });
        } else {
            let record = build_ref_record_from_haps(n_alleles, counts, haps);
            self.push_ready_preserving_order(RefMarkerRecord {
                marker,
                record,
                missing_samples,
                haploid_gt_samples,
            });
        }
    }

    /// Like [`Self::push_marker`], preserving optional MSY female/unknown missing sample flags.
    #[cfg(test)]
    pub(crate) fn push_marker_with_missing(
        &mut self,
        marker: MarkerMeta,
        counts: &[usize],
        haps: &[u8],
        missing_samples: Option<Arc<BitArray>>,
    ) {
        self.push_marker_with_flags(marker, counts, haps, missing_samples, None);
    }

    /// Flushes any buffered block records at EOF.
    pub(crate) fn finish(&mut self) {
        self.flush();
    }

    fn push_ready_preserving_order(&mut self, rec: RefMarkerRecord) {
        if self.n_block_recs == 0 && self.pending.is_empty() {
            self.ready_queue.push_back(rec);
        } else {
            self.pending.push(PendingSlot::Ready(rec));
        }
    }

    fn try_add(&mut self, n_alleles: usize, major_allele: u8, haps: &[u8]) -> bool {
        if n_alleles == 2 {
            self.try_add_biallelic(major_allele, haps)
        } else {
            self.try_add_multiallelic(major_allele, haps)
        }
    }

    fn try_add_biallelic(&mut self, major_allele: u8, haps: &[u8]) -> bool {
        let minor_allele = 1 - major_allele;
        let n_start_seq = self.seq_to_cnt.len();
        self.minor_cnt[..n_start_seq].fill(0);
        for (h, &al) in haps.iter().enumerate() {
            if al == minor_allele {
                self.minor_cnt[self.hap_to_seq[h] as usize] += 1;
            }
        }

        let mut next_seq = n_start_seq;
        for s in 0..n_start_seq {
            let mc = self.minor_cnt[s];
            if mc > 0 && mc < self.seq_to_cnt[s] {
                self.minor_new_seq[s] = next_seq as u16;
                next_seq += 1;
            } else {
                self.minor_new_seq[s] = s as u16;
            }
        }
        if next_seq > self.max_n_seq {
            return false;
        }

        self.seq_to_cnt.resize(next_seq, 0);
        for (h, &al) in haps.iter().enumerate() {
            if al == minor_allele {
                let old_seq = self.hap_to_seq[h] as usize;
                let new_seq = self.minor_new_seq[old_seq];
                if (new_seq as usize) != old_seq {
                    self.hap_to_seq[h] = new_seq;
                    self.seq_to_cnt[old_seq] -= 1;
                    self.seq_to_cnt[new_seq as usize] += 1;
                }
            }
        }

        self.block_alleles.extend_from_slice(haps);
        self.n_block_recs += 1;
        true
    }

    fn try_add_multiallelic(&mut self, major_allele: u8, haps: &[u8]) -> bool {
        let n_start_seq = self.seq_to_cnt.len();
        if self.multi_map.len() < n_start_seq {
            self.multi_map.resize_with(n_start_seq, Vec::new);
        }
        for slot in self.multi_map.iter_mut().take(n_start_seq) {
            slot.clear();
        }
        self.minor_cnt[..n_start_seq].fill(0);

        let mut next_seq = n_start_seq;
        for (h, &al) in haps.iter().enumerate() {
            if al == major_allele {
                continue;
            }
            let s = self.hap_to_seq[h] as usize;
            self.minor_cnt[s] += 1;
            let map = &mut self.multi_map[s];
            if map.is_empty() {
                map.push((al, s as u16));
            } else if !map.iter().any(|&(a, _)| a == al) {
                map.push((al, next_seq as u16));
                next_seq += 1;
            }
        }

        for s in 0..n_start_seq {
            if self.minor_cnt[s] < self.seq_to_cnt[s] && !self.multi_map[s].is_empty() {
                // Sequence `s` retains `major_allele`; reassign first minor allele to a fresh seq.
                self.multi_map[s][0].1 = next_seq as u16;
                next_seq += 1;
            }
        }
        if next_seq > self.max_n_seq {
            return false;
        }

        self.seq_to_cnt.resize(next_seq, 0);
        for (h, &al) in haps.iter().enumerate() {
            if al == major_allele {
                continue;
            }
            let old_seq = self.hap_to_seq[h] as usize;
            let new_seq = self.multi_map[old_seq]
                .iter()
                .find_map(|&(a, ns)| (a == al).then_some(ns))
                .expect("non-major allele must appear in multi_map");
            if (new_seq as usize) != old_seq {
                self.hap_to_seq[h] = new_seq;
                self.seq_to_cnt[old_seq] -= 1;
                self.seq_to_cnt[new_seq as usize] += 1;
            }
        }

        self.block_alleles.extend_from_slice(haps);
        self.n_block_recs += 1;
        true
    }

    fn flush(&mut self) {
        if self.n_block_recs == 0 {
            for slot in self.pending.drain(..) {
                match slot {
                    PendingSlot::Ready(rec) => self.ready_queue.push_back(rec),
                    PendingSlot::SeqCoded { .. } => unreachable!("n_block_recs == 0"),
                }
            }
            return;
        }

        let n_seq = self.seq_to_cnt.len();
        self.seq_to_first_hap.clear();
        self.seq_to_first_hap.resize(n_seq, usize::MAX);
        let mut remaining = n_seq;
        for (h, &s) in self.hap_to_seq.iter().enumerate() {
            let su = s as usize;
            if self.seq_to_first_hap[su] == usize::MAX {
                self.seq_to_first_hap[su] = h;
                remaining -= 1;
                if remaining == 0 {
                    break;
                }
            }
        }
        debug_assert_eq!(remaining, 0, "every sequence in active block must be populated");

        let shared_hap_to_seq: Arc<[u16]> = Arc::from(self.hap_to_seq.as_slice());
        let block_id = self.next_block_id;
        self.next_block_id = self.next_block_id.wrapping_add(1);

        let n_haps = self.n_haps;
        let block_alleles = &self.block_alleles;
        let first_haps = &self.seq_to_first_hap;

        for slot in self.pending.drain(..) {
            match slot {
                PendingSlot::Ready(rec) => self.ready_queue.push_back(rec),
                PendingSlot::SeqCoded {
                    marker,
                    row_idx,
                    missing_samples,
                    haploid_gt_samples,
                } => {
                    let row = &block_alleles[row_idx * n_haps..(row_idx + 1) * n_haps];
                    let seq_to_allele: Box<[u8]> = first_haps.iter().map(|&h| row[h]).collect();
                    self.ready_queue.push_back(RefMarkerRecord {
                        marker,
                        record: RefRecord::SeqCoded {
                            block_id,
                            hap_to_seq: Arc::clone(&shared_hap_to_seq),
                            seq_to_allele,
                        },
                        missing_samples,
                        haploid_gt_samples,
                    });
                }
            }
        }

        self.block_alleles.clear();
        self.n_block_recs = 0;
        self.hap_to_seq.fill(0);
        self.seq_to_cnt.clear();
        self.seq_to_cnt.push(n_haps as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(chrom_idx: u16, pos: u32, n_alleles: u16) -> MarkerMeta {
        let alleles = match n_alleles {
            1 => "A\t.".to_owned(),
            2 => "A\tG".to_owned(),
            3 => "A\tG,T".to_owned(),
            _ => "A\tG,T,C".to_owned(),
        };
        MarkerMeta {
            chrom_idx,
            pos,
            end_pos: -1,
            id: format!("m{pos}"),
            alleles,
            n_alleles,
            meta: None,
        }
    }

    fn counts_for(n_alleles: usize, haps: &[u8]) -> Vec<usize> {
        let mut counts = vec![0usize; n_alleles];
        for &a in haps {
            counts[a as usize] += 1;
        }
        counts
    }

    fn drain_all(coder: &mut RefSeqCoder) -> Vec<RefMarkerRecord> {
        let mut out = Vec::new();
        while let Some(r) = coder.pop_ready() {
            out.push(r);
        }
        out
    }

    #[test]
    fn default_max_n_seq_matches_java_seqcoder3() {
        assert_eq!(RefSeqCoder::default_max_n_seq(1), 3);
        assert_eq!(RefSeqCoder::default_max_n_seq(120), 35);
        assert_eq!(RefSeqCoder::default_max_n_seq(166), 43);
        assert_eq!(RefSeqCoder::default_max_n_seq(10_000), 512);
        assert_eq!(RefSeqCoder::default_max_n_seq(100_000), 2048);
        assert_eq!(RefSeqCoder::new(200).max_seq_coding_major_cnt, 397);
        assert_eq!(RefSeqCoder::new(166).max_seq_coding_major_cnt, 329);
    }

    #[test]
    fn roundtrip_biallelic_multiallelic_flushes_and_interleaved_rare() {
        let n_samples = 6; // 12 haps; threshold = floor(12 * 0.995 - 1) = 10 -> <=2 minor copies stays AlleleCoded? Wait: major <= 10 -> >=2 minor copies SeqCoded!
        let mut coder = RefSeqCoder::with_max_n_seq(n_samples, 5);
        let raw_markers: Vec<(u16, u32, usize, Vec<u8>)> = vec![
            (0, 100, 2, vec![0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1]), // SeqCoded block 0 (2 seqs)
            (0, 200, 2, vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]), // rare AlleleCoded (major=11 > 10)
            (0, 300, 3, vec![0, 2, 1, 1, 0, 2, 1, 0, 0, 2, 1, 2]), // multiallelic SeqCoded (splits >2)
            (0, 400, 2, vec![1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]), // exceeds max_n_seq=5 -> flushes block 0, starts block 1
            (1, 100, 2, vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]), // chrom change -> flushes block 1, starts block 2
            (1, 200, 1, vec![0; 12]),                              // monomorphic -> AlleleCoded
        ];

        let mut emitted = Vec::new();
        for (chr, pos, na, haps) in &raw_markers {
            let counts = counts_for(*na, haps);
            coder.push_marker(meta(*chr, *pos, *na as u16), &counts, haps);
            emitted.extend(drain_all(&mut coder));
        }
        coder.finish();
        emitted.extend(drain_all(&mut coder));

        assert_eq!(emitted.len(), raw_markers.len());
        assert!(matches!(emitted[0].record, RefRecord::SeqCoded { block_id: 0, .. }));
        assert!(matches!(emitted[1].record, RefRecord::AlleleCoded { .. }));
        assert!(matches!(emitted[2].record, RefRecord::SeqCoded { block_id: 0, .. }));
        assert!(matches!(emitted[3].record, RefRecord::SeqCoded { block_id: 1, .. }));
        assert!(matches!(emitted[4].record, RefRecord::SeqCoded { block_id: 2, .. }));
        assert!(matches!(emitted[5].record, RefRecord::AlleleCoded { .. }));

        for (i, ((_, pos, _, haps), rec)) in raw_markers.iter().zip(emitted.iter()).enumerate() {
            assert_eq!(rec.marker.pos, *pos);
            for (h, &expected) in haps.iter().enumerate() {
                assert_eq!(rec.record.allele(h), expected, "marker {i} hap {h}");
            }
        }
    }

    #[test]
    fn multiallelic_without_major_allele_in_existing_seq() {
        let mut coder = RefSeqCoder::with_max_n_seq(4, 10);
        // First marker puts haps 0..4 in seq 0 (all allele 0) and 4..8 in seq 1 (all allele 1).
        let m0 = vec![0, 0, 0, 0, 1, 1, 1, 1];
        // Second marker has major=0, and in seq 1 (haps 4..8) there are NO allele 0s (only 1 and 2).
        let m1 = vec![0, 0, 0, 0, 1, 1, 2, 2];
        for (pos, (na, haps)) in [(10, (2, &m0)), (20, (3, &m1))] {
            let counts = counts_for(na, haps);
            coder.push_marker(meta(0, pos, na as u16), &counts, haps);
        }
        coder.finish();
        let emitted = drain_all(&mut coder);
        assert_eq!(emitted.len(), 2);
        for (h, &exp) in m0.iter().enumerate() {
            assert_eq!(emitted[0].record.allele(h), exp);
        }
        for (h, &exp) in m1.iter().enumerate() {
            assert_eq!(emitted[1].record.allele(h), exp);
        }
    }
}
