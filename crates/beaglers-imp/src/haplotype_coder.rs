//! Haplotype allele-sequence indexing within a cluster interval,
//! matching `beagle5/imp/HaplotypeCoder.java`.

use anyhow::{Result, bail};
use beaglers_core::{HaplotypeMatrix, RefPanel, RefRecord};
use std::sync::Arc;

/// Bit-width-adaptive packed sequence ID array (`0..n_seqs`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackedSeqs {
    U8(Box<[u8]>),
    U16(Box<[u16]>),
    U32(Box<[u32]>),
}

impl PackedSeqs {
    /// Packs a slice of `u32` sequence IDs strictly smaller than `n_seqs`.
    pub fn from_u32_slice(vals: &[u32], n_seqs: usize) -> Self {
        if n_seqs <= (u8::MAX as usize) + 1 {
            let data: Vec<u8> = vals.iter().map(|&v| v as u8).collect();
            Self::U8(data.into_boxed_slice())
        } else if n_seqs <= (u16::MAX as usize) + 1 {
            let data: Vec<u16> = vals.iter().map(|&v| v as u16).collect();
            Self::U16(data.into_boxed_slice())
        } else {
            Self::U32(vals.to_vec().into_boxed_slice())
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::U8(d) => d.len(),
            Self::U16(d) => d.len(),
            Self::U32(d) => d.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn get(&self, idx: usize) -> usize {
        match self {
            Self::U8(d) => d[idx] as usize,
            Self::U16(d) => d[idx] as usize,
            Self::U32(d) => d[idx] as usize,
        }
    }
}

/// Maps haplotype index `0..(n_ref_haps + n_targ_haps)` to cluster sequence index `0..n_seqs`.
///
/// Sequence `0` is reserved for reference haplotypes carrying a sequence not present in any
/// target haplotype; `1..n_seqs` index distinct target haplotype sequences.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClusterSeqs {
    SeqCodedRef {
        ref_hap_to_seq: Arc<[u16]>,
        seq1_to_seq2: Box<[u32]>,
        targ_seqs: PackedSeqs,
        n_ref_haps: usize,
        n_haps: usize,
        n_seqs: usize,
    },
    Direct {
        seqs: PackedSeqs,
        n_seqs: usize,
    },
}

impl ClusterSeqs {
    #[inline]
    pub fn get(&self, hap: usize) -> usize {
        match self {
            Self::SeqCodedRef {
                ref_hap_to_seq,
                seq1_to_seq2,
                targ_seqs,
                n_ref_haps,
                ..
            } => {
                if hap < *n_ref_haps {
                    seq1_to_seq2[ref_hap_to_seq[hap] as usize] as usize
                } else {
                    targ_seqs.get(hap - *n_ref_haps)
                }
            }
            Self::Direct { seqs, .. } => seqs.get(hap),
        }
    }

    #[inline]
    pub fn n_seqs(&self) -> usize {
        match self {
            Self::SeqCodedRef { n_seqs, .. } | Self::Direct { n_seqs, .. } => *n_seqs,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::SeqCodedRef { n_haps, .. } => *n_haps,
            Self::Direct { seqs, .. } => seqs.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Reusable scratch buffers for `HaplotypeCoder` to avoid per-cluster allocations.
#[derive(Debug, Default)]
pub struct HaplotypeCoderScratch {
    seq_map_buf: Vec<u32>,
    seq_map_offsets: Vec<usize>,
    targ_hap_to_seq: Vec<u32>,
    coded_ref_hap: Vec<u32>,
    seq1_to_seq2: Vec<u32>,
    combined: Vec<u32>,
}

/// Indexes observed allele sequences across reference and target haplotypes in a marker interval
/// (`beagle5/imp/HaplotypeCoder.java`).
pub struct HaplotypeCoder<'a> {
    n_ref_haps: usize,
    n_targ_haps: usize,
    n_haps: usize,
    restrict_ref: &'a RefPanel,
    phased_targ: &'a HaplotypeMatrix,
}

impl<'a> HaplotypeCoder<'a> {
    pub fn new(restrict_ref: &'a RefPanel, phased_targ: &'a HaplotypeMatrix) -> Result<Self> {
        if !restrict_ref.markers().same_markers(phased_targ.markers()) {
            bail!("HaplotypeCoder: inconsistent markers between restrict_ref and phased_targ");
        }
        let n_ref_haps = restrict_ref.n_haps();
        let n_targ_haps = phased_targ.n_haps();
        Ok(Self {
            n_ref_haps,
            n_targ_haps,
            n_haps: n_ref_haps + n_targ_haps,
            restrict_ref,
            phased_targ,
        })
    }

    #[inline]
    pub fn ref_panel(&self) -> &'a RefPanel {
        self.restrict_ref
    }

    #[inline]
    pub fn targ_haps(&self) -> &'a HaplotypeMatrix {
        self.phased_targ
    }

    /// Indexes haplotype sequences on `[start, end)`.
    pub fn run(&self, start: usize, end: usize) -> Result<ClusterSeqs> {
        let mut scratch = HaplotypeCoderScratch::default();
        self.run_with_scratch(start, end, &mut scratch)
    }

    /// Indexes haplotype sequences on `[start, end)` reusing `scratch`.
    pub fn run_with_scratch(
        &self,
        start: usize,
        end: usize,
        scratch: &mut HaplotypeCoderScratch,
    ) -> Result<ClusterSeqs> {
        if start >= end {
            bail!("HaplotypeCoder::run: start ({start}) >= end ({end})");
        }
        if end > self.restrict_ref.n_markers() {
            bail!(
                "HaplotypeCoder::run: end ({end}) > n_markers ({})",
                self.restrict_ref.n_markers()
            );
        }
        if is_hap_coded(self.restrict_ref, start, end) {
            Ok(self.code_seq_coded_ref(start, end, scratch))
        } else {
            Ok(self.code_seq(start, end, scratch))
        }
    }

    fn code_targ(&self, start: usize, end: usize, scratch: &mut HaplotypeCoderScratch) -> usize {
        let len = end - start;
        scratch.targ_hap_to_seq.clear();
        scratch.targ_hap_to_seq.resize(self.n_targ_haps, 1);
        scratch.seq_map_buf.clear();
        scratch.seq_map_offsets.clear();

        let markers = self.restrict_ref.markers();
        let mut seq_cnt = 2usize;
        for j in 0..len {
            let m = start + j;
            let n_alleles = markers.n_alleles(m) as usize;
            let map_off = scratch.seq_map_buf.len();
            scratch.seq_map_offsets.push(map_off);
            let map_len = seq_cnt * n_alleles;
            scratch.seq_map_buf.resize(map_off + map_len, 0);
            let map_slice = &mut scratch.seq_map_buf[map_off..map_off + map_len];

            seq_cnt = 1;
            for (h, cur) in scratch.targ_hap_to_seq.iter_mut().enumerate() {
                let al = self.phased_targ.allele(m, h) as usize;
                let idx = n_alleles * (*cur as usize) + al;
                if map_slice[idx] == 0 {
                    map_slice[idx] = seq_cnt as u32;
                    seq_cnt += 1;
                }
                *cur = map_slice[idx];
            }
        }
        seq_cnt
    }

    fn code_seq_coded_ref(
        &self,
        start: usize,
        end: usize,
        scratch: &mut HaplotypeCoderScratch,
    ) -> ClusterSeqs {
        let seq_cnt = self.code_targ(start, end, scratch);
        let len = end - start;
        let markers = self.restrict_ref.markers();
        let RefRecord::SeqCoded {
            hap_to_seq: ref_hap_to_seq,
            seq_to_allele: first_s2a,
            ..
        } = self.restrict_ref.record(start)
        else {
            unreachable!("checked by is_hap_coded");
        };

        scratch.seq1_to_seq2.clear();
        scratch.seq1_to_seq2.resize(first_s2a.len(), 1);

        for j in 0..len {
            let m = start + j;
            let n_alleles = markers.n_alleles(m) as usize;
            let RefRecord::SeqCoded { seq_to_allele, .. } = self.restrict_ref.record(m) else {
                unreachable!("checked by is_hap_coded");
            };
            let map_off = scratch.seq_map_offsets[j];
            let map_slice = &scratch.seq_map_buf[map_off..];
            for s in 0..scratch.seq1_to_seq2.len() {
                let cur = scratch.seq1_to_seq2[s];
                if cur > 0 {
                    let index = (cur as usize) * n_alleles + (seq_to_allele[s] as usize);
                    scratch.seq1_to_seq2[s] = map_slice[index];
                }
            }
        }

        ClusterSeqs::SeqCodedRef {
            ref_hap_to_seq: Arc::clone(ref_hap_to_seq),
            seq1_to_seq2: scratch.seq1_to_seq2.clone().into_boxed_slice(),
            targ_seqs: PackedSeqs::from_u32_slice(&scratch.targ_hap_to_seq, seq_cnt),
            n_ref_haps: self.n_ref_haps,
            n_haps: self.n_haps,
            n_seqs: seq_cnt,
        }
    }

    fn code_seq(
        &self,
        start: usize,
        end: usize,
        scratch: &mut HaplotypeCoderScratch,
    ) -> ClusterSeqs {
        let seq_cnt = self.code_targ(start, end, scratch);
        let len = end - start;
        let markers = self.restrict_ref.markers();

        scratch.coded_ref_hap.clear();
        scratch.coded_ref_hap.resize(self.n_ref_haps, 1);

        for j in 0..len {
            let m = start + j;
            let n_alleles = markers.n_alleles(m) as usize;
            let map_off = scratch.seq_map_offsets[j];
            let map_slice = &scratch.seq_map_buf[map_off..];
            for (h, cur) in scratch.coded_ref_hap.iter_mut().enumerate() {
                if *cur > 0 {
                    let index = (*cur as usize) * n_alleles + (self.restrict_ref.allele(m, h) as usize);
                    *cur = map_slice[index];
                }
            }
        }

        scratch.combined.clear();
        scratch.combined.reserve(self.n_haps);
        scratch.combined.extend_from_slice(&scratch.coded_ref_hap);
        scratch.combined.extend_from_slice(&scratch.targ_hap_to_seq);

        ClusterSeqs::Direct {
            seqs: PackedSeqs::from_u32_slice(&scratch.combined, seq_cnt),
            n_seqs: seq_cnt,
        }
    }
}

fn is_hap_coded(ref_panel: &RefPanel, start: usize, end: usize) -> bool {
    let RefRecord::SeqCoded {
        block_id: b0,
        hap_to_seq: h0,
        ..
    } = ref_panel.record(start)
    else {
        return false;
    };
    for m in (start + 1)..end {
        let RefRecord::SeqCoded {
            block_id: bm,
            hap_to_seq: hm,
            ..
        } = ref_panel.record(m)
        else {
            return false;
        };
        if bm != b0 || (!Arc::ptr_eq(h0, hm) && h0.as_ref() != hm.as_ref()) {
            return false;
        }
    }
    true
}
