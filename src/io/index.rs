//! Streaming on-the-fly `.tbi` (Tabix v1) and `.csi` (CSI v1) index builders
//! for ordered BGZF-compressed VCF and BCF output.

use anyhow::{Context, Result};
use crate::core::ChromIds;
use crate::io::bgzip::{
    AsyncStreamWriter, BGZF_MAX_BLOCK_SIZE, BgzfCompressor, BgzfLevel, BgzipWriter,
    append_slice_as_bgzf, flush_stage_as_bgzf, new_bgzf_compressor,
};
use crate::io::direct_io::{DirectBufWriter, IoOptions};
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const CSI_MIN_SHIFT: i32 = 14;
const CSI_DEPTH: i32 = 6;
const CSI_PSEUDO_BIN_D6: u32 = 299_594;
const TBI_PSEUDO_BIN: u32 = 37_450;
const TBI_MAX_END: u32 = 1 << 29;

/// Output genomic index format produced alongside BGZF `.vcf.gz` or `.bcf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexFormat {
    /// Tabix v1 (`.tbi`) for BGZF VCF; auto-upgrades to `VcfCsi` if any end coord `> 2^29`.
    Tbi,
    /// CSI v1 (`.csi`) for BGZF VCF (with 28-byte Tabix aux metadata + sequence names).
    VcfCsi,
    /// CSI v1 (`.csi`) for BCF (`l_aux = 0`; `n_ref` equals BCF header contig count).
    BcfCsi,
}

/// Per-record coordinate and BGZF-relative virtual-offset metadata captured during encoding.
#[derive(Debug, Clone, Copy)]
pub struct SiteIndexRecord {
    pub chrom_idx: u16,
    /// 1-based VCF/BCF coordinate (`POS`).
    pub pos: u32,
    /// Reference allele span (`>= 1`).
    pub rlen: u32,
    /// Compressed byte offset relative to the start of the enclosing emitted BGZF chunk.
    pub rel_coffset: u64,
    /// Uncompressed offset within the starting BGZF block (`< BGZF_MAX_BLOCK_SIZE`).
    pub uoffset: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Chunk {
    beg: u64,
    end: u64,
}

#[derive(Debug, Clone, Copy)]
struct PendingSite {
    contig_slot: usize,
    chrom_idx: u16,
    pos: u32,
    beg: u32,
    end: u32,
    start_voff: u64,
}

#[derive(Debug, Default)]
struct ContigAccum {
    name: String,
    bins: BTreeMap<u32, Vec<Chunk>>,
    ioff: Vec<u64>,
    beg_voff: u64,
    end_voff: u64,
    n_mapped: u64,
    completed: bool,
}

impl ContigAccum {
    fn new(name: String) -> Self {
        Self {
            name,
            bins: BTreeMap::new(),
            ioff: Vec::new(),
            beg_voff: 0,
            end_voff: 0,
            n_mapped: 0,
            completed: false,
        }
    }

    fn push_interval(&mut self, beg: u32, end: u32, start_voff: u64, end_voff: u64) {
        if self.n_mapped == 0 {
            self.beg_voff = start_voff;
        }
        self.end_voff = end_voff;
        self.n_mapped += 1;

        let bin = reg2bin_depth6(beg, end);
        let chunks = self.bins.entry(bin).or_default();
        if let Some(last) = chunks.last_mut()
            && (last.end == start_voff || (start_voff >> 16) <= (last.end >> 16))
        {
            if end_voff > last.end {
                last.end = end_voff;
            }
        } else {
            chunks.push(Chunk {
                beg: start_voff,
                end: end_voff,
            });
        }

        let k_start = (beg >> CSI_MIN_SHIFT) as usize;
        let k_end = ((end - 1) >> CSI_MIN_SHIFT) as usize;
        if self.ioff.len() <= k_end {
            self.ioff.resize(k_end + 1, 0);
        }
        for slot in &mut self.ioff[k_start..=k_end] {
            if *slot == 0 || start_voff < *slot {
                *slot = start_voff;
            }
        }
    }

    fn finalize_linear_index(&mut self) {
        for i in 1..self.ioff.len() {
            if self.ioff[i] < self.ioff[i - 1] {
                self.ioff[i] = self.ioff[i - 1];
            }
        }
    }
}

/// Computes the HTSlib CSI bin for `[beg, end)` at `min_shift = 14, depth = 6`.
#[inline]
pub fn reg2bin_depth6(beg: u32, mut end: u32) -> u32 {
    if end <= beg {
        end = beg.saturating_add(1);
    }
    let last = end - 1;
    let mut t = 37_449u32; // ((1 << 18) - 1) / 7
    let mut shift = CSI_MIN_SHIFT as u32; // 14
    for l in (1..=6u32).rev() {
        if (beg >> shift) == (last >> shift) {
            return t + (beg >> shift);
        }
        t -= 1u32 << (3 * (l - 1));
        shift += 3;
    }
    0
}

#[inline]
fn csi_bin_first_slot_d6(bin: u32) -> usize {
    if bin >= 37_449 {
        (bin - 37_449) as usize
    } else if bin >= 4_681 {
        ((bin - 4_681) as usize) << 3
    } else if bin >= 585 {
        ((bin - 585) as usize) << 6
    } else if bin >= 73 {
        ((bin - 73) as usize) << 9
    } else if bin >= 9 {
        ((bin - 9) as usize) << 12
    } else if bin >= 1 {
        ((bin - 1) as usize) << 15
    } else {
        0
    }
}

#[inline]
fn depth6_to_depth5_bin(bin6: u32) -> u32 {
    if bin6 >= 37_449 {
        4_681 + (bin6 - 37_449)
    } else if bin6 >= 4_681 {
        585 + (bin6 - 4_681)
    } else if bin6 >= 585 {
        73 + (bin6 - 585)
    } else if bin6 >= 73 {
        9 + (bin6 - 73)
    } else if bin6 >= 9 {
        1 + (bin6 - 9)
    } else {
        0
    }
}

fn push_merged_chunks(dst: &mut Vec<Chunk>, incoming: &[Chunk]) {
    let mut sorted;
    let slice = if dst.is_empty() {
        incoming
    } else {
        sorted = Vec::with_capacity(dst.len() + incoming.len());
        sorted.extend_from_slice(dst);
        sorted.extend_from_slice(incoming);
        sorted.sort_unstable_by_key(|c| (c.beg, c.end));
        dst.clear();
        for c in sorted {
            if let Some(last) = dst.last_mut()
                && (last.end == c.beg || (c.beg >> 16) <= (last.end >> 16))
            {
                if c.end > last.end {
                    last.end = c.end;
                }
            } else {
                dst.push(c);
            }
        }
        return;
    };
    for &c in slice {
        if let Some(last) = dst.last_mut()
            && (last.end == c.beg || (c.beg >> 16) <= (last.end >> 16))
        {
            if c.end > last.end {
                last.end = c.end;
            }
        } else {
            dst.push(c);
        }
    }
}

/// Incremental `.tbi` / `.csi` builder fed strictly in output file order.
pub struct StreamingIndexBuilder {
    format: IndexFormat,
    contigs: Vec<ContigAccum>,
    chrom_to_slot: FxHashMap<u16, usize>,
    prev_site: Option<PendingSite>,
    max_end: u32,
    disabled_unsorted: bool,
}

impl StreamingIndexBuilder {
    /// Creates a new index builder. For `IndexFormat::BcfCsi`, `n_header_contigs`
    /// sets the fixed number of header `##contig` entries.
    pub fn new(format: IndexFormat, n_header_contigs: usize) -> Self {
        let mut contigs = Vec::new();
        let mut chrom_to_slot = FxHashMap::default();
        if format == IndexFormat::BcfCsi && n_header_contigs > 0 {
            contigs.reserve(n_header_contigs);
            for idx in 0..n_header_contigs {
                let cidx = idx as u16;
                chrom_to_slot.insert(cidx, idx);
                contigs.push(ContigAccum::new(String::new()));
            }
        }
        Self {
            format,
            contigs,
            chrom_to_slot,
            prev_site: None,
            max_end: 0,
            disabled_unsorted: false,
        }
    }

    /// Returns `true` if indexing has been disabled due to out-of-order input records.
    #[inline]
    pub fn is_disabled(&self) -> bool {
        self.disabled_unsorted
    }

    /// Registers one written record at its exact starting BGZF virtual offset
    /// `(coffset << 16) | (uoffset as u64)`.
    pub fn push_site(
        &mut self,
        chrom_idx: u16,
        chrom_name: &str,
        pos_1based: u32,
        rlen: u32,
        start_voff: u64,
    ) {
        if self.disabled_unsorted {
            return;
        }
        let span = rlen.max(1);
        let beg = pos_1based.saturating_sub(1);
        let end = beg.saturating_add(span);
        if end > self.max_end {
            self.max_end = end;
        }

        if let Some(prev) = self.prev_site {
            if prev.chrom_idx == chrom_idx {
                if pos_1based < prev.pos {
                    log::warn!(
                        "Disabling on-the-fly index generation: unsorted coordinates on '{}' ({} < {})",
                        chrom_name,
                        pos_1based,
                        prev.pos
                    );
                    self.disabled_unsorted = true;
                    self.prev_site = None;
                    return;
                }
            } else {
                if self.format == IndexFormat::BcfCsi && chrom_idx < prev.chrom_idx {
                    log::warn!(
                        "Disabling on-the-fly BCF CSI index generation: contig '{}' (rid={}) follows rid={}",
                        chrom_name,
                        chrom_idx,
                        prev.chrom_idx
                    );
                    self.disabled_unsorted = true;
                    self.prev_site = None;
                    return;
                }
                if let Some(&existing_slot) = self.chrom_to_slot.get(&chrom_idx)
                    && self.contigs[existing_slot].completed
                {
                    log::warn!(
                        "Disabling on-the-fly index generation: contig '{}' appears non-contiguously",
                        chrom_name
                    );
                    self.disabled_unsorted = true;
                    self.prev_site = None;
                    return;
                }
                self.contigs[prev.contig_slot].completed = true;
            }
        }

        let contig_slot = if let Some(&slot) = self.chrom_to_slot.get(&chrom_idx) {
            if self.contigs[slot].name.is_empty() && !chrom_name.is_empty() {
                self.contigs[slot].name = chrom_name.to_owned();
            }
            slot
        } else {
            let slot = self.contigs.len();
            self.chrom_to_slot.insert(chrom_idx, slot);
            self.contigs
                .push(ContigAccum::new(chrom_name.to_owned()));
            slot
        };

        if let Some(prev) = self.prev_site.replace(PendingSite {
            contig_slot,
            chrom_idx,
            pos: pos_1based,
            beg,
            end,
            start_voff,
        }) {
            self.contigs[prev.contig_slot].push_interval(
                prev.beg,
                prev.end,
                prev.start_voff,
                start_voff,
            );
        }
    }

    /// Finalizes pending state and writes the BGZF-compressed `.tbi` or `.csi` file.
    pub fn finish(
        mut self,
        out_data_path: &Path,
        eof_block_coffset: u64,
        bgzf_level: i32,
    ) -> Result<Option<PathBuf>> {
        if self.disabled_unsorted {
            return Ok(None);
        }
        if let Some(prev) = self.prev_site.take() {
            let eof_voff = eof_block_coffset << 16;
            self.contigs[prev.contig_slot].push_interval(
                prev.beg,
                prev.end,
                prev.start_voff,
                eof_voff,
            );
        }

        let final_fmt = if self.format == IndexFormat::Tbi && self.max_end > TBI_MAX_END {
            log::info!(
                "Coordinate span {} exceeds 512 MiB TBI limit; writing CSI index instead",
                self.max_end
            );
            IndexFormat::VcfCsi
        } else {
            self.format
        };

        for c in &mut self.contigs {
            c.finalize_linear_index();
        }

        let ext = match final_fmt {
            IndexFormat::Tbi => ".tbi",
            IndexFormat::VcfCsi | IndexFormat::BcfCsi => ".csi",
        };
        let mut os = out_data_path.as_os_str().to_os_string();
        os.push(ext);
        let idx_path = PathBuf::from(os);

        let payload = match final_fmt {
            IndexFormat::Tbi => self.encode_tbi()?,
            IndexFormat::VcfCsi => self.encode_csi(true)?,
            IndexFormat::BcfCsi => self.encode_csi(false)?,
        };

        let file = File::create(&idx_path)
            .with_context(|| format!("failed to create index file: {}", idx_path.display()))?;
        let mut gz = BgzipWriter::with_options(BufWriter::new(file), bgzf_level, 1);
        gz.write_all(&payload)?;
        gz.finish()?;
        Ok(Some(idx_path))
    }

    fn encode_tbi(&self) -> Result<Vec<u8>> {
        let mut active: Vec<&ContigAccum> =
            self.contigs.iter().filter(|c| c.n_mapped > 0).collect();
        let mut names = Vec::new();
        for c in &active {
            names.extend_from_slice(c.name.as_bytes());
            names.push(0);
        }
        let mut out = Vec::with_capacity(64 + names.len() + active.len() * 128);
        out.extend_from_slice(b"TBI\x01");
        out.extend_from_slice(&(i32::try_from(active.len())?).to_le_bytes());
        out.extend_from_slice(&2i32.to_le_bytes()); // format = TBX_VCF
        out.extend_from_slice(&1i32.to_le_bytes()); // col_seq (1-based)
        out.extend_from_slice(&2i32.to_le_bytes()); // col_beg (1-based)
        out.extend_from_slice(&0i32.to_le_bytes()); // col_end (unused)
        out.extend_from_slice(&(b'#' as i32).to_le_bytes()); // meta
        out.extend_from_slice(&0i32.to_le_bytes()); // skip
        out.extend_from_slice(&(i32::try_from(names.len())?).to_le_bytes());
        out.extend_from_slice(&names);

        for c in active.drain(..) {
            let mut bins5: BTreeMap<u32, Vec<Chunk>> = BTreeMap::new();
            for (&b6, chunks) in &c.bins {
                let b5 = depth6_to_depth5_bin(b6);
                let dst = bins5.entry(b5).or_default();
                push_merged_chunks(dst, chunks);
            }
            let n_bin = i32::try_from(bins5.len() + 1)?;
            out.extend_from_slice(&n_bin.to_le_bytes());
            for (b5, chunks) in &bins5 {
                out.extend_from_slice(&b5.to_le_bytes());
                out.extend_from_slice(&(i32::try_from(chunks.len())?).to_le_bytes());
                for ch in chunks {
                    out.extend_from_slice(&ch.beg.to_le_bytes());
                    out.extend_from_slice(&ch.end.to_le_bytes());
                }
            }
            // Pseudo-bin 37450
            out.extend_from_slice(&TBI_PSEUDO_BIN.to_le_bytes());
            out.extend_from_slice(&2i32.to_le_bytes());
            out.extend_from_slice(&c.beg_voff.to_le_bytes());
            out.extend_from_slice(&c.end_voff.to_le_bytes());
            out.extend_from_slice(&c.n_mapped.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes());

            let n_intv = i32::try_from(c.ioff.len())?;
            out.extend_from_slice(&n_intv.to_le_bytes());
            for &off in &c.ioff {
                out.extend_from_slice(&off.to_le_bytes());
            }
        }
        out.extend_from_slice(&0u64.to_le_bytes()); // n_no_coor
        Ok(out)
    }

    fn encode_csi(&self, with_tabix_aux: bool) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(64 + self.contigs.len() * 128);
        out.extend_from_slice(b"CSI\x01");
        out.extend_from_slice(&CSI_MIN_SHIFT.to_le_bytes());
        out.extend_from_slice(&CSI_DEPTH.to_le_bytes());

        let refs: Vec<&ContigAccum> = if with_tabix_aux {
            let active: Vec<&ContigAccum> =
                self.contigs.iter().filter(|c| c.n_mapped > 0).collect();
            let mut names = Vec::new();
            for c in &active {
                names.extend_from_slice(c.name.as_bytes());
                names.push(0);
            }
            let l_aux = i32::try_from(28 + names.len())?;
            out.extend_from_slice(&l_aux.to_le_bytes());
            out.extend_from_slice(&2i32.to_le_bytes()); // format = TBX_VCF
            out.extend_from_slice(&1i32.to_le_bytes()); // col_seq
            out.extend_from_slice(&2i32.to_le_bytes()); // col_beg
            out.extend_from_slice(&0i32.to_le_bytes()); // col_end
            out.extend_from_slice(&(b'#' as i32).to_le_bytes()); // meta
            out.extend_from_slice(&0i32.to_le_bytes()); // skip
            out.extend_from_slice(&(i32::try_from(names.len())?).to_le_bytes());
            out.extend_from_slice(&names);
            active
        } else {
            out.extend_from_slice(&0i32.to_le_bytes()); // l_aux = 0 for BCF
            self.contigs.iter().collect()
        };

        out.extend_from_slice(&(i32::try_from(refs.len())?).to_le_bytes());
        for c in refs {
            if c.n_mapped == 0 {
                out.extend_from_slice(&0i32.to_le_bytes());
                continue;
            }
            let n_bin = i32::try_from(c.bins.len() + 1)?;
            out.extend_from_slice(&n_bin.to_le_bytes());
            for (&bin, chunks) in &c.bins {
                let slot = csi_bin_first_slot_d6(bin);
                let loffset = c.ioff.get(slot).copied().unwrap_or(0);
                out.extend_from_slice(&bin.to_le_bytes());
                out.extend_from_slice(&loffset.to_le_bytes());
                out.extend_from_slice(&(i32::try_from(chunks.len())?).to_le_bytes());
                for ch in chunks {
                    out.extend_from_slice(&ch.beg.to_le_bytes());
                    out.extend_from_slice(&ch.end.to_le_bytes());
                }
            }
            // Pseudo-bin for depth = 6
            out.extend_from_slice(&CSI_PSEUDO_BIN_D6.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes());
            out.extend_from_slice(&2i32.to_le_bytes());
            out.extend_from_slice(&c.beg_voff.to_le_bytes());
            out.extend_from_slice(&c.end_voff.to_le_bytes());
            out.extend_from_slice(&c.n_mapped.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes());
        }

        out.extend_from_slice(&0u64.to_le_bytes()); // n_no_coor
        Ok(out)
    }
}

/// Batch-recorded site coordinates and chunk-relative BGZF offsets.
#[derive(Debug, Clone)]
pub struct BatchSiteIndex {
    pub chrom_idx: u16,
    pub chrom_name: Option<String>,
    pub pos: u32,
    pub rlen: u32,
    pub rel_coffset: u64,
    pub uoffset: u16,
}

enum SinkMode {
    Bgzip {
        writer: AsyncStreamWriter,
        level: BgzfLevel,
        bgzf_level: i32,
        single_stage: Vec<u8>,
        single_comp: Box<BgzfCompressor>,
        disk_coffset: u64,
    },
    Plain {
        writer: AsyncStreamWriter,
        single_stage: Vec<u8>,
    },
}

/// Shared sequential/chunked output sink over [`AsyncStreamWriter`] tracking exact BGZF
/// virtual offsets and writing `.tbi` / `.csi` on `finish()`.
pub struct IndexedStreamSink {
    mode: SinkMode,
    out_path: PathBuf,
    chrom_ids: ChromIds,
    index_builder: Option<StreamingIndexBuilder>,
}

impl IndexedStreamSink {
    pub fn create(
        out_path: &Path,
        io_opts: IoOptions,
        is_bgzip: bool,
        bgzf_level: i32,
        index_cfg: Option<(IndexFormat, usize)>,
        chrom_ids: ChromIds,
    ) -> Result<Self> {
        let bw = DirectBufWriter::create(out_path, io_opts)?;
        let mode = if is_bgzip {
            let lvl_i32 = bgzf_level.clamp(1, 12);
            let level = crate::io::bgzip::bgzf_level(lvl_i32);
            SinkMode::Bgzip {
                writer: AsyncStreamWriter::create(bw, true)?,
                level,
                bgzf_level: lvl_i32,
                single_stage: Vec::with_capacity(BGZF_MAX_BLOCK_SIZE),
                single_comp: Box::new(new_bgzf_compressor(level)),
                disk_coffset: 0,
            }
        } else {
            SinkMode::Plain {
                writer: AsyncStreamWriter::create(bw, false)?,
                single_stage: Vec::with_capacity(1024 * 1024),
            }
        };
        let index_builder = if is_bgzip {
            index_cfg.map(|(fmt, n_contigs)| StreamingIndexBuilder::new(fmt, n_contigs))
        } else {
            None
        };
        Ok(Self {
            mode,
            out_path: out_path.to_path_buf(),
            chrom_ids,
            index_builder,
        })
    }

    #[inline]
    pub fn is_bgzip(&self) -> bool {
        matches!(self.mode, SinkMode::Bgzip { .. })
    }

    #[inline]
    pub fn compression_level(&self) -> BgzfLevel {
        match &self.mode {
            SinkMode::Bgzip { level, .. } => *level,
            SinkMode::Plain { .. } => BgzfLevel::default(),
        }
    }

    /// Writes header bytes and immediately seals the header BGZF block so variant records
    /// start on a clean BGZF block boundary.
    pub fn write_header_bytes(&mut self, hdr: &[u8]) -> Result<()> {
        self.write_single_raw(hdr)?;
        self.flush_single_stage()
    }

    fn write_single_raw(&mut self, data: &[u8]) -> Result<()> {
        match &mut self.mode {
            SinkMode::Bgzip {
                writer,
                single_stage,
                single_comp,
                disk_coffset,
                ..
            } => {
                if single_stage.len() + data.len() >= BGZF_MAX_BLOCK_SIZE {
                    let mut out = Vec::with_capacity(single_stage.len() + data.len() + 64);
                    append_slice_as_bgzf(data, single_stage, single_comp, &mut out)?;
                    if !out.is_empty() {
                        *disk_coffset += out.len() as u64;
                        writer.send_chunks(vec![out])?;
                    }
                } else {
                    single_stage.extend_from_slice(data);
                }
                Ok(())
            }
            SinkMode::Plain {
                writer,
                single_stage,
            } => {
                single_stage.extend_from_slice(data);
                if single_stage.len() >= 1024 * 1024 {
                    writer.send_chunks(vec![std::mem::take(single_stage)])?;
                }
                Ok(())
            }
        }
    }

    /// Writes a single serialized record while registering its starting virtual offset.
    pub fn write_single_record(
        &mut self,
        data: &[u8],
        chrom_idx: u16,
        chrom_name: &str,
        pos_1based: u32,
        rlen: u32,
    ) -> Result<()> {
        if let (
            Some(idx),
            SinkMode::Bgzip {
                disk_coffset,
                single_stage,
                ..
            },
        ) = (&mut self.index_builder, &self.mode)
        {
            let voff = (*disk_coffset << 16) | (single_stage.len() as u64);
            idx.push_site(chrom_idx, chrom_name, pos_1based, rlen, voff);
        }
        self.write_single_raw(data)
    }

    pub fn flush_single_stage(&mut self) -> Result<()> {
        match &mut self.mode {
            SinkMode::Bgzip {
                writer,
                single_stage,
                single_comp,
                disk_coffset,
                ..
            } => {
                if !single_stage.is_empty() {
                    let mut out = Vec::with_capacity(single_stage.len() + 32);
                    flush_stage_as_bgzf(single_stage, single_comp, &mut out)?;
                    if !out.is_empty() {
                        *disk_coffset += out.len() as u64;
                        writer.send_chunks(vec![out])?;
                    }
                }
                Ok(())
            }
            SinkMode::Plain {
                writer,
                single_stage,
            } => {
                if !single_stage.is_empty() {
                    writer.send_chunks(vec![std::mem::take(single_stage)])?;
                }
                Ok(())
            }
        }
    }

    /// Sends one pre-compressed BGZF chunk produced by a fused worker, mapping relative
    /// block/intra-block offsets into file-absolute virtual offsets.
    pub fn send_preencoded_chunk(
        &mut self,
        chunk: Vec<u8>,
        records: &[SiteIndexRecord],
    ) -> Result<()> {
        self.flush_single_stage()?;
        if let (Some(idx), SinkMode::Bgzip { disk_coffset, .. }) =
            (&mut self.index_builder, &self.mode)
        {
            let base = *disk_coffset;
            for rec in records {
                let name = if (rec.chrom_idx as usize) < self.chrom_ids.len() {
                    self.chrom_ids.id(rec.chrom_idx)
                } else {
                    ""
                };
                let voff = ((base + rec.rel_coffset) << 16) | (rec.uoffset as u64);
                idx.push_site(rec.chrom_idx, name, rec.pos, rec.rlen, voff);
            }
        }
        if chunk.is_empty() {
            return Ok(());
        }
        match &mut self.mode {
            SinkMode::Bgzip {
                writer,
                disk_coffset,
                ..
            } => {
                *disk_coffset += chunk.len() as u64;
                writer.send_chunks(vec![chunk])
            }
            SinkMode::Plain { writer, .. } => writer.send_chunks(vec![chunk]),
        }
    }

    /// Sends parallel batch chunks along with optional per-chunk relative site index records.
    pub fn send_parallel_chunks_indexed(
        &mut self,
        chunks: Vec<(Vec<u8>, Vec<BatchSiteIndex>)>,
    ) -> Result<()> {
        self.flush_single_stage()?;
        if chunks.is_empty() {
            return Ok(());
        }
        let mut to_send = Vec::with_capacity(chunks.len());
        match &mut self.mode {
            SinkMode::Bgzip {
                writer,
                disk_coffset,
                ..
            } => {
                for (chunk, recs) in chunks {
                    let base = *disk_coffset;
                    if let Some(ref mut idx) = self.index_builder {
                        for rec in recs {
                            let (cidx, cname): (u16, &str) = match rec.chrom_name {
                                Some(ref name) => {
                                    let ci = self.chrom_ids.get_or_insert(name)?;
                                    (ci, self.chrom_ids.id(ci))
                                }
                                None => {
                                    let name = if (rec.chrom_idx as usize) < self.chrom_ids.len() {
                                        self.chrom_ids.id(rec.chrom_idx)
                                    } else {
                                        ""
                                    };
                                    (rec.chrom_idx, name)
                                }
                            };
                            let voff = ((base + rec.rel_coffset) << 16) | (rec.uoffset as u64);
                            idx.push_site(cidx, cname, rec.pos, rec.rlen, voff);
                        }
                    }
                    if !chunk.is_empty() {
                        *disk_coffset += chunk.len() as u64;
                        to_send.push(chunk);
                    }
                }
                if !to_send.is_empty() {
                    writer.send_chunks(to_send)?;
                }
                Ok(())
            }
            SinkMode::Plain { writer, .. } => {
                for (chunk, _) in chunks {
                    if !chunk.is_empty() {
                        to_send.push(chunk);
                    }
                }
                if !to_send.is_empty() {
                    writer.send_chunks(to_send)?;
                }
                Ok(())
            }
        }
    }

    /// Flushes remaining buffered bytes, closes the output file, and writes `.tbi`/`.csi`.
    pub fn finish(mut self) -> Result<Option<PathBuf>> {
        self.flush_single_stage()?;
        let (eof_coffset, bgzf_level) = match self.mode {
            SinkMode::Bgzip {
                writer,
                disk_coffset,
                bgzf_level,
                ..
            } => {
                writer.finish()?;
                (disk_coffset, bgzf_level)
            }
            SinkMode::Plain { writer, .. } => {
                writer.finish()?;
                return Ok(None);
            }
        };
        if let Some(idx) = self.index_builder.take() {
            return idx.finish(&self.out_path, eof_coffset, bgzf_level);
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use tempfile::tempdir;

    #[test]
    fn reg2bin_and_tbi_mapping_match_htslib_spec() {
        // [99, 100) lies in first 16 KiB leaf bin at depth 6 -> 37449 (depth 5 -> 4681)
        let b6_a = reg2bin_depth6(99, 100);
        assert_eq!(b6_a, 37_449);
        assert_eq!(depth6_to_depth5_bin(b6_a), 4_681);
        assert_eq!(csi_bin_first_slot_d6(b6_a), 0);

        // [19999, 20000) lies in second 16 KiB leaf bin
        let b6_b = reg2bin_depth6(19_999, 20_000);
        assert_eq!(b6_b, 37_450);
        assert_eq!(depth6_to_depth5_bin(b6_b), 4_682);
        assert_eq!(csi_bin_first_slot_d6(b6_b), 1);

        // Span crossing 16 KiB boundary collapses to parent level (4681)
        let b6_cross = reg2bin_depth6(16_380, 16_390);
        assert_eq!(b6_cross, 4_681);
        assert_eq!(depth6_to_depth5_bin(b6_cross), 585);
        assert_eq!(csi_bin_first_slot_d6(b6_cross), 0);

        // Coordinate > 512 MiB triggers auto-upgrade from TBI to CSI
        let big_beg = (1u32 << 29) + 100;
        let b6_big = reg2bin_depth6(big_beg, big_beg + 1);
        assert!(b6_big >= 37_449);
    }

    #[test]
    fn streaming_index_builder_tbi_and_csi_auto_upgrade_and_unsorted_guard() {
        let dir = tempdir().unwrap();

        // TBI build for normal coordinates
        let tbi_base = dir.path().join("normal.vcf.gz");
        let mut idx = StreamingIndexBuilder::new(IndexFormat::Tbi, 0);
        idx.push_site(0, "chr1", 100, 1, 0x100 << 16);
        idx.push_site(0, "chr1", 20_000, 1, (0x100 << 16) | 32);
        idx.push_site(1, "chr2", 500, 3, (0x200 << 16) | 10);
        let p = idx.finish(&tbi_base, 0x300, 3).unwrap().unwrap();
        assert_eq!(p, dir.path().join("normal.vcf.gz.tbi"));
        let mut dec = flate2::read::MultiGzDecoder::new(File::open(&p).unwrap());
        let mut raw = Vec::new();
        dec.read_to_end(&mut raw).unwrap();
        assert_eq!(&raw[..4], b"TBI\x01");

        // > 512 MiB coordinate auto-upgrades TBI -> VCF CSI
        let big_base = dir.path().join("big.vcf.gz");
        let mut idx_big = StreamingIndexBuilder::new(IndexFormat::Tbi, 0);
        idx_big.push_site(0, "chr1", (1u32 << 29) + 500, 1, 0x100 << 16);
        let p_big = idx_big.finish(&big_base, 0x200, 3).unwrap().unwrap();
        assert_eq!(p_big, dir.path().join("big.vcf.gz.csi"));
        let mut dec_big = flate2::read::MultiGzDecoder::new(File::open(&p_big).unwrap());
        let mut raw_big = Vec::new();
        dec_big.read_to_end(&mut raw_big).unwrap();
        assert_eq!(&raw_big[..4], b"CSI\x01");

        // Unsorted coordinates disable index gracefully without error
        let unsorted_base = dir.path().join("unsorted.vcf.gz");
        let mut idx_bad = StreamingIndexBuilder::new(IndexFormat::Tbi, 0);
        idx_bad.push_site(0, "chr1", 500, 1, 0x100 << 16);
        idx_bad.push_site(0, "chr1", 100, 1, 0x120 << 16);
        assert!(idx_bad.is_disabled());
        assert!(idx_bad.finish(&unsorted_base, 0x200, 3).unwrap().is_none());
        assert!(!dir.path().join("unsorted.vcf.gz.tbi").exists());
    }
}
