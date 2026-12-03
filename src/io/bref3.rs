//! Pure-Rust big-endian `.bref3` reader matching
//! `beagle5/bref/{Bref3Header,Bref3Reader,AsIsBref3Writer}.java`.

use crate::io::{
    DirectBufReader, ExcludeFilters, IoOptions, MarkerMeta, RefMarkerRecord, RefRecordIter,
    RefReader, SharedChromIds, build_ref_panel, intern_chrom, new_shared_chrom_ids,
};
use anyhow::{Context, Result, bail};
use crate::core::{GeneticMap, RefPanel, RefRecord, SampleTable};
use std::collections::VecDeque;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

/// Magic number at the start of a `.bref3` file (`AsIsBref3Writer.MAGIC_NUMBER_V3`).
pub const MAGIC_NUMBER_V3: i32 = 2_055_763_188;

const SEQ_CODED: u8 = 0;
const ALLELE_CODED: u8 = 1;

/// Lexicographic permutations of `["A", "C", "G", "T"]`, matching `Bref3Reader.snvPerms()`.
pub const SNV_PERMS: [[&str; 4]; 24] = [
    ["A", "C", "G", "T"],
    ["A", "C", "T", "G"],
    ["A", "G", "C", "T"],
    ["A", "G", "T", "C"],
    ["A", "T", "C", "G"],
    ["A", "T", "G", "C"],
    ["C", "A", "G", "T"],
    ["C", "A", "T", "G"],
    ["C", "G", "A", "T"],
    ["C", "G", "T", "A"],
    ["C", "T", "A", "G"],
    ["C", "T", "G", "A"],
    ["G", "A", "C", "T"],
    ["G", "A", "T", "C"],
    ["G", "C", "A", "T"],
    ["G", "C", "T", "A"],
    ["G", "T", "A", "C"],
    ["G", "T", "C", "A"],
    ["T", "A", "C", "G"],
    ["T", "A", "G", "C"],
    ["T", "C", "A", "G"],
    ["T", "C", "G", "A"],
    ["T", "G", "A", "C"],
    ["T", "G", "C", "A"],
];

/// Streaming pure-Rust `.bref3` reference panel reader.
pub struct Bref3Reader<R: Read + Send = DirectBufReader> {
    reader: R,
    program: String,
    samples: Arc<SampleTable>,
    chrom_ids: SharedChromIds,
    filters: ExcludeFilters,
    included_hap_indices: Vec<usize>,
    inv_included_hap_indices: Vec<i32>,
    hap_buf: Vec<u8>,
    block_buffer: VecDeque<RefMarkerRecord>,
    next_block_id: u32,
    eof: bool,
    entered_interval: bool,
    // State for standalone `RefReader::read_next_window`
    window_overlap: Vec<RefMarkerRecord>,
    window_next: Option<RefMarkerRecord>,
    window_started: bool,
}

impl Bref3Reader<DirectBufReader> {
    /// Opens a `.bref3` file with default settings (no filters, fresh `SharedChromIds`).
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with(path, new_shared_chrom_ids(), ExcludeFilters::default())
    }

    /// Opens a `.bref3` file with shared `ChromIds` and exclusion/interval filters.
    pub fn open_with(
        path: &Path,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
    ) -> Result<Self> {
        Self::open_with_io(path, chrom_ids, filters, IoOptions::default())
    }

    /// Opens a `.bref3` file with explicit `IoOptions` (supporting `O_DIRECT`).
    pub fn open_with_io(
        path: &Path,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
        io_opts: IoOptions,
    ) -> Result<Self> {
        let reader = DirectBufReader::open(path, io_opts)
            .with_context(|| format!("failed to open bref3 file: {}", path.display()))?;
        Self::from_reader(reader, chrom_ids, filters)
    }
}

impl<R: Read + Send> Bref3Reader<R> {
    /// Constructs a `Bref3Reader` from any big-endian byte stream.
    pub fn from_reader(
        mut reader: R,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
    ) -> Result<Self> {
        let magic = read_i32_be(&mut reader)?;
        if magic != MAGIC_NUMBER_V3 {
            bail!(
                "invalid bref3 magic number: expected {MAGIC_NUMBER_V3}, got {magic}"
            );
        }
        let program = read_java_utf(&mut reader)?;
        let unfiltered_ids = read_string_array(&mut reader)?;
        if unfiltered_ids.is_empty() {
            bail!("bref3 file contains 0 samples");
        }

        let mut filtered_ids = Vec::with_capacity(unfiltered_ids.len());
        let mut included_hap_indices = Vec::with_capacity(unfiltered_ids.len() * 2);
        let mut inv_included_hap_indices = vec![-1i32; unfiltered_ids.len() * 2];

        for (s_idx, id) in unfiltered_ids.into_iter().enumerate() {
            if filters.accept_sample(&id) {
                let out_s = filtered_ids.len();
                let h0 = s_idx << 1;
                let h1 = h0 | 1;
                included_hap_indices.push(h0);
                included_hap_indices.push(h1);
                inv_included_hap_indices[h0] = (out_s << 1) as i32;
                inv_included_hap_indices[h1] = ((out_s << 1) | 1) as i32;
                filtered_ids.push(id);
            }
        }
        if filtered_ids.is_empty() {
            bail!("all samples in bref3 file were excluded");
        }

        let samples = Arc::new(SampleTable::all_diploid(filtered_ids)?);
        let hap_buf = vec![0u8; inv_included_hap_indices.len() * 2];

        Ok(Self {
            reader,
            program,
            samples,
            chrom_ids,
            filters,
            included_hap_indices,
            inv_included_hap_indices,
            hap_buf,
            block_buffer: VecDeque::new(),
            next_block_id: 0,
            eof: false,
            entered_interval: false,
            window_overlap: Vec::new(),
            window_next: None,
            window_started: false,
        })
    }

    /// Returns the encoding program string stored in the `.bref3` header.
    pub fn program(&self) -> &str {
        &self.program
    }

    /// Returns the `SampleTable` of included reference samples.
    pub fn samples_arc(&self) -> &Arc<SampleTable> {
        &self.samples
    }

    /// Reads the entire `.bref3` stream (respecting filters) into a single `RefPanel`.
    pub fn read_all(&mut self) -> Result<RefPanel> {
        let mut records = Vec::new();
        while let Some(rec) = self.next_record()? {
            records.push(rec);
        }
        if records.is_empty() {
            bail!("no reference records found in bref3 file");
        }
        build_ref_panel(&records, Arc::clone(&self.samples))
    }

    fn read_next_block(&mut self) -> Result<bool> {
        while self.block_buffer.is_empty() && !self.eof {
            let n_recs = read_i32_be(&mut self.reader)?;
            if n_recs == 0 {
                self.eof = true;
                return Ok(false);
            }
            if n_recs < 0 {
                bail!("negative bref3 block record count: {n_recs}");
            }
            let n_recs = n_recs as usize;
            let chrom = read_java_utf(&mut self.reader)?;
            let chrom_idx = intern_chrom(&self.chrom_ids, &chrom)?;
            let n_seq = read_u16_be(&mut self.reader)? as usize;

            self.reader.read_exact(&mut self.hap_buf)?;
            let mut hap_to_seq_vec = Vec::with_capacity(self.included_hap_indices.len());
            for &orig_hap in &self.included_hap_indices {
                let off = orig_hap << 1;
                let seq = u16::from_be_bytes([self.hap_buf[off], self.hap_buf[off + 1]]);
                hap_to_seq_vec.push(seq);
            }
            let hap_to_seq: Arc<[u16]> = Arc::from(hap_to_seq_vec);
            let block_id = self.next_block_id;
            self.next_block_id = self.next_block_id.wrapping_add(1);

            for _ in 0..n_recs {
                let marker = self.read_marker(&chrom, chrom_idx)?;
                let flag = read_u8(&mut self.reader)?;
                let record = match flag {
                    SEQ_CODED => {
                        let mut seq_to_allele = vec![0u8; n_seq];
                        self.reader.read_exact(&mut seq_to_allele)?;
                        RefRecord::SeqCoded {
                            block_id,
                            hap_to_seq: Arc::clone(&hap_to_seq),
                            seq_to_allele: seq_to_allele.into_boxed_slice(),
                        }
                    }
                    ALLELE_CODED => self.read_allele_coded_record(marker.n_alleles)?,
                    other => bail!("invalid bref3 record flag: {other}"),
                };

                if let Some(ci) = self.filters.chrom_int {
                    if ci.contains(marker.chrom_idx, marker.pos) {
                        self.entered_interval = true;
                    } else {
                        if self.entered_interval {
                            // Past the contiguous chromosome interval.
                            self.eof = true;
                            // Continue consuming or stop; we can stop reading further.
                        }
                        continue;
                    }
                }

                if self
                    .filters
                    .accept_marker(&chrom, marker.chrom_idx, marker.pos, &marker.id)
                {
                    self.block_buffer.push_back(RefMarkerRecord { marker, record });
                }
            }
        }
        Ok(!self.block_buffer.is_empty())
    }

    fn read_marker(&mut self, _chrom: &str, chrom_idx: u16) -> Result<MarkerMeta> {
        let pos_i32 = read_i32_be(&mut self.reader)?;
        if pos_i32 < 0 {
            bail!("negative marker pos in bref3: {pos_i32}");
        }
        let pos = pos_i32 as u32;
        let id = read_byte_len_string_array_joined(&mut self.reader, ';')?;
        let allele_code = read_i8(&mut self.reader)?;

        if allele_code == -1 {
            let str_alleles = read_string_array(&mut self.reader)?;
            if str_alleles.is_empty() {
                bail!("empty allele list in bref3 marker at pos {pos}");
            }
            let end_pos = read_i32_be(&mut self.reader)?;
            let n_alleles = u16::try_from(str_alleles.len())
                .map_err(|_| anyhow::anyhow!("too many alleles in bref3 marker: {}", str_alleles.len()))?;
            let alleles = format_ref_alt(&str_alleles);
            let meta = if end_pos >= 0 {
                Some(format!(".\t.\tEND={end_pos}"))
            } else {
                None
            };
            Ok(MarkerMeta {
                chrom_idx,
                pos,
                end_pos,
                id,
                alleles,
                n_alleles,
                meta,
            })
        } else {
            let code = allele_code as u8;
            let n_alleles = 1 + (code & 0b11) as u16;
            let perm_index = (code >> 2) as usize;
            if perm_index >= SNV_PERMS.len() {
                bail!("invalid SNV perm index {perm_index} in bref3");
            }
            let perm = &SNV_PERMS[perm_index][..n_alleles as usize];
            let alleles = format_ref_alt(perm);
            Ok(MarkerMeta {
                chrom_idx,
                pos,
                end_pos: -1,
                id,
                alleles,
                n_alleles,
                meta: None,
            })
        }
    }

    fn read_allele_coded_record(&mut self, n_alleles: u16) -> Result<RefRecord> {
        let mut major_allele: Option<u8> = None;
        let mut minor_haps: Vec<Box<[u32]>> = Vec::with_capacity(n_alleles as usize);

        for a in 0..n_alleles {
            let len = read_i32_be(&mut self.reader)?;
            if len == -1 {
                if major_allele.is_some() {
                    bail!("multiple major alleles (-1) in bref3 allele-coded record");
                }
                major_allele = Some(a as u8);
                minor_haps.push(Box::new([]));
            } else if len < -1 {
                bail!("invalid bref3 allele-coded hap list length: {len}");
            } else {
                let mut haps = Vec::with_capacity(len as usize);
                for _ in 0..len {
                    let orig_hap = read_i32_be(&mut self.reader)?;
                    if orig_hap < 0 || (orig_hap as usize) >= self.inv_included_hap_indices.len() {
                        bail!("bref3 hap index {orig_hap} out of range");
                    }
                    let mapped = self.inv_included_hap_indices[orig_hap as usize];
                    if mapped >= 0 {
                        haps.push(mapped as u32);
                    }
                }
                minor_haps.push(haps.into_boxed_slice());
            }
        }

        let major_allele = major_allele
            .ok_or_else(|| anyhow::anyhow!("missing major allele (-1) in bref3 allele-coded record"))?;
        Ok(RefRecord::AlleleCoded {
            major_allele,
            minor_haps,
        })
    }
}

impl<R: Read + Send> RefRecordIter for Bref3Reader<R> {
    fn samples(&self) -> &Arc<SampleTable> {
        &self.samples
    }

    fn chrom_ids(&self) -> &SharedChromIds {
        &self.chrom_ids
    }

    fn next_record(&mut self) -> Result<Option<RefMarkerRecord>> {
        if let Some(rec) = self.block_buffer.pop_front() {
            return Ok(Some(rec));
        }
        if self.eof {
            return Ok(None);
        }
        self.read_next_block()?;
        Ok(self.block_buffer.pop_front())
    }
}

impl<R: Read + Send> RefReader for Bref3Reader<R> {
    fn samples(&self) -> &SampleTable {
        &self.samples
    }

    fn read_next_window(
        &mut self,
        gen_map: &GeneticMap,
        window_cm: f32,
        window_markers: usize,
        overlap_cm: f32,
    ) -> Result<Option<RefPanel>> {
        if !self.window_started {
            self.window_started = true;
            self.window_next = RefRecordIter::next_record(self)?;
        }
        let Some(first) = self.window_next.clone() else {
            return Ok(None);
        };
        let chrom_idx = first.marker.chrom_idx;
        let first_cm = gen_map.gen_pos(chrom_idx, first.marker.pos)?;
        let end_cm = if self.window_overlap.is_empty() {
            first_cm + window_cm as f64
        } else {
            first_cm + (window_cm - overlap_cm) as f64
        };
        let end_pos = gen_map.base_pos(chrom_idx, end_cm)? as i64;

        let mut recs = std::mem::take(&mut self.window_overlap);
        while let Some(ref cur) = self.window_next {
            if cur.marker.chrom_idx != chrom_idx
                || (cur.marker.pos as i64) >= end_pos
                || recs.len() >= window_markers
            {
                break;
            }
            recs.push(self.window_next.take().unwrap());
            self.window_next = RefRecordIter::next_record(self)?;
        }

        let chrom_end = self
            .window_next
            .as_ref()
            .is_none_or(|n| n.marker.chrom_idx != chrom_idx);
        if !chrom_end && !recs.is_empty() {
            let overlap_markers = window_markers >> 2;
            let last_pos = recs.last().unwrap().marker.pos;
            let last_cm = gen_map.gen_pos(chrom_idx, last_pos)?;
            let start_cm = last_cm - overlap_cm as f64;
            let key = gen_map.base_pos(chrom_idx, start_cm)? as i64;
            let ov_start = find_overlap_start_pos(
                &recs,
                |r| r.marker.pos,
                key,
                overlap_markers,
            );
            self.window_overlap = recs[ov_start..].to_vec();
        }
        let panel = build_ref_panel(&recs, Arc::clone(&self.samples))?;
        Ok(Some(panel))
    }
}

pub(crate) fn find_overlap_start_pos<T, F: Fn(&T) -> u32>(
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

fn format_ref_alt<S: AsRef<str>>(alleles: &[S]) -> String {
    let mut out = String::with_capacity(alleles.len() * 3);
    out.push_str(alleles[0].as_ref());
    out.push('\t');
    if alleles.len() == 1 {
        out.push('.');
    } else {
        for (i, al) in alleles[1..].iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(al.as_ref());
        }
    }
    out
}

#[inline]
fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

#[inline]
fn read_i8<R: Read>(r: &mut R) -> Result<i8> {
    Ok(read_u8(r)? as i8)
}

#[inline]
fn read_u16_be<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_be_bytes(b))
}

#[inline]
fn read_i32_be<R: Read>(r: &mut R) -> Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_be_bytes(b))
}

/// Decodes a Java `DataInput.readUTF()` Modified UTF-8 string (`u16` BE byte length + payload).
pub fn read_java_utf<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u16_be(r)? as usize;
    let mut bytes = vec![0u8; len];
    r.read_exact(&mut bytes)?;
    decode_modified_utf8(&bytes)
}

/// Decodes Java Modified UTF-8 bytes into a standard Rust `String`.
pub fn decode_modified_utf8(bytes: &[u8]) -> Result<String> {
    // Fast path: pure ASCII with no NUL
    if bytes.iter().all(|&b| b > 0 && b < 0x80) {
        // SAFETY: all bytes are 0x01..=0x7F.
        return Ok(unsafe { String::from_utf8_unchecked(bytes.to_vec()) });
    }

    let mut out = String::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let b1 = bytes[i];
        if b1 < 0x80 {
            out.push(b1 as char);
            i += 1;
        } else if (b1 & 0xE0) == 0xC0 {
            if i + 1 >= bytes.len() {
                bail!("truncated 2-byte modified UTF-8 sequence");
            }
            let b2 = bytes[i + 1];
            if (b2 & 0xC0) != 0x80 {
                bail!("invalid 2-byte modified UTF-8 continuation byte");
            }
            let cu = (((b1 & 0x1F) as u32) << 6) | ((b2 & 0x3F) as u32);
            let ch = char::from_u32(cu)
                .ok_or_else(|| anyhow::anyhow!("invalid unicode scalar U+{cu:04X}"))?;
            out.push(ch);
            i += 2;
        } else if (b1 & 0xF0) == 0xE0 {
            if i + 2 >= bytes.len() {
                bail!("truncated 3-byte modified UTF-8 sequence");
            }
            let b2 = bytes[i + 1];
            let b3 = bytes[i + 2];
            if (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80 {
                bail!("invalid 3-byte modified UTF-8 continuation bytes");
            }
            let cu = (((b1 & 0x0F) as u32) << 12)
                | (((b2 & 0x3F) as u32) << 6)
                | ((b3 & 0x3F) as u32);
            if (0xD800..=0xDBFF).contains(&cu)
                && i + 5 < bytes.len()
                && (bytes[i + 3] & 0xF0) == 0xE0
                && (bytes[i + 4] & 0xC0) == 0x80
                && (bytes[i + 5] & 0xC0) == 0x80
            {
                let lo = (((bytes[i + 3] & 0x0F) as u32) << 12)
                    | (((bytes[i + 4] & 0x3F) as u32) << 6)
                    | ((bytes[i + 5] & 0x3F) as u32);
                if (0xDC00..=0xDFFF).contains(&lo) {
                    let cp = 0x10000 + ((cu - 0xD800) << 10) + (lo - 0xDC00);
                    let ch = char::from_u32(cp)
                        .ok_or_else(|| anyhow::anyhow!("invalid surrogate pair U+{cp:06X}"))?;
                    out.push(ch);
                    i += 6;
                    continue;
                }
            }
            let ch = char::from_u32(cu)
                .ok_or_else(|| anyhow::anyhow!("invalid 3-byte modified UTF-8 char U+{cu:04X}"))?;
            out.push(ch);
            i += 3;
        } else {
            bail!("invalid modified UTF-8 leading byte 0x{b1:02X}");
        }
    }
    Ok(out)
}

fn read_string_array<R: Read>(r: &mut R) -> Result<Vec<String>> {
    let len = read_i32_be(r)?;
    if len < 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(len as usize);
    for _ in 0..len {
        out.push(read_java_utf(r)?);
    }
    Ok(out)
}

fn read_byte_len_string_array_joined<R: Read>(r: &mut R, delim: char) -> Result<String> {
    let len = read_u8(r)? as usize;
    if len == 0 {
        return Ok(".".to_owned());
    }
    let mut out = String::new();
    for j in 0..len {
        if j > 0 {
            out.push(delim);
        }
        out.push_str(&read_java_utf(r)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn modified_utf8_decoding() {
        // ASCII + NUL (C0 80) + 2-byte é (C3 A9) + supplementary U+1F600 (ED A0 BD ED B8 80)
        let raw = [
            0x00, 0x0C, // length = 12
            b'a', b'b', 0xC0, 0x80, 0xC3, 0xA9, 0xED, 0xA0, 0xBD, 0xED, 0xB8, 0x80,
        ];
        let s = read_java_utf(&mut Cursor::new(&raw)).unwrap();
        assert_eq!(s, "ab\0é😀");
    }

    #[test]
    fn snv_perms_match_lexicographic_order() {
        assert_eq!(SNV_PERMS[0], ["A", "C", "G", "T"]);
        assert_eq!(SNV_PERMS[1], ["A", "C", "T", "G"]);
        assert_eq!(SNV_PERMS[23], ["T", "G", "C", "A"]);
        for w in SNV_PERMS.windows(2) {
            assert!(w[0] < w[1]);
        }
    }

    #[test]
    fn rejects_wrong_magic() {
        let bad = 12345i32.to_be_bytes();
        let err = Bref3Reader::from_reader(
            Cursor::new(&bad),
            new_shared_chrom_ids(),
            ExcludeFilters::default(),
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("magic"));
    }
}
