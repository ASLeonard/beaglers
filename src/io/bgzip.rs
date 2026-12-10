//! BGZF / multi-member gzip reader and parallel `sirocco`-accelerated BGZF writer.

use anyhow::{Result, bail};
use crate::core::profiler;
use crossbeam_channel::{Sender, bounded};
use rayon::prelude::*;
use sirocco::{
    Format,
    deflate::{Encoder, Flush, Level},
    inflate::Decoder,
};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Chain, Cursor, Read, Write};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

/// BGZF compression level backed by `sirocco::deflate::Level`.
pub type BgzfLevel = Level;

/// BGZF raw DEFLATE block compressor backed by `sirocco::deflate::Encoder`.
pub type BgzfCompressor = Encoder;

/// Constructs a `sirocco` BGZF compression level (`0..=9`).
#[inline]
pub fn bgzf_level(level: u8) -> BgzfLevel {
    assert!(level <= 9, "BGZF compression level must be in 0..=9, got {level}");
    Level::new(level)
}

/// Allocates a raw DEFLATE compressor configured for `level`.
#[inline]
pub fn new_bgzf_compressor(level: BgzfLevel) -> BgzfCompressor {
    Encoder::new(Format::Deflate, level)
}

#[inline]
fn new_gzip_decoder() -> Box<Decoder> {
    Box::new(Decoder::new(Format::Gzip))
}

#[inline]
fn decompress_bgzf_block(dec: &mut Decoder, block: &[u8], dst: &mut [u8]) -> io::Result<usize> {
    let p = dec
        .decompress(block, dst, true)
        .map_err(|e| io::Error::other(format!("BGZF decompress failed: {e}")))?;
    if !p.done {
        dec.reset();
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "BGZF block did not finish in expected buffer",
        ));
    }
    let n = p.output.len();
    if n != dst.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("BGZF block size mismatch: expected {}, got {n}", dst.len()),
        ));
    }
    Ok(n)
}

use crate::io::direct_io::{DirectBufReader, DirectBufWriter, IoOptions};

const PARALLEL_BGZF_RAW_BYTES: usize = 4 * 1024 * 1024;
const SINGLE_BGZF_RAW_BYTES: usize = 512 * 1024;
const BGZF_DECOMP_BLOCKS_PER_TASK: usize = 4;
const BGZF_WRITE_BATCH_BLOCKS: usize = 64;

/// Maximum uncompressed bytes per BGZF block (`65280`, matching htslib `BGZF_MAX_BLOCK_SIZE`).
pub const BGZF_MAX_BLOCK_SIZE: usize = 65_280;

/// Standard 28-byte empty BGZF EOF marker block.
pub const BGZF_EOF_BLOCK: [u8; 28] = [
    0x1f, 0x8b, 0x08, 0x04, // GZIP magic, CM=8 (deflate), FLG=4 (FEXTRA)
    0x00, 0x00, 0x00, 0x00, // MTIME
    0x00, 0xff, // XFL, OS
    0x06, 0x00, // XLEN = 6
    0x42, 0x43, // SI1='B', SI2='C'
    0x02, 0x00, // SLEN = 2
    0x1b, 0x00, // BSIZE = 27 (28 - 1)
    0x03, 0x00, // empty deflate block (BFINAL=1, BTYPE=00, LEN=0, NLEN=0xffff) -> actually fixed empty block 0x03 0x00
    0x00, 0x00, 0x00, 0x00, // CRC32 = 0
    0x00, 0x00, 0x00, 0x00, // ISIZE = 0
];

/// Opens a plain text or gzip/BGZF file as a buffered reader using `IoOptions`
/// (with `O_DIRECT` on Linux / `F_NOCACHE` on macOS when requested).
pub fn open_maybe_gzip_with_io(
    path: &Path,
    io_opts: IoOptions,
) -> Result<Box<dyn BufRead + Send>> {
    let mut reader = DirectBufReader::open(path, io_opts)?;
    let prefix = reader.fill_buf()?;
    if prefix.len() >= 2 && prefix[0..2] == [0x1f, 0x8b] {
        Ok(Box::new(ParallelBgzfReader::new(
            reader,
            io_opts.io_threads,
        )))
    } else {
        Ok(Box::new(reader))
    }
}

/// Opens a plain text or gzip/BGZF file as a buffered reader by inspecting magic bytes.
pub fn open_maybe_gzip(path: &Path) -> Result<Box<dyn BufRead + Send>> {
    open_maybe_gzip_with_io(path, IoOptions::default())
}

/// Byte span and uncompressed size of a single BGZF block inside a mapped file.
#[derive(Debug, Clone, Copy)]
pub struct BgzfBlockSpan {
    pub start: usize,
    pub end: usize,
    pub isize: usize,
}

/// Scans a prefix of complete BGZF blocks from `data`, populating `spans` with non-empty blocks
/// and returning `(consumed_raw_bytes, need_more_bytes_for_next_header_or_block)`.
fn scan_bgzf_prefix(data: &[u8], spans: &mut Vec<BgzfBlockSpan>) -> (usize, bool) {
    spans.clear();
    let mut pos = 0usize;
    let mut need_more = false;
    while pos < data.len() {
        if pos + 18 > data.len() {
            need_more = true;
            break;
        }
        if data[pos] != 0x1f
            || data[pos + 1] != 0x8b
            || data[pos + 2] != 0x08
            || (data[pos + 3] & 0x04) == 0
        {
            need_more = false;
            break;
        }
        let xlen = u16::from_le_bytes([data[pos + 10], data[pos + 11]]) as usize;
        let extra_start = pos + 12;
        let extra_end = extra_start + xlen;
        if extra_end + 8 > data.len() {
            need_more = extra_end + 8 <= pos + 65_536;
            break;
        }
        let mut p = extra_start;
        let mut bsize_opt = None;
        while p + 4 <= extra_end {
            let si1 = data[p];
            let si2 = data[p + 1];
            let slen = u16::from_le_bytes([data[p + 2], data[p + 3]]) as usize;
            let val_start = p + 4;
            let val_end = val_start + slen;
            if val_end > extra_end {
                break;
            }
            if si1 == b'B' && si2 == b'C' && slen == 2 {
                bsize_opt = Some(u16::from_le_bytes([data[val_start], data[val_start + 1]]) as usize);
                break;
            }
            p = val_end;
        }
        let Some(bsize) = bsize_opt else {
            need_more = false;
            break;
        };
        let block_len = bsize + 1;
        if block_len < 26 || extra_end + 8 > pos + block_len {
            need_more = false;
            break;
        }
        let end = pos + block_len;
        if end > data.len() {
            need_more = true;
            break;
        }
        let isize = u32::from_le_bytes([
            data[end - 4],
            data[end - 3],
            data[end - 2],
            data[end - 1],
        ]) as usize;
        if isize > BGZF_MAX_BLOCK_SIZE {
            need_more = false;
            break;
        }
        if isize > 0 {
            spans.push(BgzfBlockSpan {
                start: pos,
                end,
                isize,
            });
        }
        pos = end;
    }
    (pos, need_more)
}

const MULTI_GZ_BUF_LEN: usize = 256 * 1024;

/// Streaming gzip decompressor backed by pure-Rust `sirocco` supporting single-member,
/// multi-member concatenated gzip, and BGZF streams (including empty 28-byte EOF blocks).
pub struct MultiGzReader<R: Read> {
    inner: BufReader<R>,
    decoder: Box<sirocco::inflate::Decoder>,
    buf: Vec<u8>,
    pos: usize,
    pending: std::ops::Range<usize>,
    full: bool,
    member_done: bool,
    started: bool,
    eof: bool,
}

impl<R: Read> MultiGzReader<R> {
    pub fn new(inner: R) -> Self {
        Self {
            inner: BufReader::new(inner),
            decoder: Box::new(sirocco::inflate::Decoder::new(sirocco::Format::Gzip)),
            buf: Vec::new(),
            pos: 0,
            pending: 0..0,
            full: false,
            member_done: false,
            started: false,
            eof: false,
        }
    }

    fn fill(&mut self) -> io::Result<()> {
        if self.buf.is_empty() {
            self.buf = vec![0u8; MULTI_GZ_BUF_LEN];
        }
        while self.pending.is_empty() && !self.eof {
            if !self.started {
                if self.inner.fill_buf()?.is_empty() {
                    self.eof = true;
                    break;
                }
                self.started = true;
            } else if self.member_done {
                if self.inner.fill_buf()?.is_empty() {
                    self.eof = true;
                    break;
                }
                self.decoder.reset();
                self.pos = 0;
                self.full = false;
                self.member_done = false;
            }
            if self.full {
                let dropped = self.decoder.make_room(&mut self.buf);
                self.pos -= dropped;
                self.full = false;
            }
            let input = self.inner.fill_buf()?;
            let at_eof = input.is_empty();
            let p = self.decoder.decompress(input, &mut self.buf, at_eof)?;
            let (consumed, len, done, full) = (p.consumed, p.output.len(), p.done, p.full);
            self.inner.consume(consumed);
            let start = self.pos;
            self.pos += len;
            self.pending = start..self.pos;
            self.full = full;
            self.member_done = done;
        }
        Ok(())
    }
}

impl<R: Read> Read for MultiGzReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        self.fill()?;
        let n = self.pending.len().min(buf.len());
        buf[..n].copy_from_slice(&self.buf[self.pending.start..self.pending.start + n]);
        self.pending.start += n;
        Ok(n)
    }
}

/// Parallel BGZF `Read + BufRead` decompressor with transparent fallback to `MultiGzReader`
/// for non-BGZF gzip streams.
type PlainGzFallback<R> = BufReader<MultiGzReader<Chain<Cursor<Vec<u8>>, R>>>;

pub struct ParallelBgzfReader<R: Read + Send> {
    inner: Option<R>,
    raw_buf: Vec<u8>,
    raw_pos: usize,
    raw_len: usize,
    target_raw_bytes: usize,
    inner_eof: bool,
    uncomp_buf: Vec<u8>,
    uncomp_pos: usize,
    uncomp_len: usize,
    decomp: Box<Decoder>,
    parallel: bool,
    spans_scratch: Vec<BgzfBlockSpan>,
    fallback: Option<PlainGzFallback<R>>,
}

impl<R: Read + Send> ParallelBgzfReader<R> {
    /// Wraps `inner`, batch-decompressing consecutive BGZF blocks via Rayon when `n_threads > 1`.
    pub fn new(inner: R, n_threads: usize) -> Self {
        let parallel = n_threads > 1;
        let target_raw_bytes = if parallel {
            PARALLEL_BGZF_RAW_BYTES
        } else {
            SINGLE_BGZF_RAW_BYTES
        };
        Self {
            inner: Some(inner),
            raw_buf: vec![0u8; target_raw_bytes],
            raw_pos: 0,
            raw_len: 0,
            target_raw_bytes,
            inner_eof: false,
            uncomp_buf: Vec::new(),
            uncomp_pos: 0,
            uncomp_len: 0,
            decomp: new_gzip_decoder(),
            parallel,
            spans_scratch: Vec::with_capacity(128),
            fallback: None,
        }
    }

    fn refill_uncomp(&mut self) -> io::Result<()> {
        loop {
            if self.fallback.is_some() {
                return Ok(());
            }

            if self.raw_pos > 0 {
                let rem = self.raw_len - self.raw_pos;
                if rem > 0 {
                    self.raw_buf.copy_within(self.raw_pos..self.raw_len, 0);
                }
                self.raw_len = rem;
                self.raw_pos = 0;
            }

            if !self.inner_eof && self.raw_len < self.target_raw_bytes {
                if self.raw_buf.len() < self.target_raw_bytes {
                    self.raw_buf.resize(self.target_raw_bytes, 0);
                }
                let inner = self
                    .inner
                    .as_mut()
                    .ok_or_else(|| io::Error::other("ParallelBgzfReader missing inner stream"))?;
                while self.raw_len < self.target_raw_bytes {
                    match inner.read(&mut self.raw_buf[self.raw_len..self.target_raw_bytes]) {
                        Ok(0) => {
                            self.inner_eof = true;
                            break;
                        }
                        Ok(n) => self.raw_len += n,
                        Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(e),
                    }
                }
            }

            if self.raw_len == 0 && self.inner_eof {
                self.uncomp_pos = 0;
                self.uncomp_len = 0;
                return Ok(());
            }

            let (consumed, need_more) =
                scan_bgzf_prefix(&self.raw_buf[..self.raw_len], &mut self.spans_scratch);

            if consumed > 0 {
                if self.spans_scratch.is_empty() {
                    // Only empty BGZF EOF block(s) consumed; advance and check for concatenated members.
                    self.raw_pos = consumed;
                    continue;
                }
                let total_uncomp: usize = self.spans_scratch.iter().map(|s| s.isize).sum();
                if self.uncomp_buf.len() < total_uncomp {
                    self.uncomp_buf.resize(total_uncomp, 0);
                }
                let raw_slice = &self.raw_buf[..consumed];
                let dst = &mut self.uncomp_buf[..total_uncomp];
                if self.spans_scratch.len() == 1 || !self.parallel {
                    let mut off = 0usize;
                    for span in &self.spans_scratch {
                        let n = decompress_bgzf_block(
                            &mut self.decomp,
                            &raw_slice[span.start..span.end],
                            &mut dst[off..off + span.isize],
                        )?;
                        off += n;
                    }
                } else {
                    let spans = &self.spans_scratch;
                    let chunk_size = BGZF_DECOMP_BLOCKS_PER_TASK;
                    let mut slices: Vec<(usize, usize, &mut [u8])> =
                        Vec::with_capacity(spans.len().div_ceil(chunk_size));
                    let mut rest = dst;
                    for (idx, span_chunk) in spans.chunks(chunk_size).enumerate() {
                        let bytes: usize = span_chunk.iter().map(|s| s.isize).sum();
                        let (head, tail) = rest.split_at_mut(bytes);
                        slices.push((idx * chunk_size, span_chunk.len(), head));
                        rest = tail;
                    }
                    slices
                        .into_par_iter()
                        .try_for_each_init(new_gzip_decoder, |dec, (span_base, count, out)| {
                            let mut off = 0usize;
                            for span in &spans[span_base..span_base + count] {
                                let n = decompress_bgzf_block(
                                    dec,
                                    &raw_slice[span.start..span.end],
                                    &mut out[off..off + span.isize],
                                )?;
                                off += n;
                            }
                            Ok::<_, io::Error>(())
                        })?;
                }
                self.raw_pos = consumed;
                self.uncomp_pos = 0;
                self.uncomp_len = total_uncomp;
                return Ok(());
            }

            if need_more && !self.inner_eof {
                let new_len = self.raw_buf.len() + 65_536;
                self.raw_buf.resize(new_len, 0);
                let inner = self
                    .inner
                    .as_mut()
                    .ok_or_else(|| io::Error::other("ParallelBgzfReader missing inner stream"))?;
                let mut got_any = false;
                while self.raw_len < new_len {
                    match inner.read(&mut self.raw_buf[self.raw_len..new_len]) {
                        Ok(0) => {
                            self.inner_eof = true;
                            break;
                        }
                        Ok(n) => {
                            self.raw_len += n;
                            got_any = true;
                            if self.raw_len >= 65_536 {
                                break;
                            }
                        }
                        Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(e),
                    }
                }
                if got_any || self.inner_eof {
                    continue;
                }
            }

            // Not a standard BGZF stream (e.g. plain multi-member/standard gzip): switch permanently.
            let prefix = self.raw_buf[..self.raw_len].to_vec();
            let inner = self
                .inner
                .take()
                .ok_or_else(|| io::Error::other("ParallelBgzfReader missing inner stream"))?;
            let chained = Cursor::new(prefix).chain(inner);
            self.fallback = Some(BufReader::with_capacity(
                1024 * 1024,
                MultiGzReader::new(chained),
            ));
            self.raw_buf = Vec::new();
            self.raw_len = 0;
            self.raw_pos = 0;
            return Ok(());
        }
    }
}

impl<R: Read + Send> Read for ParallelBgzfReader<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        if let Some(ref mut fb) = self.fallback {
            return fb.read(out);
        }
        let avail = self.fill_buf()?;
        if avail.is_empty() {
            return Ok(0);
        }
        let n = avail.len().min(out.len());
        out[..n].copy_from_slice(&avail[..n]);
        self.consume(n);
        Ok(n)
    }
}

impl<R: Read + Send> BufRead for ParallelBgzfReader<R> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.fallback.is_none() && self.uncomp_pos >= self.uncomp_len {
            self.refill_uncomp()?;
        }
        if let Some(ref mut fb) = self.fallback {
            return fb.fill_buf();
        }
        Ok(&self.uncomp_buf[self.uncomp_pos..self.uncomp_len])
    }

    fn consume(&mut self, amt: usize) {
        if let Some(ref mut fb) = self.fallback {
            fb.consume(amt);
        } else {
            self.uncomp_pos = (self.uncomp_pos + amt).min(self.uncomp_len);
        }
    }
}

/// Scans `data` for BGZF block boundaries (`BC` FEXTRA subfield).
/// Returns `None` if `data` is not a valid BGZF stream (e.g., plain VCF or non-BGZF gzip).
pub fn index_bgzf_blocks(data: &[u8]) -> Option<Vec<BgzfBlockSpan>> {
    if data.len() < 18 || data[0..3] != [0x1f, 0x8b, 0x08] {
        return None;
    }
    let mut spans = Vec::with_capacity((data.len() / 16_384).max(16));
    let mut pos = 0usize;
    while pos < data.len() {
        if pos + 18 > data.len() {
            return None;
        }
        if data[pos] != 0x1f || data[pos + 1] != 0x8b || data[pos + 2] != 0x08 {
            return None;
        }
        let flg = data[pos + 3];
        if (flg & 0x04) == 0 {
            return None;
        }
        let xlen = u16::from_le_bytes([data[pos + 10], data[pos + 11]]) as usize;
        let extra_start = pos + 12;
        let extra_end = extra_start + xlen;
        if extra_end + 8 > data.len() {
            return None;
        }
        let mut p = extra_start;
        let mut bsize_opt = None;
        while p + 4 <= extra_end {
            let si1 = data[p];
            let si2 = data[p + 1];
            let slen = u16::from_le_bytes([data[p + 2], data[p + 3]]) as usize;
            let val_start = p + 4;
            let val_end = val_start + slen;
            if val_end > extra_end {
                return None;
            }
            if si1 == b'B' && si2 == b'C' && slen == 2 {
                bsize_opt = Some(u16::from_le_bytes([data[val_start], data[val_start + 1]]) as usize);
                break;
            }
            p = val_end;
        }
        let bsize = bsize_opt?;
        let block_len = bsize + 1;
        let end = pos + block_len;
        if block_len < 26 || end > data.len() {
            return None;
        }
        let isize = u32::from_le_bytes([
            data[end - 4],
            data[end - 3],
            data[end - 2],
            data[end - 1],
        ]) as usize;
        if isize > BGZF_MAX_BLOCK_SIZE {
            return None;
        }
        if isize > 0 {
            spans.push(BgzfBlockSpan {
                start: pos,
                end,
                isize,
            });
        }
        pos = end;
    }
    Some(spans)
}

/// Decompresses a slice of BGZF blocks in parallel using `sirocco` and `rayon`,
/// returning a single concatenated byte buffer.
pub fn decompress_bgzf_batch(
    data: &[u8],
    spans: &[BgzfBlockSpan],
    prefix: &[u8],
) -> Result<Vec<u8>> {
    let total_uncomp: usize = spans.iter().map(|s| s.isize).sum();
    let mut out = vec![0u8; prefix.len() + total_uncomp];
    out[..prefix.len()].copy_from_slice(prefix);

    let chunk_size = BGZF_DECOMP_BLOCKS_PER_TASK;
    let mut slices: Vec<(usize, &mut [u8])> = Vec::new();
    let mut rest = &mut out[prefix.len()..];
    for (idx, span_chunk) in spans.chunks(chunk_size).enumerate() {
        let bytes: usize = span_chunk.iter().map(|s| s.isize).sum();
        let (head, tail) = rest.split_at_mut(bytes);
        slices.push((idx * chunk_size, head));
        rest = tail;
    }

    slices
        .into_par_iter()
        .try_for_each_init(new_gzip_decoder, |dec, (span_base, dst)| -> Result<()> {
            let count = (spans.len() - span_base).min(chunk_size);
            let mut off = 0usize;
            for span in &spans[span_base..span_base + count] {
                let n = decompress_bgzf_block(
                    dec,
                    &data[span.start..span.end],
                    &mut dst[off..off + span.isize],
                )?;
                off += n;
            }
            Ok(())
        })?;

    Ok(out)
}

/// Compresses a single `<= BGZF_MAX_BLOCK_SIZE` slice and appends a complete BGZF block onto `out`.
pub fn compress_bgzf_block_append(
    input: &[u8],
    compressor: &mut BgzfCompressor,
    out: &mut Vec<u8>,
) -> Result<()> {
    if input.len() > BGZF_MAX_BLOCK_SIZE {
        bail!(
            "BGZF block input len {} exceeds max {}",
            input.len(),
            BGZF_MAX_BLOCK_SIZE
        );
    }
    let start = out.len();
    let max_deflate_len = input.len() + 5;
    out.resize(start + 18 + max_deflate_len + 8, 0);

    let crc = crc32fast::hash(input);
    let isize_val = input.len() as u32;

    let p = compressor.compress(
        input,
        &mut out[start + 18..start + 18 + max_deflate_len],
        Flush::Finish,
    );
    let payload_len = if p.done {
        p.output.len()
    } else {
        compressor.reset();
        // Fall back to RFC 1951 stored block (uncompressed)
        let len = input.len() as u16;
        let nlen = !len;
        out[start + 18] = 0x01; // BFINAL=1, BTYPE=00 (uncompressed)
        out[start + 19..start + 21].copy_from_slice(&len.to_le_bytes());
        out[start + 21..start + 23].copy_from_slice(&nlen.to_le_bytes());
        out[start + 23..start + 23 + input.len()].copy_from_slice(input);
        5 + input.len()
    };

    let bsize_usize = payload_len + 25;
    if bsize_usize > u16::MAX as usize {
        bail!("BGZF BSIZE overflow: {bsize_usize}");
    }
    let bsize = bsize_usize as u16;

    // 18-byte BGZF header
    out[start..start + 16].copy_from_slice(&[
        0x1f, 0x8b, 0x08, 0x04, // magic, CM, FLG
        0x00, 0x00, 0x00, 0x00, // MTIME
        0x00, 0xff, // XFL, OS
        0x06, 0x00, // XLEN = 6
        0x42, 0x43, // 'B', 'C'
        0x02, 0x00, // SLEN = 2
    ]);
    out[start + 16..start + 18].copy_from_slice(&bsize.to_le_bytes());

    let trailer_off = start + 18 + payload_len;
    out[trailer_off..trailer_off + 4].copy_from_slice(&crc.to_le_bytes());
    out[trailer_off + 4..trailer_off + 8].copy_from_slice(&isize_val.to_le_bytes());
    out.truncate(trailer_off + 8);
    Ok(())
}

/// Compresses a single `<= BGZF_MAX_BLOCK_SIZE` slice into a complete BGZF block in `out_block`.
pub fn compress_bgzf_block(
    input: &[u8],
    compressor: &mut BgzfCompressor,
    out_block: &mut Vec<u8>,
) -> Result<()> {
    out_block.clear();
    compress_bgzf_block_append(input, compressor, out_block)
}

/// Feeds `input` through a reusable `stage` buffer (`len < BGZF_MAX_BLOCK_SIZE`), emitting full
/// 65,280-byte BGZF blocks directly onto `out` without extra whole-row intermediate copies.
pub fn append_slice_as_bgzf(
    mut input: &[u8],
    stage: &mut Vec<u8>,
    compressor: &mut BgzfCompressor,
    out: &mut Vec<u8>,
) -> Result<()> {
    if !stage.is_empty() {
        let space = BGZF_MAX_BLOCK_SIZE - stage.len();
        if input.len() < space {
            stage.extend_from_slice(input);
            return Ok(());
        }
        stage.extend_from_slice(&input[..space]);
        compress_bgzf_block_append(stage, compressor, out)?;
        stage.clear();
        input = &input[space..];
    }

    while input.len() >= BGZF_MAX_BLOCK_SIZE {
        let (head, tail) = input.split_at(BGZF_MAX_BLOCK_SIZE);
        compress_bgzf_block_append(head, compressor, out)?;
        input = tail;
    }

    if !input.is_empty() {
        stage.extend_from_slice(input);
    }
    Ok(())
}

/// Compresses any remaining partial `stage` bytes onto `out` and clears `stage`.
pub fn flush_stage_as_bgzf(
    stage: &mut Vec<u8>,
    compressor: &mut BgzfCompressor,
    out: &mut Vec<u8>,
) -> Result<()> {
    if !stage.is_empty() {
        compress_bgzf_block_append(stage, compressor, out)?;
        stage.clear();
    }
    Ok(())
}

const ASYNC_WRITER_MAX_SLOTS: usize = 128;
const ASYNC_WRITER_MAX_QUEUED_BYTES: usize = 512 * 1024 * 1024;

struct QueueBudget {
    queued_bytes: usize,
    closed: bool,
}

struct CloseOnExit(Arc<(Mutex<QueueBudget>, Condvar)>);

impl Drop for CloseOnExit {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.0;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.closed = true;
        cvar.notify_all();
    }
}

/// Dedicated background disk-I/O writer thread backed by a slot- and byte-bounded queue
/// over [`DirectBufWriter`].
pub struct AsyncStreamWriter {
    tx: Option<Sender<(Vec<Vec<u8>>, usize)>>,
    budget: Arc<(Mutex<QueueBudget>, Condvar)>,
    max_queued_bytes: usize,
    handle: Option<JoinHandle<Result<File>>>,
}

impl AsyncStreamWriter {
    /// Spawns a dedicated writer thread that owns `inner` and flushes queued byte chunks sequentially.
    pub fn create(inner: DirectBufWriter, write_bgzf_eof: bool) -> Result<Self> {
        Self::create_with_budget(
            inner,
            write_bgzf_eof,
            ASYNC_WRITER_MAX_SLOTS,
            ASYNC_WRITER_MAX_QUEUED_BYTES,
        )
    }

    fn create_with_budget(
        mut inner: DirectBufWriter,
        write_bgzf_eof: bool,
        max_slots: usize,
        max_queued_bytes: usize,
    ) -> Result<Self> {
        let (tx, rx) = bounded::<(Vec<Vec<u8>>, usize)>(max_slots.max(1));
        let budget = Arc::new((
            Mutex::new(QueueBudget {
                queued_bytes: 0,
                closed: false,
            }),
            Condvar::new(),
        ));
        let budget_rx = Arc::clone(&budget);
        let handle = std::thread::Builder::new()
            .name("beaglers-io-wr".into())
            .spawn(move || -> Result<File> {
                let _close_guard = CloseOnExit(Arc::clone(&budget_rx));
                while let Ok((chunks, batch_bytes)) = rx.recv() {
                    let prof = profiler::is_enabled();
                    let t0 = prof.then(Instant::now);
                    let mut written = 0u64;
                    for chunk in &chunks {
                        if !chunk.is_empty() {
                            inner.write_all(chunk)?;
                            written += chunk.len() as u64;
                        }
                    }
                    drop(chunks);
                    {
                        let (lock, cvar) = &*budget_rx;
                        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                        st.queued_bytes = st.queued_bytes.saturating_sub(batch_bytes);
                        cvar.notify_one();
                    }
                    if let Some(t) = t0 {
                        profiler::add_io_thread_write_ns(t.elapsed().as_nanos() as u64);
                    }
                    profiler::add_disk_bytes_out(written);
                }

                let prof = profiler::is_enabled();
                let t0 = prof.then(Instant::now);
                if write_bgzf_eof {
                    inner.write_all(&BGZF_EOF_BLOCK)?;
                    profiler::add_disk_bytes_out(BGZF_EOF_BLOCK.len() as u64);
                }
                let res = inner.finish_into_file();
                if let Some(t) = t0 {
                    profiler::add_io_thread_write_ns(t.elapsed().as_nanos() as u64);
                }
                res
            })?;
        Ok(Self {
            tx: Some(tx),
            budget,
            max_queued_bytes: max_queued_bytes.max(1),
            handle: Some(handle),
        })
    }

    /// Enqueues `chunks` for asynchronous sequential writing (offloading both I/O and buffer drops).
    pub fn send_chunks(&mut self, chunks: Vec<Vec<u8>>) -> Result<()> {
        if chunks.is_empty() {
            return Ok(());
        }
        let _wait = profiler::guard_io_wait();
        if self.tx.is_none() {
            bail!("AsyncStreamWriter already finished");
        }
        let batch_bytes: usize = chunks.iter().map(Vec::len).sum();
        {
            let (lock, cvar) = &*self.budget;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !st.closed
                && st.queued_bytes > 0
                && st.queued_bytes.saturating_add(batch_bytes) > self.max_queued_bytes
            {
                st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            st.queued_bytes = st.queued_bytes.saturating_add(batch_bytes);
        }
        let send_res = self
            .tx
            .as_ref()
            .expect("checked tx.is_some()")
            .send((chunks, batch_bytes));
        if send_res.is_err() {
            {
                let (lock, cvar) = &*self.budget;
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                st.queued_bytes = st.queued_bytes.saturating_sub(batch_bytes);
                cvar.notify_all();
            }
            drop(self.tx.take());
            if let Some(handle) = self.handle.take() {
                match handle.join() {
                    Ok(Err(e)) => return Err(e),
                    Ok(Ok(_)) => bail!("background I/O writer exited unexpectedly"),
                    Err(_) => bail!("background I/O writer thread panicked"),
                }
            }
            bail!("background I/O writer channel closed");
        }
        Ok(())
    }

    /// Closes the channel, waits for the writer thread to finish and flush, and returns the
    /// underlying [`File`] (useful when seeking back to patch a fixed-size header).
    pub fn finish_into_file(mut self) -> Result<File> {
        let _wait = profiler::guard_io_wait();
        drop(self.tx.take());
        if let Some(handle) = self.handle.take() {
            match handle.join() {
                Ok(res) => return res,
                Err(_) => bail!("background I/O writer thread panicked"),
            }
        }
        bail!("AsyncStreamWriter already finished");
    }

    /// Closes the channel, waits for the writer thread to finish and flush, and propagates any error.
    pub fn finish(self) -> Result<()> {
        self.finish_into_file().map(|_| ())
    }
}

impl Drop for AsyncStreamWriter {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Parallel `sirocco` BGZF writer.
pub struct BgzipWriter<W: Write + Send> {
    writer: Option<W>,
    buf: Vec<u8>,
    level: BgzfLevel,
    parallel: bool,
    finished: bool,
}

impl<W: Write + Send> BgzipWriter<W> {
    /// Creates a new `BgzipWriter` using default compression level and available parallelism.
    pub fn new(writer: W) -> Self {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Self::with_options(writer, 6, n_threads)
    }

    /// Creates a new `BgzipWriter` with explicit compression level (`1..=9`) and thread count.
    pub fn with_options(writer: W, level: u8, n_threads: usize) -> Self {
        let lvl = bgzf_level(level);
        let parallel = n_threads > 1;
        let cap = if parallel {
            BGZF_MAX_BLOCK_SIZE * BGZF_WRITE_BATCH_BLOCKS
        } else {
            BGZF_MAX_BLOCK_SIZE
        };
        Self {
            writer: Some(writer),
            buf: Vec::with_capacity(cap),
            level: lvl,
            parallel,
            finished: false,
        }
    }

    /// Compresses and writes already-accumulated buffer blocks in parallel if multi-block.
    fn flush_buffer(&mut self, partial: bool) -> Result<()> {
        let Some(ref mut w) = self.writer else {
            bail!("BgzipWriter already finished");
        };
        let full_bytes = (self.buf.len() / BGZF_MAX_BLOCK_SIZE) * BGZF_MAX_BLOCK_SIZE;
        let to_flush = if partial { self.buf.len() } else { full_bytes };
        if to_flush == 0 {
            return Ok(());
        }

        let slice = &self.buf[..to_flush];
        let n_blocks = to_flush.div_ceil(BGZF_MAX_BLOCK_SIZE);
        if n_blocks == 1 || !self.parallel {
            let mut comp = new_bgzf_compressor(self.level);
            let mut block = Vec::with_capacity(BGZF_MAX_BLOCK_SIZE + 64);
            for chunk in slice.chunks(BGZF_MAX_BLOCK_SIZE) {
                compress_bgzf_block(chunk, &mut comp, &mut block)?;
                w.write_all(&block)?;
            }
        } else {
            let level = self.level;
            let blocks: Result<Vec<Vec<u8>>> = slice
                .par_chunks(BGZF_MAX_BLOCK_SIZE)
                .map_init(
                    || new_bgzf_compressor(level),
                    |comp, chunk| {
                        let mut out_block = Vec::with_capacity(chunk.len() + 32);
                        compress_bgzf_block_append(chunk, comp, &mut out_block)?;
                        Ok(out_block)
                    },
                )
                .collect();
            for block in blocks? {
                w.write_all(&block)?;
            }
        }

        if to_flush == self.buf.len() {
            self.buf.clear();
        } else {
            self.buf.drain(..to_flush);
        }
        Ok(())
    }

    /// Compresses arbitrary pre-chunked slices (`<= BGZF_MAX_BLOCK_SIZE` each) in parallel
    /// and writes them sequentially after flushing any buffered bytes.
    pub fn write_parallel_chunks(&mut self, chunks: &[&[u8]]) -> Result<()> {
        self.flush_buffer(true)?;
        if chunks.is_empty() {
            return Ok(());
        }
        let Some(ref mut w) = self.writer else {
            bail!("BgzipWriter already finished");
        };
        if chunks.len() == 1 || !self.parallel {
            let mut comp = new_bgzf_compressor(self.level);
            let mut block = Vec::with_capacity(BGZF_MAX_BLOCK_SIZE + 64);
            for &chunk in chunks {
                for sub in chunk.chunks(BGZF_MAX_BLOCK_SIZE) {
                    compress_bgzf_block(sub, &mut comp, &mut block)?;
                    w.write_all(&block)?;
                }
            }
        } else {
            let sub_chunks: Vec<&[u8]> = chunks
                .iter()
                .flat_map(|c| c.chunks(BGZF_MAX_BLOCK_SIZE))
                .collect();
            let level = self.level;
            let blocks: Result<Vec<Vec<u8>>> = sub_chunks
                .par_iter()
                .map_init(
                    || new_bgzf_compressor(level),
                    |comp, &chunk| {
                        let mut out_block = Vec::with_capacity(chunk.len() + 32);
                        compress_bgzf_block_append(chunk, comp, &mut out_block)?;
                        Ok(out_block)
                    },
                )
                .collect();
            for block in blocks? {
                w.write_all(&block)?;
            }
        }
        Ok(())
    }

    /// Flushes all data, writes the BGZF EOF empty block, and returns the underlying writer.
    pub fn finish(mut self) -> Result<W> {
        self.finish_inner()?;
        Ok(self.writer.take().expect("writer present before finish"))
    }

    /// Flushes all data and writes the BGZF EOF empty block in-place (for trait objects).
    pub fn finish_in_place(&mut self) -> Result<()> {
        self.finish_inner()
    }

    fn finish_inner(&mut self) -> Result<()> {
        if self.finished {
            return Ok(());
        }
        self.flush_buffer(true)?;
        if let Some(ref mut w) = self.writer {
            w.write_all(&BGZF_EOF_BLOCK)?;
            w.flush()?;
        }
        self.finished = true;
        Ok(())
    }
}

impl<W: Write + Send> Write for BgzipWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.finished {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "BgzipWriter already finished",
            ));
        }
        self.buf.extend_from_slice(buf);
        let batch_threshold = if self.parallel {
            BGZF_MAX_BLOCK_SIZE * BGZF_WRITE_BATCH_BLOCKS
        } else {
            BGZF_MAX_BLOCK_SIZE
        };
        if self.buf.len() >= batch_threshold {
            self.flush_buffer(false)
                .map_err(|e| io::Error::other(e.to_string()))?;
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.finished {
            return Ok(());
        }
        self.flush_buffer(true)
            .map_err(|e| io::Error::other(e.to_string()))?;
        if let Some(ref mut w) = self.writer {
            w.flush()?;
        }
        Ok(())
    }
}

impl<W: Write + Send> Drop for BgzipWriter<W> {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.finish_inner();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn bgzip_roundtrip_multi_block_and_eof() {
        let mut payload = Vec::new();
        for i in 0..10_000 {
            payload.extend_from_slice(format!("line_{i}\tchr22\t{}\tA\tG\n", i * 100).as_bytes());
        }
        assert!(payload.len() > BGZF_MAX_BLOCK_SIZE * 2);

        let mut compressed = Vec::new();
        {
            let mut writer = BgzipWriter::with_options(&mut compressed, 6, 4);
            writer.write_all(&payload).unwrap();
            writer.finish_in_place().unwrap();
        }
        assert!(compressed.ends_with(&BGZF_EOF_BLOCK));

        let mut dec = MultiGzReader::new(&compressed[..]);
        let mut roundtrip = Vec::new();
        dec.read_to_end(&mut roundtrip).unwrap();
        assert_eq!(roundtrip, payload);
    }

    #[test]
    fn bgzip_parallel_chunks_roundtrip() {
        let c1 = vec![b'A'; 70_000];
        let c2 = b"hello world\n".to_vec();
        let mut compressed = Vec::new();
        {
            let mut writer = BgzipWriter::with_options(&mut compressed, 4, 2);
            writer.write_parallel_chunks(&[&c1, &c2]).unwrap();
            writer.finish_in_place().unwrap();
        }
        let mut dec = MultiGzReader::new(&compressed[..]);
        let mut out = Vec::new();
        dec.read_to_end(&mut out).unwrap();
        let mut expected = c1;
        expected.extend_from_slice(&c2);
        assert_eq!(out, expected);
    }

    #[test]
    fn bgzip_index_and_parallel_decompress_roundtrip() {
        let mut payload = Vec::new();
        for i in 0..8_000 {
            payload.extend_from_slice(format!("22\t{}\t.\tA\tG\t.\tPASS\t.\tGT\t0|1\n", i + 1).as_bytes());
        }
        let mut compressed = Vec::new();
        {
            let mut writer = BgzipWriter::with_options(&mut compressed, 6, 4);
            writer.write_all(&payload).unwrap();
            writer.finish_in_place().unwrap();
        }
        let spans = index_bgzf_blocks(&compressed).expect("valid BGZF");
        assert!(spans.len() >= 2);
        let decompressed = decompress_bgzf_batch(&compressed, &spans, b"").unwrap();
        assert_eq!(decompressed, payload);
        assert!(index_bgzf_blocks(b"not a gzip").is_none());
    }

    #[test]
    fn parallel_bgzf_reader_multi_block_concat_and_plain_gzip_fallback() {
        let mut part1 = Vec::new();
        for i in 0..8_000 {
            part1.extend_from_slice(format!("1\t{}\trs{i}\tA\tG\t.\tPASS\t.\tGT\t0|1\n", i + 1).as_bytes());
        }
        let mut part2 = Vec::new();
        for i in 8_000..12_000 {
            part2.extend_from_slice(format!("2\t{}\trs{i}\tC\tT\t.\tPASS\t.\tGT\t1|0\n", i + 1).as_bytes());
        }
        let mut expected = part1.clone();
        expected.extend_from_slice(&part2);
        assert!(expected.len() > 250_000);

        let mut concat_bgzf = Vec::new();
        {
            let mut w1 = BgzipWriter::with_options(&mut concat_bgzf, 3, 2);
            w1.write_all(&part1).unwrap();
            w1.finish_in_place().unwrap();
        }
        {
            let mut w2 = BgzipWriter::with_options(&mut concat_bgzf, 3, 2);
            w2.write_all(&part2).unwrap();
            w2.finish_in_place().unwrap();
        }

        let mut r = ParallelBgzfReader::new(&concat_bgzf[..], 4);
        let mut got = Vec::new();
        r.read_to_end(&mut got).unwrap();
        assert_eq!(got, expected);

        // Plain non-BGZF gzip stream via sirocco::compress
        let plain_gz = sirocco::compress(
            sirocco::Format::Gzip,
            sirocco::deflate::Level::DEFAULT,
            &expected,
        );
        let mut r_fb = ParallelBgzfReader::new(&plain_gz[..], 4);
        let mut got_fb = Vec::new();
        r_fb.read_to_end(&mut got_fb).unwrap();
        assert_eq!(got_fb, expected);
    }

    #[test]
    fn multi_gz_reader_handles_single_multi_large_bgzf_empty_and_truncated() {
        let lvl = sirocco::deflate::Level::DEFAULT;

        // 0-byte empty input -> Ok(0)
        let mut out = Vec::new();
        assert_eq!(MultiGzReader::new(&[][..]).read_to_end(&mut out).unwrap(), 0);

        // Single-member gzip
        let single_payload = b"single gzip member payload\n";
        let single_gz = sirocco::compress(sirocco::Format::Gzip, lvl, single_payload);
        out.clear();
        MultiGzReader::new(&single_gz[..])
            .read_to_end(&mut out)
            .unwrap();
        assert_eq!(out, single_payload);

        // Multi-member concatenated gzip including an empty member between non-empty members
        let m1 = b"first-member|";
        let m_empty = b"";
        let m2 = b"second-member\n";
        let mut multi_gz = Vec::new();
        multi_gz.extend_from_slice(&sirocco::compress(sirocco::Format::Gzip, lvl, m1));
        multi_gz.extend_from_slice(&sirocco::compress(sirocco::Format::Gzip, lvl, m_empty));
        multi_gz.extend_from_slice(&sirocco::compress(sirocco::Format::Gzip, lvl, m2));
        out.clear();
        MultiGzReader::new(&multi_gz[..])
            .read_to_end(&mut out)
            .unwrap();
        assert_eq!(out, b"first-member|second-member\n");

        // > 300 KiB stream exercising make_room sliding window across 256 KiB buffer
        let large_payload: Vec<u8> = (0..320_000)
            .map(|i| ((i * 31 + (i >> 5)) & 0xff) as u8)
            .collect();
        let large_gz = sirocco::compress(sirocco::Format::Gzip, lvl, &large_payload);
        out.clear();
        MultiGzReader::new(&large_gz[..])
            .read_to_end(&mut out)
            .unwrap();
        assert_eq!(out, large_payload);

        // BGZF stream with empty 28-byte EOF block
        let mut bgzf_bytes = Vec::new();
        {
            let mut w = BgzipWriter::with_options(&mut bgzf_bytes, 4, 2);
            w.write_all(&large_payload[..90_000]).unwrap();
            w.finish_in_place().unwrap();
        }
        assert!(bgzf_bytes.ends_with(&BGZF_EOF_BLOCK));
        out.clear();
        MultiGzReader::new(&bgzf_bytes[..])
            .read_to_end(&mut out)
            .unwrap();
        assert_eq!(out, large_payload[..90_000]);

        // Truncated gzip returns Err
        let truncated = &single_gz[..single_gz.len() / 2];
        out.clear();
        assert!(MultiGzReader::new(truncated).read_to_end(&mut out).is_err());
    }

    #[test]
    fn async_stream_writer_byte_budget_roundtrips_and_allows_oversized_batch() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("async_budget.bin");
        let bw = DirectBufWriter::create(&path, IoOptions::default()).unwrap();
        let mut writer = AsyncStreamWriter::create_with_budget(bw, false, 16, 1024).unwrap();
        let budget = Arc::clone(&writer.budget);

        let mut expected = Vec::new();
        for i in 0..8u8 {
            let b1 = vec![i.wrapping_add(1); 300];
            let b2 = vec![i.wrapping_add(17); 300];
            expected.extend_from_slice(&b1);
            expected.extend_from_slice(&b2);
            writer.send_chunks(vec![b1, b2]).unwrap();
        }
        // Single batch larger than max_queued_bytes (4096 > 1024) must still proceed without deadlock.
        let big = vec![0xA5u8; 4096];
        expected.extend_from_slice(&big);
        writer.send_chunks(vec![big]).unwrap();

        let tail = b"final-tail-chunk".to_vec();
        expected.extend_from_slice(&tail);
        writer.send_chunks(vec![tail]).unwrap();

        writer.finish().unwrap();
        {
            let st = budget.0.lock().unwrap();
            assert_eq!(st.queued_bytes, 0);
            assert!(st.closed);
        }
        let actual = std::fs::read(&path).unwrap();
        assert_eq!(actual, expected);
    }
}
