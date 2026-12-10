//! Streaming VCF input: header parsing and a background reader thread per file that hands
//! batches of complete lines to the joiner. BGZF is decompressed in parallel by the crate's
//! `ParallelBgzfReader`; `.bcf` is piped through `bcftools view`.

use anyhow::{Context, Result, bail};
use beaglers::io::bcf::is_bcf_path;
use beaglers::io::bgzip::open_maybe_gzip;
use crossbeam_channel::{Receiver, bounded};
use memchr::memchr_iter;
use std::io::Read;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;

const READ_CHUNK_BYTES: usize = 16 << 20;
const READ_AHEAD_CHUNKS: usize = 4;

/// Byte source that yields buffers of complete `\n`-terminated lines.
struct Source {
    reader: Box<dyn Read + Send>,
    child: Option<Child>,
    leftover: Vec<u8>,
    eof: bool,
}

impl Source {
    fn open(path: &Path) -> Result<Self> {
        if is_bcf_path(path) {
            let mut child = Command::new("bcftools")
                .args(["view", "-Ov", "--no-version"])
                .arg(path)
                .stdout(Stdio::piped())
                .spawn()
                .with_context(|| format!("{} is BCF: bcftools must be on PATH", path.display()))?;
            let stdout = child.stdout.take().context("bcftools stdout")?;
            return Ok(Self::new(Box::new(stdout), Some(child)));
        }
        let reader = open_maybe_gzip(path).with_context(|| format!("failed to open {}", path.display()))?;
        Ok(Self::new(Box::new(reader), None))
    }

    fn new(reader: Box<dyn Read + Send>, child: Option<Child>) -> Self {
        Self {
            reader,
            child,
            leftover: Vec::new(),
            eof: false,
        }
    }

    fn next_buffer(&mut self) -> Result<Option<Vec<u8>>> {
        loop {
            if self.eof {
                if let Some(mut c) = self.child.take() {
                    let status = c.wait()?;
                    if !status.success() {
                        bail!("bcftools view exited with {status}");
                    }
                }
                if self.leftover.is_empty() {
                    return Ok(None);
                }
                let mut buf = std::mem::take(&mut self.leftover);
                buf.push(b'\n');
                return Ok(Some(buf));
            }
            let mut buf = std::mem::take(&mut self.leftover);
            let start = buf.len();
            buf.resize(start + READ_CHUNK_BYTES, 0);
            let mut filled = start;
            while filled < buf.len() {
                let n = self.reader.read(&mut buf[filled..])?;
                if n == 0 {
                    self.eof = true;
                    break;
                }
                filled += n;
            }
            buf.truncate(filled);
            match buf.iter().rposition(|&b| b == b'\n') {
                Some(nl) => {
                    self.leftover.extend_from_slice(&buf[nl + 1..]);
                    buf.truncate(nl + 1);
                    return Ok(Some(buf));
                }
                None => self.leftover = buf,
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Header {
    pub samples: Vec<String>,
    pub contigs: Vec<String>,
    pub source: String,
}

/// An opened VCF: parsed header plus a channel of record batches from a reader thread.
pub struct VcfStream {
    pub header: Header,
    pub chunks: Receiver<Result<Chunk>>,
}

/// Parses the header, then moves the source onto a reader thread.
pub fn open_vcf(path: &Path) -> Result<VcfStream> {
    let (header, src, rest) = read_header(path)?;
    Ok(VcfStream {
        header,
        chunks: spawn_reader(src, rest),
    })
}

/// The first buffer of data records, read synchronously (used for precision detection).
pub fn first_records(path: &Path) -> Result<Vec<u8>> {
    let (_, mut src, rest) = read_header(path)?;
    let buf = if rest.contains(&b'\n') { rest } else { src.next_buffer()?.unwrap_or_default() };
    Ok(buf)
}

/// Parses header lines; returns the source positioned after `#CHROM` plus any data bytes
/// already read past it.
fn read_header(path: &Path) -> Result<(Header, Source, Vec<u8>)> {
    let mut src = Source::open(path)?;
    let mut header = Header::default();
    while let Some(buf) = src.next_buffer()? {
        let mut start = 0usize;
        for nl in memchr_iter(b'\n', &buf) {
            let line = trim_cr(&buf[start..nl]);
            start = nl + 1;
            if let Some(body) = line.strip_prefix(b"##contig=<") {
                let s = String::from_utf8_lossy(body);
                if let Some(id) = s.trim_end_matches('>').split(',').find_map(|kv| kv.strip_prefix("ID=")) {
                    header.contigs.push(id.to_owned());
                }
            } else if let Some(body) = line.strip_prefix(b"##source=") {
                header.source = String::from_utf8_lossy(body).trim_matches('"').to_owned();
            } else if line.starts_with(b"#CHROM") {
                header.samples = std::str::from_utf8(line)?.split('\t').skip(9).map(str::to_owned).collect();
                let rest = buf[start..].to_vec();
                return Ok((header, src, rest));
            }
        }
    }
    bail!("{}: missing #CHROM header line", path.display())
}

#[inline]
fn trim_cr(line: &[u8]) -> &[u8] {
    line.strip_suffix(b"\r").unwrap_or(line)
}

/// A batch of data lines sharing one buffer.
pub struct Chunk {
    buf: Arc<Vec<u8>>,
    lines: Vec<(usize, usize)>,
}

fn split_lines(buf: Vec<u8>) -> Chunk {
    let mut lines = Vec::with_capacity(buf.len() / 256 + 1);
    let mut start = 0usize;
    for nl in memchr_iter(b'\n', &buf) {
        let end = start + trim_cr(&buf[start..nl]).len();
        if end > start && buf[start] != b'#' {
            lines.push((start, end));
        }
        start = nl + 1;
    }
    Chunk {
        buf: Arc::new(buf),
        lines,
    }
}

fn spawn_reader(mut src: Source, rest: Vec<u8>) -> Receiver<Result<Chunk>> {
    let (tx, rx) = bounded::<Result<Chunk>>(READ_AHEAD_CHUNKS);
    std::thread::spawn(move || {
        if !rest.is_empty() && tx.send(Ok(split_lines(rest))).is_err() {
            return;
        }
        loop {
            let msg = match src.next_buffer() {
                Ok(Some(buf)) => Ok(split_lines(buf)),
                Ok(None) => return,
                Err(e) => Err(e),
            };
            let failed = msg.is_err();
            if tx.send(msg).is_err() || failed {
                return;
            }
        }
    });
    rx
}

/// A cheap, owned handle to one record line.
#[derive(Clone)]
pub struct LineRef {
    buf: Arc<Vec<u8>>,
    start: usize,
    end: usize,
}

impl LineRef {
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.buf[self.start..self.end]
    }
}

/// Peekable record cursor over a reader thread's batches.
pub struct Cursor {
    chunks: Receiver<Result<Chunk>>,
    chunk: Option<Chunk>,
    idx: usize,
    pub last_key: (u32, u64),
    pub label: String,
}

impl Cursor {
    pub fn new(chunks: Receiver<Result<Chunk>>, label: String) -> Self {
        Self {
            chunks,
            chunk: None,
            idx: 0,
            last_key: (0, 0),
            label,
        }
    }

    pub fn peek(&mut self) -> Result<Option<LineRef>> {
        loop {
            if let Some(c) = &self.chunk
                && self.idx < c.lines.len()
            {
                let (start, end) = c.lines[self.idx];
                return Ok(Some(LineRef {
                    buf: Arc::clone(&c.buf),
                    start,
                    end,
                }));
            }
            match self.chunks.recv() {
                Ok(next) => {
                    self.chunk = Some(next?);
                    self.idx = 0;
                }
                Err(_) => {
                    self.chunk = None;
                    return Ok(None);
                }
            }
        }
    }

    pub fn advance(&mut self) {
        self.idx += 1;
    }
}
