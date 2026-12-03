//! Lustre-aware 4 KiB-aligned `O_DIRECT` (Linux) / `F_NOCACHE` (macOS) sequential and
//! parallel positional I/O primitives, avoiding page-cache / `mmap` I/O storms at HPC scale.

use anyhow::{Context, Result, bail};
use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, Read, Write};
use std::path::Path;
use std::ptr::NonNull;

#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt;

/// Alignment required by Linux `O_DIRECT` (bytes).
pub const DIRECT_ALIGN: usize = 4096;

/// Default Lustre-friendly I/O buffer size (4 MiB).
pub const DEFAULT_IO_BUFFER_BYTES: usize = 4 * 1024 * 1024;

const MIN_IO_BUFFER_BYTES: usize = 64 * 1024;
const MAX_PARALLEL_SLAB_BYTES: usize = 64 * 1024 * 1024;
const PARALLEL_PREAD_MAX_THREADS: usize = 8;

/// I/O configuration shared across `beaglers-io` readers and writers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoOptions {
    pub direct_io: bool,
    pub buffer_bytes: usize,
}

impl Default for IoOptions {
    fn default() -> Self {
        Self {
            direct_io: false,
            buffer_bytes: DEFAULT_IO_BUFFER_BYTES,
        }
    }
}

impl IoOptions {
    /// Constructs aligned `IoOptions`, clamping `buffer_bytes` to a 4 KiB multiple `>= 64 KiB`.
    pub fn new(direct_io: bool, buffer_bytes: usize) -> Self {
        let clamped = buffer_bytes.max(MIN_IO_BUFFER_BYTES);
        let aligned = clamped.next_multiple_of(DIRECT_ALIGN);
        Self {
            direct_io,
            buffer_bytes: aligned,
        }
    }
}

/// 4 KiB-aligned owned byte buffer for `O_DIRECT` transfers.
struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: `AlignedBuf` uniquely owns its heap allocation cleanly across threads.
unsafe impl Send for AlignedBuf {}
// SAFETY: `AlignedBuf` uniquely owns its heap allocation; `&AlignedBuf` only grants `&[u8]`.
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    fn new(len: usize) -> Self {
        let alloc_len = len.max(DIRECT_ALIGN).next_multiple_of(DIRECT_ALIGN);
        let layout = Layout::from_size_align(alloc_len, DIRECT_ALIGN)
            .expect("valid 4096-aligned Layout");
        // SAFETY: `alloc_len >= DIRECT_ALIGN > 0`.
        let raw = unsafe { alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        Self {
            ptr,
            len: alloc_len,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is valid for `self.len` bytes; callers track initialized prefix.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is uniquely owned and valid for `self.len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        let layout = Layout::from_size_align(self.len, DIRECT_ALIGN)
            .expect("valid 4096-aligned Layout");
        // SAFETY: allocated cleanly with the identical `layout` in `AlignedBuf::new`.
        unsafe { dealloc(self.ptr.as_ptr(), layout) };
    }
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[inline]
fn is_direct_unsupported(err: &io::Error) -> bool {
    matches!(
        err.raw_os_error(),
        Some(libc::EINVAL | libc::EOPNOTSUPP | libc::EPERM)
    )
}

#[inline]
fn is_direct_einval(err: &io::Error) -> bool {
    err.raw_os_error() == Some(libc::EINVAL)
}

fn open_read(path: &Path, direct_io: bool) -> Result<(File, bool)> {
    #[cfg(target_os = "linux")]
    if direct_io {
        match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
        {
            Ok(file) => return Ok((file, true)),
            Err(e) if is_direct_unsupported(&e) => {
                log::warn!(
                    "O_DIRECT unsupported for reading {} ({e}); falling back to buffered I/O",
                    path.display()
                );
            }
            Err(e) => {
                return Err(e)
                    .with_context(|| format!("failed to open {} with O_DIRECT", path.display()));
            }
        }
    }

    let file =
        File::open(path).with_context(|| format!("failed to open file: {}", path.display()))?;

    #[cfg(target_os = "macos")]
    if direct_io {
        // Best-effort uncached I/O on macOS (does not require 4 KiB transfer alignment).
        // SAFETY: valid open file descriptor.
        let _ = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
    }

    #[cfg(target_os = "linux")]
    if !direct_io {
        // Best-effort sequential hint for large reads.
        // SAFETY: valid open file descriptor.
        let _ = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_SEQUENTIAL) };
    }

    let _ = direct_io;
    Ok((file, false))
}

fn open_write_create(path: &Path, direct_io: bool) -> Result<(File, bool)> {
    #[cfg(target_os = "linux")]
    if direct_io {
        match OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
        {
            Ok(file) => return Ok((file, true)),
            Err(e) if is_direct_unsupported(&e) => {
                log::warn!(
                    "O_DIRECT unsupported for writing {} ({e}); falling back to buffered I/O",
                    path.display()
                );
            }
            Err(e) => {
                return Err(e)
                    .with_context(|| format!("failed to create {} with O_DIRECT", path.display()));
            }
        }
    }

    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
        .with_context(|| format!("failed to create file: {}", path.display()))?;

    #[cfg(target_os = "macos")]
    if direct_io {
        // SAFETY: valid open file descriptor.
        let _ = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
    }

    let _ = direct_io;
    Ok((file, false))
}

fn disable_direct_io(file: &File) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        let fd = file.as_raw_fd();
        // SAFETY: `F_GETFL` / `F_SETFL` are standard POSIX operations on an open fd.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags < 0 {
            return Err(io::Error::last_os_error());
        }
        let res = unsafe { libc::fcntl(fd, libc::F_SETFL, flags & !libc::O_DIRECT) };
        if res < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    let _ = file;
    Ok(())
}

/// 4 KiB-aligned buffered sequential reader supporting Linux `O_DIRECT` with automatic fallback.
pub struct DirectBufReader {
    file: File,
    file_len: u64,
    file_pos: u64,
    buf: AlignedBuf,
    pos: usize,
    len: usize,
    active_direct: bool,
}

impl DirectBufReader {
    /// Opens `path` with the specified `IoOptions`.
    pub fn open(path: &Path, opts: IoOptions) -> Result<Self> {
        let opts = IoOptions::new(opts.direct_io, opts.buffer_bytes);
        let (file, active_direct) = open_read(path, opts.direct_io)?;
        let file_len = file
            .metadata()
            .with_context(|| format!("failed to stat {}", path.display()))?
            .len();
        Ok(Self {
            file,
            file_len,
            file_pos: 0,
            buf: AlignedBuf::new(opts.buffer_bytes),
            pos: 0,
            len: 0,
            active_direct,
        })
    }

    /// Returns the total byte length of the underlying file at open time.
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    fn refill_inner(&mut self) -> io::Result<&[u8]> {
        if self.pos < self.len {
            return Ok(&self.buf.as_slice()[self.pos..self.len]);
        }
        if self.file_pos >= self.file_len {
            self.pos = 0;
            self.len = 0;
            return Ok(&[]);
        }

        let buf_cap = self.buf.len();
        loop {
            let n = match self.file.read(&mut self.buf.as_mut_slice()[..buf_cap]) {
                Ok(n) => n,
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if self.active_direct && is_direct_einval(&e) => {
                    log::warn!(
                        "O_DIRECT read returned EINVAL at offset {}; switching to buffered I/O",
                        self.file_pos
                    );
                    disable_direct_io(&self.file)?;
                    self.active_direct = false;
                    continue;
                }
                Err(e) => return Err(e),
            };
            self.file_pos += n as u64;
            self.pos = 0;
            self.len = n;
            if self.active_direct
                && (n & (DIRECT_ALIGN - 1)) != 0
                && self.file_pos < self.file_len
            {
                disable_direct_io(&self.file)?;
                self.active_direct = false;
            }
            return Ok(&self.buf.as_slice()[..self.len]);
        }
    }
}

impl Read for DirectBufReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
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

impl BufRead for DirectBufReader {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        self.refill_inner()
    }

    fn consume(&mut self, amt: usize) {
        self.pos = (self.pos + amt).min(self.len);
    }
}

/// Zero-`mmap` positional reader with a 4 KiB-aligned slab and parallel `pread` waves
/// across striped Lustre OSTs.
pub struct DirectPositionalReader {
    file: File,
    file_len: u64,
    slab: AlignedBuf,
    slab_off: u64,
    slab_len: usize,
    chunk_bytes: usize,
    max_slab_bytes: usize,
    active_direct: bool,
}

impl DirectPositionalReader {
    /// Opens `path` for aligned positional reads with optional Linux `O_DIRECT`.
    pub fn open(path: &Path, opts: IoOptions) -> Result<Self> {
        let opts = IoOptions::new(opts.direct_io, opts.buffer_bytes);
        let (file, active_direct) = open_read(path, opts.direct_io)?;
        let file_len = file
            .metadata()
            .with_context(|| format!("failed to stat {}", path.display()))?
            .len();
        let chunk_bytes = opts.buffer_bytes;
        let max_slab_bytes = chunk_bytes
            .saturating_mul(PARALLEL_PREAD_MAX_THREADS)
            .min(MAX_PARALLEL_SLAB_BYTES)
            .max(chunk_bytes);
        let file_aligned = (file_len as usize).next_multiple_of(DIRECT_ALIGN).max(DIRECT_ALIGN);
        let init_slab = chunk_bytes.min(file_aligned).max(DIRECT_ALIGN);
        Ok(Self {
            file,
            file_len,
            slab: AlignedBuf::new(init_slab),
            slab_off: 0,
            slab_len: 0,
            chunk_bytes,
            max_slab_bytes,
            active_direct,
        })
    }

    /// Returns total byte length of the file.
    #[inline]
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Reads `dst.len()` bytes starting at `offset`, prefetching forward up to
    /// `hint_end_offset` (capped by `max_slab_bytes`) via parallel 4 KiB-aligned `pread`s.
    pub fn read_exact_at(
        &mut self,
        offset: u64,
        mut dst: &mut [u8],
        hint_end_offset: u64,
    ) -> Result<()> {
        let end_req = offset
            .checked_add(dst.len() as u64)
            .context("positional read offset overflow")?;
        if end_req > self.file_len {
            bail!(
                "positional read out of bounds: {}..{} > file_len {}",
                offset,
                end_req,
                self.file_len
            );
        }
        let mut cur_off = offset;
        while !dst.is_empty() {
            let slab_end = self.slab_off + (self.slab_len as u64);
            if cur_off >= self.slab_off && cur_off < slab_end {
                let in_slab = (cur_off - self.slab_off) as usize;
                let avail = self.slab_len - in_slab;
                let take = avail.min(dst.len());
                dst[..take].copy_from_slice(&self.slab.as_slice()[in_slab..in_slab + take]);
                cur_off += take as u64;
                dst = &mut dst[take..];
                continue;
            }
            self.refill_slab(cur_off, dst.len(), hint_end_offset)?;
        }
        Ok(())
    }

    fn refill_slab(&mut self, cur_off: u64, min_need: usize, hint_end_offset: u64) -> Result<()> {
        let aligned_off = cur_off & !(DIRECT_ALIGN as u64 - 1);
        let req_end = cur_off + (min_need as u64);
        let want_end = hint_end_offset.max(req_end).min(self.file_len);
        let rem_file_u64 = self.file_len.saturating_sub(aligned_off);
        let rem_file = usize::try_from(rem_file_u64).unwrap_or(self.max_slab_bytes);
        let max_file_aligned = rem_file.next_multiple_of(DIRECT_ALIGN).max(DIRECT_ALIGN);

        let min_span = ((req_end - aligned_off) as usize)
            .next_multiple_of(DIRECT_ALIGN)
            .max(DIRECT_ALIGN);
        let want_span = ((want_end - aligned_off) as usize)
            .next_multiple_of(DIRECT_ALIGN)
            .max(min_span);
        let target_len = want_span
            .max(self.chunk_bytes.min(max_file_aligned))
            .min(self.max_slab_bytes.max(min_span))
            .min(max_file_aligned);

        if self.slab.len() < target_len {
            self.slab = AlignedBuf::new(target_len);
        }

        let valid_total = rem_file_u64.min(target_len as u64) as usize;
        self.pread_slab(aligned_off, target_len, valid_total)?;
        self.slab_off = aligned_off;
        self.slab_len = valid_total;
        Ok(())
    }

    fn pread_slab(
        &mut self,
        aligned_off: u64,
        target_len: usize,
        valid_total: usize,
    ) -> Result<()> {
        let n_chunks = target_len.div_ceil(self.chunk_bytes);
        if n_chunks <= 1 || !cfg!(unix) {
            let res = pread_exact_or_eof(
                &self.file,
                &mut self.slab.as_mut_slice()[..target_len],
                aligned_off,
                valid_total,
            );
            match res {
                Ok(()) => return Ok(()),
                Err(e) if self.active_direct && is_direct_einval(&e) => {
                    log::warn!(
                        "O_DIRECT positional read returned EINVAL at offset {aligned_off}; falling back to buffered I/O"
                    );
                    disable_direct_io(&self.file)?;
                    self.active_direct = false;
                    pread_exact_or_eof(
                        &self.file,
                        &mut self.slab.as_mut_slice()[..target_len],
                        aligned_off,
                        valid_total,
                    )?;
                    return Ok(());
                }
                Err(e) => return Err(e.into()),
            }
        }

        let file = &self.file;
        let chunk_bytes = self.chunk_bytes;
        let slab_slice = &mut self.slab.as_mut_slice()[..target_len];
        let mut saw_einval = false;
        let mut first_err: Option<io::Error> = None;

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_chunks);
            for (idx, chunk) in slab_slice.chunks_mut(chunk_bytes).enumerate() {
                let rel_start = idx * chunk_bytes;
                let expected = valid_total.saturating_sub(rel_start).min(chunk.len());
                let chunk_off = aligned_off + rel_start as u64;
                handles.push(scope.spawn(move || pread_exact_or_eof(file, chunk, chunk_off, expected)));
            }
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        if is_direct_einval(&e) {
                            saw_einval = true;
                        }
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                    Err(_) => {
                        if first_err.is_none() {
                            first_err = Some(io::Error::other("parallel pread worker panicked"));
                        }
                    }
                }
            }
        });

        if saw_einval && self.active_direct {
            log::warn!(
                "O_DIRECT parallel pread returned EINVAL at offset {aligned_off}; falling back to buffered I/O"
            );
            disable_direct_io(&self.file)?;
            self.active_direct = false;
            pread_exact_or_eof(
                &self.file,
                &mut self.slab.as_mut_slice()[..target_len],
                aligned_off,
                valid_total,
            )?;
            return Ok(());
        }
        if let Some(e) = first_err {
            return Err(e.into());
        }
        Ok(())
    }
}

fn pread_exact_or_eof(
    file: &File,
    buf: &mut [u8],
    offset: u64,
    expected_valid: usize,
) -> io::Result<()> {
    #[cfg(unix)]
    {
        let mut read_so_far = 0usize;
        while read_so_far < expected_valid {
            // If `buf.len() > expected_valid`, allow `O_DIRECT` to pass the full 4K-aligned slice
            // as long as `read_so_far == 0`; after partial read we only continue up to `buf.len()`.
            let target = &mut buf[read_so_far..];
            match file.read_at(target, offset + read_so_far as u64) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!(
                            "unexpected EOF reading at offset {}: expected {expected_valid}, got {read_so_far}",
                            offset
                        ),
                    ));
                }
                Ok(n) => read_so_far += n,
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = (file, buf, offset, expected_valid);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "positional read requires unix FileExt::read_at",
        ))
    }
}

/// 4 KiB-aligned buffered sequential writer supporting Linux `O_DIRECT` with tail unaligned
/// flush via `F_SETFL & !O_DIRECT`.
pub struct DirectBufWriter {
    file: Option<File>,
    buf: AlignedBuf,
    len: usize,
    active_direct: bool,
    finished: bool,
}

impl DirectBufWriter {
    /// Creates or truncates `path` with the given `IoOptions`.
    pub fn create(path: &Path, opts: IoOptions) -> Result<Self> {
        let opts = IoOptions::new(opts.direct_io, opts.buffer_bytes);
        let (file, active_direct) = open_write_create(path, opts.direct_io)?;
        Ok(Self {
            file: Some(file),
            buf: AlignedBuf::new(opts.buffer_bytes),
            len: 0,
            active_direct,
            finished: false,
        })
    }

    fn write_all_aware(&mut self, mut slice: &[u8]) -> io::Result<()> {
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| io::Error::other("DirectBufWriter used after finish"))?;
        while !slice.is_empty() {
            match file.write(slice) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "failed to write whole buffer",
                    ));
                }
                Ok(n) => slice = &slice[n..],
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if self.active_direct && is_direct_einval(&e) => {
                    log::warn!("O_DIRECT write returned EINVAL; disabling O_DIRECT fallback");
                    disable_direct_io(file)?;
                    self.active_direct = false;
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    fn flush_aligned_blocks(&mut self) -> io::Result<()> {
        if self.len == 0 {
            return Ok(());
        }
        let to_write = if self.active_direct {
            self.len & !(DIRECT_ALIGN - 1)
        } else {
            self.len
        };
        if to_write == 0 {
            return Ok(());
        }
        // Temporarily copy to bypass split borrow against `&mut self` in `write_all_aware`.
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| io::Error::other("DirectBufWriter used after finish"))?;
        let mut written = 0usize;
        while written < to_write {
            let chunk = &self.buf.as_slice()[written..to_write];
            match file.write(chunk) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "failed to write whole buffer",
                    ));
                }
                Ok(n) => written += n,
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if self.active_direct && is_direct_einval(&e) => {
                    log::warn!("O_DIRECT write returned EINVAL; disabling O_DIRECT fallback");
                    disable_direct_io(file)?;
                    self.active_direct = false;
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
        let rem = self.len - to_write;
        if rem > 0 {
            self.buf.as_mut_slice().copy_within(to_write..self.len, 0);
        }
        self.len = rem;
        Ok(())
    }

    /// Flushes all buffered bytes (disabling `O_DIRECT` if needed for any `< 4 KiB` tail)
    /// and returns the flushed `File`.
    pub fn finish_into_file(mut self) -> Result<File> {
        self.finish_in_place()?;
        Ok(self.file.take().expect("file present before finish"))
    }

    /// Flushes all buffered bytes (including any unaligned `< 4 KiB` tail) and closes cleanly.
    pub fn finish(mut self) -> Result<()> {
        self.finish_in_place()?;
        Ok(())
    }

    /// In-place final flush suitable for `&mut self` callers (e.g., `Drop` / trait impls).
    pub fn finish_in_place(&mut self) -> Result<()> {
        if self.finished {
            return Ok(());
        }
        self.flush_aligned_blocks()?;
        if self.active_direct {
            if let Some(ref file) = self.file {
                disable_direct_io(file)?;
            }
            self.active_direct = false;
        }
        self.flush_aligned_blocks()?;
        if let Some(ref mut file) = self.file {
            file.flush()?;
        }
        self.finished = true;
        Ok(())
    }
}

impl Write for DirectBufWriter {
    fn write(&mut self, mut src: &[u8]) -> io::Result<usize> {
        let total = src.len();
        while !src.is_empty() {
            if self.len == self.buf.len() {
                self.flush_aligned_blocks()?;
            }
            if !self.active_direct && self.len == 0 && src.len() >= self.buf.len() {
                self.write_all_aware(src)?;
                return Ok(total);
            }
            let space = self.buf.len() - self.len;
            let take = space.min(src.len());
            self.buf.as_mut_slice()[self.len..self.len + take].copy_from_slice(&src[..take]);
            self.len += take;
            src = &src[take..];
        }
        Ok(total)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.flush_aligned_blocks()?;
        if !self.active_direct
            && let Some(ref mut file) = self.file
        {
            file.flush()?;
        }
        Ok(())
    }
}

impl Drop for DirectBufWriter {
    fn drop(&mut self) {
        if !self.finished && self.file.is_some() {
            let _ = self.finish_in_place();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Seek, SeekFrom};
    use tempfile::tempdir;

    #[test]
    fn direct_buf_writer_and_reader_roundtrip_unaligned_and_header_patch() {
        let dir = tempdir().unwrap();
        for &direct in &[false, true] {
            for &size in &[3usize, 4095, 4096, 4097, 150_003] {
                let p = dir.path().join(format!("rw_{direct}_{size}.bin"));
                let opts = IoOptions::new(direct, 64 * 1024);
                let payload: Vec<u8> = (0..size).map(|i| ((i * 31 + 7) % 251) as u8).collect();

                let mut w = DirectBufWriter::create(&p, opts).unwrap();
                w.write_all(&[0u8; 12]).unwrap();
                if size > 12 {
                    w.write_all(&payload[12..]).unwrap();
                } else {
                    // Re-test plain exact payload for tiny files
                    drop(w);
                    let mut w2 = DirectBufWriter::create(&p, opts).unwrap();
                    w2.write_all(&payload).unwrap();
                    w2.finish().unwrap();
                    let mut r = DirectBufReader::open(&p, opts).unwrap();
                    let mut got = Vec::new();
                    r.read_to_end(&mut got).unwrap();
                    assert_eq!(got, payload);
                    continue;
                }
                let mut f = w.finish_into_file().unwrap();
                f.seek(SeekFrom::Start(0)).unwrap();
                f.write_all(&payload[..12]).unwrap();
                f.flush().unwrap();

                let mut r = DirectBufReader::open(&p, opts).unwrap();
                assert_eq!(r.file_len(), size as u64);
                let mut got = Vec::new();
                r.read_to_end(&mut got).unwrap();
                assert_eq!(got, payload, "mismatch at direct={direct}, size={size}");
            }
        }
    }

    #[test]
    fn direct_positional_reader_parallel_pread_and_boundary_reads() {
        let dir = tempdir().unwrap();
        let p = dir.path().join("pos_500k.bin");
        let len = 500_003usize;
        let data: Vec<u8> = (0..len).map(|i| ((i * 17 + 3) % 253) as u8).collect();
        std::fs::write(&p, &data).unwrap();

        for &direct in &[false, true] {
            let opts = IoOptions::new(direct, 64 * 1024);
            let mut pr = DirectPositionalReader::open(&p, opts).unwrap();
            assert_eq!(pr.file_len(), len as u64);

            // Cross chunk boundaries, sparse offsets, and full-wave prefetch hint
            let mut row = vec![0u8; 321];
            for off in [0usize, 3, 4093, 65_530, 131_070, 262_140, 499_680] {
                pr.read_exact_at(off as u64, &mut row, len as u64).unwrap();
                assert_eq!(&row[..], &data[off..off + 321], "off={off} direct={direct}");
            }
        }
    }
}
