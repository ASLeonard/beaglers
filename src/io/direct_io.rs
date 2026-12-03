//! Lustre-aware 4 KiB-aligned `O_DIRECT` (Linux) / `F_NOCACHE` (macOS) sequential and
//! parallel positional I/O primitives, avoiding page-cache / `mmap` I/O storms at HPC scale.

use anyhow::{Context, Result, bail};
use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, Read, Write};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::OnceLock;

#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt;

/// Minimum alignment floor required by Linux `O_DIRECT` (bytes).
pub const DIRECT_ALIGN: usize = 4096;

/// Preferred Lustre stripe alignment (1 MiB) for large sequential/positional I/O.
const LUSTRE_STRIPE_ALIGN: usize = 1024 * 1024;

/// Default Lustre-friendly I/O buffer size (4 MiB).
pub const DEFAULT_IO_BUFFER_BYTES: usize = 4 * 1024 * 1024;

const MIN_IO_BUFFER_BYTES: usize = 64 * 1024;
const MAX_PARALLEL_SLAB_BYTES: usize = 64 * 1024 * 1024;
const PARALLEL_PREAD_MAX_THREADS: usize = 8;

/// Returns the runtime OS page size (at least [`DIRECT_ALIGN`]) cached across calls.
#[inline]
pub fn direct_align() -> usize {
    static ALIGN: OnceLock<usize> = OnceLock::new();
    *ALIGN.get_or_init(|| {
        #[cfg(unix)]
        {
            // SAFETY: `sysconf(_SC_PAGESIZE)` is always safe to call.
            let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            if ps > 0 {
                let ps_u = ps as usize;
                if ps_u.is_power_of_two() {
                    return ps_u.max(DIRECT_ALIGN);
                }
            }
        }
        DIRECT_ALIGN
    })
}

/// I/O configuration shared across `beaglers-io` readers and writers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoOptions {
    pub direct_io: bool,
    pub buffer_bytes: usize,
    pub io_threads: usize,
}

impl Default for IoOptions {
    fn default() -> Self {
        Self {
            direct_io: false,
            buffer_bytes: DEFAULT_IO_BUFFER_BYTES,
            io_threads: PARALLEL_PREAD_MAX_THREADS,
        }
    }
}

impl IoOptions {
    /// Constructs page-aligned `IoOptions`, clamping `buffer_bytes` to a page multiple `>= 64 KiB`.
    pub fn new(direct_io: bool, buffer_bytes: usize) -> Self {
        let align = direct_align();
        let clamped = buffer_bytes.max(MIN_IO_BUFFER_BYTES);
        let aligned = clamped.next_multiple_of(align);
        Self {
            direct_io,
            buffer_bytes: aligned,
            io_threads: PARALLEL_PREAD_MAX_THREADS,
        }
    }

    /// Sets the parallel positional-I/O thread limit (clamped to `1..=8`).
    pub fn with_io_threads(mut self, threads: usize) -> Self {
        self.io_threads = threads.clamp(1, PARALLEL_PREAD_MAX_THREADS);
        self
    }
}

/// 4 KiB / page-aligned owned byte buffer for `O_DIRECT` transfers.
struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
    align: usize,
}

// SAFETY: `AlignedBuf` uniquely owns its heap allocation cleanly across threads.
unsafe impl Send for AlignedBuf {}
// SAFETY: `AlignedBuf` uniquely owns its heap allocation; `&AlignedBuf` only grants `&[u8]`.
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    fn new(len: usize, align: usize) -> Self {
        let align = align.max(DIRECT_ALIGN);
        let alloc_len = len.max(align).next_multiple_of(align);
        let layout =
            Layout::from_size_align(alloc_len, align).expect("valid page-aligned Layout");
        // SAFETY: `alloc_len >= DIRECT_ALIGN > 0`.
        let raw = unsafe { alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        Self {
            ptr,
            len: alloc_len,
            align,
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
        let layout = Layout::from_size_align(self.len, self.align)
            .expect("valid page-aligned Layout");
        // SAFETY: allocated cleanly with the identical `layout` in `AlignedBuf::new`.
        unsafe { dealloc(self.ptr.as_ptr(), layout) };
    }
}

/// Best-effort hint to read ahead sequentially on Linux page-cached files.
#[inline]
pub fn advise_sequential(file: &File) {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: valid open file descriptor.
        let _ = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_SEQUENTIAL) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = file;
}

/// Best-effort hint to drop already-consumed `[offset, offset + len)` pages on Linux.
#[inline]
pub fn advise_dontneed(file: &File, offset: u64, len: usize) {
    #[cfg(target_os = "linux")]
    {
        if len > 0 && offset <= i64::MAX as u64 {
            let max_len = (i64::MAX as u64).saturating_sub(offset);
            let clamped = (len as u64).min(max_len);
            if clamped > 0 {
                // SAFETY: valid open file descriptor with non-negative `off_t` range.
                let _ = unsafe {
                    libc::posix_fadvise(
                        file.as_raw_fd(),
                        offset as libc::off_t,
                        clamped as libc::off_t,
                        libc::POSIX_FADV_DONTNEED,
                    )
                };
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (file, offset, len);
}

#[inline]
fn is_direct_unsupported(err: &io::Error) -> bool {
    matches!(
        err.raw_os_error(),
        Some(libc::EINVAL | libc::EOPNOTSUPP | libc::EPERM)
    )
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
        // Best-effort uncached I/O on macOS (does not require page-aligned transfers).
        // SAFETY: valid open file descriptor.
        let _ = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
    }

    if !direct_io {
        advise_sequential(&file);
    }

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

/// Page-aligned buffered sequential reader supporting Linux `O_DIRECT` with automatic fallback.
pub struct DirectBufReader {
    file: File,
    file_len: u64,
    file_pos: u64,
    buf: AlignedBuf,
    pos: usize,
    len: usize,
    align: usize,
    is_regular_file: bool,
    active_direct: bool,
    prev_read_off: u64,
    prev_read_len: usize,
}

impl DirectBufReader {
    /// Opens `path` with the specified `IoOptions`.
    pub fn open(path: &Path, opts: IoOptions) -> Result<Self> {
        let align = direct_align();
        let opts = IoOptions::new(opts.direct_io, opts.buffer_bytes);
        let (file, mut active_direct) = open_read(path, opts.direct_io)?;
        let meta = file
            .metadata()
            .with_context(|| format!("failed to stat {}", path.display()))?;
        let is_regular_file = meta.is_file();
        let file_len = meta.len();
        if !is_regular_file && active_direct {
            disable_direct_io(&file)?;
            active_direct = false;
        }
        Ok(Self {
            file,
            file_len,
            file_pos: 0,
            buf: AlignedBuf::new(opts.buffer_bytes, align),
            pos: 0,
            len: 0,
            align,
            is_regular_file,
            active_direct,
            prev_read_off: 0,
            prev_read_len: 0,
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
        if self.is_regular_file && self.file_pos >= self.file_len {
            if !self.active_direct && self.prev_read_len > 0 {
                advise_dontneed(&self.file, self.prev_read_off, self.prev_read_len);
                self.prev_read_len = 0;
            }
            self.pos = 0;
            self.len = 0;
            return Ok(&[]);
        }

        if !self.active_direct && self.is_regular_file && self.prev_read_len > 0 {
            advise_dontneed(&self.file, self.prev_read_off, self.prev_read_len);
            self.prev_read_len = 0;
        }

        let buf_cap = self.buf.len();
        loop {
            let n = match self.file.read(&mut self.buf.as_mut_slice()[..buf_cap]) {
                Ok(n) => n,
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if self.active_direct && is_direct_unsupported(&e) => {
                    log::warn!(
                        "O_DIRECT read unsupported at offset {} ({e}); switching to buffered I/O",
                        self.file_pos
                    );
                    disable_direct_io(&self.file)?;
                    self.active_direct = false;
                    continue;
                }
                Err(e) => return Err(e),
            };
            let read_start = self.file_pos;
            self.file_pos += n as u64;
            self.pos = 0;
            self.len = n;
            self.prev_read_off = read_start;
            self.prev_read_len = n;
            if self.active_direct
                && (n & (self.align - 1)) != 0
                && (!self.is_regular_file || self.file_pos < self.file_len)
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

/// Zero-`mmap` positional reader with a page-aligned slab and parallel `pread` waves
/// across striped Lustre OSTs.
pub struct DirectPositionalReader {
    file: File,
    file_len: u64,
    slab: AlignedBuf,
    slab_off: u64,
    slab_len: usize,
    chunk_bytes: usize,
    max_slab_bytes: usize,
    align: usize,
    max_io_threads: usize,
    active_direct: bool,
}

impl DirectPositionalReader {
    /// Opens `path` for aligned positional reads with optional Linux `O_DIRECT`.
    pub fn open(path: &Path, opts: IoOptions) -> Result<Self> {
        let align = direct_align();
        let max_io_threads = opts.io_threads.clamp(1, PARALLEL_PREAD_MAX_THREADS);
        let opts = IoOptions::new(opts.direct_io, opts.buffer_bytes).with_io_threads(max_io_threads);
        let (file, active_direct) = open_read(path, opts.direct_io)?;
        let file_len = file
            .metadata()
            .with_context(|| format!("failed to stat {}", path.display()))?
            .len();
        let chunk_bytes = opts.buffer_bytes;
        let max_slab_bytes = chunk_bytes
            .saturating_mul(max_io_threads)
            .min(MAX_PARALLEL_SLAB_BYTES.max(chunk_bytes))
            .max(chunk_bytes);
        let init_slab = (file_len.min(chunk_bytes as u64) as usize)
            .next_multiple_of(align)
            .max(align);
        Ok(Self {
            file,
            file_len,
            slab: AlignedBuf::new(init_slab, align),
            slab_off: 0,
            slab_len: 0,
            chunk_bytes,
            max_slab_bytes,
            align,
            max_io_threads,
            active_direct,
        })
    }

    /// Returns total byte length of the file.
    #[inline]
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn slab_len(&self) -> usize {
        self.slab_len
    }

    /// Reads `dst.len()` bytes starting at `offset`, prefetching forward up to
    /// `hint_end_offset` (capped by `max_slab_bytes`) via parallel page/stripe-aligned `pread`s.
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
        if !self.active_direct
            && self.slab_len > 0
            && cur_off >= self.slab_off.saturating_add(self.slab_len as u64)
        {
            advise_dontneed(&self.file, self.slab_off, self.slab_len);
        }

        let off_align = if self.chunk_bytes >= LUSTRE_STRIPE_ALIGN
            && self.max_slab_bytes >= 2 * LUSTRE_STRIPE_ALIGN
            && hint_end_offset.saturating_sub(cur_off) >= LUSTRE_STRIPE_ALIGN as u64
        {
            LUSTRE_STRIPE_ALIGN as u64
        } else {
            self.align as u64
        };
        let aligned_off = cur_off & !(off_align - 1);

        let rem_file_u64 = self.file_len.saturating_sub(aligned_off);
        let capped_rem = rem_file_u64.min(self.max_slab_bytes as u64) as usize;
        let max_file_aligned = capped_rem
            .next_multiple_of(self.align)
            .max(self.align)
            .min(self.max_slab_bytes);

        let req_end = cur_off.saturating_add(min_need as u64).min(self.file_len);
        let want_end = hint_end_offset.max(req_end).min(self.file_len);

        let min_span_u64 = req_end
            .saturating_sub(aligned_off)
            .min(self.max_slab_bytes as u64);
        let min_span = (min_span_u64 as usize)
            .next_multiple_of(self.align)
            .max(self.align)
            .min(self.max_slab_bytes);

        let want_span_u64 = want_end
            .saturating_sub(aligned_off)
            .min(self.max_slab_bytes as u64);
        let want_span = (want_span_u64 as usize)
            .next_multiple_of(self.align)
            .max(min_span)
            .min(self.max_slab_bytes);

        let min_prefetch = if want_end > req_end {
            self.chunk_bytes.min(max_file_aligned)
        } else {
            min_span
        };
        let target_len = want_span
            .max(min_prefetch)
            .min(self.max_slab_bytes)
            .min(max_file_aligned);

        if self.slab.len() < target_len {
            self.slab = AlignedBuf::new(target_len, self.align);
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
        if n_chunks <= 1 || self.max_io_threads <= 1 || !cfg!(unix) {
            let res = pread_exact_or_eof(
                &self.file,
                &mut self.slab.as_mut_slice()[..target_len],
                aligned_off,
                valid_total,
            );
            match res {
                Ok(()) => return Ok(()),
                Err(e) if self.active_direct && is_direct_unsupported(&e) => {
                    log::warn!(
                        "O_DIRECT positional read unsupported at offset {aligned_off} ({e}); falling back to buffered I/O"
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
        let mut saw_unsupported = false;
        let mut first_err: Option<io::Error> = None;

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_chunks);
            for (idx, chunk) in slab_slice.chunks_mut(chunk_bytes).enumerate() {
                let rel_start = idx * chunk_bytes;
                let expected = valid_total.saturating_sub(rel_start).min(chunk.len());
                let chunk_off = aligned_off + rel_start as u64;
                handles
                    .push(scope.spawn(move || pread_exact_or_eof(file, chunk, chunk_off, expected)));
            }
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        if is_direct_unsupported(&e) {
                            saw_unsupported = true;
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

        if saw_unsupported && self.active_direct {
            log::warn!(
                "O_DIRECT parallel pread unsupported at offset {aligned_off}; falling back to buffered I/O"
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

/// Page-aligned buffered sequential writer supporting Linux `O_DIRECT` with tail unaligned
/// flush via `F_SETFL & !O_DIRECT`.
pub struct DirectBufWriter {
    file: Option<File>,
    buf: AlignedBuf,
    len: usize,
    align: usize,
    active_direct: bool,
    finished: bool,
}

impl DirectBufWriter {
    /// Creates or truncates `path` with the given `IoOptions`.
    pub fn create(path: &Path, opts: IoOptions) -> Result<Self> {
        let align = direct_align();
        let opts = IoOptions::new(opts.direct_io, opts.buffer_bytes);
        let (file, active_direct) = open_write_create(path, opts.direct_io)?;
        Ok(Self {
            file: Some(file),
            buf: AlignedBuf::new(opts.buffer_bytes, align),
            len: 0,
            align,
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
                Err(e) if self.active_direct && is_direct_unsupported(&e) => {
                    log::warn!("O_DIRECT write unsupported ({e}); disabling O_DIRECT fallback");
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
            self.len & !(self.align - 1)
        } else {
            self.len
        };
        if to_write == 0 {
            return Ok(());
        }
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
                Ok(n) => {
                    written += n;
                    if self.active_direct && written < to_write && (n & (self.align - 1)) != 0 {
                        log::warn!(
                            "O_DIRECT write returned unaligned short count ({n}); disabling O_DIRECT fallback"
                        );
                        disable_direct_io(file)?;
                        self.active_direct = false;
                    }
                }
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if self.active_direct && is_direct_unsupported(&e) => {
                    log::warn!("O_DIRECT write unsupported ({e}); disabling O_DIRECT fallback");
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

    /// Flushes all buffered bytes, clears `O_DIRECT` if still active so subsequent
    /// unaligned header patches work cleanly, and returns the flushed `File`.
    pub fn finish_into_file(mut self) -> Result<File> {
        self.finish_in_place()?;
        let file = self.file.take().expect("file present before finish");
        if self.active_direct {
            disable_direct_io(&file)?;
            self.active_direct = false;
        }
        Ok(file)
    }

    /// Flushes all buffered bytes (including any unaligned tail) and closes cleanly.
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
        if self.active_direct && self.len > 0 {
            if let Some(ref file) = self.file {
                disable_direct_io(file)?;
            }
            self.active_direct = false;
            self.flush_aligned_blocks()?;
        }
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
                // Keep buffered writes stripe/buffer-aligned and hold any remainder in `self.buf`.
                let aligned_len = (src.len() / self.buf.len()) * self.buf.len();
                self.write_all_aware(&src[..aligned_len])?;
                src = &src[aligned_len..];
                continue;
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
        let align = direct_align();
        let sizes = [
            3usize,
            4095,
            4096,
            4097,
            align - 1,
            align,
            align + 1,
            2 * align,
            150_003,
        ];
        for &direct in &[false, true] {
            for &size in &sizes {
                let p = dir.path().join(format!("rw_{direct}_{size}.bin"));
                let opts = IoOptions::new(direct, 64 * 1024);
                let payload: Vec<u8> = (0..size).map(|i| ((i * 31 + 7) % 251) as u8).collect();

                let mut w = DirectBufWriter::create(&p, opts).unwrap();
                w.write_all(&[0u8; 12]).unwrap();
                if size > 12 {
                    w.write_all(&payload[12..]).unwrap();
                } else {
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
    fn direct_buf_writer_large_unaligned_chunks_and_followups() {
        let dir = tempdir().unwrap();
        for &direct in &[false, true] {
            let p = dir.path().join(format!("big_unaligned_{direct}.bin"));
            let opts = IoOptions::new(direct, 64 * 1024);
            let mut expected = Vec::new();
            let c1: Vec<u8> = (0..100_000).map(|i| ((i * 13 + 5) % 251) as u8).collect();
            let c2: Vec<u8> = (0..70_005).map(|i| ((i * 7 + 11) % 241) as u8).collect();
            let c3 = b"tail_bytes".to_vec();

            let mut w = DirectBufWriter::create(&p, opts).unwrap();
            w.write_all(&c1).unwrap();
            w.write_all(&c2).unwrap();
            w.write_all(&c3).unwrap();
            w.finish().unwrap();

            expected.extend_from_slice(&c1);
            expected.extend_from_slice(&c2);
            expected.extend_from_slice(&c3);

            let mut r = DirectBufReader::open(&p, opts).unwrap();
            let mut got = Vec::new();
            r.read_to_end(&mut got).unwrap();
            assert_eq!(got, expected);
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
            for &io_threads in &[1usize, 8usize] {
                let opts = IoOptions::new(direct, 64 * 1024).with_io_threads(io_threads);
                let mut pr = DirectPositionalReader::open(&p, opts).unwrap();
                assert_eq!(pr.file_len(), len as u64);

                let mut row = vec![0u8; 321];
                for off in [0usize, 3, 4093, 65_530, 131_070, 262_140, 499_680] {
                    pr.read_exact_at(off as u64, &mut row, len as u64).unwrap();
                    assert_eq!(
                        &row[..],
                        &data[off..off + 321],
                        "off={off} direct={direct} io_threads={io_threads}"
                    );
                }
            }

            // Multi-slab read larger than `max_slab_bytes` (64 KiB * 1 thread = 64 KiB).
            let single_opts = IoOptions::new(direct, 64 * 1024).with_io_threads(1);
            let mut pr = DirectPositionalReader::open(&p, single_opts).unwrap();
            let mut big = vec![0u8; 150_000];
            pr.read_exact_at(12_345, &mut big, len as u64).unwrap();
            assert_eq!(&big[..], &data[12_345..12_345 + 150_000]);
        }

        // 1 MiB Lustre stripe-aligned jump (> 2.5 MiB file) + point-read vs wave-read check.
        let big_p = dir.path().join("pos_stripe.bin");
        let big_len = 2_600_007usize;
        let big_data: Vec<u8> = (0..big_len).map(|i| ((i * 29 + 1) % 247) as u8).collect();
        std::fs::write(&big_p, &big_data).unwrap();
        let stripe_opts = IoOptions::new(true, LUSTRE_STRIPE_ALIGN).with_io_threads(2);
        let mut pr = DirectPositionalReader::open(&big_p, stripe_opts).unwrap();
        let mut magic = [0u8; 3];
        pr.read_exact_at(0, &mut magic, 3).unwrap();
        assert_eq!(&magic, &big_data[..3]);
        assert!(
            pr.slab_len() <= direct_align(),
            "point read should load at most one page ({}), got {}",
            direct_align(),
            pr.slab_len()
        );
        let mut buf = vec![0u8; 4099];
        pr.read_exact_at(1_100_000, &mut buf, big_len as u64).unwrap();
        assert_eq!(&buf[..], &big_data[1_100_000..1_100_000 + 4099]);
        assert!(pr.slab_len() > direct_align());
    }
}
