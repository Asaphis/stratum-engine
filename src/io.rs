//! Direct block I/O for weights that live on storage.
//!
//! The engine never lets the kernel page cache decide what stays resident.
//! When the working set is larger than RAM the page cache thrashes: it evicts
//! pages that are needed next, then re-reads them. We bypass it with `O_DIRECT`
//! and manage a small fixed pool of aligned buffers ourselves.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::Path;

/// Alignment required by `O_DIRECT` on every filesystem we target.
pub const ALIGN: usize = 4096;

/// A file opened for direct, unbuffered reads.
pub struct DirectFile {
    file: File,
    len: u64,
}

impl DirectFile {
    /// Open `path` bypassing the page cache.
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)?;
        let len = file.metadata()?.len();
        Ok(Self { file, len })
    }

    /// Open `path` through the kernel page cache.
    ///
    /// The right mode when the whole model fits in RAM: after the first pass
    /// the kernel serves reads at memory speed, and the O_DIRECT discipline
    /// that protects a larger-than-RAM working set is pure overhead.
    pub fn open_cached(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new().read(true).open(path)?;
        let len = file.metadata()?.len();
        Ok(Self { file, len })
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Read `buf.len()` bytes starting at `offset`.
    ///
    /// `buf` should be aligned to [`ALIGN`] when the request is otherwise
    /// block-aligned; other callers are staged through an aligned scratch
    /// buffer. The final block of a file whose length is not a multiple of
    /// [`ALIGN`] is short at the device level, so reads tolerate a short
    /// transfer there and still deliver exactly the requested bytes.
    ///
    /// Staging goes through a per-thread reusable buffer, so steady-state
    /// tile reads neither allocate nor zero their scratch.
    pub fn read_at(&self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        if offset >= self.len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "read past end of file",
            ));
        }

        let out_aligned = (out.as_ptr() as usize) % ALIGN == 0;
        let start = offset & !(ALIGN as u64 - 1);
        let want_end = (offset + out.len() as u64).min(self.len);
        let whole = (want_end - offset) as usize == out.len();

        if out_aligned && whole && start == offset && out.len() % ALIGN == 0 {
            let got = self.read_up_to(out, offset)?;
            if got < out.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short read inside the requested range",
                ));
            }
            return Ok(());
        }

        let span = (want_end.div_ceil(ALIGN as u64) * ALIGN as u64 - start) as usize;
        with_stage(span, |stage| {
            let got = self.read_up_to(&mut stage[..span], start)?;
            let skip = (offset - start) as usize;
            if got.saturating_sub(skip) < out.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short read inside the requested range",
                ));
            }
            out.copy_from_slice(&stage[skip..skip + out.len()]);
            Ok(())
        })
    }

    /// Read up to `buf.len()` bytes at `offset`, tolerating the short final
    /// transfer a device gives at end-of-file. Returns bytes actually read.
    fn read_up_to(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        let mut filled = 0usize;
        while filled < buf.len() {
            let n = self.file.read_at(&mut buf[filled..], offset + filled as u64)?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        Ok(filled)
    }

    /// Hint the kernel that this range will be needed soon.
    ///
    /// Best effort: a failure here is never fatal, the read below still works.
    pub fn advise_willneed(&self, offset: u64, len: u64) {
        let end = (offset + len).min(self.len);
        if end > offset {
            unsafe {
                libc::posix_fadvise(
                    self.file.as_raw_fd(),
                    offset as libc::off_t,
                    (end - offset) as libc::off_t,
                    libc::POSIX_FADV_WILLNEED,
                );
            }
        }
    }
}

/// Run `f` with a per-thread aligned staging buffer of at least `span` bytes.
///
/// The buffer is allocated once per thread and reused across calls, grown in
/// place only when a larger span arrives: steady-state reads on the tile hot
/// path pay no allocation and no page faults.
fn with_stage<R>(span: usize, f: impl FnOnce(&mut [u8]) -> io::Result<R>) -> io::Result<R> {
    thread_local! {
        static STAGE: std::cell::RefCell<Option<AlignedBuf>> =
            const { std::cell::RefCell::new(None) };
    }
    STAGE.with(|cell| {
        let mut slot = cell.borrow_mut();
        let grow = match slot.as_ref() {
            Some(buf) => buf.capacity() < span,
            None => true,
        };
        if grow {
            *slot = Some(AlignedBuf::new(span)?);
        }
        let buf = slot.as_mut().expect("stage buffer just created");
        f(&mut buf.as_mut_slice()[..span])
    })
}

/// A page-aligned byte buffer, required for `O_DIRECT` transfers.
///
/// The buffer is not zeroed: every use writes the bytes before reading them
/// back, and on the tile hot path a zeroing pass would cost a full memset
/// of the transfer size per read.
pub struct AlignedBuf {
    ptr: *mut u8,
    cap: usize,
}

impl AlignedBuf {
    pub fn new(len: usize) -> io::Result<Self> {
        let cap = len.max(ALIGN).div_ceil(ALIGN) * ALIGN;
        let mut ptr: *mut libc::c_void = std::ptr::null_mut();
        let rc = unsafe { libc::posix_memalign(&mut ptr, ALIGN, cap) };
        if rc != 0 || ptr.is_null() {
            return Err(io::Error::from_raw_os_error(rc));
        }
        Ok(Self {
            ptr: ptr as *mut u8,
            cap,
        })
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.cap) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.cap) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { libc::free(self.ptr as *mut libc::c_void) };
    }
}

// The buffer is uniquely owned; sending it between threads is sound.
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;

    /// Fixture directory. Tests must not rely on `/tmp`: container images
    /// sometimes sweep it mid-run, which shows up as a file that exists at
    /// write time and is gone at open time. Next to the test binary is stable.
    fn fixture_dir() -> std::path::PathBuf {
        let dir = std::env::var_os("STRATUM_TEST_DIR")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::current_exe()
                    .ok()
                    .and_then(|p| p.parent().map(PathBuf::from))
            })
            .unwrap_or_else(std::env::temp_dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Each test gets its own file; tests run in parallel and must not
    /// delete each other's fixture.
    fn temp_file(tag: &str, len: usize) -> std::path::PathBuf {
        let mut p = fixture_dir();
        p.push(format!("stratum-io-test-{}-{}", std::process::id(), tag));
        let mut f = File::create(&p).unwrap();
        let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        f.write_all(&data).unwrap();
        f.sync_all().unwrap();
        p
    }

    #[test]
    fn aligned_read_matches_contents() {
        let p = temp_file("aligned", 1 << 20);
        let f = DirectFile::open(&p).unwrap();
        let mut buf = AlignedBuf::new(8192).unwrap();
        f.read_at(4096, buf.as_mut_slice()).unwrap();
        for (i, b) in buf.as_slice()[..8192].iter().enumerate() {
            assert_eq!(*b, ((4096 + i) % 251) as u8);
        }
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn unaligned_offset_and_length() {
        let p = temp_file("unaligned", 1 << 20);
        let f = DirectFile::open(&p).unwrap();
        let mut out = vec![0u8; 1000];
        f.read_at(1234, &mut out).unwrap();
        for (i, b) in out.iter().enumerate() {
            assert_eq!(*b, ((1234 + i) % 251) as u8);
        }
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn read_past_end_is_an_error() {
        let p = temp_file("eof", 4096);
        let f = DirectFile::open(&p).unwrap();
        let mut out = vec![0u8; 4096];
        assert!(f.read_at(1 << 20, &mut out).is_err());
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn tail_block_of_an_unaligned_file_reads_completely() {
        let len = 4096 + 904;
        let p = temp_file("tail", len);
        let f = DirectFile::open(&p).unwrap();
        let mut out = vec![0u8; 904];
        f.read_at(4096, &mut out).unwrap();
        for (i, b) in out.iter().enumerate() {
            assert_eq!(*b, ((4096 + i) % 251) as u8);
        }
        let mut last = [0u8; 1];
        f.read_at(len as u64 - 1, &mut last).unwrap();
        assert_eq!(last[0], ((len - 1) % 251) as u8);
        std::fs::remove_file(p).ok();
    }
}
