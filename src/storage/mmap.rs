//! A read-only, mmap-backed weight source.
//!
//! Mapping the model file means the compute endpoint can read packed weights
//! straight from the kernel's page cache with no copy and no syscall: the
//! bytes the dot products consume are the mapped pages themselves. This is
//! the zero-copy serving path for the weights the RAM budget pinned; the
//! streamed side keeps reading through O_DIRECT into pooled buffers.

use std::fs::File;
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::Path;

use super::{StorageError, WeightSource};

/// The whole file mapped read-only; `view` hands out slices into it.
pub struct MmapWeightSource {
    file: File,
    ptr: *mut u8,
    len: u64,
}

unsafe impl Send for MmapWeightSource {}
unsafe impl Sync for MmapWeightSource {}

impl MmapWeightSource {
    /// Map `path` read-only. The mapping is virtual: nothing is read from
    /// storage until a page is touched, and the kernel keeps resident
    /// whatever fits, so a mapping larger than RAM is safe.
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        if len == 0 {
            return Ok(Self {
                file,
                ptr: std::ptr::null_mut(),
                len: 0,
            });
        }
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len as usize,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        // Transparent huge pages for the weight mapping: a token streams
        // gigabytes of pinned weights, and 2 MiB pages cut the TLB misses
        // that walk costs by orders of magnitude. Best effort only.
        unsafe {
            libc::madvise(
                ptr as *mut libc::c_void,
                len as usize,
                libc::MADV_HUGEPAGE,
            );
        }
        // Stop fault-around readahead: the access pattern is slab-granular
        // (whole expert slabs, chosen by the router), so the kernel's
        // neighbourhood read on a miss pulls in megabytes of neighbouring
        // slabs nobody routed to. Measured on the reference server, that
        // flood read 74 GB from storage for a 2 GB-per-token hot set and
        // evicted the hot slabs out of the page cache, so every token
        // re-faulted them from disk. Reads are exact; prefetching happens
        // where the routing is known.
        unsafe {
            libc::madvise(
                ptr as *mut libc::c_void,
                len as usize,
                libc::MADV_RANDOM,
            );
        }
        Ok(Self {
            file,
            ptr: ptr as *mut u8,
            len,
        })
    }

    /// Ask the kernel to start reading a range into the page cache in the
    /// background. Used at open to warm everything the RAM budget pinned,
    /// so the first tokens don't wait on demand paging.
    pub fn advise_willneed(&self, offset: u64, len: u64) {
        if self.ptr.is_null() || offset >= self.len {
            return;
        }
        let len = len.min(self.len - offset) as usize;
        if len == 0 {
            return;
        }
        unsafe {
            libc::madvise(
                self.ptr.add(offset as usize) as *mut libc::c_void,
                len,
                libc::MADV_WILLNEED,
            );
        }
    }

    /// Tell the kernel a range is no longer hot, so its pages stop
    /// competing with the pinned working set for cache residency.
    pub fn advise_dontneed(&self, offset: u64, len: u64) {
        if self.ptr.is_null() || offset >= self.len {
            return;
        }
        let len = len.min(self.len - offset) as usize;
        if len == 0 {
            return;
        }
        unsafe {
            libc::madvise(
                self.ptr.add(offset as usize) as *mut libc::c_void,
                len,
                libc::MADV_DONTNEED,
            );
        }
    }

    /// Fault the range in and pin its pages: mlocked page-cache pages
    /// cannot be reclaimed, which is the only pinning the kernel honours.
    /// Errors (over-commit) are reported; callers treat a locked slab as
    /// resident only when this returns Ok.
    pub fn lock(&self, offset: u64, len: u64) -> Result<(), std::io::Error> {
        if self.ptr.is_null() || offset >= self.len {
            return Ok(());
        }
        let len = len.min(self.len - offset) as usize;
        if len == 0 {
            return Ok(());
        }
        let rc = unsafe {
            libc::mlock(self.ptr.add(offset as usize) as *const libc::c_void, len)
        };
        if rc != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }

    /// Release the pin: the pages stay cached but become evictable again.
    pub fn unlock(&self, offset: u64, len: u64) {
        if self.ptr.is_null() || offset >= self.len {
            return;
        }
        let len = len.min(self.len - offset) as usize;
        if len == 0 {
            return;
        }
        unsafe {
            libc::munlock(self.ptr.add(offset as usize) as *const libc::c_void, len);
        }
    }

    fn slice(&self, offset: u64, len: u64) -> Option<&[u8]> {
        if self.ptr.is_null() || offset.checked_add(len)? > self.len {
            return None;
        }
        Some(unsafe {
            std::slice::from_raw_parts(self.ptr.add(offset as usize), len as usize)
        })
    }
}

impl Drop for MmapWeightSource {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len as usize);
            }
        }
    }
}

impl WeightSource for MmapWeightSource {
    fn len(&self) -> Result<u64, StorageError> {
        Ok(self.len)
    }

    fn read_exact_at(&self, offset: u64, out: &mut [u8]) -> Result<(), StorageError> {
        if out.is_empty() {
            return Ok(());
        }
        let src = self.slice(offset, out.len() as u64).ok_or_else(|| {
            StorageError::RangeTooLong {
                offset,
                len: out.len() as u64,
                source_len: self.len,
            }
        })?;
        out.copy_from_slice(src);
        Ok(())
    }

    fn supports_views(&self) -> bool {
        true
    }

    fn view(&self, offset: u64, len: u64) -> Option<&[u8]> {
        self.slice(offset, len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn views_and_reads_match_the_file_bytes() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("stratum-mmap-{}-view.bin", std::process::id()));
        let bytes: Vec<u8> = (0..65536u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();

        let src = MmapWeightSource::open(&path).unwrap();
        assert_eq!(src.len().unwrap(), 65536);
        assert!(src.supports_views());

        let view = src.view(1000, 4096).unwrap();
        assert_eq!(view, &bytes[1000..1000 + 4096]);

        let mut out = vec![0u8; 4096];
        src.read_exact_at(1000, &mut out).unwrap();
        assert_eq!(out, &bytes[1000..1000 + 4096]);

        assert!(src.view(65000, 1000).is_none(), "past the end");
        assert!(src.view(65536, 1).is_none());

        src.advise_willneed(0, 65536);
        std::fs::remove_file(&path).ok();
    }
}
