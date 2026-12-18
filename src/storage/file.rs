//! A local file as a [`WeightSource`].
//!
//! Wraps the direct-I/O reader so the engine's storage contract is served
//! from real disk without the page cache deciding what stays resident. The
//! contract requires reads at any offset, of any length, into any caller
//! buffer; the direct reader needs alignment, so unaligned calls are staged
//! internally and the caller never sees the difference.

use super::{StorageError, WeightSource};
use crate::io::{AlignedBuf, DirectFile, ALIGN};
use std::io;
use std::path::Path;

/// A local file serving exact byte ranges through direct I/O.
pub struct FileWeightSource {
    file: DirectFile,
}

impl FileWeightSource {
    /// Open `path` bypassing the page cache.
    pub fn open(path: &Path) -> io::Result<Self> {
        Ok(Self {
            file: DirectFile::open(path)?,
        })
    }

    /// Open `path` through the kernel page cache, for models that fit in RAM.
    pub fn open_cached(path: &Path) -> io::Result<Self> {
        Ok(Self {
            file: DirectFile::open_cached(path)?,
        })
    }
}

impl WeightSource for FileWeightSource {
    fn len(&self) -> Result<u64, StorageError> {
        Ok(self.file.len())
    }

    fn read_exact_at(&self, offset: u64, out: &mut [u8]) -> Result<(), StorageError> {
        if out.is_empty() {
            return Ok(());
        }
        let len = self.file.len();
        if offset >= len {
            return Err(StorageError::OutOfRange {
                offset,
                len: out.len() as u64,
                source_len: len,
            });
        }
        if offset + out.len() as u64 > len {
            return Err(StorageError::RangeTooLong {
                offset,
                len: out.len() as u64,
                source_len: len,
            });
        }

        let out_aligned = (out.as_ptr() as usize) % ALIGN == 0;
        if out_aligned {
            self.file
                .read_at(offset, out)
                .map_err(StorageError::from)
        } else {
            let mut scratch = AlignedBuf::new(out.len()).map_err(StorageError::from)?;
            self.file
                .read_at(offset, &mut scratch.as_mut_slice()[..out.len()])
                .map_err(StorageError::from)?;
            out.copy_from_slice(&scratch.as_slice()[..out.len()]);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;
    use std::path::PathBuf;

    fn fixture_dir() -> PathBuf {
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

    fn temp_file(tag: &str, len: usize) -> (PathBuf, Vec<u8>) {
        let mut p = fixture_dir();
        p.push(format!("stratum-filesrc-{}-{}", std::process::id(), tag));
        let data: Vec<u8> = (0..len).map(|i| ((i * 7 + 3) % 253) as u8).collect();
        let mut f = File::create(&p).unwrap();
        f.write_all(&data).unwrap();
        f.sync_all().unwrap();
        (p, data)
    }

    #[test]
    fn aligned_and_unaligned_reads_match_contents() {
        let (p, data) = temp_file("mixed", 1 << 20);
        let src = FileWeightSource::open(&p).unwrap();
        assert_eq!(src.len().unwrap(), data.len() as u64);

        for (offset, length) in [(0usize, 4096), (1, 1000), (4097, 333), (123_456, 7777)] {
            let mut out = vec![0u8; length];
            src.read_exact_at(offset as u64, &mut out).unwrap();
            assert_eq!(out, data[offset..offset + length], "offset={offset}");
        }
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn unaligned_caller_buffer_is_staged() {
        let (p, data) = temp_file("stage", 1 << 20);
        let src = FileWeightSource::open(&p).unwrap();
        let mut big = vec![0u8; 5001];
        {
            let out = &mut big[1..5001];
            assert!((out.as_ptr() as usize) % ALIGN != 0 || out.len() % ALIGN != 0);
            src.read_exact_at(9, out).unwrap();
        }
        assert_eq!(&big[1..5001], &data[9..5009]);
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn read_past_end_is_out_of_range() {
        let (p, _data) = temp_file("eof", 4096);
        let src = FileWeightSource::open(&p).unwrap();
        let mut out = vec![0u8; 8];
        assert_eq!(
            src.read_exact_at(4096, &mut out).unwrap_err(),
            StorageError::OutOfRange {
                offset: 4096,
                len: 8,
                source_len: 4096
            }
        );
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn read_crossing_the_end_is_range_too_long() {
        let (p, _data) = temp_file("cross", 100);
        let src = FileWeightSource::open(&p).unwrap();
        let mut out = vec![0u8; 8];
        assert_eq!(
            src.read_exact_at(97, &mut out).unwrap_err(),
            StorageError::RangeTooLong {
                offset: 97,
                len: 8,
                source_len: 100
            }
        );
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn zero_length_read_at_any_offset_succeeds() {
        let (p, _data) = temp_file("empty", 4096);
        let src = FileWeightSource::open(&p).unwrap();
        let mut out: Vec<u8> = Vec::new();
        src.read_exact_at(0, &mut out).unwrap();
        src.read_exact_at(u64::MAX, &mut out).unwrap();
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn boundary_read_touches_the_last_byte() {
        let (p, data) = temp_file("edge", 8192);
        let src = FileWeightSource::open(&p).unwrap();
        let mut out = [0u8; 1];
        src.read_exact_at(8191, &mut out).unwrap();
        assert_eq!(out[0], data[8191]);
        std::fs::remove_file(p).ok();
    }
}
