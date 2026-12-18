//! A deterministic in-memory [`WeightSource`] for tests.
//!
//! The mock serves synthetic bytes generated from a pure pattern function, so
//! a test can predict every byte of a source of any size without allocating
//! it. Fault injection lets tests exercise short reads and unavailable
//! sources on demand — the failure paths a real backing store produces under
//! load — without waiting for a real device to misbehave.

use super::{StorageError, WeightSource};
use std::sync::Mutex;

/// The byte the mock serves at absolute index `i`.
///
/// Deliberately not a constant and not zero: a test that reads the wrong
/// range must be able to tell *which* wrong range it got.
pub fn pattern(i: u64) -> u8 {
    ((i % 251).wrapping_mul(31) % 251) as u8
}

/// What the mock should start doing wrong, and after how many reads.
#[derive(Clone, Copy, Debug, Default)]
pub struct Faults {
    /// After this many completed reads, every read fails outright.
    pub fail_after: Option<u64>,
    /// After this many completed reads, every read returns only part of the
    /// requested bytes and reports a [`StorageError::ShortRead`].
    pub short_after: Option<u64>,
    /// How many trailing bytes a short read withholds. Defaults to 1.
    pub short_withhold: usize,
}

struct FaultState {
    completed: u64,
    faults: Faults,
}

/// A mock source over synthetic bytes.
pub struct MockWeightSource {
    len: u64,
    state: Mutex<FaultState>,
}

impl MockWeightSource {
    /// A clean source of `len` pattern bytes.
    pub fn new(len: u64) -> Self {
        Self {
            len,
            state: Mutex::new(FaultState {
                completed: 0,
                faults: Faults::default(),
            }),
        }
    }

    /// A source configured to misbehave after `faults` threshold is crossed.
    pub fn with_faults(len: u64, faults: Faults) -> Self {
        Self {
            len,
            state: Mutex::new(FaultState {
                completed: 0,
                faults,
            }),
        }
    }
}

impl WeightSource for MockWeightSource {
    fn len(&self) -> Result<u64, StorageError> {
        Ok(self.len)
    }

    fn read_exact_at(&self, offset: u64, out: &mut [u8]) -> Result<(), StorageError> {
        if out.is_empty() {
            return Ok(());
        }
        if offset >= self.len {
            return Err(StorageError::OutOfRange {
                offset,
                len: out.len() as u64,
                source_len: self.len,
            });
        }
        if offset + out.len() as u64 > self.len {
            return Err(StorageError::RangeTooLong {
                offset,
                len: out.len() as u64,
                source_len: self.len,
            });
        }

        let mut state = self.state.lock().unwrap();
        if let Some(after) = state.faults.fail_after {
            if state.completed >= after {
                return Err(StorageError::Unavailable(format!(
                    "mock source faulted after {} reads",
                    state.completed
                )));
            }
        }
        if let Some(after) = state.faults.short_after {
            if state.completed >= after {
                let withhold = state.faults.short_withhold.max(1);
                let returned = out.len().saturating_sub(withhold).max(1);
                for (i, b) in out[..returned].iter_mut().enumerate() {
                    *b = pattern(offset + i as u64);
                }
                state.completed += 1;
                return Err(StorageError::ShortRead {
                    offset,
                    requested: out.len(),
                    returned,
                });
            }
        }
        for (i, b) in out.iter_mut().enumerate() {
            *b = pattern(offset + i as u64);
        }
        state.completed += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    const LEN: u64 = 1 << 16;

    #[test]
    fn reads_match_the_pattern() {
        let src = MockWeightSource::new(LEN);
        let mut out = vec![0u8; 1000];
        src.read_exact_at(0, &mut out).unwrap();
        for (i, b) in out.iter().enumerate() {
            assert_eq!(*b, pattern(i as u64));
        }
    }

    #[test]
    fn unaligned_offsets_read_the_right_bytes() {
        let src = MockWeightSource::new(LEN);
        let mut out = vec![0u8; 333];
        src.read_exact_at(12345, &mut out).unwrap();
        for (i, b) in out.iter().enumerate() {
            assert_eq!(*b, pattern(12345 + i as u64));
        }
    }

    #[test]
    fn zero_length_read_at_any_offset_succeeds() {
        let src = MockWeightSource::new(LEN);
        let mut out: Vec<u8> = Vec::new();
        src.read_exact_at(0, &mut out).unwrap();
        src.read_exact_at(LEN, &mut out).unwrap();
        src.read_exact_at(u64::MAX, &mut out).unwrap();
    }

    #[test]
    fn read_past_end_is_out_of_range() {
        let src = MockWeightSource::new(LEN);
        let mut out = vec![0u8; 8];
        assert_eq!(
            src.read_exact_at(LEN, &mut out).unwrap_err(),
            StorageError::OutOfRange {
                offset: LEN,
                len: 8,
                source_len: LEN
            }
        );
    }

    #[test]
    fn read_crossing_the_end_is_range_too_long() {
        let src = MockWeightSource::new(100);
        let mut out = vec![0u8; 8];
        assert_eq!(
            src.read_exact_at(97, &mut out).unwrap_err(),
            StorageError::RangeTooLong {
                offset: 97,
                len: 8,
                source_len: 100
            }
        );
    }

    #[test]
    fn boundary_read_touches_the_last_byte() {
        let src = MockWeightSource::new(LEN);
        let mut out = [0u8; 1];
        src.read_exact_at(LEN - 1, &mut out).unwrap();
        assert_eq!(out[0], pattern(LEN - 1));
    }

    #[test]
    fn faulted_source_fails_every_read_after_the_threshold() {
        let src = MockWeightSource::with_faults(
            LEN,
            Faults {
                fail_after: Some(2),
                ..Faults::default()
            },
        );
        let mut out = vec![0u8; 16];
        src.read_exact_at(0, &mut out).unwrap();
        src.read_exact_at(16, &mut out).unwrap();
        let err = src.read_exact_at(32, &mut out).unwrap_err();
        assert!(matches!(err, StorageError::Unavailable(_)));
        assert!(src.read_exact_at(48, &mut out).is_err());
    }

    #[test]
    fn short_read_returns_partial_bytes_and_an_error() {
        let src = MockWeightSource::with_faults(
            LEN,
            Faults {
                short_after: Some(1),
                short_withhold: 4,
                ..Faults::default()
            },
        );
        let mut out = vec![0u8; 64];
        src.read_exact_at(0, &mut out).unwrap();
        let err = src.read_exact_at(100, &mut out).unwrap_err();
        assert_eq!(
            err,
            StorageError::ShortRead {
                offset: 100,
                requested: 64,
                returned: 60
            }
        );
        for (i, b) in out[..60].iter().enumerate() {
            assert_eq!(*b, pattern(100 + i as u64));
        }
    }

    #[test]
    fn concurrent_reads_are_independent() {
        let src = std::sync::Arc::new(MockWeightSource::new(LEN));
        let handles: Vec<_> = (0..8)
            .map(|t| {
                let src = std::sync::Arc::clone(&src);
                thread::spawn(move || {
                    let base = t * 4096;
                    for round in 0..64 {
                        let mut out = vec![0u8; 128];
                        src.read_exact_at(base + round * 128, &mut out).unwrap();
                        for (i, b) in out.iter().enumerate() {
                            let idx = base + round * 128 + i as u64;
                            assert_eq!(*b, pattern(idx));
                        }
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn len_and_is_empty_report_the_source_size() {
        assert_eq!(MockWeightSource::new(LEN).len().unwrap(), LEN);
        assert!(MockWeightSource::new(0).is_empty());
        assert!(!MockWeightSource::new(LEN).is_empty());
    }
}
