//! The storage contract: where weight bytes come from.
//!
//! Storage is the durable home of the model. Everything behind this module —
//! a local disk, an attached drive, a network mount, any other backing store —
//! is interchangeable: the rest of the engine only ever asks for exact byte
//! ranges and must not know or care which device delivered them.
//!
//! The contract is deliberately small. A source reports its length and fills
//! caller-owned buffers at a given offset. It never allocates on the caller's
//! behalf, never hands out a reference into its own storage, and never leaves
//! a failed read half-defined: a buffer passed to `read_exact_at` is either
//! fully written or the call returns an error.

pub mod file;
pub mod gguf;
pub mod mmap;
pub mod mock;

use std::fmt;
use std::io;

/// A half-open byte range `[offset, offset + len)` inside a source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteRange {
    pub offset: u64,
    pub len: u64,
}

impl ByteRange {
    /// Build a range, rejecting offsets that overflow the address space.
    pub fn new(offset: u64, len: u64) -> Result<Self, StorageError> {
        let end = offset
            .checked_add(len)
            .ok_or(StorageError::RangeOverflow { offset, len })?;
        Ok(Self {
            offset,
            len: end - offset,
        })
    }

    /// First byte past the range.
    pub fn end(&self) -> u64 {
        self.offset + self.len
    }

    /// True when the range covers no bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl fmt::Display for ByteRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}..{})", self.offset, self.end())
    }
}

/// Why a storage request failed.
///
/// These are typed so the runtime can tell a caller-fixable mistake (a range
/// past the end of the model) from a backing-store failure (a short read, an
/// unavailable source). Compute failures must never surface as these.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StorageError {
    /// The requested range starts at or beyond the end of the source.
    OutOfRange {
        offset: u64,
        len: u64,
        source_len: u64,
    },
    /// The range crosses the end of the source.
    RangeTooLong {
        offset: u64,
        len: u64,
        source_len: u64,
    },
    /// `offset + len` overflows `u64`.
    RangeOverflow { offset: u64, len: u64 },
    /// The source returned fewer bytes than requested.
    ShortRead {
        offset: u64,
        requested: usize,
        returned: usize,
    },
    /// The backing store refused or could not serve the request.
    Unavailable(String),
}

impl fmt::Display for StorageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfRange {
                offset,
                len,
                source_len,
            } => write!(
                f,
                "range start {offset} (+{len} bytes) is past the end of the source ({source_len} bytes)"
            ),
            Self::RangeTooLong {
                offset,
                len,
                source_len,
            } => write!(
                f,
                "range {offset}..{} exceeds the source length {source_len}",
                offset + len
            ),
            Self::RangeOverflow { offset, len } => {
                write!(f, "range {offset} + {len} bytes overflows u64")
            }
            Self::ShortRead {
                offset,
                requested,
                returned,
            } => write!(
                f,
                "short read at offset {offset}: requested {requested} bytes, source returned {returned}"
            ),
            Self::Unavailable(why) => write!(f, "weight source unavailable: {why}"),
        }
    }
}

impl std::error::Error for StorageError {}

impl From<io::Error> for StorageError {
    fn from(e: io::Error) -> Self {
        Self::Unavailable(e.to_string())
    }
}

/// A source of model weight bytes.
///
/// # Concurrency contract
///
/// Implementations must permit concurrent calls through `&self` from several
/// threads; each call must be independent of the others. Calls may block on
/// the backing store. This first contract has no cancellation: a call runs to
/// completion or fails with a [`StorageError`]. If a later runtime needs
/// cancellation, it arrives as a new method or a context argument, not as a
/// silent change to these semantics.
///
/// # Alignment contract
///
/// Callers may request any offset and any length; no alignment is required of
/// the caller. A source that needs device alignment (for example `O_DIRECT`)
/// stages the unaligned head and tail internally and still fills exactly the
/// bytes the caller asked for.
pub trait WeightSource: Send + Sync {
    /// Total bytes the source can serve.
    fn len(&self) -> Result<u64, StorageError>;

    /// True when the source serves no bytes.
    fn is_empty(&self) -> bool {
        self.len().map(|l| l == 0).unwrap_or(true)
    }

    /// Fill `out` entirely with the source bytes starting at `offset`.
    ///
    /// On success every byte of `out` was written from the source. On error
    /// the buffer content is unspecified and must not be used.
    fn read_exact_at(&self, offset: u64, out: &mut [u8]) -> Result<(), StorageError>;

    /// True when [`Self::view`] can serve any in-range bytes without a copy.
    fn supports_views(&self) -> bool {
        false
    }

    /// A read-only view of the source bytes at `offset`, when the source can
    /// serve one without copying (an mmap-backed source). The executor uses
    /// views to compute straight from the kernel's page cache, skipping the
    /// read into a pooled buffer entirely.
    fn view(&self, _offset: u64, _len: u64) -> Option<&[u8]> {
        None
    }

    /// Ask the kernel to start fetching a range into its cache in the
    /// background. A no-op for sources without a cache.
    fn advise_willneed(&self, _offset: u64, _len: u64) {}

    /// Tell the kernel a range is no longer hot. A no-op for sources
    /// without a cache.
    fn advise_dontneed(&self, _offset: u64, _len: u64) {}

    /// Pin the range's pages in RAM. Returns Err when the kernel refuses
    /// (over-commit); the default never pins.
    fn lock(&self, _offset: u64, _len: u64) -> Result<(), std::io::Error> {
        Ok(())
    }

    /// Release a pin taken with [`Self::lock`].
    fn unlock(&self, _offset: u64, _len: u64) {}

    /// Fill the leading `range.len()` bytes of `out` from `range`.
    ///
    /// `out` may be larger than the range (a leased buffer is typically a
    /// fixed slot); only the first `range.len()` bytes are written.
    fn read_range(&self, range: ByteRange, out: &mut [u8]) -> Result<(), StorageError> {
        if out.len() < range.len as usize {
            return Err(StorageError::Unavailable(format!(
                "buffer of {} bytes cannot hold range {} ({} bytes)",
                out.len(),
                range,
                range.len
            )));
        }
        self.read_exact_at(range.offset, &mut out[..range.len as usize])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_construction_and_bounds() {
        let r = ByteRange::new(10, 5).unwrap();
        assert_eq!(r.end(), 15);
        assert!(!r.is_empty());
        assert!(ByteRange::new(0, 0).unwrap().is_empty());
    }

    #[test]
    fn range_overflow_is_rejected() {
        assert_eq!(
            ByteRange::new(u64::MAX, 1).unwrap_err(),
            StorageError::RangeOverflow {
                offset: u64::MAX,
                len: 1
            }
        );
    }

    #[test]
    fn error_messages_are_actionable() {
        let e = StorageError::ShortRead {
            offset: 4096,
            requested: 512,
            returned: 100,
        };
        let msg = e.to_string();
        assert!(msg.contains("4096") && msg.contains("512") && msg.contains("100"));
    }
}
