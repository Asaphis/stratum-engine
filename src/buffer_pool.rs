//! The bounded, reusable working set: the engine's memory promise.
//!
//! Every weight tile the engine moves from storage travels through this pool.
//! The pool owns a fixed number of fixed-size buffers, declared up front in
//! bytes, and never allocates another one. A caller must hold a lease to read
//! into a buffer; when every slot is leased, a producer waits or backs off —
//! it never grows the pool. This is the property that lets a model larger
//! than RAM run in a small, known working set: as the model grows, the number
//! of tiles grows, not the memory.

use crate::io::{AlignedBuf, ALIGN as IO_ALIGN};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Instant;

/// Why a pool operation failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolError {
    /// The request does not fit in one slot. Tile it or use a bigger pool
    /// configuration; the pool will never allocate past its declared bound.
    RequestTooLarge {
        slot_capacity: usize,
        requested: usize,
    },
    /// The pool was configured with a zero slot count or capacity.
    InvalidConfiguration,
}

impl std::fmt::Display for PoolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RequestTooLarge {
                slot_capacity,
                requested,
            } => write!(
                f,
                "request of {requested} bytes exceeds the slot capacity of {slot_capacity} bytes; tile it or reconfigure the pool"
            ),
            Self::InvalidConfiguration => {
                write!(f, "pool needs at least one slot with capacity above zero")
            }
        }
    }
}

impl std::error::Error for PoolError {}

/// A snapshot of the pool's observable counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolCounters {
    /// Number of slots the pool was configured with.
    pub slot_count: usize,
    /// Aligned capacity of one slot in bytes.
    pub slot_capacity: usize,
    /// `slot_count * slot_capacity`: the pool's entire possible footprint.
    pub declared_bytes: u64,
    /// Leases outstanding right now.
    pub live_leases: usize,
    /// Largest number of leases ever outstanding at once.
    pub high_water: usize,
    /// Leases granted since construction.
    pub acquired_total: u64,
    /// Fills refused because the request exceeded the slot capacity.
    pub refused_too_large: u64,
    /// Acquisitions that had to wait for a slot (backpressure events).
    pub contended_acquires: u64,
    /// Total time acquire calls spent waiting, in microseconds.
    pub total_wait_us: u64,
    /// Bytes copied into leases since construction.
    pub bytes_filled: u64,
}

struct SlotBuffer {
    buf: AlignedBuf,
    ptr: *mut u8,
}

struct PoolState {
    free: Vec<usize>,
    live: usize,
}

/// A fixed-size pool of reusable, aligned buffers.
///
/// The allocation is exactly `slot_count * slot_capacity` bytes, made once at
/// construction. At most `slot_count` leases can exist; `acquire` applies
/// backpressure by blocking until a slot is returned, and `try_acquire`
/// reports exhaustion instead of waiting. A lease returns its slot on drop —
/// including when its owner returns an error, is cancelled, or unwinds.
pub struct BufferPool {
    slots: Box<[SlotBuffer]>,
    slot_capacity: usize,
    state: Mutex<PoolState>,
    slot_freed: Condvar,
    acquired_total: AtomicU64,
    refused_too_large: AtomicU64,
    contended_acquires: AtomicU64,
    total_wait_us: AtomicU64,
    bytes_filled: AtomicU64,
    high_water: AtomicU64,
}

unsafe impl Send for BufferPool {}
unsafe impl Sync for BufferPool {}

impl std::fmt::Debug for BufferPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BufferPool")
            .field("slot_count", &self.slots.len())
            .field("slot_capacity", &self.slot_capacity)
            .field("counters", &self.counters())
            .finish()
    }
}

impl BufferPool {
    /// Build a pool of `slot_count` buffers, each able to hold
    /// `slot_capacity` payload bytes.
    ///
    /// Capacities are rounded up to the direct-I/O alignment so a leased slot
    /// can back an `O_DIRECT` transfer without a second buffer. The rounded
    /// size is what `declared_bytes` and the counters report.
    pub fn new(slot_count: usize, slot_capacity: usize) -> Result<Self, PoolError> {
        if slot_count == 0 || slot_capacity == 0 {
            return Err(PoolError::InvalidConfiguration);
        }
        let aligned = slot_capacity.div_ceil(IO_ALIGN) * IO_ALIGN;
        let mut slots = Vec::with_capacity(slot_count);
        for _ in 0..slot_count {
            let mut buf = AlignedBuf::new(aligned)
                .map_err(|_| PoolError::InvalidConfiguration)?;
            let ptr = buf.as_mut_slice().as_mut_ptr();
            slots.push(SlotBuffer { buf, ptr });
        }
        let slots = slots.into_boxed_slice();
        Ok(Self {
            slots,
            slot_capacity: aligned,
            state: Mutex::new(PoolState {
                free: (0..slot_count).rev().collect(),
                live: 0,
            }),
            slot_freed: Condvar::new(),
            acquired_total: AtomicU64::new(0),
            refused_too_large: AtomicU64::new(0),
            contended_acquires: AtomicU64::new(0),
            total_wait_us: AtomicU64::new(0),
            bytes_filled: AtomicU64::new(0),
            high_water: AtomicU64::new(0),
        })
    }

    /// The pool's entire possible footprint in bytes, fixed at construction.
    pub fn declared_bytes(&self) -> u64 {
        self.slots.len() as u64 * self.slot_capacity as u64
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Aligned capacity of one slot.
    pub fn slot_capacity(&self) -> usize {
        self.slot_capacity
    }

    /// Take a free slot if one exists; `None` when the pool is exhausted.
    pub fn try_acquire(&self) -> Option<Lease<'_>> {
        let slot = {
            let mut state = self.state.lock().unwrap();
            state.free.pop()?
        };
        Some(self.grant(slot))
    }

    /// Take a free slot, blocking until one is returned.
    ///
    /// This is the backpressure path: a producer that cannot get a slot waits
    /// here instead of allocating anywhere else in the process.
    pub fn acquire(&self) -> Lease<'_> {
        let started = Instant::now();
        let mut state = self.state.lock().unwrap();
        let slot = loop {
            match state.free.pop() {
                Some(slot) => break slot,
                None => {
                    self.contended_acquires.fetch_add(1, Ordering::Relaxed);
                    state = self.slot_freed.wait(state).unwrap();
                }
            }
        };
        drop(state);
        self.total_wait_us
            .fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        self.grant(slot)
    }

    fn grant(&self, slot: usize) -> Lease<'_> {
        self.acquired_total.fetch_add(1, Ordering::Relaxed);
        let mut state = self.state.lock().unwrap();
        state.live += 1;
        let live = state.live;
        self.high_water.fetch_max(live as u64, Ordering::Relaxed);
        Lease {
            pool: self,
            slot,
            len: self.slot_capacity,
        }
    }

    fn release(&self, slot: usize) {
        let mut state = self.state.lock().unwrap();
        state.live -= 1;
        state.free.push(slot);
        drop(state);
        self.slot_freed.notify_one();
    }

    /// Current counters.
    pub fn counters(&self) -> PoolCounters {
        let state = self.state.lock().unwrap();
        PoolCounters {
            slot_count: self.slots.len(),
            slot_capacity: self.slot_capacity,
            declared_bytes: self.declared_bytes(),
            live_leases: state.live,
            high_water: self.high_water.load(Ordering::Relaxed) as usize,
            acquired_total: self.acquired_total.load(Ordering::Relaxed),
            refused_too_large: self.refused_too_large.load(Ordering::Relaxed),
            contended_acquires: self.contended_acquires.load(Ordering::Relaxed),
            total_wait_us: self.total_wait_us.load(Ordering::Relaxed),
            bytes_filled: self.bytes_filled.load(Ordering::Relaxed),
        }
    }
}

/// Exclusive ownership of one pool slot.
///
/// The lease is the only way to write into a pooled buffer. Drop returns the
/// slot to the pool and wakes one waiter; every error, cancellation, and
/// panic path releases through the same drop, so a lease can never be
/// forgotten.
pub struct Lease<'p> {
    pool: &'p BufferPool,
    slot: usize,
    len: usize,
}

// A lease has a single owner and its slot is exclusively reserved for it,
// so it may move to another thread between acquire and drop.
unsafe impl Send for Lease<'_> {}

impl Lease<'_> {
    /// The usable bytes of the slot.
    pub fn capacity(&self) -> usize {
        self.len
    }

    /// Copy `src` into the slot, as a read into the lease.
    ///
    /// A source larger than the slot is refused here rather than silently
    /// truncated: the planner tiles oversized ranges, the pool never hides
    /// them.
    pub fn fill(&mut self, src: &[u8]) -> Result<(), PoolError> {
        if src.len() > self.len {
            self.pool.refused_too_large();
            return Err(PoolError::RequestTooLarge {
                slot_capacity: self.len,
                requested: src.len(),
            });
        }
        let slot = &self.pool.slots[self.slot];
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), slot.ptr, src.len());
        }
        self.pool
            .bytes_filled
            .fetch_add(src.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// The first `len` bytes of the slot as an immutable view.
    pub fn as_slice(&self, len: usize) -> &[u8] {
        assert!(len <= self.len, "view longer than the slot");
        let slot = &self.pool.slots[self.slot];
        unsafe { std::slice::from_raw_parts(slot.ptr, len) }
    }

    /// The first `len` bytes of the slot as a mutable view.
    pub fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        assert!(len <= self.len, "view longer than the slot");
        let slot = &self.pool.slots[self.slot];
        unsafe { std::slice::from_raw_parts_mut(slot.ptr, len) }
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.pool.release(self.slot);
    }
}

impl BufferPool {
    fn refused_too_large(&self) {
        self.refused_too_large.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn declared_bound_equals_slots_times_aligned_capacity() {
        let pool = BufferPool::new(4, 1000).unwrap();
        assert_eq!(pool.slot_count(), 4);
        assert_eq!(pool.slot_capacity(), 4096);
        assert_eq!(pool.declared_bytes(), 4 * 4096);
    }

    #[test]
    fn zero_configuration_is_rejected() {
        assert_eq!(
            BufferPool::new(0, 4096).unwrap_err(),
            PoolError::InvalidConfiguration
        );
        assert_eq!(
            BufferPool::new(2, 0).unwrap_err(),
            PoolError::InvalidConfiguration
        );
    }

    #[test]
    fn no_more_leases_than_slots_can_exist() {
        let pool = BufferPool::new(3, 512).unwrap();
        let a = pool.try_acquire().unwrap();
        let b = pool.try_acquire().unwrap();
        let c = pool.try_acquire().unwrap();
        assert!(pool.try_acquire().is_none());
        assert_eq!(pool.counters().live_leases, 3);
        drop((a, b, c));
        assert_eq!(pool.counters().live_leases, 0);
    }

    #[test]
    fn released_slot_is_acquirable_again() {
        let pool = BufferPool::new(1, 512).unwrap();
        {
            let _lease = pool.try_acquire().unwrap();
            assert!(pool.try_acquire().is_none());
        }
        assert!(pool.try_acquire().is_some());
    }

    #[test]
    fn lease_drop_on_panic_still_returns_the_slot() {
        let pool = Arc::new(BufferPool::new(1, 512).unwrap());
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _lease = pool.try_acquire().unwrap();
            panic!("executor failure mid-flight");
        }));
        assert!(result.is_err());
        assert_eq!(pool.counters().live_leases, 0);
        assert!(pool.try_acquire().is_some());
    }

    #[test]
    fn exhausted_pool_blocks_until_a_lease_is_dropped() {
        let pool = Arc::new(BufferPool::new(1, 512).unwrap());
        let holder = pool.try_acquire().unwrap();

        let waiter = {
            let pool = Arc::clone(&pool);
            thread::spawn(move || {
                let _lease = pool.acquire();
                pool.counters().live_leases
            })
        };
        thread::sleep(Duration::from_millis(50));
        assert_eq!(pool.counters().live_leases, 1, "waiter must not have a slot yet");

        drop(holder);
        assert_eq!(waiter.join().unwrap(), 1);
    }

    #[test]
    fn backpressure_is_counted_with_wait_time() {
        let pool = Arc::new(BufferPool::new(1, 512).unwrap());
        let holder = pool.try_acquire().unwrap();
        let (started_tx, started_rx) = mpsc::channel::<()>();
        let waiter = {
            let pool = Arc::clone(&pool);
            thread::spawn(move || {
                started_tx.send(()).unwrap();
                let lease = pool.acquire();
                drop(lease);
                pool.counters()
            })
        };
        started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("waiter started");
        thread::sleep(Duration::from_millis(30));
        drop(holder);
        let c = waiter.join().unwrap();
        assert_eq!(c.contended_acquires, 1);
        assert!(c.total_wait_us >= 1_000, "wait time must be recorded");
        assert_eq!(c.acquired_total, 2);
    }

    #[test]
    fn fill_records_bytes_and_a_oversized_fill_is_refused() {
        let pool = BufferPool::new(1, 512).unwrap();
        let cap = pool.slot_capacity();
        assert_eq!(cap, 4096, "capacity is aligned up to the I/O alignment");
        let mut lease = pool.try_acquire().unwrap();
        lease.fill(&vec![7u8; cap]).unwrap();
        assert_eq!(pool.counters().bytes_filled, cap as u64);
        assert_eq!(
            lease.fill(&vec![0u8; cap + 1]).unwrap_err(),
            PoolError::RequestTooLarge {
                slot_capacity: cap,
                requested: cap + 1
            }
        );
        assert_eq!(
            pool.counters().bytes_filled,
            cap as u64,
            "rejected fill writes nothing"
        );
        assert_eq!(pool.counters().refused_too_large, 1);
    }

    #[test]
    fn filled_bytes_are_readable_back() {
        let pool = BufferPool::new(1, 64).unwrap();
        let mut lease = pool.try_acquire().unwrap();
        lease.fill(&(0..64u8).collect::<Vec<u8>>()).unwrap();
        assert_eq!(lease.as_slice(64), (0..64u8).collect::<Vec<u8>>());
        lease.as_mut_slice(64)[0] = 200;
        assert_eq!(lease.as_slice(64)[0], 200);
    }

    #[test]
    fn high_water_tracks_peak_leases_and_never_grows_the_pool() {
        let pool = BufferPool::new(2, 512).unwrap();
        let bound = pool.declared_bytes();
        for round in 0..50 {
            let mut a = pool.try_acquire().unwrap();
            let b = pool.try_acquire().unwrap();
            assert!(pool.try_acquire().is_none());
            a.fill(&[round as u8; 512]).unwrap();
            drop((a, b));
        }
        let c = pool.counters();
        assert_eq!(c.high_water, 2);
        assert_eq!(c.declared_bytes, bound, "the bound never changes");
        assert_eq!(c.acquired_total, 100);
    }

    #[test]
    fn concurrent_workers_share_a_fixed_pool_safely() {
        let pool = Arc::new(BufferPool::new(2, 512).unwrap());
        let handles: Vec<_> = (0..6)
            .map(|t| {
                let pool = Arc::clone(&pool);
                thread::spawn(move || {
                    for round in 0..20u8 {
                        let mut lease = pool.acquire();
                        lease.fill(&[(t as u8) ^ round; 512]).unwrap();
                        assert_eq!(lease.as_slice(512)[0], (t as u8) ^ round);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let c = pool.counters();
        assert_eq!(c.live_leases, 0);
        assert!(c.high_water <= 2, "never more leases than slots");
        assert_eq!(c.bytes_filled, 6 * 20 * 512);
    }
}
