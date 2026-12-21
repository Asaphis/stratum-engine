//! The decode pool: resident workers that run row-split matvec phases
//! under a barrier, so a decode token uses every core without paying a
//! dispatch round trip per call.
//!
//! Measured on the reference server, the queue-based matvec pool left the
//! workers idle most of the decode wall clock: each call paid roughly a
//! millisecond of publish/reply latency while its compute took a fraction
//! of that, so thread time summed to the wall time and three of four cores
//! did nothing. Here the coordinating thread publishes one job per worker
//! (a contiguous row span of the phase's tensors), runs its own span, and
//! waits until every worker has stored its rows. Outputs are disjoint, so
//! there is no reduction pass and no reply channel.

use crate::executor::{ComputeError, ExecutionEndpoint, MatVecEndpoint};
use crate::planner::{DType, OpKind, PlannedOp, TensorMeta};
use crate::storage::WeightSource;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// One tensor's slice of a phase: metadata, its weight source class, and
/// the activation its rows multiply against.
pub struct PhaseTensor {
    pub meta: TensorMeta,
    pub pinned: bool,
    pub input: Arc<[f32]>,
}

/// One worker's contiguous rows of one tensor.
struct RowShare {
    tensor: usize,
    row_begin: usize,
    rows: usize,
    offset: u64,
    len: u64,
}

/// Per-tensor facts the assembler and counters need.
struct TensorInfo {
    rows: usize,
    row_bytes: u64,
    bytes: u64,
    pinned: bool,
    shares: usize,
    /// Plan context for the endpoint: one op per tensor, whole-tensor
    /// geometry, no tiles (workers execute explicitly built row tiles).
    op: PlannedOp,
}

/// A row-split matvec phase over one or more same-dtype tensors. Build it
/// once per call site (the tensor list is fixed per layer); run it once
/// per token.
pub struct Phase {
    tensors: Vec<PhaseTensor>,
    infos: Vec<TensorInfo>,
    shares: Vec<Vec<RowShare>>,
    dtype: DType,
    cols: u64,
    workers: usize,
}

impl Phase {
    pub fn build(tensors: Vec<PhaseTensor>, workers: usize) -> Self {
        assert!(!tensors.is_empty(), "a phase needs tensors");
        let dtype = tensors[0].meta.dtype;
        let cols = tensors[0].meta.cols;
        let workers = workers.max(1);
        let mut infos: Vec<TensorInfo> = Vec::with_capacity(tensors.len());
        let mut shares: Vec<Vec<RowShare>> = (0..workers).map(|_| Vec::new()).collect();
        for (ti, t) in tensors.iter().enumerate() {
            let row_bytes = t.meta.dtype.row_bytes(t.meta.cols).unwrap_or(0);
            let rows = t.meta.rows as usize;
            for w in 0..workers {
                let begin = w * rows / workers;
                let end = (w + 1) * rows / workers;
                if end > begin {
                    shares[w].push(RowShare {
                        tensor: ti,
                        row_begin: begin,
                        rows: end - begin,
                        offset: t.meta.offset + begin as u64 * row_bytes,
                        len: (end - begin) as u64 * row_bytes,
                    });
                }
            }
            infos.push(TensorInfo {
                rows,
                row_bytes,
                bytes: rows as u64 * row_bytes,
                pinned: t.pinned,
                shares: shares.iter().map(|s| s.iter().filter(|sh| sh.tensor == ti).count()).sum(),
                op: PlannedOp {
                    id: 0,
                    kind: OpKind::MatVec,
                    tensor: t.meta.name.clone(),
                    input_elements: cols,
                    output_elements: t.meta.rows,
                    dtype: t.meta.dtype,
                    tiles: Vec::new(),
                    workspace_bytes: 0,
                    output_bytes: 0,
                },
            });
        }
        Self {
            tensors,
            infos,
            shares,
            dtype,
            cols,
            workers,
        }
    }
}

/// What one worker executes for one phase run.
struct Job {
    phase: *const Phase,
    worker: usize,
    pinned: Arc<dyn WeightSource>,
    streamed: Arc<dyn WeightSource>,
}
// The phase outlives every job run: the coordinator holds `&Phase` across
// the barrier and workers finish before it returns.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

struct Shared {
    gen: AtomicU64,
    shutdown: AtomicBool,
    jobs: Vec<Mutex<Option<Job>>>,
    results: Vec<Mutex<Option<Result<Vec<Vec<f32>>, ComputeError>>>>,
    arrivals: Mutex<usize>,
    arrivals_cv: Condvar,
    wake: Mutex<u64>,
    wake_cv: Condvar,
}

/// Phases smaller than this run on the coordinating thread alone: waking
/// the workers and crossing the barrier costs a few hundred microseconds,
/// more than a couple of megabytes of dot products.
const WAKE_THRESHOLD_BYTES: u64 = 2 * 1024 * 1024;

/// The pool: `workers` resident threads; the coordinating thread runs
/// worker 0's share itself and waits for the rest at the barrier.
pub struct DecodePool {
    workers: usize,
    shared: Arc<Shared>,
    pinned: Arc<dyn WeightSource>,
    streamed: Arc<dyn WeightSource>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl DecodePool {
    pub fn new(
        workers: usize,
        pinned: Arc<dyn WeightSource>,
        streamed: Arc<dyn WeightSource>,
    ) -> Self {
        let workers = workers.max(2);
        let shared = Arc::new(Shared {
            gen: AtomicU64::new(0),
            shutdown: std::sync::atomic::AtomicBool::new(false),
            jobs: (0..workers).map(|_| Mutex::new(None)).collect(),
            results: (0..workers).map(|_| Mutex::new(None)).collect(),
            arrivals: Mutex::new(0),
            arrivals_cv: Condvar::new(),
            wake: Mutex::new(0),
            wake_cv: Condvar::new(),
        });
        let mut handles = Vec::new();
        for w in 1..workers {
            let shared = shared.clone();
            handles.push(std::thread::spawn(move || worker_loop(shared, w)));
        }
        Self {
            workers,
            shared,
            pinned,
            streamed,
            handles,
        }
    }

    pub fn threads(&self) -> usize {
        self.workers
    }

    pub fn phase(&self, tensors: Vec<PhaseTensor>) -> Phase {
        // Below the wake threshold the barrier costs more than the
        // arithmetic: build a one-worker phase the coordinator runs alone.
        let total: u64 = tensors
            .iter()
            .map(|t| {
                let row_bytes = t.meta.dtype.row_bytes(t.meta.cols).unwrap_or(0);
                t.meta.rows.saturating_mul(row_bytes)
            })
            .sum();
        let workers = if total < WAKE_THRESHOLD_BYTES { 1 } else { self.workers };
        Phase::build(tensors, workers)
    }

    /// Run one phase: publish worker jobs, run worker 0's share on the
    /// calling thread, wait for the workers, then assemble each tensor's
    /// output from the per-worker row spans. One output vector per tensor,
    /// in phase order.
    pub fn run(
        &self,
        phase: &Phase,
        counters: &mut crate::accounting::PerfCounters,
    ) -> Result<Vec<Vec<f32>>, ComputeError> {
        let gen = self.shared.gen.fetch_add(1, Ordering::AcqRel) + 1;
        for w in 1..phase.workers {
            *self.shared.jobs[w].lock().unwrap() = Some(Job {
                phase,
                worker: w,
                pinned: self.pinned.clone(),
                streamed: self.streamed.clone(),
            });
        }
        {
            let mut wake = self.shared.wake.lock().unwrap();
            *wake = gen;
            self.shared.wake_cv.notify_all();
        }
        let mut collected: Vec<Option<Result<Vec<Vec<f32>>, ComputeError>>> =
            Vec::with_capacity(self.workers);
        collected.push(Some(run_worker(phase, 0, &*self.pinned, &*self.streamed)));
        {
            let mut arrivals = self.shared.arrivals.lock().unwrap();
            while *arrivals < phase.workers - 1 {
                arrivals = self.shared.arrivals_cv.wait(arrivals).unwrap();
            }
            *arrivals = 0;
        }
        for info in &phase.infos {
            counters.add_inline_matvec(info.shares as u64, info.bytes, info.pinned);
        }
        for w in 1..phase.workers {
            collected.push(self.shared.results[w].lock().unwrap().take());
        }
        let mut outs: Vec<Vec<f32>> = phase
            .infos
            .iter()
            .map(|info| vec![0f32; info.rows])
            .collect();
        for (w, result) in collected.into_iter().enumerate() {
            let rows = result.unwrap_or_else(|| {
                Err(ComputeError::BlockGeometry(format!(
                    "decode worker {w} did not report a result"
                )))
            })?;
            for (share, out) in phase.shares[w].iter().zip(rows) {
                outs[share.tensor][share.row_begin..share.row_begin + share.rows]
                    .copy_from_slice(&out);
            }
        }
        Ok(outs)
    }
}

/// Execute one worker's shares of a phase: per share, view or read the
/// rows and run the endpoint once per tensor input.
fn run_worker(
    phase: &Phase,
    worker: usize,
    pinned: &dyn WeightSource,
    streamed: &dyn WeightSource,
) -> Result<Vec<Vec<f32>>, ComputeError> {
    let mut outs: Vec<Vec<f32>> = Vec::with_capacity(phase.shares[worker].len());
    for share in &phase.shares[worker] {
        let t = &phase.tensors[share.tensor];
        let info = &phase.infos[share.tensor];
        let source = if t.pinned { pinned } else { streamed };
        let mut out = vec![0f32; share.rows];
        let op = crate::planner::PlannedOp {
            output_elements: share.rows as u64,
            ..info.op.clone()
        };
        let tile = crate::planner::Tile {
            range: crate::storage::ByteRange::new(share.offset, share.len)
                .map_err(|_| ComputeError::BlockGeometry("share range overflows".into()))?,
            // The endpoint indexes its accumulator with the tile's
            // row_begin, and here the accumulator is the share-local
            // output, so the share's tile starts at row zero.
            row_begin: 0,
            rows: share.rows as u64,
            col_begin: 0,
            cols: phase.cols,
        };
        match source.view(share.offset, share.len) {
            Some(bytes) => {
                MatVecEndpoint.execute(&op, &tile, bytes, &t.input, &mut out)?;
            }
            None => {
                let mut scratch = vec![0u8; share.len as usize];
                source
                    .read_exact_at(share.offset, &mut scratch)
                    .map_err(|e| ComputeError::BlockGeometry(format!("streamed read: {e}")))?;
                MatVecEndpoint.execute(&op, &tile, &scratch, &t.input, &mut out)?;
            }
        }
        outs.push(out);
    }
    Ok(outs)
}

fn worker_loop(shared: Arc<Shared>, worker: usize) {
    let mut seen: u64 = 0;
    loop {
        {
            let mut wake = shared.wake.lock().unwrap();
            while *wake <= seen {
                wake = shared.wake_cv.wait(wake).unwrap();
            }
        }
        seen += 1;
        if shared.shutdown.load(std::sync::atomic::Ordering::Acquire) {
            break;
        }
        let job = shared.jobs[worker].lock().unwrap().take();
        let Some(job) = job else { continue };
        // SAFETY: the coordinator holds `&Phase` across the barrier and
        // workers finish their shares before it returns; `run_worker` only
        // reads the phase and the sources it owns.
        let phase: &Phase = unsafe { &*job.phase };
        let result = run_worker(phase, worker, &*job.pinned, &*job.streamed);
        *shared.results[worker].lock().unwrap() = Some(result);
        let mut arrivals = shared.arrivals.lock().unwrap();
        *arrivals += 1;
        if *arrivals >= shared.jobs.len() - 1 {
            shared.arrivals_cv.notify_all();
        }
    }
}

impl Drop for DecodePool {
    fn drop(&mut self) {
        self.shared
            .shutdown
            .store(true, std::sync::atomic::Ordering::Release);
        {
            let mut wake = self.shared.wake.lock().unwrap();
            *wake += 1;
            self.shared.wake_cv.notify_all();
        }
        self.handles.drain(..).for_each(|h| {
            let _ = h.join();
        });
    }
}
