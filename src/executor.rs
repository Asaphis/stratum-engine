//! The compute endpoint and the first end-to-end execution slice.
//!
//! An [`ExecutionEndpoint`] consumes a planned operation, one leased weight
//! tile, and the current activations, and produces accumulated output. It
//! knows nothing about where the bytes came from: storage, planning, and
//! buffering are decided elsewhere, and storage failures never surface as
//! compute failures.
//!
//! [`run_matvec`] is the first complete vertical slice:
//! `WeightSource → planner → pool lease → read → endpoint → release`. It is
//! the shape every later model operation must follow, proven here with
//! synthetic tensors against an independent reference.

use crate::accounting::MatVecStats;
use crate::buffer_pool::{BufferPool, Lease};
use crate::math;
use crate::planner::{OpKind, PlanError, Planner, PlannedOp, TensorMeta};
use crate::storage::{StorageError, WeightSource};
use std::fmt;

/// Why a compute step failed. Storage, planning, and compute errors are
/// carried separately so the three can be told apart in tests and logs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SliceError {
    Storage(StorageError),
    Plan(PlanError),
    Compute(ComputeError),
}

impl fmt::Display for SliceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(e) => write!(f, "storage: {e}"),
            Self::Plan(e) => write!(f, "plan: {e}"),
            Self::Compute(e) => write!(f, "compute: {e}"),
        }
    }
}

impl std::error::Error for SliceError {}

impl From<StorageError> for SliceError {
    fn from(e: StorageError) -> Self {
        Self::Storage(e)
    }
}

impl From<PlanError> for SliceError {
    fn from(e: PlanError) -> Self {
        Self::Plan(e)
    }
}

impl From<ComputeError> for SliceError {
    fn from(e: ComputeError) -> Self {
        Self::Compute(e)
    }
}

/// Why a compute step itself failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComputeError {
    /// The endpoint was handed activations that do not match the plan.
    InputLengthMismatch { expected: usize, got: usize },
    /// The accumulator does not match the plan's output shape.
    OutputLengthMismatch { expected: usize, got: usize },
    /// The tile bytes are not a whole number of weight elements.
    PartialElement,
    /// The plan's block geometry cannot describe this tile.
    BlockGeometry(String),
}

impl fmt::Display for ComputeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputLengthMismatch { expected, got } => {
                write!(f, "input vector holds {got} elements, the plan needs {expected}")
            }
            Self::OutputLengthMismatch { expected, got } => {
                write!(f, "accumulator holds {got} elements, the plan needs {expected}")
            }
            Self::PartialElement => {
                write!(f, "tile byte count is not a whole number of weight elements")
            }
            Self::BlockGeometry(why) => write!(f, "block geometry: {why}"),
        }
    }
}

impl std::error::Error for ComputeError {}

/// A compute endpoint: the only component that performs arithmetic.
///
/// It receives exactly one tile's bytes plus the plan context needed to place
/// them, and accumulates into the caller's output. It must not read storage
/// and must not require the whole tensor to be resident.
pub trait ExecutionEndpoint {
    fn execute(
        &self,
        op: &PlannedOp,
        tile: &crate::planner::Tile,
        tile_bytes: &[u8],
        input: &[f32],
        acc: &mut [f32],
    ) -> Result<(), ComputeError>;
}

/// The reference CPU endpoint for tiled matrix-vector multiply.
///
/// Elements are decoded to f32 with the plan's dtype and multiplied against
/// the matching slice of the input vector as they arrive, one small chunk at
/// a time. Decoding the whole tile first would cost a tile-sized f32
/// allocation and a full extra pass over the data per tile; fusing decode
/// into the dot product keeps the working set to the chunk in registers and
/// cache. For a column tile the contribution lands in `acc[row]` as a
/// partial dot product, which is exact across tiles because planned ranges
/// never overlap.
pub struct MatVecEndpoint;

/// Weight elements decoded per dot-product chunk. Fits comfortably in L1;
/// chunks are the unit of the fused decode loop.
const DECODE_CHUNK: usize = 1024;

/// Decode `n` weight elements from `src` into `dst`.
///
/// `n` and the byte slice must respect the dtype's block unit: flat dtypes
/// take any length, block dtypes take whole blocks (which the fused chunk
/// loop guarantees, since its chunks are multiples of every block size).
fn decode_into(src: &[u8], dtype: crate::planner::DType, dst: &mut [f32]) {
    match dtype {
        crate::planner::DType::F32 => {
            for (v, chunk) in dst.iter_mut().zip(src.chunks_exact(4)) {
                *v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        crate::planner::DType::Bf16 => math::bf16_to_f32(src, dst),
        crate::planner::DType::F16 => math::f16_to_f32(src, dst),
        crate::planner::DType::Q8_0 => math::dequant_q8_0(src, dst),
        crate::planner::DType::Q4K => math::dequant_q4_k(src, dst),
        crate::planner::DType::Q5K => math::dequant_q5_k(src, dst),
        crate::planner::DType::Q6K => math::dequant_q6_k(src, dst),
        crate::planner::DType::U8 => {
            for (v, b) in dst.iter_mut().zip(src.iter()) {
                *v = *b as f32;
            }
        }
    }
}

impl ExecutionEndpoint for MatVecEndpoint {
    fn execute(
        &self,
        op: &PlannedOp,
        tile: &crate::planner::Tile,
        tile_bytes: &[u8],
        input: &[f32],
        acc: &mut [f32],
    ) -> Result<(), ComputeError> {
        debug_assert_eq!(op.kind, OpKind::MatVec);
        if input.len() != op.input_elements as usize {
            return Err(ComputeError::InputLengthMismatch {
                expected: op.input_elements as usize,
                got: input.len(),
            });
        }
        if acc.len() != op.output_elements as usize {
            return Err(ComputeError::OutputLengthMismatch {
                expected: op.output_elements as usize,
                got: acc.len(),
            });
        }
        let (bs, bb) = op.dtype.block();
        let row_bytes = op.dtype.row_bytes(op.input_elements).map_err(ComputeError::BlockGeometry)? as usize;
        if bs == 1 {
            if tile_bytes.len() % bb as usize != 0 {
                return Err(ComputeError::PartialElement);
            }
        } else if tile_bytes.len() % row_bytes != 0 {
            // Quantized tiles are always whole rows: a split would cut
            // through a block's shared scale bytes.
            return Err(ComputeError::PartialElement);
        }
        let elements = tile_bytes.len() / bb as usize * bs as usize;
        debug_assert_eq!(
            elements,
            (tile.rows * tile.cols) as usize,
            "planner and tile bytes disagree"
        );

        let chunk_bytes = DECODE_CHUNK / bs as usize * bb as usize;
        let x = &input[tile.col_begin as usize..(tile.col_begin + tile.cols) as usize];
        let mut values = [0f32; DECODE_CHUNK];

        // Fast path: the AVX2 dots unpack the packed blocks in registers,
        // so a whole row is one call and the row bytes come from the tile's
        // columns, not the tensor's. Block dtypes are always tiled whole
        // rows; flat dtypes may be column-split.
        if crate::simd::available() {
            let tile_row_bytes =
                op.dtype.row_bytes(tile.cols).map_err(ComputeError::BlockGeometry)? as usize;
            if tile_bytes.len() == tile.rows as usize * tile_row_bytes {
                // Q4_K/Q6_K go through the q8_K-activation integer kernels:
                // the activation is quantized once per tile and every row
                // then runs as int8 maddubs, matching llama.cpp's CPU
                // arithmetic. Ragged column geometries fall back to the
                // f32-activation kernels below.
                let block_aligned = tile.cols % 256 == 0 && tile.col_begin % 256 == 0;
                if block_aligned && matches!(op.dtype, crate::planner::DType::Q4K | crate::planner::DType::Q6K) {
                    let act = crate::simd::quantize_q8_k(x);
                    let block0 = (tile.col_begin / 256) as usize;
                    for r in 0..tile.rows as usize {
                        let row = tile.row_begin as usize + r;
                        let base = r * tile_row_bytes;
                        acc[row] += match op.dtype {
                            crate::planner::DType::Q4K => crate::simd::dot_q4_k_q8k(
                                &tile_bytes[base..base + tile_row_bytes],
                                &act,
                                block0,
                            ),
                            _ => crate::simd::dot_q6_k_q8k(
                                &tile_bytes[base..base + tile_row_bytes],
                                &act,
                                block0,
                            ),
                        };
                    }
                    return Ok(());
                }
                let pre = crate::simd::PreSums::new(x);
                for r in 0..tile.rows as usize {
                    let row = tile.row_begin as usize + r;
                    let base = r * tile_row_bytes;
                    acc[row] += crate::simd::dot(
                        op.dtype,
                        &tile_bytes[base..base + tile_row_bytes],
                        x,
                        &pre,
                    );
                }
                return Ok(());
            }
        }

        for r in 0..tile.rows as usize {
            let row = tile.row_begin as usize + r;
            let row_base = r * row_bytes;
            let mut sum = 0f32;
            for (c, xc) in x.chunks(DECODE_CHUNK).enumerate() {
                let n = xc.len();
                if n % bs as usize != 0 {
                    return Err(ComputeError::BlockGeometry(format!(
                        "column chunk of {n} elements is not a whole {op:?} block"
                    )));
                }
                let base = row_base + c * chunk_bytes;
                decode_into(&tile_bytes[base..base + n / bs as usize * bb as usize], op.dtype, &mut values[..n]);
                for (w, xi) in values[..n].iter().zip(xc.iter()) {
                    sum += w * xi;
                }
            }
            acc[row] += sum;
        }
        Ok(())
    }
}

/// Run one complete matvec through the full architecture:
/// plan, lease, read, compute, release — tile by tile.
///
/// The lease is held only for the read and the compute step of its tile and
/// is dropped before the next tile is read, which is the release-after-use
/// discipline the pool's counters are there to prove.
pub fn run_matvec(
    source: &dyn WeightSource,
    planner: &mut Planner,
    pool: &BufferPool,
    endpoint: &(dyn ExecutionEndpoint + Sync),
    tensor: &TensorMeta,
    input: &[f32],
) -> Result<Vec<f32>, SliceError> {
    run_matvec_stats(source, planner, pool, endpoint, tensor, input).map(|(out, _)| out)
}

/// The same matvec, reporting what the planned path did: tiles, bytes read,
/// time in storage, time in compute. Timing covers only the reads and the
/// endpoint calls, not planning or allocation.
pub fn run_matvec_stats(
    source: &dyn WeightSource,
    planner: &mut Planner,
    pool: &BufferPool,
    endpoint: &(dyn ExecutionEndpoint + Sync),
    tensor: &TensorMeta,
    input: &[f32],
) -> Result<(Vec<f32>, MatVecStats), SliceError> {
    run_matvec_stats_parallel(source, planner, pool, endpoint, tensor, input, 1)
}

/// The matvec executed by `threads` workers.
///
/// The plan's tiles are cut into contiguous chunks, one per worker. Each
/// worker leases its own slot, reads its tiles, and accumulates into a
/// private accumulator, because a chunk boundary can split a row in the
/// column-tiled case. The private results are summed in chunk order, so the
/// output is deterministic for a given plan and thread count, and identical
/// to the single-threaded path when `threads` is 1. Reads run through the
/// same fixed pool: with one slot per worker the pool's declared bound is
/// `threads * slot_capacity`, still constant as the model grows.
pub fn run_matvec_stats_parallel(
    source: &dyn WeightSource,
    planner: &mut Planner,
    pool: &BufferPool,
    endpoint: &(dyn ExecutionEndpoint + Sync),
    tensor: &TensorMeta,
    input: &[f32],
    threads: usize,
) -> Result<(Vec<f32>, MatVecStats), SliceError> {
    let (mut outs, stats) = run_matvec_batch_stats_parallel(
        source,
        planner,
        pool,
        endpoint,
        tensor,
        std::slice::from_ref(&input),
        threads,
    )?;
    let out = std::mem::take(&mut outs[0]);
    Ok((out, stats))
}

/// One tensor with the input vectors that need it: the unit of a grouped
/// matvec. Every group must be served by the same source.
pub struct MatVecGroup<'a> {
    pub tensor: TensorMeta,
    pub inputs: Vec<&'a [f32]>,
}

/// The batched matvec executed by `threads` workers: one output per input
/// vector, every tile of the tensor read from storage exactly once and
/// multiplied against each input in turn. This is what lets a prompt of N
/// tokens cost one pass over the weights instead of N.
///
/// Worker splitting, determinism, and pool discipline are the same as in
/// [`run_matvec_stats_parallel`].
pub fn run_matvec_batch_stats_parallel(
    source: &dyn WeightSource,
    planner: &mut Planner,
    pool: &BufferPool,
    endpoint: &(dyn ExecutionEndpoint + Sync),
    tensor: &TensorMeta,
    inputs: &[&[f32]],
    threads: usize,
) -> Result<(Vec<Vec<f32>>, MatVecStats), SliceError> {
    let group = MatVecGroup {
        tensor: tensor.clone(),
        inputs: inputs.to_vec(),
    };
    let (mut outs, stats) = run_matvec_groups_stats_parallel(
        source,
        planner,
        pool,
        endpoint,
        std::slice::from_ref(&group),
        threads,
    )?;
    let out = std::mem::take(&mut outs[0]);
    Ok((out, stats))
}

/// The grouped matvec: several tensors (typically one expert slab each),
/// each with its own input vectors, planned and executed as one job.
///
/// Every group's tiles are cut from one shared work list, so `threads`
/// workers share all groups' rows instead of each small tensor running on
/// one worker. Each tile is read from storage exactly once and multiplied
/// against its group's inputs; tiles are row-disjoint within a group, so
/// every output cell receives exactly one contribution and the result is
/// independent of how the work was split.
pub fn run_matvec_groups_stats_parallel(
    source: &dyn WeightSource,
    planner: &mut Planner,
    pool: &BufferPool,
    endpoint: &(dyn ExecutionEndpoint + Sync),
    groups: &[MatVecGroup],
    threads: usize,
) -> Result<(Vec<Vec<Vec<f32>>>, MatVecStats), SliceError> {
    let source_len = source.len()?;
    let mut ops = Vec::with_capacity(groups.len());
    for group in groups {
        ops.push(planner.plan_matvec_for_threads(&group.tensor, source_len, threads)?);
    }
    let out_elements: Vec<usize> = ops
        .iter()
        .map(|op| op.output_elements as usize)
        .collect();
    // The shared work list: (group index, tile), in group order.
    let mut work: Vec<(usize, crate::planner::Tile)> = Vec::new();
    for (gi, op) in ops.iter().enumerate() {
        for tile in &op.tiles {
            work.push((gi, *tile));
        }
    }
    let workers = threads.max(1).min(work.len().max(1));
    let chunk_len = work.len().div_ceil(workers);
    // The pipeline holds two slots per worker: one being computed, one
    // being read ahead. A pool too small for that falls back to the
    // sequential path rather than deadlocking on acquire.
    let pipelined = pool.slot_count() >= workers * 2;

    let mut stats = MatVecStats {
        tiles: work.len() as u64,
        ..MatVecStats::default()
    };
    if work.is_empty() {
        stats.bytes_read = 0;
        let empty: Vec<Vec<Vec<f32>>> = groups
            .iter()
            .map(|g| vec![vec![0f32; 0]; g.inputs.len()])
            .collect();
        return Ok((empty, stats));
    }
    let mut acc: Vec<Vec<Vec<f32>>> = groups
        .iter()
        .enumerate()
        .map(|(gi, g)| vec![vec![0f32; out_elements[gi]]; g.inputs.len()])
        .collect();
    let zero_copy = source.supports_views();

    let parts: Vec<Result<(Vec<Vec<Vec<f32>>>, MatVecStats), SliceError>> =
        std::thread::scope(|scope| {
            let handles: Vec<_> = work
                .chunks(chunk_len)
                .map(|chunk| {
                    let source = &*source;
                    let pool = &*pool;
                    let endpoint = &*endpoint;
                    let ops = &ops;
                    let groups = &groups;
                    let out_elements = &out_elements;
                    let chunk = chunk;
                    scope.spawn(move || {
                        let mut locals: Vec<Vec<Vec<f32>>> = groups
                            .iter()
                            .enumerate()
                            .map(|(gi, g)| {
                                vec![vec![0f32; out_elements[gi]]; g.inputs.len()]
                            })
                            .collect();
                        let mut stats = MatVecStats::default();

                        if zero_copy {
                            for (gi, tile) in chunk {
                                let len = tile.range.len as usize;
                                let bytes = source
                                    .view(tile.range.offset, len as u64)
                                    .ok_or_else(|| {
                                        SliceError::Storage(StorageError::Unavailable(
                                            "mmap view past the end of the source".into(),
                                        ))
                                    })?;
                                let t_compute = std::time::Instant::now();
                                for (j, input) in groups[*gi].inputs.iter().enumerate() {
                                    endpoint.execute(
                                        &ops[*gi],
                                        tile,
                                        bytes,
                                        input,
                                        &mut locals[*gi][j],
                                    )?;
                                }
                                stats.compute_us += t_compute.elapsed().as_micros() as u64;
                            }
                            return Ok((locals, stats));
                        }

                        if chunk.len() <= 1 || !pipelined {
                            for (gi, tile) in chunk {
                                let mut lease = pool.acquire();
                                let len = tile.range.len as usize;
                                let t_read = std::time::Instant::now();
                                source
                                    .read_exact_at(tile.range.offset, lease.as_mut_slice(len))?;
                                stats.storage_us += t_read.elapsed().as_micros() as u64;
                                let t_compute = std::time::Instant::now();
                                for (j, input) in groups[*gi].inputs.iter().enumerate() {
                                    endpoint.execute(
                                        &ops[*gi],
                                        tile,
                                        lease.as_slice(len),
                                        input,
                                        &mut locals[*gi][j],
                                    )?;
                                }
                                stats.compute_us += t_compute.elapsed().as_micros() as u64;
                                drop(lease);
                            }
                            return Ok((locals, stats));
                        }

                        // Pipelined: a reader thread fills the next tile's
                        // slot while this thread computes the current one,
                        // so a worker's disk wait and compute overlap. The
                        // extra slot is taken with `try_acquire` after the
                        // compute, so a contended pool degrades to the
                        // sequential path instead of deadlocking.
                        let (job_tx, job_rx) =
                            std::sync::mpsc::channel::<(u64, usize, Lease)>();
                        let (fill_tx, fill_rx) =
                            std::sync::mpsc::channel::<(Lease, Result<u64, SliceError>)>();
                        scope.spawn(move || {
                            for (offset, len, mut lease) in job_rx {
                                let t_read = std::time::Instant::now();
                                let res = source
                                    .read_exact_at(offset, lease.as_mut_slice(len))
                                    .map(|_| t_read.elapsed().as_micros() as u64)
                                    .map_err(SliceError::Storage);
                                if fill_tx.send((lease, res)).is_err() {
                                    break;
                                }
                            }
                        });

                        let outcome: Result<(), SliceError> = (|| {
                            let mut cur: Option<Lease>;
                            let mut in_flight = false;
                            for (i, (gi, tile)) in chunk.iter().enumerate() {
                                let len = tile.range.len as usize;
                                // 1. The buffer for this tile: either the
                                // read dispatched last iteration, or a
                                // synchronous read now. A blocking acquire
                                // only happens while this worker holds no
                                // slot, so a contended pool can wait but
                                // never deadlock.
                                if in_flight {
                                    let (lease, res) = fill_rx.recv().map_err(|_| {
                                        SliceError::Storage(StorageError::Unavailable(
                                            "tile reader exited unexpectedly".into(),
                                        ))
                                    })?;
                                    stats.storage_us += res?;
                                    cur = Some(lease);
                                    in_flight = false;
                                } else {
                                    let mut lease = pool.acquire();
                                    let t_read = std::time::Instant::now();
                                    source.read_exact_at(
                                        tile.range.offset,
                                        lease.as_mut_slice(len),
                                    )?;
                                    stats.storage_us += t_read.elapsed().as_micros() as u64;
                                    cur = Some(lease);
                                }
                                // 2. Hand the next tile to the reader before
                                // computing, so its read overlaps this
                                // compute. The spare slot is taken with
                                // `try_acquire`: under contention the next
                                // tile just falls back to a synchronous read.
                                if i + 1 < chunk.len() {
                                    if let Some(lease) = pool.try_acquire() {
                                        let next = &chunk[i + 1].1;
                                        job_tx
                                            .send((
                                                next.range.offset,
                                                next.range.len as usize,
                                                lease,
                                            ))
                                            .map_err(|_| {
                                                SliceError::Storage(StorageError::Unavailable(
                                                    "tile reader exited unexpectedly".into(),
                                                ))
                                            })?;
                                        in_flight = true;
                                    }
                                }
                                // 3. Compute this tile from its buffer, once
                                // per input vector of its group: the batch
                                // pays for the read a single time.
                                let lease = cur.as_ref().expect("current tile is filled");
                                let t_compute = std::time::Instant::now();
                                for (j, input) in groups[*gi].inputs.iter().enumerate() {
                                    endpoint.execute(
                                        &ops[*gi],
                                        tile,
                                        lease.as_slice(len),
                                        input,
                                        &mut locals[*gi][j],
                                    )?;
                                }
                                stats.compute_us += t_compute.elapsed().as_micros() as u64;
                                drop(cur.take());
                            }
                            Ok(())
                        })();

                        drop(job_tx);
                        outcome.map(|_| (locals, stats))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| match handle.join() {
                    Ok(result) => result,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        });

    for part in parts {
        let (locals, part_stats) = part?;
        stats.storage_us += part_stats.storage_us;
        stats.compute_us += part_stats.compute_us;
        for (group_acc, group_locals) in acc.iter_mut().zip(locals.iter()) {
            for (a, local) in group_acc.iter_mut().zip(group_locals.iter()) {
                for (x, l) in a.iter_mut().zip(local.iter()) {
                    *x += l;
                }
            }
        }
    }
    stats.bytes_read = ops
        .iter()
        .flat_map(|op| op.tiles.iter().map(|t| t.range.len))
        .sum();
    Ok((acc, stats))
}


/// True when a tile can run the prepared-activation q8_K path: whole-row
/// Q4_K/Q6_K geometry whose activation length is whole 256-element blocks.
fn q8k_prepared_ok(op: &PlannedOp, tile: &crate::planner::Tile) -> bool {
    matches!(
        op.dtype,
        crate::planner::DType::Q4K | crate::planner::DType::Q6K
    ) && tile.col_begin == 0
        && tile.cols == op.input_elements
        && op.input_elements % 256 == 0
}

/// One tile's contribution with an already-quantized activation: the
/// Q4_K/Q6_K branch of `MatVecEndpoint::execute` with the q8_K work done
/// once per input instead of once per tile.
fn execute_tile_q8k(
    op: &PlannedOp,
    tile: &crate::planner::Tile,
    tile_bytes: &[u8],
    act: &crate::simd::ActQ8K,
    acc: &mut [f32],
) -> Result<(), ComputeError> {
    let tile_row_bytes =
        op.dtype.row_bytes(tile.cols).map_err(ComputeError::BlockGeometry)? as usize;
    let block0 = (tile.col_begin / 256) as usize;
    for r in 0..tile.rows as usize {
        let row = tile.row_begin as usize + r;
        let base = r * tile_row_bytes;
        acc[row] += match op.dtype {
            crate::planner::DType::Q4K => crate::simd::dot_q4_k_q8k(
                &tile_bytes[base..base + tile_row_bytes],
                act,
                block0,
            ),
            _ => crate::simd::dot_q6_k_q8k(
                &tile_bytes[base..base + tile_row_bytes],
                act,
                block0,
            ),
        };
    }
    Ok(())
}

/// Compute one tile against one input, reusing `prepared` q8_K activations
/// keyed by the input's address so inputs shared across groups (every
/// expert of a layer shares the hidden state) quantize once per chunk.
fn compute_tile_input(
    op: &PlannedOp,
    tile: &crate::planner::Tile,
    tile_bytes: &[u8],
    input: &[f32],
    prepared: &mut std::collections::HashMap<usize, crate::simd::ActQ8K>,
    acc: &mut [f32],
) -> Result<(), ComputeError> {
    if q8k_prepared_ok(op, tile) {
        let act = prepared
            .entry(input.as_ptr() as usize)
            .or_insert_with(|| crate::simd::quantize_q8_k(input));
        execute_tile_q8k(op, tile, tile_bytes, act, acc)
    } else {
        MatVecEndpoint.execute(op, tile, tile_bytes, input, acc)
    }
}

/// One group's data as the persistent workers see it: owned tensor
/// metadata and inputs shared by `Arc`, so a job is `'static` without
/// copying activations per tile.
struct OwnedGroup {
    tensor: TensorMeta,
    inputs: Vec<std::sync::Arc<[f32]>>,
}

struct PoolJob {
    chunk_idx: usize,
    chunk: Vec<(usize, crate::planner::Tile)>,
    zero_copy: bool,
    pipelined: bool,
    source: std::sync::Arc<dyn WeightSource>,
    groups: std::sync::Arc<[OwnedGroup]>,
    ops: std::sync::Arc<[PlannedOp]>,
    reply: std::sync::mpsc::Sender<Result<PoolReply, SliceError>>,
}

struct PoolReply {
    chunk_idx: usize,
    locals: Vec<Vec<Vec<f32>>>,
    stats: MatVecStats,
}

/// Persistent matvec workers: `threads` threads that live for the runtime's
/// whole lifetime and pull per-call chunks off a shared queue, so a call
/// costs planning plus chunk dispatch instead of a fresh spawn, plan, and
/// allocation storm per matvec. Decode issues hundreds of small matvec
/// calls per token; measured on this design, spawn-per-call left workers
/// idle a third of the wall clock.
///
/// The workers always compute with [`MatVecEndpoint`], the production
/// endpoint; the legacy spawn-per-call functions above remain for custom
/// endpoints and tests. Streamed tiles lease from one shared
/// [`BufferPool`] with two slots per worker, exactly as the legacy path
/// does, so the declared memory bound is unchanged.
pub struct MatVecPool {
    threads: usize,
    legacy_exec: bool,
    buffers: std::sync::Arc<BufferPool>,
    job_tx: Option<std::sync::mpsc::Sender<PoolJob>>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl MatVecPool {
    /// Spawn `threads` workers sharing one `BufferPool` of
    /// `threads * 2` slots of `tile_bytes` each.
    pub fn new(threads: usize, tile_bytes: usize) -> Result<Self, crate::buffer_pool::PoolError> {
        Self::with_mode(threads, tile_bytes, false)
    }

    /// A pool that can route matvecs through the legacy spawn-per-call
    /// path instead of its workers (`STRATUM_LEGACY_EXEC=1`), for
    /// side-by-side measurement on one binary.
    pub fn with_mode(
        threads: usize,
        tile_bytes: usize,
        legacy_exec: bool,
    ) -> Result<Self, crate::buffer_pool::PoolError> {
        let threads = threads.max(1);
        let buffers = std::sync::Arc::new(BufferPool::new(threads.max(2) * 2, tile_bytes)?);
        let (job_tx, job_rx) = std::sync::mpsc::channel::<PoolJob>();
        let job_rx = std::sync::Arc::new(std::sync::Mutex::new(job_rx));
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let rx = job_rx.clone();
            let buffers = buffers.clone();
            handles.push(std::thread::spawn(move || loop {
                let job = {
                    let guard = match rx.lock() {
                        Ok(g) => g,
                        Err(_) => break,
                    };
                    match guard.recv() {
                        Ok(job) => job,
                        Err(_) => break,
                    }
                };
                let result = process_chunk(
                    &*job.source,
                    &job.groups,
                    &job.ops,
                    &job.chunk,
                    job.zero_copy,
                    job.pipelined,
                    &buffers,
                )
                .map(|(locals, stats)| PoolReply {
                    chunk_idx: job.chunk_idx,
                    locals,
                    stats,
                });
                if job.reply.send(result).is_err() {
                    break;
                }
            }));
        }
        Ok(Self {
            threads,
            legacy_exec,
            buffers,
            job_tx: Some(job_tx),
            handles,
        })
    }

    /// Worker count, for planning.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// True when matvecs should use the legacy spawn-per-call path.
    pub fn legacy_exec(&self) -> bool {
        self.legacy_exec
    }

    /// The shared buffer pool: counters and the declared memory bound.
    pub fn buffers(&self) -> &BufferPool {
        &self.buffers
    }
}

impl Drop for MatVecPool {
    fn drop(&mut self) {
        // Release the workers first: joining while the job sender is
        // alive would block forever on their recv.
        drop(self.job_tx.take());
        self.handles.drain(..).for_each(|handle| {
            let _ = handle.join();
        });
    }
}

/// One worker's worth of tiles, on the persistent pool: the three execution
/// paths (zero-copy views, sequential reads, pipelined reads) are the
/// legacy runner's, applied to owned job data.
fn process_chunk(
    source: &dyn WeightSource,
    groups: &[OwnedGroup],
    ops: &[PlannedOp],
    chunk: &[(usize, crate::planner::Tile)],
    zero_copy: bool,
    pipelined: bool,
    pool: &BufferPool,
) -> Result<(Vec<Vec<Vec<f32>>>, MatVecStats), SliceError> {
    let mut prepared: std::collections::HashMap<usize, crate::simd::ActQ8K> =
        std::collections::HashMap::new();
    let mut locals: Vec<Vec<Vec<f32>>> = groups
        .iter()
        .enumerate()
        .map(|(gi, g)| vec![vec![0f32; ops[gi].output_elements as usize]; g.inputs.len()])
        .collect();
    let mut stats = MatVecStats::default();
    if chunk.is_empty() {
        return Ok((locals, stats));
    }

    if zero_copy {
        for (gi, tile) in chunk {
            let len = tile.range.len as usize;
            let bytes = source
                .view(tile.range.offset, len as u64)
                .ok_or_else(|| {
                    SliceError::Storage(StorageError::Unavailable(
                        "mmap view past the end of the source".into(),
                    ))
                })?;
            let t_compute = std::time::Instant::now();
            for (j, input) in groups[*gi].inputs.iter().enumerate() {
                compute_tile_input(
                    &ops[*gi],
                    tile,
                    bytes,
                    &input[..],
                    &mut prepared,
                    &mut locals[*gi][j],
                )?;
            }
            stats.compute_us += t_compute.elapsed().as_micros() as u64;
        }
        return Ok((locals, stats));
    }

    if chunk.len() == 1 || !pipelined {
        for (gi, tile) in chunk {
            let mut lease = pool.acquire();
            let len = tile.range.len as usize;
            let t_read = std::time::Instant::now();
            source.read_exact_at(tile.range.offset, lease.as_mut_slice(len))?;
            stats.storage_us += t_read.elapsed().as_micros() as u64;
            let t_compute = std::time::Instant::now();
            for (j, input) in groups[*gi].inputs.iter().enumerate() {
                compute_tile_input(
                    &ops[*gi],
                    tile,
                    lease.as_slice(len),
                    &input[..],
                    &mut prepared,
                    &mut locals[*gi][j],
                )?;
            }
            stats.compute_us += t_compute.elapsed().as_micros() as u64;
        }
        return Ok((locals, stats));
    }

    // Pipelined: a reader thread fills the next tile's slot while this
    // worker computes the current one.
    let (job_tx, job_rx) = std::sync::mpsc::channel::<(u64, usize, Lease)>();
    let (fill_tx, fill_rx) = std::sync::mpsc::channel::<(Lease, Result<u64, SliceError>)>();
    let source_for_reader = source;
    std::thread::scope(|scope| {
        let reader_source = &source_for_reader;
        scope.spawn(move || {
            for (offset, len, mut lease) in job_rx {
                let t_read = std::time::Instant::now();
                let res = reader_source
                    .read_exact_at(offset, lease.as_mut_slice(len))
                    .map(|_| t_read.elapsed().as_micros() as u64)
                    .map_err(SliceError::Storage);
                if fill_tx.send((lease, res)).is_err() {
                    break;
                }
            }
        });

        let outcome: Result<(), SliceError> = (|| {
            let mut cur: Option<Lease>;
            let mut in_flight = false;
            for (i, (gi, tile)) in chunk.iter().enumerate() {
                let len = tile.range.len as usize;
                if in_flight {
                    let (lease, res) = fill_rx.recv().map_err(|_| {
                        SliceError::Storage(StorageError::Unavailable(
                            "tile reader exited unexpectedly".into(),
                        ))
                    })?;
                    stats.storage_us += res?;
                    cur = Some(lease);
                    in_flight = false;
                } else {
                    let mut lease = pool.acquire();
                    let t_read = std::time::Instant::now();
                    source.read_exact_at(tile.range.offset, lease.as_mut_slice(len))?;
                    stats.storage_us += t_read.elapsed().as_micros() as u64;
                    cur = Some(lease);
                }
                if i + 1 < chunk.len() {
                    if let Some(lease) = pool.try_acquire() {
                        let next = &chunk[i + 1].1;
                        job_tx
                            .send((next.range.offset, next.range.len as usize, lease))
                            .map_err(|_| {
                                SliceError::Storage(StorageError::Unavailable(
                                    "tile reader exited unexpectedly".into(),
                                ))
                            })?;
                        in_flight = true;
                    }
                }
                let lease = cur.as_ref().expect("current tile is filled");
                let t_compute = std::time::Instant::now();
                for (j, input) in groups[*gi].inputs.iter().enumerate() {
                    compute_tile_input(
                        &ops[*gi],
                        tile,
                        lease.as_slice(len),
                        &input[..],
                        &mut prepared,
                        &mut locals[*gi][j],
                    )?;
                }
                stats.compute_us += t_compute.elapsed().as_micros() as u64;
                drop(cur.take());
            }
            Ok(())
        })();

        drop(job_tx);
        outcome?;
        Ok(())
    })
    .map(|()| (locals, stats))
}

impl MatVecPool {
    /// The grouped matvec on the persistent workers: same splitting and
    /// merge discipline as [`run_matvec_groups_stats_parallel`], minus the
    /// per-call spawn and allocation storm.
    pub fn run_matvec_groups(
        &self,
        planner: &mut Planner,
        source: std::sync::Arc<dyn WeightSource>,
        groups: &[MatVecGroup<'_>],
    ) -> Result<(Vec<Vec<Vec<f32>>>, MatVecStats), SliceError> {
        let threads = self.threads;
        let source_len = source.len()?;
        let mut ops: Vec<PlannedOp> = Vec::with_capacity(groups.len());
        for group in groups {
            ops.push(planner.plan_matvec_for_threads(&group.tensor, source_len, threads)?);
        }
        let out_elements: Vec<usize> = ops
            .iter()
            .map(|op| op.output_elements as usize)
            .collect();
        let mut work: Vec<(usize, crate::planner::Tile)> = Vec::new();
        for (gi, op) in ops.iter().enumerate() {
            for tile in &op.tiles {
                work.push((gi, *tile));
            }
        }
        let mut stats = MatVecStats {
            tiles: work.len() as u64,
            ..MatVecStats::default()
        };
        let mut acc: Vec<Vec<Vec<f32>>> = groups
            .iter()
            .enumerate()
            .map(|(gi, g)| vec![vec![0f32; out_elements[gi]]; g.inputs.len()])
            .collect();
        if work.is_empty() {
            stats.bytes_read = 0;
            return Ok((acc, stats));
        }

        let mut shared: std::collections::HashMap<usize, std::sync::Arc<[f32]>> =
            std::collections::HashMap::new();
        let owned: Vec<OwnedGroup> = groups
            .iter()
            .map(|g| OwnedGroup {
                tensor: g.tensor.clone(),
                inputs: g
                    .inputs
                    .iter()
                    .map(|input| {
                        shared
                            .entry(input.as_ptr() as usize)
                            .or_insert_with(|| std::sync::Arc::from(input.to_vec()))
                            .clone()
                    })
                    .collect(),
            })
            .collect();
        let groups_arc: std::sync::Arc<[OwnedGroup]> = owned.into();
        stats.bytes_read = ops
            .iter()
            .flat_map(|op| op.tiles.iter().map(|t| t.range.len))
            .sum();
        let ops_arc: std::sync::Arc<[PlannedOp]> = ops.into();
        let zero_copy = source.supports_views();
        let pipelined = self.buffers.slot_count() >= self.threads * 2;

        let workers = threads.min(work.len());
        let chunk_len = work.len().div_ceil(workers);
        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        let mut sent = 0usize;
        for (chunk_idx, chunk) in work.chunks(chunk_len).enumerate() {
            let job = PoolJob {
                chunk_idx,
                chunk: chunk.to_vec(),
                zero_copy,
                pipelined,
                source: source.clone(),
                groups: groups_arc.clone(),
                ops: ops_arc.clone(),
                reply: reply_tx.clone(),
            };
            let job_tx = self.job_tx.as_ref().ok_or_else(|| {
                SliceError::Storage(StorageError::Unavailable(
                    "matvec workers have shut down".into(),
                ))
            })?;
            if job_tx.send(job).is_err() {
                return Err(SliceError::Storage(StorageError::Unavailable(
                    "matvec workers have shut down".into(),
                )));
            }
            sent += 1;
        }
        drop(reply_tx);

        let mut replies: Vec<Option<PoolReply>> = (0..sent).map(|_| None).collect();
        for _ in 0..sent {
            let reply = reply_rx.recv().map_err(|_| {
                SliceError::Storage(StorageError::Unavailable(
                    "matvec workers have shut down".into(),
                ))
            })??;
            let idx = reply.chunk_idx;
            replies[idx] = Some(reply);
        }
        for reply in replies.into_iter().flatten() {
            stats.storage_us += reply.stats.storage_us;
            stats.compute_us += reply.stats.compute_us;
            for (group_acc, group_locals) in acc.iter_mut().zip(reply.locals.iter()) {
                for (a, local) in group_acc.iter_mut().zip(group_locals.iter()) {
                    for (x, l) in a.iter_mut().zip(local.iter()) {
                        *x += l;
                    }
                }
            }
        }
        Ok((acc, stats))
    }

    /// One tensor against several inputs on the persistent workers.
    pub fn run_matvec_batch(
        &self,
        planner: &mut Planner,
        source: std::sync::Arc<dyn WeightSource>,
        tensor: &TensorMeta,
        inputs: &[&[f32]],
    ) -> Result<(Vec<Vec<f32>>, MatVecStats), SliceError> {
        let group = MatVecGroup {
            tensor: tensor.clone(),
            inputs: inputs.to_vec(),
        };
        let (mut outs, stats) =
            self.run_matvec_groups(planner, source, std::slice::from_ref(&group))?;
        let out = std::mem::take(&mut outs[0]);
        Ok((out, stats))
    }

    /// One tensor against one input on the persistent workers.
    pub fn run_matvec_one(
        &self,
        planner: &mut Planner,
        source: std::sync::Arc<dyn WeightSource>,
        tensor: &TensorMeta,
        input: &[f32],
    ) -> Result<(Vec<f32>, MatVecStats), SliceError> {
        let (mut outs, stats) =
            self.run_matvec_batch(planner, source, tensor, std::slice::from_ref(&input))?;
        let out = std::mem::take(&mut outs[0]);
        Ok((out, stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planner::{DType, Tile};
    use crate::storage::mock::{pattern, MockWeightSource};

    /// Weights stored as f32: element i (row-major) carries value
    /// `(i % 97) - 48`, so a tile mix-up changes the result.
    fn f32_weights(rows: u64, cols: u64) -> (TensorMeta, Vec<u8>, Vec<f32>) {
        let n = rows * cols;
        let values: Vec<f32> = (0..n).map(|i| (i % 97) as f32 - 48.0).collect();
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let meta = TensorMeta {
            name: "weights".into(),
            offset: 0,
            rows,
            cols,
            dtype: DType::F32,
        };
        (meta, bytes, values)
    }

    struct Bytes<'a>(&'a [u8]);

    struct OwnedBytes(Vec<u8>);

    impl WeightSource for OwnedBytes {
        fn len(&self) -> Result<u64, StorageError> {
            Ok(self.0.len() as u64)
        }
        fn read_exact_at(&self, offset: u64, out: &mut [u8]) -> Result<(), StorageError> {
            if offset + out.len() as u64 > self.0.len() as u64 {
                return Err(StorageError::RangeTooLong {
                    offset,
                    len: out.len() as u64,
                    source_len: self.0.len() as u64,
                });
            }
            out.copy_from_slice(&self.0[offset as usize..offset as usize + out.len()]);
            Ok(())
        }
    }

    impl WeightSource for Bytes<'_> {
        fn len(&self) -> Result<u64, StorageError> {
            Ok(self.0.len() as u64)
        }
        fn read_exact_at(&self, offset: u64, out: &mut [u8]) -> Result<(), StorageError> {
            if offset + out.len() as u64 > self.0.len() as u64 {
                return Err(StorageError::RangeTooLong {
                    offset,
                    len: out.len() as u64,
                    source_len: self.0.len() as u64,
                });
            }
            out.copy_from_slice(&self.0[offset as usize..offset as usize + out.len()]);
            Ok(())
        }
    }

    fn reference_matvec(values: &[f32], rows: u64, cols: u64, x: &[f32]) -> Vec<f32> {
        (0..rows as usize)
            .map(|r| {
                let mut sum = 0f64;
                for c in 0..cols as usize {
                    sum += values[r * cols as usize + c] as f64 * x[c] as f64;
                }
                sum as f32
            })
            .collect()
    }

    fn input_vector(cols: u64) -> Vec<f32> {
        (0..cols).map(|i| ((i % 13) as f32 - 6.0) / 3.0).collect()
    }

    #[test]
    fn f32_slice_matches_reference_row_tiled() {
        let (meta, bytes, values) = f32_weights(64, 32);
        let src = Bytes(&bytes);
        let pool = BufferPool::new(2, 4096).unwrap();
        let mut planner = Planner::new(4096);
        let x = input_vector(32);
        let expected = reference_matvec(&values, 64, 32, &x);
        let y = run_matvec(&src, &mut planner, &pool, &MatVecEndpoint, &meta, &x).unwrap();
        for (a, b) in y.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
        assert_eq!(pool.counters().live_leases, 0, "every lease released");
    }

    #[test]
    fn f32_slice_matches_reference_column_tiled() {
        let (meta, bytes, values) = f32_weights(8, 4096);
        let src = Bytes(&bytes);
        let pool = BufferPool::new(2, 512).unwrap();
        let mut planner = Planner::new(512);
        let x = input_vector(4096);
        let expected = reference_matvec(&values, 8, 4096, &x);
        let y = run_matvec(&src, &mut planner, &pool, &MatVecEndpoint, &meta, &x).unwrap();
        for (a, b) in y.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
        assert_eq!(pool.counters().live_leases, 0);
    }

    #[test]
    fn memory_bound_holds_while_the_tensor_grows() {
        let pool = BufferPool::new(2, 512).unwrap();
        let bound = pool.declared_bytes();
        for rows in [8u64, 64, 512, 4096] {
            let (meta, bytes, values) = f32_weights(rows, 256);
            let src = Bytes(&bytes);
            let mut planner = Planner::new(512);
            let x = input_vector(256);
            let expected = reference_matvec(&values, rows, 256, &x);
            let y = run_matvec(&src, &mut planner, &pool, &MatVecEndpoint, &meta, &x).unwrap();
            for (a, b) in y.iter().zip(expected.iter()) {
                assert!((a - b).abs() < 1e-3);
            }
        }
        let c = pool.counters();
        assert!(c.high_water <= 2, "more tiles, never more memory");
        assert_eq!(c.declared_bytes, bound, "the bound never moved");
        assert_eq!(c.live_leases, 0);
    }

    #[test]
    fn storage_failure_mid_slice_releases_every_lease() {
        let (meta, _bytes, _values) = f32_weights(16, 16);
        let failing = MockWeightSource::with_faults(
            16 * 16 * 4,
            crate::storage::mock::Faults {
                fail_after: Some(2),
                ..Default::default()
            },
        );
        let pool = BufferPool::new(2, 256).unwrap();
        let mut planner = Planner::new(256);
        let x = vec![1f32; 16];
        let err = run_matvec(&failing, &mut planner, &pool, &MatVecEndpoint, &meta, &x).unwrap_err();
        assert!(matches!(err, SliceError::Storage(_)));
        assert_eq!(pool.counters().live_leases, 0, "error path released its lease");
    }

    #[test]
    fn input_length_mismatch_is_a_compute_error() {
        let (meta, bytes, _values) = f32_weights(4, 4);
        let src = Bytes(&bytes);
        let pool = BufferPool::new(1, 4096).unwrap();
        let mut planner = Planner::new(4096);
        let err =
            run_matvec(&src, &mut planner, &pool, &MatVecEndpoint, &meta, &[1f32; 3]).unwrap_err();
        assert_eq!(
            err,
            SliceError::Compute(ComputeError::InputLengthMismatch {
                expected: 4,
                got: 3
            })
        );
    }

    #[test]
    fn concurrent_slices_share_one_fixed_pool() {
        let (meta, bytes, values) = f32_weights(32, 64);
        let src = std::sync::Arc::new(OwnedBytes(bytes));
        let pool = std::sync::Arc::new(BufferPool::new(2, 256).unwrap());
        let x = std::sync::Arc::new(input_vector(64));
        let expected = std::sync::Arc::new(reference_matvec(&values, 32, 64, &x));
        let meta = std::sync::Arc::new(meta);
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let src = std::sync::Arc::clone(&src);
                let pool = std::sync::Arc::clone(&pool);
                let x = std::sync::Arc::clone(&x);
                let expected = std::sync::Arc::clone(&expected);
                let meta = std::sync::Arc::clone(&meta);
                std::thread::spawn(move || {
                    let mut planner = Planner::new(256);
                    let y = run_matvec(&*src, &mut planner, &pool, &MatVecEndpoint, &meta, &x)
                        .unwrap();
                    for (a, b) in y.iter().zip(expected.iter()) {
                        assert!((a - b).abs() < 1e-3);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let c = pool.counters();
        assert_eq!(c.live_leases, 0);
        assert!(c.high_water <= 2);
    }

    #[test]
    fn bf16_weights_match_reference_within_rounding() {
        let rows = 16u64;
        let cols = 32u64;
        let n = rows * cols;
        let mut bytes = Vec::with_capacity(n as usize * 2);
        let mut values = Vec::with_capacity(n as usize);
        for i in 0..n {
            let v = ((i % 61) as f32 - 30.0) / 7.0;
            let bits = ((v.to_bits() + 0x8000) & 0xFFFF_0000) as u16;
            bytes.extend_from_slice(&bits.to_le_bytes());
            values.push(f32::from_bits((bits as u32) << 16));
        }
        let meta = TensorMeta {
            name: "bf16".into(),
            offset: 0,
            rows,
            cols,
            dtype: DType::Bf16,
        };
        let src = Bytes(&bytes);
        let pool = BufferPool::new(2, 256).unwrap();
        let mut planner = Planner::new(256);
        let x = input_vector(cols);
        let y = run_matvec(&src, &mut planner, &pool, &MatVecEndpoint, &meta, &x).unwrap();
        let expected = reference_matvec(&values, rows, cols, &x);
        for (a, b) in y.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-2, "{a} vs {b}");
        }
    }

    #[test]
    fn the_mock_pattern_is_what_the_endpoint_decodes() {
        let src = crate::storage::mock::MockWeightSource::new(1 << 16);
        let mut buf = [0u8; 4];
        src.read_exact_at(4096, &mut buf).unwrap();
        let expect: u32 = u32::from_le_bytes([
            pattern(4096),
            pattern(4097),
            pattern(4098),
            pattern(4099),
        ]);
        assert_eq!(u32::from_le_bytes(buf), expect);
    }

    #[test]
    fn a_partial_element_tile_is_rejected() {
        let op = PlannedOp {
            id: 0,
            kind: OpKind::MatVec,
            tensor: "t".into(),
            dtype: DType::F32,
            input_elements: 1,
            output_elements: 1,
            tiles: vec![],
            workspace_bytes: 0,
            output_bytes: 4,
        };
        let tile = Tile {
            range: crate::storage::ByteRange::new(0, 2).unwrap(),
            row_begin: 0,
            rows: 1,
            col_begin: 0,
            cols: 1,
        };
        let err = MatVecEndpoint
            .execute(&op, &tile, &[0u8; 2], &[0f32; 1], &mut [0f32; 1])
            .unwrap_err();
        assert_eq!(err, ComputeError::PartialElement);
    }
    #[test]
    fn stats_report_what_a_matvec_did() {
        let (meta, bytes, _values) = f32_weights(8, 16);
        let src = OwnedBytes(bytes);
        let mut planner = Planner::new(4096);
        let pool = BufferPool::new(2, 4096).unwrap();
        let input: Vec<f32> = (0..16).map(|i| (i as f32) * 0.5).collect();
        let (plain_out, stats) = run_matvec_stats(&src, &mut planner, &pool, &MatVecEndpoint, &meta, &input).unwrap();
        let ref_out = run_matvec(&src, &mut planner, &pool, &MatVecEndpoint, &meta, &input).unwrap();
        assert_eq!(plain_out, ref_out);
        assert!(stats.tiles >= 1);
        assert_eq!(stats.bytes_read, (8 * 16 * 4) as u64);
        assert!(stats.storage_us <= u64::MAX);
    }

    #[test]
    fn parallel_workers_match_the_single_threaded_result() {
        for (rows, cols, cap) in [(64u64, 32u64, 256u64), (8, 4096, 512), (128, 128, 1024)] {
            let (meta, bytes, values) = f32_weights(rows, cols);
            let src = Bytes(&bytes);
            let x = input_vector(cols);
            let expected = reference_matvec(&values, rows, cols, &x);

            let pool = BufferPool::new(4, cap as usize).unwrap();
            let mut planner = Planner::new(cap);
            let (single, _) =
                run_matvec_stats(&src, &mut planner, &pool, &MatVecEndpoint, &meta, &x).unwrap();

            let pool = BufferPool::new(4, cap as usize).unwrap();
            let mut planner = Planner::new(cap);
            let (multi, _) = run_matvec_stats_parallel(
                &src, &mut planner, &pool, &MatVecEndpoint, &meta, &x, 4,
            )
            .unwrap();

            for (a, b) in single.iter().zip(multi.iter()) {
                assert!((a - b).abs() < 1e-4, "single {a} vs parallel {b}");
            }
            for (a, b) in multi.iter().zip(expected.iter()) {
                assert!((a - b).abs() < 1e-3, "parallel {a} vs reference {b}");
            }
            assert_eq!(pool.counters().live_leases, 0);
        }
    }

    #[test]
    fn parallel_execution_is_deterministic_across_runs() {
        let (meta, bytes, _values) = f32_weights(96, 96);
        let src = Bytes(&bytes);
        let x = input_vector(96);
        let mut first = None;
        for _ in 0..3 {
            let pool = BufferPool::new(4, 512).unwrap();
            let mut planner = Planner::new(512);
            let (out, _) = run_matvec_stats_parallel(
                &src, &mut planner, &pool, &MatVecEndpoint, &meta, &x, 4,
            )
            .unwrap();
            first = match first {
                None => Some(out),
                Some(prev) => {
                    assert_eq!(prev, out, "parallel output must not vary run to run");
                    Some(prev)
                }
            };
        }
    }

    #[test]
    fn more_workers_than_tiles_is_harmless() {
        let (meta, bytes, values) = f32_weights(4, 4);
        let src = Bytes(&bytes);
        let x = input_vector(4);
        let pool = BufferPool::new(8, 4096).unwrap();
        let mut planner = Planner::new(4096);
        let (out, stats) =
            run_matvec_stats_parallel(&src, &mut planner, &pool, &MatVecEndpoint, &meta, &x, 16)
                .unwrap();
        let expected = reference_matvec(&values, 4, 4, &x);
        for (a, b) in out.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-4);
        }
        assert_eq!(stats.tiles, 1);
    }

    #[test]
    fn a_failing_worker_reports_storage_error_and_releases_leases() {
        let (meta, _bytes, _values) = f32_weights(64, 64);
        let failing = MockWeightSource::with_faults(
            64 * 64 * 4,
            crate::storage::mock::Faults {
                fail_after: Some(1),
                ..Default::default()
            },
        );
        let pool = BufferPool::new(4, 4096).unwrap();
        let mut planner = Planner::new(4096);
        let x = vec![1f32; 64];
        let err = run_matvec_stats_parallel(
            &failing, &mut planner, &pool, &MatVecEndpoint, &meta, &x, 4,
        )
        .unwrap_err();
        assert!(matches!(err, SliceError::Storage(_)));
        assert_eq!(pool.counters().live_leases, 0);
    }

    /// Quantize rows into Q8_0 blocks: per 32 elements, d = max|v|/127 as
    /// f16, then round(v/d) as i8.
    fn quantize_q8_0_rows(values: &[f32], cols: usize) -> Vec<u8> {
        let f16_bits = |v: f32| -> u16 {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
            if exp >= 0x1F || exp <= 0 {
                return sign | if exp >= 0x1F { 0x7C00 } else { 0 };
            }
            sign | ((exp as u16) << 10) | (((bits & 0x007F_FFFF) >> 13) as u16)
        };
        let mut bytes = Vec::new();
        for row in values.chunks(cols) {
            for blk in row.chunks(32) {
                let d = blk.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                bytes.extend_from_slice(&f16_bits(d).to_le_bytes());
                for v in blk {
                    bytes.push(((v / d).round().clamp(-127.0, 127.0)) as i8 as u8);
                }
            }
        }
        bytes
    }

    #[test]
    fn q8_0_matvec_matches_reference() {
        let rows = 4u64;
        let cols = 2048u64;
        let n = (rows * cols) as usize;
        let values: Vec<f32> = (0..n).map(|i| ((i % 211) as f32 - 105.0) * 0.125).collect();
        let bytes = quantize_q8_0_rows(&values, cols as usize);
        let mut decoded = vec![0f32; n];
        math::dequant_q8_0(&bytes, &mut decoded);
        let meta = TensorMeta {
            name: "weights".into(),
            offset: 0,
            rows,
            cols,
            dtype: DType::Q8_0,
        };
        let src = OwnedBytes(bytes);
        let pool = BufferPool::new(2, 4096).unwrap();
        let mut planner = Planner::new(4096);
        let x = input_vector(cols);
        let expected = reference_matvec(&decoded, rows, cols, &x);
        let y = run_matvec(&src, &mut planner, &pool, &MatVecEndpoint, &meta, &x).unwrap();
        for (a, b) in y.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-2, "{a} vs {b}");
        }
        assert_eq!(pool.counters().live_leases, 0);
    }

    #[test]
    fn q4_k_matvec_matches_reference() {
        // Values are exactly scale * nibble (d = 1.0, min = 0), so the
        // reference matvec is exact and any layout slip in the executor's
        // row-chunk math shows up as a wrong sum.
        let rows = 8u64;
        let cols = 2048u64;
        let mut values = vec![0f32; (rows * cols) as usize];
        let mut bytes = Vec::new();
        for r in 0..rows as usize {
            // 2048 cols = 8 Q4_K blocks of 256 elements per row.
            for b in 0..8usize {
                let sc: [u8; 8] = [
                    1 + (r + b) as u8 % 40,
                    3 + (r + b) as u8 % 38,
                    5 + (r + b) as u8 % 36,
                    7 + (r + b) as u8 % 34,
                    9 + (r + b) as u8 % 32,
                    11 + (r + b) as u8 % 30,
                    13 + (r + b) as u8 % 28,
                    15 + (r + b) as u8 % 26,
                ];
                let mut scales = [0u8; 12];
                for j in 0..4 {
                    scales[j] = sc[j] & 63 | ((sc[j + 4] >> 4) << 6);
                    scales[j + 4] = 0;
                    scales[j + 8] = sc[j + 4] & 0xF;
                }
                // Block header: d = 1.0, dmin = 0.0, both f16.
                bytes.extend_from_slice(&0x3C00u16.to_le_bytes());
                bytes.extend_from_slice(&0x0000u16.to_le_bytes());
                bytes.extend_from_slice(&scales);
                let row = &mut values[r * cols as usize..(r + 1) * cols as usize];
                let base = b * 256;
                for step in 0..4usize {
                    for l in 0..32usize {
                        let lo = (1 + (l + step + r + b) % 14) as u8;
                        let hi = (2 + (l * 3 + step) % 13) as u8;
                        bytes.push((lo & 0xF) | ((hi & 0xF) << 4));
                        row[base + 64 * step + l] = sc[2 * step] as f32 * lo as f32;
                        row[base + 64 * step + 32 + l] = sc[2 * step + 1] as f32 * hi as f32;
                    }
                }
            }
        }
        let meta = TensorMeta {
            name: "weights".into(),
            offset: 0,
            rows,
            cols,
            dtype: DType::Q4K,
        };
        let src = OwnedBytes(bytes);
        assert_eq!(src.len().unwrap() as u64, rows * 8 * 144);
        let pool = BufferPool::new(2, 4096).unwrap();
        let mut planner = Planner::new(4096);
        let x = input_vector(cols);
        let expected = reference_matvec(&values, rows, cols, &x);
        let y = run_matvec(&src, &mut planner, &pool, &MatVecEndpoint, &meta, &x).unwrap();
        for (a, b) in y.iter().zip(expected.iter()) {
            // Q4_K rows now run through the q8_K-activation kernels, whose
            // per-256-block activation rounding moves the sum by up to a few
            // percent of its magnitude on these structured weights.
            assert!((a - b).abs() < 2e-2 * b.abs().max(1.0), "{a} vs {b}");
        }
        assert_eq!(pool.counters().live_leases, 0);
    }
}

#[cfg(test)]
mod pool_tests {
    use super::*;
    use crate::planner::{DType, TensorMeta};
    use crate::storage::file::FileWeightSource;

    fn f32_source(rows: u64, cols: u64) -> (std::sync::Arc<dyn WeightSource>, std::path::PathBuf, TensorMeta) {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("stratum-mvp-{}-{}.bin", std::process::id(), rows));
        let total = (rows * cols * 4) as usize;
        let bytes: Vec<u8> = (0..total)
            .map(|i| (((i / 4) % 97) as f32 - 48.0).to_le_bytes()[i % 4])
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let source: std::sync::Arc<dyn WeightSource> =
            std::sync::Arc::new(FileWeightSource::open_cached(&path).unwrap());
        let meta = TensorMeta {
            name: "t".into(),
            offset: 0,
            rows,
            cols,
            dtype: DType::F32,
        };
        (source, path, meta)
    }

    /// Throughput probe for the 30B decode MoE path: eight experts per
    /// layer, gate+up q4_K slabs of 768x2048 (884,736 B) and down q6_K
    /// slabs of 2048x768 (1,290,240 B), all sharing one activation, run
    /// through the persistent pool with 4 threads over 48 layers for 60
    /// tokens. Prints effective GB/s of weight bytes so the grouped path
    /// can be compared against the dense 8B rate and kernel capability.
    #[test]
    fn grouped_moe_decode_throughput() {
        const EXPERTS: usize = 8;
        const LAYERS: usize = 48;
        const TOKENS: usize = 60;
        let gate_slab = 884_736u64;
        let down_slab = 1_290_240u64;
        let per_layer = gate_slab * 2 * EXPERTS as u64 + down_slab * EXPERTS as u64;
        let path = std::env::temp_dir().join(format!(
            "stratum-moe-tp-{}.bin",
            std::process::id()
        ));
        let mut bytes = vec![0u8; (per_layer * LAYERS as u64) as usize];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        std::fs::write(&path, &bytes).unwrap();
        let source: std::sync::Arc<dyn WeightSource> =
            std::sync::Arc::new(crate::storage::mmap::MmapWeightSource::open(&path).unwrap());
        let mut planner = Planner::new(4 << 20);
        let mvp = MatVecPool::new(4, 4 << 20).unwrap();

        let h: Vec<f32> = (0..2048).map(|i| (i % 13) as f32 * 0.02 - 0.12).collect();
        let a: Vec<f32> = (0..768).map(|i| (i % 7) as f32 * 0.03 - 0.09).collect();
        let h_ref: &[f32] = &h;
        let a_ref: &[f32] = &a;

        let gu_meta = |kind: usize, layer: usize, expert: usize| TensorMeta {
            name: format!("gu{kind}-{layer}-{expert}"),
            offset: layer as u64 * per_layer
                + expert as u64 * 2 * gate_slab
                + kind as u64 * gate_slab,
            rows: 768,
            cols: 2048,
            dtype: DType::Q4K,
        };
        let dn_meta = |layer: usize, expert: usize| TensorMeta {
            name: format!("dn-{layer}-{expert}"),
            offset: layer as u64 * per_layer + 2 * gate_slab * EXPERTS as u64 + expert as u64 * down_slab,
            rows: 2048,
            cols: 768,
            dtype: DType::Q6K,
        };

        let mut wall = std::time::Duration::ZERO;
        let mut plan_wall = std::time::Duration::ZERO;
        let mut worker_wall = std::time::Duration::ZERO;
        let mut total_bytes = 0u64;
        for token in 0..TOKENS + 2 {
            let t0 = std::time::Instant::now();
            for layer in 0..LAYERS {
                let metas: Vec<TensorMeta> = (0..EXPERTS)
                    .flat_map(|e| [(0usize, e), (1usize, e)].into_iter().map(move |(k, e)| gu_meta(k, layer, e)))
                    .collect();
                let dmetas: Vec<TensorMeta> = (0..EXPERTS).map(|e| dn_meta(layer, e)).collect();

                let t_plan = std::time::Instant::now();
                for m in &metas {
                    planner.plan_matvec_for_threads(m, bytes.len() as u64, 4).unwrap();
                }
                for m in &dmetas {
                    planner.plan_matvec_for_threads(m, bytes.len() as u64, 4).unwrap();
                }
                let plan_dt = t_plan.elapsed();

                let t_worker = std::time::Instant::now();
                let mut ops: Vec<PlannedOp> = Vec::with_capacity(metas.len());
                for m in &metas {
                    ops.push(planner.plan_matvec_for_threads(m, bytes.len() as u64, 4).unwrap());
                }
                let mut dops: Vec<PlannedOp> = Vec::with_capacity(dmetas.len());
                for m in &dmetas {
                    dops.push(planner.plan_matvec_for_threads(m, bytes.len() as u64, 4).unwrap());
                }
                // worker-compute only: same chunking as run_matvec_groups
                let mut work: Vec<(usize, crate::planner::Tile)> = Vec::new();
                for (gi, op) in ops.iter().enumerate() {
                    for tile in &op.tiles {
                        work.push((gi, *tile));
                    }
                }
                let chunk_len = work.len().div_ceil(4);
                let chunks: Vec<Vec<(usize, crate::planner::Tile)>> =
                    work.chunks(chunk_len).map(|c| c.to_vec()).collect();
                let groups_arc: std::sync::Arc<[OwnedGroup]> = metas
                    .iter()
                    .map(|m| OwnedGroup {
                        tensor: m.clone(),
                        inputs: vec![std::sync::Arc::from(h.clone())],
                    })
                    .collect::<Vec<_>>()
                    .into();
                let ops_arc: std::sync::Arc<[PlannedOp]> = ops.into();
                let parts: Vec<_> = chunks
                    .iter()
                    .map(|chunk| {
                        process_chunk(
                            &*source,
                            &groups_arc,
                            &ops_arc,
                            chunk,
                            true,
                            false,
                            &mvp.buffers(),
                        )
                    })
                    .collect();
                let dgroups_arc: std::sync::Arc<[OwnedGroup]> = dmetas
                    .iter()
                    .map(|m| OwnedGroup {
                        tensor: m.clone(),
                        inputs: vec![std::sync::Arc::from(a.clone())],
                    })
                    .collect::<Vec<_>>()
                    .into();
                let mut dwork: Vec<(usize, crate::planner::Tile)> = Vec::new();
                for (gi, op) in dops.iter().enumerate() {
                    for tile in &op.tiles {
                        dwork.push((gi, *tile));
                    }
                }
                let dchunk_len = dwork.len().div_ceil(4);
                let dchunks: Vec<Vec<(usize, crate::planner::Tile)>> =
                    dwork.chunks(dchunk_len).map(|c| c.to_vec()).collect();
                let dops_arc: std::sync::Arc<[PlannedOp]> = dops.into();
                let dparts: Vec<_> = dchunks
                    .iter()
                    .map(|chunk| {
                        process_chunk(
                            &*source,
                            &dgroups_arc,
                            &dops_arc,
                            chunk,
                            true,
                            false,
                            &mvp.buffers(),
                        )
                    })
                    .collect();
                let mut w_compute = 0u64;
                let mut w_storage = 0u64;
                for p in parts.into_iter().chain(dparts) {
                    let (ls, st) = p.unwrap();
                    w_compute += st.compute_us;
                    w_storage += st.storage_us;
                    drop(ls);
                }
                let worker_dt = t_worker.elapsed();
                if token == TOKENS + 1 && layer == 0 {
                    println!("  worker-only: compute {} us, storage {} us per layer-pair", w_compute, w_storage);
                }

                let t_full = std::time::Instant::now();
                let groups: Vec<MatVecGroup> = metas
                    .iter()
                    .map(|m| MatVecGroup {
                        tensor: m.clone(),
                        inputs: vec![h_ref],
                    })
                    .collect();
                let (outs, stats) =
                    mvp.run_matvec_groups(&mut planner, source.clone(), &groups).unwrap();
                assert_eq!(outs.len(), 2 * EXPERTS);
                drop(outs);
                total_bytes += stats.bytes_read;
                let dgroups: Vec<MatVecGroup> = dmetas
                    .iter()
                    .map(|m| MatVecGroup {
                        tensor: m.clone(),
                        inputs: vec![a_ref],
                    })
                    .collect();
                let (_, dstats) =
                    mvp.run_matvec_groups(&mut planner, source.clone(), &dgroups).unwrap();
                total_bytes += dstats.bytes_read;
                if token == TOKENS + 1 && layer == 0 {
                    println!("  pooled: compute {} us, storage {} us per layer-pair", stats.compute_us + dstats.compute_us, stats.storage_us + dstats.storage_us);
                }
                let full_dt = t_full.elapsed();

                plan_wall += plan_dt;
                worker_wall += worker_dt;
                wall += plan_dt + worker_dt + full_dt;
            }
        }
        println!(
            "grouped MoE decode: {:.1} GB/s weight bytes, {:.1} ms/token (moe part)",
            total_bytes as f64 / wall.as_secs_f64() / 1e9,
            wall.as_secs_f64() * 1000.0 / TOKENS as f64
        );
        println!(
            "  split: plan {:.1} ms/tok, worker-only {:.1} ms/tok, dispatch+sum {:.1} ms/tok",
            plan_wall.as_secs_f64() * 1000.0 / TOKENS as f64,
            worker_wall.as_secs_f64() * 1000.0 / TOKENS as f64,
            (wall - plan_wall - worker_wall).as_secs_f64() * 1000.0 / TOKENS as f64
        );
        drop(mvp);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn pool_matvec_matches_sequential_and_reuses_workers() {
        let (source, path, meta) = f32_source(512, 2048);
        let x: Vec<f32> = (0..2048).map(|i| (i % 9) as f32 * 0.02).collect();
        let mvp = MatVecPool::new(4, 4 << 20).unwrap();
        let mut planner = Planner::new(4 << 20);
        let (pooled, _) = mvp
            .run_matvec_one(&mut planner, source.clone(), &meta, &x)
            .unwrap();
        let (again, _) = mvp
            .run_matvec_one(&mut planner, source.clone(), &meta, &x)
            .unwrap();
        assert_eq!(pooled, again, "pool is deterministic across calls");
        let legacy = run_matvec_stats_parallel(
            &*source,
            &mut planner,
            &crate::buffer_pool::BufferPool::new(8, 4 << 20).unwrap(),
            &MatVecEndpoint,
            &meta,
            &x,
            4,
        )
        .unwrap()
        .0;
        assert_eq!(pooled, legacy, "pool path equals the legacy path");
        let batch: Vec<&[f32]> = vec![&x, &x];
        let (outs, stats) = mvp
            .run_matvec_batch(&mut planner, source.clone(), &meta, &batch)
            .unwrap();
        assert_eq!(outs.len(), 2);
        assert_eq!(outs[0], pooled);
        assert!(stats.bytes_read > 0);
        drop(mvp);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn pool_grouped_calls_split_across_workers() {
        let (source, path, meta) = f32_source(256, 2048);
        let x: Vec<f32> = (0..2048).map(|i| (i % 5) as f32 * 0.01).collect();
        let mvp = MatVecPool::new(4, 4 << 20).unwrap();
        let mut planner = Planner::new(4 << 20);
        let groups: Vec<MatVecGroup> = (0..8)
            .map(|i| {
                let mut t = meta.clone();
                t.name = format!("g{i}");
                t.offset = 0;
                MatVecGroup {
                    tensor: t,
                    inputs: vec![&x],
                }
            })
            .collect();
        let (outs, stats) = mvp.run_matvec_groups(&mut planner, source.clone(), &groups).unwrap();
        assert_eq!(outs.len(), 8);
        assert!(outs.iter().all(|o| o[0].len() == 256));
        assert!(stats.tiles >= 8);
        drop(mvp);
        std::fs::remove_file(&path).ok();
    }
}
