//! The operation and tile planner.
//!
//! The planner turns a model operation into the exact byte ranges its
//! computation needs, cut into tiles that each fit one pool slot. It replaces
//! "read a layer because it is a layer" with "read the ranges this
//! computation needs": a tile is the smallest schedulable unit, chosen from
//! the operation's real shape, never from a file's grouping.
//!
//! Planning is deterministic: the same metadata and budget always produce the
//! same plan, so a local-file source and any future source execute identical
//! work. Metadata that cannot describe a plan consistent with the slot
//! capacity fails with a typed error — never with a hidden oversized
//! allocation.

use crate::storage::ByteRange;
use std::fmt;

/// The byte width of one weight element on storage.
///
/// Quantized dtypes are block-based: elements travel in fixed blocks that
/// carry shared scales, so the atomic unit is the block, not the element.
/// [`DType::block`] reports that unit; row math always goes through it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    U8,
    F32,
    F16,
    Bf16,
    /// 8-bit blocks of 32: one f16 scale plus 32 i8 values.
    Q8_0,
    /// 4-bit K-quant blocks of 256: 144 bytes each (4.5 bits per weight).
    Q4K,
    /// 5-bit K-quant blocks of 256: 176 bytes each (5.5 bits per weight).
    Q5K,
    /// 6-bit K-quant blocks of 256: 210 bytes each (6.5625 bits per weight).
    Q6K,
}

impl DType {
    /// Bytes per stored element for flat dtypes; for block dtypes the
    /// fractional equivalent (block bytes divided by block size), which is
    /// only meaningful through [`DType::block`].
    pub fn element_bytes(self) -> u64 {
        match self {
            Self::U8 => 1,
            Self::F16 | Self::Bf16 => 2,
            Self::F32 => 4,
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
        }
    }

    /// The block unit: `(elements per block, bytes per block)`.
    /// Flat dtypes are blocks of one element.
    pub fn block(self) -> (u64, u64) {
        match self {
            Self::U8 => (1, 1),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::F32 => (1, 4),
            Self::Q8_0 => (32, 34),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
        }
    }

    /// Stored bytes of one full row of `cols` elements. Block dtypes
    /// require `cols` to be a whole number of blocks.
    pub fn row_bytes(self, cols: u64) -> Result<u64, String> {
        let (bs, bb) = self.block();
        if cols % bs != 0 {
            return Err(format!(
                "{cols} columns is not a whole number of {bs}-element blocks"
            ));
        }
        Ok(cols / bs * bb)
    }
}

/// Why a plan could not be produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanError {
    /// A tensor with no elements cannot be planned.
    EmptyTensor { tensor: String },
    /// One weight element does not fit in a slot even alone; no tiling can
    /// preserve the operation.
    ElementExceedsSlot {
        tensor: String,
        element_bytes: u64,
        slot_capacity: u64,
    },
    /// The metadata's geometry contradicts itself (zero rows or columns, or
    /// byte math that overflows).
    InconsistentMetadata { tensor: String, why: String },
    /// The planned ranges would run past the end of the backing source.
    RangePastSource {
        tensor: String,
        range_end: u64,
        source_len: u64,
    },
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyTensor { tensor } => write!(f, "tensor {tensor} has no elements"),
            Self::ElementExceedsSlot {
                tensor,
                element_bytes,
                slot_capacity,
            } => write!(
                f,
                "tensor {tensor}: one element is {element_bytes} bytes but a slot holds {slot_capacity}"
            ),
            Self::InconsistentMetadata { tensor, why } => {
                write!(f, "tensor {tensor}: inconsistent metadata: {why}")
            }
            Self::RangePastSource {
                tensor,
                range_end,
                source_len,
            } => write!(
                f,
                "tensor {tensor}: planned range ends at {range_end}, past the source length {source_len}"
            ),
        }
    }
}

impl std::error::Error for PlanError {}

/// The shape and location of one stored weight tensor.
///
/// Row-major, `ne[0]`-fastest, exactly as the GGUF table describes a tensor:
/// `rows × cols` elements starting at `offset` in the source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorMeta {
    pub name: String,
    pub offset: u64,
    pub rows: u64,
    pub cols: u64,
    pub dtype: DType,
}

impl TensorMeta {
    /// Bytes in one full row of the stored tensor.
    fn row_bytes(&self) -> Result<u64, PlanError> {
        self.dtype.row_bytes(self.cols).map_err(|why| {
            PlanError::InconsistentMetadata {
                tensor: self.name.clone(),
                why,
            }
        })
    }

    /// Total stored bytes of the tensor.
    fn total_bytes(&self) -> Result<u64, PlanError> {
        if self.rows == 0 || self.cols == 0 {
            return Err(PlanError::EmptyTensor {
                tensor: self.name.clone(),
            });
        }
        self.row_bytes()?.checked_mul(self.rows).ok_or_else(|| {
            PlanError::InconsistentMetadata {
                tensor: self.name.clone(),
                why: "rows x row bytes overflows u64".into(),
            }
        })
    }
}

/// One planned read: a contiguous byte range plus the sub-matrix it carries.
///
/// `row_begin/rows/col_begin/cols` locate the tile inside the logical matrix,
/// so the compute endpoint can accumulate a partial result without knowing
/// how the planner chose to cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile {
    pub range: ByteRange,
    pub row_begin: u64,
    pub rows: u64,
    pub col_begin: u64,
    pub cols: u64,
}

/// The operation kinds the planner supports. The first is a tiled
/// matrix-vector multiply against synthetic or real metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpKind {
    MatVec,
}

/// A complete, executable plan for one operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedOp {
    /// Stable within one model index; callers order by it.
    pub id: u64,
    pub kind: OpKind,
    pub tensor: String,
    /// Elements in the input vector (`x` of `y = W·x`).
    pub input_elements: u64,
    /// Elements in the output vector (`y`).
    pub output_elements: u64,
    /// The stored element type, carried so the endpoint can decode tiles.
    pub dtype: DType,
    /// Every tile in execution order; concatenated ranges cover the whole
    /// tensor with no gaps and no overlaps.
    pub tiles: Vec<Tile>,
    /// Bytes the executor needs beyond the tiles: input plus output vectors.
    pub workspace_bytes: u64,
    pub output_bytes: u64,
}

impl PlannedOp {
    /// True when every tile fits one slot and the coverage is exact.
    pub fn is_well_formed(&self, slot_capacity: u64) -> bool {
        if self.tiles.is_empty() {
            return false;
        }
        let mut expected_start = match self.tiles.first() {
            Some(t) => t.range.offset,
            None => return false,
        };
        for t in &self.tiles {
            if t.range.len == 0 || t.range.len > slot_capacity {
                return false;
            }
            if t.range.offset != expected_start {
                return false;
            }
            expected_start = t.range.end();
        }
        true
    }
}

/// The planner. Holds nothing per-model: it plans from the metadata handed to
/// it, so any source can execute the resulting result. Decode re-issues the
/// same matvecs every token, so plans for a (tensor, thread-count) key are
/// cached and cloned out instead of recomputed.
pub struct Planner {
    slot_capacity: u64,
    next_op_id: u64,
    cache: std::collections::HashMap<(u64, u64, u64, u32, u32, usize), PlannedOp>,
}

impl Planner {
    /// A planner whose tiles must each fit `slot_capacity` bytes.
    pub fn new(slot_capacity: u64) -> Self {
        Self {
            slot_capacity,
            next_op_id: 0,
            cache: std::collections::HashMap::new(),
        }
    }

    /// Plan `y = W·x` for one tensor.
    ///
    /// Tiles are cut row-major: whole rows per tile while a row fits, then
    /// column tiles within a row when even one row does not. The plan always
    /// covers the entire tensor.
    pub fn plan_matvec(
        &mut self,
        tensor: &TensorMeta,
        source_len: u64,
    ) -> Result<PlannedOp, PlanError> {
        self.plan_matvec_impl(tensor, source_len, self.slot_capacity)
    }

    /// Plan `y = W·x` sized for `threads` compute workers.
    ///
    /// A tensor smaller than one slot would otherwise be a single tile —
    /// one worker, no compute parallelism — so its tile capacity is the
    /// tensor's bytes divided across the workers, floored at
    /// [`Self::MIN_SPLIT_CAPACITY`] so per-tile overhead cannot dominate.
    /// Large tensors keep the full slot capacity.
    pub fn plan_matvec_for_threads(
        &mut self,
        tensor: &TensorMeta,
        source_len: u64,
        threads: usize,
    ) -> Result<PlannedOp, PlanError> {
        let total = tensor.total_bytes()?;
        let capacity = if threads <= 1 {
            self.slot_capacity
        } else {
            let split = total / threads as u64;
            let floor = Self::MIN_SPLIT_CAPACITY.min(self.slot_capacity);
            split.clamp(floor, self.slot_capacity)
        };
        let key = (
            tensor.offset,
            tensor.rows,
            tensor.cols,
            tensor.dtype as u32,
            capacity as u32,
            source_len as usize,
        );
        if let Some(cached) = self.cache.get(&key) {
            return Ok(cached.clone());
        }
        let plan = self.plan_matvec_impl(tensor, source_len, capacity)?;
        self.cache.insert(key, plan.clone());
        Ok(plan)
    }

    /// Smallest tile worth issuing to a worker: below this, per-tile costs
    /// (planning, leasing, pre-sums) outweigh the compute they carry.
    const MIN_SPLIT_CAPACITY: u64 = 256 * 1024;

    fn plan_matvec_impl(
        &mut self,
        tensor: &TensorMeta,
        source_len: u64,
        slot_capacity: u64,
    ) -> Result<PlannedOp, PlanError> {
        let row_bytes = tensor.row_bytes()?;
        let total = tensor.total_bytes()?;
        if tensor.dtype.element_bytes() > slot_capacity {
            return Err(PlanError::ElementExceedsSlot {
                tensor: tensor.name.clone(),
                element_bytes: tensor.dtype.element_bytes(),
                slot_capacity,
            });
        }
        let end = tensor
            .offset
            .checked_add(total)
            .ok_or_else(|| PlanError::InconsistentMetadata {
                tensor: tensor.name.clone(),
                why: "tensor offset + size overflows u64".into(),
            })?;
        if end > source_len {
            return Err(PlanError::RangePastSource {
                tensor: tensor.name.clone(),
                range_end: end,
                source_len,
            });
        }

        let mut tiles = Vec::new();
        if row_bytes <= slot_capacity {
            let rows_per_tile = (slot_capacity / row_bytes).max(1);
            let mut row = 0;
            while row < tensor.rows {
                let rows = rows_per_tile.min(tensor.rows - row);
                let offset = tensor.offset + row * row_bytes;
                tiles.push(Tile {
                    range: ByteRange::new(offset, rows * row_bytes).map_err(|e| {
                        PlanError::InconsistentMetadata {
                            tensor: tensor.name.clone(),
                            why: e.to_string(),
                        }
                    })?,
                    row_begin: row,
                    rows,
                    col_begin: 0,
                    cols: tensor.cols,
                });
                row += rows;
            }
        } else if tensor.dtype.block().0 > 1 {
            // Quantized rows cannot be split mid-block: a column tile would
            // cut through scale bytes. A row must fit one slot whole.
            return Err(PlanError::ElementExceedsSlot {
                tensor: tensor.name.clone(),
                element_bytes: row_bytes,
                slot_capacity: slot_capacity,
            });
        } else {
            let cols_per_tile = slot_capacity / tensor.dtype.element_bytes();
            let mut row = 0;
            while row < tensor.rows {
                let mut col = 0;
                while col < tensor.cols {
                    let cols = cols_per_tile.min(tensor.cols - col);
                    let offset = tensor.offset + row * row_bytes + col * tensor.dtype.element_bytes();
                    tiles.push(Tile {
                        range: ByteRange::new(offset, cols * tensor.dtype.element_bytes())
                            .map_err(|e| PlanError::InconsistentMetadata {
                                tensor: tensor.name.clone(),
                                why: e.to_string(),
                            })?,
                        row_begin: row,
                        rows: 1,
                        col_begin: col,
                        cols,
                    });
                    col += cols;
                }
                row += 1;
            }
        }

        let (bs, bb) = tensor.dtype.block();
        let stored = |n: u64| n * bb / bs;
        let id = self.next_op_id;
        self.next_op_id += 1;
        Ok(PlannedOp {
            id,
            kind: OpKind::MatVec,
            tensor: tensor.name.clone(),
            input_elements: tensor.cols,
            output_elements: tensor.rows,
            dtype: tensor.dtype,
            workspace_bytes: stored(tensor.cols) + stored(tensor.rows),
            output_bytes: stored(tensor.rows),
            tiles,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(name: &str, rows: u64, cols: u64, dtype: DType, offset: u64) -> TensorMeta {
        TensorMeta {
            name: name.into(),
            offset,
            rows,
            cols,
            dtype,
        }
    }

    #[test]
    fn plan_is_deterministic() {
        let t = tensor("blk.0.ffn", 100, 64, DType::Bf16, 4096);
        let mut a = Planner::new(8192);
        let mut b = Planner::new(8192);
        assert_eq!(a.plan_matvec(&t, 1 << 20).unwrap(), b.plan_matvec(&t, 1 << 20).unwrap());
    }

    #[test]
    fn small_tensors_split_across_threads_but_not_below_one_row() {
        // 32768 rows of 64 bytes = 2 MiB: one slot-sized tile for
        // threads = 1, four ~512 KiB tiles for threads = 4.
        let t = tensor("slab", 32768, 64, DType::U8, 0);
        let mut p = Planner::new(4 << 20);
        let one = p.plan_matvec_for_threads(&t, 1 << 22, 1).unwrap();
        assert_eq!(one.tiles.len(), 1);
        let four = p.plan_matvec_for_threads(&t, 1 << 22, 4).unwrap();
        assert_eq!(four.tiles.len(), 4);
        assert!(four.is_well_formed(4 << 20));
        // A tensor tinier than the split floor stays a single tile.
        let tiny = tensor("router", 8, 64, DType::U8, 0);
        let op = p.plan_matvec_for_threads(&tiny, 1 << 20, 8).unwrap();
        assert_eq!(op.tiles.len(), 1);
    }

    #[test]
    fn whole_rows_per_tile_when_a_row_fits() {
        let t = tensor("w", 10, 64, DType::Bf16, 0);
        let row_bytes = 64 * 2;
        let mut p = Planner::new(row_bytes * 4);
        let op = p.plan_matvec(&t, 1 << 20).unwrap();
        assert_eq!(op.tiles.len(), 3, "4 + 4 + 2 rows");
        assert_eq!(op.tiles[0].rows, 4);
        assert_eq!(op.tiles[1].row_begin, 4);
        assert_eq!(op.tiles[2].rows, 2);
        assert!(op.is_well_formed(row_bytes * 4));
    }

    #[test]
    fn column_tiles_when_one_row_exceeds_a_slot() {
        let t = tensor("big", 3, 4096, DType::F32, 0);
        let mut p = Planner::new(1024);
        let op = p.plan_matvec(&t, 1 << 20).unwrap();
        assert_eq!(op.tiles.len(), 3 * 16, "256 floats per slot, 16 tiles per row");
        assert!(op.tiles.iter().all(|t| t.rows == 1));
        assert_eq!(op.tiles[1].col_begin, 256);
        assert_eq!(op.tiles[16].row_begin, 1);
        assert!(op.is_well_formed(1024));
    }

    #[test]
    fn coverage_is_exact_no_gaps_no_overlaps() {
        for (rows, cols, cap, dtype) in [
            (17, 33, 512, DType::Bf16),
            (1, 1, 4096, DType::F32),
            (128, 128, 4096, DType::Bf16),
            (5, 5000, 1024, DType::F32),
            (7, 3, 64, DType::U8),
        ] {
            let t = tensor("t", rows, cols, dtype, 1 << 12);
            let mut p = Planner::new(cap);
            let op = p.plan_matvec(&t, 1 << 20).unwrap();
            assert!(op.is_well_formed(cap), "rows={rows} cols={cols} cap={cap}");
            let covered: u64 = op.tiles.iter().map(|t| t.range.len).sum();
            let expected = rows * cols * dtype.element_bytes();
            assert_eq!(covered, expected);
            let logical: u64 = op
                .tiles
                .iter()
                .map(|t| t.rows * t.cols * dtype.element_bytes())
                .sum();
            assert_eq!(logical, expected, "logical elements cover the tensor");
        }
    }

    #[test]
    fn single_element_tensor_plans_as_one_tile() {
        let t = tensor("tiny", 1, 1, DType::Bf16, 100);
        let mut p = Planner::new(4096);
        let op = p.plan_matvec(&t, 1 << 20).unwrap();
        assert_eq!(op.tiles.len(), 1);
        assert_eq!(op.tiles[0].range.len, 2);
    }

    #[test]
    fn empty_tensor_is_rejected() {
        let mut p = Planner::new(4096);
        assert_eq!(
            p.plan_matvec(&tensor("w", 0, 10, DType::F32, 0), 1 << 20).unwrap_err(),
            PlanError::EmptyTensor { tensor: "w".into() }
        );
    }

    #[test]
    fn element_larger_than_slot_is_rejected_up_front() {
        let mut p = Planner::new(1);
        assert_eq!(
            p.plan_matvec(&tensor("w", 2, 2, DType::F32, 0), 1 << 20).unwrap_err(),
            PlanError::ElementExceedsSlot {
                tensor: "w".into(),
                element_bytes: 4,
                slot_capacity: 1
            }
        );
    }

    #[test]
    fn range_past_source_is_rejected() {
        let t = tensor("w", 4, 4, DType::Bf16, 1 << 20);
        let mut p = Planner::new(4096);
        assert_eq!(
            p.plan_matvec(&t, 1 << 12).unwrap_err(),
            PlanError::RangePastSource {
                tensor: "w".into(),
                range_end: (1 << 20) + 32,
                source_len: 1 << 12
            }
        );
    }

    #[test]
    fn offset_overflow_is_inconsistent_metadata() {
        let t = tensor("w", 1, 1, DType::F32, u64::MAX - 1);
        let mut p = Planner::new(4096);
        assert!(matches!(
            p.plan_matvec(&t, u64::MAX).unwrap_err(),
            PlanError::InconsistentMetadata { .. }
        ));
    }

    #[test]
    fn workspace_and_output_account_for_both_vectors() {
        let t = tensor("w", 8, 16, DType::Bf16, 0);
        let mut p = Planner::new(4096);
        let op = p.plan_matvec(&t, 1 << 20).unwrap();
        assert_eq!(op.input_elements, 16);
        assert_eq!(op.output_elements, 8);
        assert_eq!(op.workspace_bytes, (16 + 8) * 2);
        assert_eq!(op.output_bytes, 8 * 2);
    }

    #[test]
    fn op_ids_increase_across_plans() {
        let mut p = Planner::new(4096);
        let a = p
            .plan_matvec(&tensor("a", 1, 1, DType::U8, 0), 1 << 20)
            .unwrap();
        let b = p
            .plan_matvec(&tensor("b", 1, 1, DType::U8, 0), 1 << 20)
            .unwrap();
        assert_eq!(b.id, a.id + 1);
    }

    #[test]
    fn q8_0_rows_tile_whole_rows_only() {
        // 2048 cols = 64 blocks of 34 bytes = 2176 bytes per row; a 4096-byte
        // slot fits one row, never a column split.
        let mut p = Planner::new(4096);
        let op = p
            .plan_matvec(&tensor("w", 4, 2048, DType::Q8_0, 0), 1 << 20)
            .unwrap();
        assert_eq!(op.tiles.len(), 4);
        for t in &op.tiles {
            assert_eq!(t.rows, 1);
            assert_eq!(t.cols, 2048);
            assert_eq!(t.col_begin, 0);
            assert_eq!(t.range.len, 2176);
        }
        assert_eq!(op.workspace_bytes, (2048 + 4) * 34 / 32);
    }

    #[test]
    fn q4_k_rows_pack_into_a_slot() {
        // 2048 cols = 8 blocks of 144 bytes = 1152 bytes per row; three rows
        // fit a 4096-byte slot.
        let mut p = Planner::new(4096);
        let op = p
            .plan_matvec(&tensor("w", 8, 2048, DType::Q4K, 512), 1 << 20)
            .unwrap();
        assert_eq!(op.tiles.len(), 3);
        assert_eq!(op.tiles[0].rows, 3);
        assert_eq!(op.tiles[1].rows, 3);
        assert_eq!(op.tiles[2].rows, 2);
        for t in &op.tiles {
            assert_eq!(t.cols, 2048);
            assert_eq!(t.col_begin, 0);
        }
        assert_eq!(op.tiles[1].range.offset, 512 + 3 * 1152);
    }

    #[test]
    fn quantized_row_past_slot_is_rejected_not_column_split() {
        // 8192 cols = 32 blocks of 144 = 4608 bytes per row, past the slot.
        let mut p = Planner::new(4096);
        assert_eq!(
            p.plan_matvec(&tensor("w", 2, 8192, DType::Q4K, 0), 1 << 20),
            Err(PlanError::ElementExceedsSlot {
                tensor: "w".into(),
                element_bytes: 4608,
                slot_capacity: 4096,
            })
        );
    }

    #[test]
    fn block_dtype_rejects_cols_not_whole_blocks() {
        let mut p = Planner::new(4096);
        assert!(matches!(
            p.plan_matvec(&tensor("w", 2, 100, DType::Q8_0, 0), 1 << 20),
            Err(PlanError::InconsistentMetadata { .. })
        ));
        assert!(matches!(
            p.plan_matvec(&tensor("w", 2, 2048, DType::Q6K, 0), 1 << 20),
            Ok(_)
        ));
    }
}
