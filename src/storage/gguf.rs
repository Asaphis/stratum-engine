//! The GGUF adapter: the model file's tensor table as planner metadata.
//!
//! The GGUF parser already reads the header and tensor table without loading
//! any weight payload; this adapter maps its entries onto the planner's
//! [`TensorMeta`] so a real model file can be planned and executed through
//! the new architecture with nothing but range reads. The parser's offsets
//! are absolute — the data-section alignment fix lives in `gguf.rs` — so the
//! adapter carries them across unchanged.

use super::file::FileWeightSource;
use crate::gguf::{Gguf, TensorInfo, TensorType};
use crate::planner::{DType, TensorMeta};
use std::fmt;
use std::path::Path;

/// Why a tensor could not be described to the planner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdapterError {
    UnknownTensor(String),
    /// Matrix-vector planning needs a stored matrix; norms and biases are
    /// vectors.
    NotTwoDimensional { tensor: String, dims: usize },
    /// The engine does not decode this quantization yet.
    UnsupportedDType { tensor: String, dtype: &'static str },
}

impl fmt::Display for AdapterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownTensor(name) => write!(f, "no tensor named {name} in the model"),
            Self::NotTwoDimensional { tensor, dims } => write!(
                f,
                "tensor {tensor} has {dims} dimension(s); matvec planning needs 2"
            ),
            Self::UnsupportedDType { tensor, dtype } => write!(
                f,
                "tensor {tensor} is stored as {dtype}, which the planner cannot decode yet"
            ),
        }
    }
}

impl std::error::Error for AdapterError {}

/// A GGUF model file opened for planned, ranged access.
///
/// The header and tensor table are parsed once at open; the weight payload is
/// only ever read through the [`WeightSource`] this exposes.
pub struct GgufModelSource {
    gguf: Gguf,
    source: std::sync::Arc<dyn super::WeightSource>,
}

impl GgufModelSource {
    /// Parse the header and open the same file as a range source.
    pub fn open(path: &Path) -> std::io::Result<Self> {
        Ok(Self {
            gguf: Gguf::open(path)?,
            source: std::sync::Arc::new(FileWeightSource::open(path)?),
        })
    }

    /// The same, with the weight payload read through the page cache.
    pub fn open_cached(path: &Path) -> std::io::Result<Self> {
        Ok(Self {
            gguf: Gguf::open(path)?,
            source: std::sync::Arc::new(FileWeightSource::open_cached(path)?),
        })
    }

    /// The same, with the weight payload memory-mapped: the compute endpoint
    /// reads pinned weights straight from the page cache, with no copy into
    /// pooled buffers.
    pub fn open_mmap(path: &Path) -> std::io::Result<Self> {
        Ok(Self {
            gguf: Gguf::open(path)?,
            source: std::sync::Arc::new(super::mmap::MmapWeightSource::open(path)?),
        })
    }

    /// The backing source every planned read goes through.
    pub fn source(&self) -> &dyn super::WeightSource {
        &*self.source
    }

    /// The weight source shared by `Arc`, for the persistent worker pool.
    pub fn arc(&self) -> std::sync::Arc<dyn super::WeightSource> {
        std::sync::Arc::clone(&self.source)
    }

    /// Ask the kernel to start fetching a range into its cache in the
    /// background.
    pub fn advise_willneed(&self, offset: u64, len: u64) {
        self.source.advise_willneed(offset, len);
    }

    /// Tell the kernel a range is no longer hot.
    pub fn advise_dontneed(&self, offset: u64, len: u64) {
        self.source.advise_dontneed(offset, len);
    }

    /// Pin a range's pages in RAM (mlock through the mmap source).
    pub fn lock(&self, offset: u64, len: u64) -> Result<(), std::io::Error> {
        self.source.lock(offset, len)
    }

    /// Release the pin on a range.
    pub fn unlock(&self, offset: u64, len: u64) {
        self.source.unlock(offset, len);
    }

    /// Bytes before the first tensor: header, metadata key/values, and the
    /// tensor table. This is what parsing holds in memory for the model's
    /// lifetime.
    pub fn metadata_bytes(&self) -> u64 {
        self.gguf.data_offset
    }

    /// One entry from the parsed tensor table.
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.gguf.tensor(name)
    }

    pub fn tensor_count(&self) -> usize {
        self.gguf.tensors.len()
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.gguf.tensors.iter().map(|t| t.name.as_str())
    }

    /// Describe one stored tensor to the planner.
    ///
    /// GGUF stores `ne[0]` fastest, so a stored `rows × cols` matrix appears
    /// as `dims = [cols, rows]` — carried across in that order. Tensors with
    /// more than two stored dimensions (some converters ship 4-D Q/K/V) are
    /// flattened: `ne[0]` is the contiguous input dimension, and the
    /// remaining axes multiply out to the output rows in file order.
    pub fn tensor_meta(&self, name: &str) -> Result<TensorMeta, AdapterError> {
        let t: &TensorInfo = self
            .gguf
            .tensor(name)
            .ok_or_else(|| AdapterError::UnknownTensor(name.to_string()))?;
        if t.dims.is_empty() {
            return Err(AdapterError::NotTwoDimensional {
                tensor: t.name.clone(),
                dims: 0,
            });
        }
        if t.dims.len() == 1 {
            return Err(AdapterError::NotTwoDimensional {
                tensor: t.name.clone(),
                dims: 1,
            });
        }
        let dtype = match t.dtype {
            TensorType::F32 => DType::F32,
            TensorType::F16 => DType::F16,
            TensorType::BF16 => DType::Bf16,
            TensorType::Q8_0 => DType::Q8_0,
            TensorType::Q4K => DType::Q4K,
            TensorType::Q5K => DType::Q5K,
            TensorType::Q6K => DType::Q6K,
            other => {
                return Err(AdapterError::UnsupportedDType {
                    tensor: t.name.clone(),
                    dtype: other.name(),
                })
            }
        };
        Ok(TensorMeta {
            name: t.name.clone(),
            offset: t.offset,
            rows: t.dims[1..].iter().product(),
            cols: t.dims[0],
            dtype,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer_pool::BufferPool;
    use crate::executor::{run_matvec, ExecutionEndpoint, MatVecEndpoint};
    use crate::planner::Planner;
    use std::fs::File;
    use std::io::{Seek, Write};

    const ALIGNMENT: u64 = 32;

    /// Write a minimal valid GGUF v3 file: one 2-D f32 tensor whose data is
    /// `(i % 97) - 48` per element, row-major.
    fn write_gguf(path: &Path, name: &str, rows: u64, cols: u64) -> Vec<f32> {
        let mut f = File::create(path).unwrap();
        let put = |f: &mut File, bytes: &[u8]| f.write_all(bytes).unwrap();

        put(&mut f, b"GGUF");
        put(&mut f, &3u32.to_le_bytes());
        put(&mut f, &1u64.to_le_bytes());
        put(&mut f, &0u64.to_le_bytes());

        put(&mut f, &(name.len() as u64).to_le_bytes());
        put(&mut f, name.as_bytes());
        put(&mut f, &2u32.to_le_bytes());
        put(&mut f, &cols.to_le_bytes());
        put(&mut f, &rows.to_le_bytes());
        put(&mut f, &0u32.to_le_bytes());
        put(&mut f, &0u64.to_le_bytes());

        let cursor = f.stream_position().unwrap();
        let data_offset = cursor.div_ceil(ALIGNMENT) * ALIGNMENT;
        let pad = (data_offset - cursor) as usize;
        put(&mut f, &vec![0u8; pad]);

        let values: Vec<f32> = (0..rows * cols).map(|i| (i % 97) as f32 - 48.0).collect();
        for v in &values {
            put(&mut f, &v.to_le_bytes());
        }
        f.sync_all().unwrap();
        values
    }

    fn temp_path(tag: &str) -> std::path::PathBuf {
        let dir = std::env::var_os("STRATUM_TEST_DIR")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::current_exe()
                    .ok()
                    .and_then(|p| p.parent().map(std::path::PathBuf::from))
            })
            .unwrap_or_else(std::env::temp_dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut p = dir;
        p.push(format!("stratum-gguf-{}-{}.gguf", std::process::id(), tag));
        p
    }

    #[test]
    fn tensor_metadata_maps_from_the_real_table() {
        let p = temp_path("meta");
        let _values = write_gguf(&p, "blk.0.attn_q", 8, 16);
        let model = GgufModelSource::open(&p).unwrap();
        assert_eq!(model.tensor_count(), 1);

        let meta = model.tensor_meta("blk.0.attn_q").unwrap();
        assert_eq!(meta.rows, 8);
        assert_eq!(meta.cols, 16);
        assert_eq!(meta.dtype, DType::F32);
        assert!(meta.offset >= ALIGNMENT, "offset is past the aligned data start");

        let end = meta.offset + 8 * 16 * 4;
        assert!(end <= model.source().len().unwrap());
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn unknown_and_vector_tensors_are_reported() {
        let p = temp_path("errors");
        write_gguf(&p, "blk.0.w", 4, 4);
        let model = GgufModelSource::open(&p).unwrap();

        assert_eq!(
            model.tensor_meta("nope").unwrap_err(),
            AdapterError::UnknownTensor("nope".into())
        );
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn a_real_gguf_tensor_runs_through_the_full_slice() {
        let (rows, cols) = (16u64, 64u64);
        let p = temp_path("slice");
        let values = write_gguf(&p, "blk.0.ffn_down", rows, cols);
        let model = GgufModelSource::open(&p).unwrap();
        let meta = model.tensor_meta("blk.0.ffn_down").unwrap();

        let pool = BufferPool::new(2, 512).unwrap();
        let mut planner = Planner::new(512);
        let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) / 3.0).collect();
        let y = run_matvec(
            model.source(),
            &mut planner,
            &pool,
            &MatVecEndpoint,
            &meta,
            &x,
        )
        .unwrap();

        let mut expected = vec![0f32; rows as usize];
        for r in 0..rows as usize {
            let mut sum = 0f64;
            for c in 0..cols as usize {
                sum += values[r * cols as usize + c] as f64 * x[c] as f64;
            }
            expected[r] = sum as f32;
        }
        for (a, b) in y.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-3, "{a} vs {b}");
        }
        let c = pool.counters();
        assert_eq!(c.live_leases, 0);
        assert!(c.high_water <= 2);
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn declared_tensor_past_the_file_fails_in_planning() {
        let p = temp_path("short");
        write_gguf(&p, "w", 4, 4);
        let model = GgufModelSource::open(&p).unwrap();
        let mut meta = model.tensor_meta("w").unwrap();
        meta.rows = 1 << 20;

        let pool = BufferPool::new(1, 4096).unwrap();
        let mut planner = Planner::new(4096);
        let err = run_matvec(
            model.source(),
            &mut planner,
            &pool,
            &MatVecEndpoint,
            &meta,
            &vec![0f32; meta.cols as usize],
        )
        .unwrap_err();
        assert!(matches!(
            err,
            crate::executor::SliceError::Plan(
                crate::planner::PlanError::RangePastSource { .. }
            )
        ));
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn an_execution_endpoint_rejects_a_wrong_shape_tile() {
        let op = crate::planner::PlannedOp {
            id: 0,
            kind: crate::planner::OpKind::MatVec,
            tensor: "w".into(),
            dtype: DType::F32,
            input_elements: 2,
            output_elements: 2,
            tiles: vec![],
            workspace_bytes: 0,
            output_bytes: 8,
        };
        let tile = crate::planner::Tile {
            range: crate::storage::ByteRange::new(0, 8).unwrap(),
            row_begin: 0,
            rows: 1,
            col_begin: 0,
            cols: 2,
        };
        let err = MatVecEndpoint
            .execute(&op, &tile, &[0u8; 8], &[0f32; 2], &mut [0f32; 3])
            .unwrap_err();
        assert_eq!(
            err,
            crate::executor::ComputeError::OutputLengthMismatch {
                expected: 2,
                got: 3
            }
        );
    }
}
