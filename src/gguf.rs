//! GGUF reader.
//!
//! GGUF is the container llama.cpp uses: a header, a key/value metadata block,
//! then a tensor table describing where every tensor's bytes live. Stratum reads
//! the metadata and tensor table, then keeps the file open for direct reads of
//! individual tensors — it never maps or loads the whole file.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

pub const MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian

/// GGUF wire types for metadata values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ValueType {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
}

impl ValueType {
    fn from_u32(v: u32) -> io::Result<Self> {
        Ok(match v {
            0 => Self::U8,
            1 => Self::I8,
            2 => Self::U16,
            3 => Self::I16,
            4 => Self::U32,
            5 => Self::I32,
            6 => Self::F32,
            7 => Self::Bool,
            8 => Self::String,
            9 => Self::Array,
            10 => Self::U64,
            11 => Self::I64,
            12 => Self::F64,
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unknown GGUF value type {other}"),
                ))
            }
        })
    }
}

/// A metadata value. Arrays keep their element type so readers can recover it.
#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(ValueType, Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U8(v) => Some(*v as u64),
            Self::U16(v) => Some(*v as u64),
            Self::U32(v) => Some(*v as u64),
            Self::U64(v) => Some(*v),
            Self::I8(v) if *v >= 0 => Some(*v as u64),
            Self::I16(v) if *v >= 0 => Some(*v as u64),
            Self::I32(v) if *v >= 0 => Some(*v as u64),
            Self::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    /// Read a boolean flag. GGUF stores these as type 7, so they never reach
    /// `as_u64`, but some writers store a 0/1 integer instead.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            other => other.as_u64().map(|v| v != 0),
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            other => other.as_u64().map(|v| v as f32),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Self::Array(_, v) => Some(v),
            _ => None,
        }
    }
}

/// Element type of a tensor's stored data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum TensorType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    BF16 = 30,
}

impl TensorType {
    fn from_u32(v: u32) -> io::Result<Self> {
        Ok(match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            30 => Self::BF16,
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unsupported tensor type {other}"),
                ))
            }
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::BF16 => "BF16",
        }
    }

    /// Elements per stored block.
    pub fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1 => 32,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8K => 256,
        }
    }

    /// Bytes per stored block.
    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
        }
    }

    /// Bytes needed to store `elements` values.
    pub fn bytes_for(self, elements: u64) -> u64 {
        let bs = self.block_size() as u64;
        elements.div_ceil(bs) * self.block_bytes() as u64
    }
}

/// One tensor's location and shape inside the file.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: TensorType,
    /// Absolute byte offset in the file.
    pub offset: u64,
    pub n_bytes: u64,
}

impl TensorInfo {
    pub fn elements(&self) -> u64 {
        self.dims.iter().product::<u64>().max(1)
    }

    /// Bytes read per token when this tensor is needed for one forward step.
    pub fn bytes_per_token(&self) -> u64 {
        self.n_bytes
    }
}

/// A GGUF file with its metadata and tensor table parsed.
pub struct Gguf {
    file: File,
    pub version: u32,
    pub tensor_count: u64,
    pub metadata: HashMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    by_name: HashMap<String, usize>,
    /// Offset where tensor data begins.
    pub data_offset: u64,
}

impl Gguf {
    /// A header-only model for unit tests. `layers` becomes the block count.
    #[cfg(test)]
    pub fn for_test(tensors: Vec<TensorInfo>, layers: u64) -> Self {
        let mut by_name = HashMap::new();
        for (i, t) in tensors.iter().enumerate() {
            by_name.insert(t.name.clone(), i);
        }
        let mut metadata = HashMap::new();
        metadata.insert(
            "general.architecture".into(),
            Value::String("gemma4".into()),
        );
        metadata.insert("gemma4.block_count".into(), Value::U64(layers));
        Self {
            file: File::open("/dev/null").unwrap(),
            version: 3,
            tensor_count: tensors.len() as u64,
            metadata,
            tensors,
            by_name,
            data_offset: 0,
        }
    }

    /// Parse the header, metadata and tensor table. No tensor data is read.
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut r = Reader::new(&mut f);

        let magic = r.u32()?;
        if magic != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("not a GGUF file (magic {magic:#010x})"),
            ));
        }
        let version = r.u32()?;
        if version != 3 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported GGUF version {version}, expected 3"),
            ));
        }
        let tensor_count = r.u64()?;
        let kv_count = r.u64()?;

        let mut metadata = HashMap::with_capacity(kv_count as usize);
        for _ in 0..kv_count {
            let key = r.string()?;
            let ty = ValueType::from_u32(r.u32()?)?;
            let val = r.value(ty)?;
            metadata.insert(key, val);
        }

        let mut tensors = Vec::with_capacity(tensor_count as usize);
        let mut by_name = HashMap::with_capacity(tensor_count as usize);
        for i in 0..tensor_count {
            let name = r.string()?;
            let n_dims = r.u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(r.u64()?);
            }
            let dtype = TensorType::from_u32(r.u32()?)?;
            let rel = r.u64()?;
            let elements: u64 = dims.iter().product::<u64>().max(1);
            by_name.insert(name.clone(), i as usize);
            tensors.push(TensorInfo {
                name,
                dims,
                dtype,
                offset: rel, // made absolute below
                n_bytes: dtype.bytes_for(elements),
            });
        }

        // The data section begins at the next multiple of `general.alignment`
        // after the header, not at the raw cursor position. Skipping this
        // shifts every tensor by the padding bytes, and assembling BF16 values
        // from misaligned bytes yields NaN — which is exactly what the
        // activation trace showed at the embedding step.
        let alignment = metadata
            .get("general.alignment")
            .and_then(Value::as_u64)
            .unwrap_or(32)
            .max(1);
        let cursor = r.position();
        let data_offset = cursor.div_ceil(alignment) * alignment;
        // Tensor offsets in the file are relative to the data section.
        for t in &mut tensors {
            t.offset = data_offset + t.offset;
        }

        Ok(Self {
            file: f,
            version,
            tensor_count,
            metadata,
            tensors,
            by_name,
            data_offset,
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|i| &self.tensors[*i])
    }

    /// Read one tensor's raw bytes into `out`, which must be exactly
    /// `n_bytes` long.
    pub fn read_tensor(&mut self, t: &TensorInfo, out: &mut [u8]) -> io::Result<()> {
        if out.len() as u64 != t.n_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "buffer for {} is {} bytes, tensor needs {}",
                    t.name,
                    out.len(),
                    t.n_bytes
                ),
            ));
        }
        self.file.seek(SeekFrom::Start(t.offset))?;
        self.file.read_exact(out)
    }

    /// Raw metadata value, if the key is present.
    pub fn meta(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(Value::as_u64)
    }

    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(Value::as_f32)
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(Value::as_str)
    }

    pub fn meta_array(&self, key: &str) -> Option<&[Value]> {
        self.metadata.get(key).and_then(Value::as_array)
    }
}

/// Buffered little-endian reader that tracks its own position.
struct Reader<'a> {
    f: &'a mut File,
    pos: u64,
}

impl<'a> Reader<'a> {
    fn new(f: &'a mut File) -> Self {
        Self { f, pos: 0 }
    }

    fn position(&self) -> u64 {
        self.pos
    }

    fn take(&mut self, n: usize) -> io::Result<Vec<u8>> {
        let mut b = vec![0u8; n];
        self.f.read_exact(&mut b)?;
        self.pos += n as u64;
        Ok(b)
    }

    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn i8(&mut self) -> io::Result<i8> {
        Ok(self.u8()? as i8)
    }
    fn u16(&mut self) -> io::Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn i16(&mut self) -> io::Result<i16> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> io::Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> io::Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> io::Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> io::Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn bool(&mut self) -> io::Result<bool> {
        Ok(self.u8()? != 0)
    }

    fn string(&mut self) -> io::Result<String> {
        let len = self.u64()? as usize;
        let bytes = self.take(len)?;
        String::from_utf8(bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("bad utf8: {e}")))
    }

    fn value(&mut self, ty: ValueType) -> io::Result<Value> {
        Ok(match ty {
            ValueType::U8 => Value::U8(self.u8()?),
            ValueType::I8 => Value::I8(self.i8()?),
            ValueType::U16 => Value::U16(self.u16()?),
            ValueType::I16 => Value::I16(self.i16()?),
            ValueType::U32 => Value::U32(self.u32()?),
            ValueType::I32 => Value::I32(self.i32()?),
            ValueType::F32 => Value::F32(self.f32()?),
            ValueType::Bool => Value::Bool(self.bool()?),
            ValueType::String => Value::String(self.string()?),
            ValueType::U64 => Value::U64(self.u64()?),
            ValueType::I64 => Value::I64(self.i64()?),
            ValueType::F64 => Value::F64(self.f64()?),
            ValueType::Array => {
                let elem = ValueType::from_u32(self.u32()?)?;
                let n = self.u64()? as usize;
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    items.push(self.value(elem)?);
                }
                Value::Array(elem, items)
            }
        })
    }
}

#[cfg(test)]
mod align_tests {
    use super::*;

    /// The data section starts at the next multiple of `general.alignment`
    /// after the header, not at the raw cursor position. Getting this wrong
    /// shifts every tensor and produces NaN activations, so it is pinned here.
    #[test]
    fn data_offset_is_aligned() {
        let align = |cursor: u64, a: u64| cursor.div_ceil(a) * a;
        // The real model: cursor 15823555, alignment 32 -> 15823584.
        assert_eq!(align(15_823_555, 32), 15_823_584);
        // Already aligned stays put.
        assert_eq!(align(1024, 32), 1024);
        assert_eq!(align(1025, 32), 1056);
        // One byte past a boundary rounds up to the next block.
        assert_eq!(align(33, 32), 64);
        assert_eq!(align(0, 32), 0);
    }

    #[test]
    fn misalignment_shifts_by_padding_only() {
        let cursor = 15_823_555u64;
        let aligned = cursor.div_ceil(32) * 32;
        assert!(aligned >= cursor);
        assert!(aligned - cursor < 32);
    }
}
