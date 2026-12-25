//! Minimal, dependency-free GGUF metadata reader.
//!
//! Parses the header, key/value metadata, and the tensor table (name, shape,
//! dtype) of a `.gguf` checkpoint and stops there — tensor *data* is left
//! unmapped so a caller can inspect a model before loading any weights. Std
//! only, no unsafe, no allocations beyond the metadata itself.
//!
//! Format reference: ggml-org's `gguf.h` / llama.cpp `gguf-parser`. Layout is
//! little-endian throughout.

use std::collections::BTreeMap;
use std::fmt;
use std::io::{self, Read};

/// GGUF magic: the ASCII bytes `G G U F` read as a little-endian u32.
const MAGIC: u32 = 0x4655_4747;

// KV value types (gguf.h `gguf_type`).
const T_U8: u32 = 0;
const T_I8: u32 = 1;
const T_U16: u32 = 2;
const T_I16: u32 = 3;
const T_U32: u32 = 4;
const T_I32: u32 = 5;
const T_F32: u32 = 6;
const T_BOOL: u32 = 7;
const T_STRING: u32 = 8;
const T_ARRAY: u32 = 9;
const T_U64: u32 = 10;
const T_I64: u32 = 11;
const T_F64: u32 = 12;

/// Guard against a corrupt/hostile file asking for an absurd element count.
const MAX_ARRAY_LEN: u64 = 8_000_000;

#[derive(Clone, Debug)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(Vec<Value>),
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::U8(v) => write!(f, "{v}"),
            Value::I8(v) => write!(f, "{v}"),
            Value::U16(v) => write!(f, "{v}"),
            Value::I16(v) => write!(f, "{v}"),
            Value::U32(v) => write!(f, "{v}"),
            Value::I32(v) => write!(f, "{v}"),
            Value::F32(v) => write!(f, "{v}"),
            Value::Bool(v) => write!(f, "{v}"),
            Value::Str(v) => write!(f, "{v:?}"),
            Value::U64(v) => write!(f, "{v}"),
            Value::I64(v) => write!(f, "{v}"),
            Value::F64(v) => write!(f, "{v}"),
            Value::Array(v) => {
                write!(f, "[")?;
                for (i, item) in v.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{item}")?;
                }
                write!(f, "]")
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    /// ggml dtype enum; see [`dtype_name`].
    pub dtype: u32,
    /// Byte offset of this tensor's data relative to the start of the data
    /// section (after alignment padding).
    pub offset: u64,
}

pub struct Gguf {
    pub version: u32,
    pub kv: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    /// Byte offset in the file where tensor data begins (header + KV + tensor
    /// table, rounded up to `general.alignment`).
    pub data_start: u64,
}

impl Gguf {
    pub fn arch(&self) -> Option<&str> {
        match self.kv.get("general.architecture") {
            Some(Value::Str(s)) => Some(s),
            _ => None,
        }
    }

    pub fn model_name(&self) -> Option<&str> {
        match self.kv.get("general.name") {
            Some(Value::Str(s)) => Some(s),
            _ => None,
        }
    }

    /// Look up a u64 KV entry regardless of whether it was stored as u32/u64.
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        match self.kv.get(key) {
            Some(Value::U32(v)) => Some(*v as u64),
            Some(Value::U64(v)) => Some(*v),
            _ => None,
        }
    }

    /// Vocabulary size. Key name varies by exporter (`llama.vocab_size` for
    /// llama.cpp-converted checkpoints, `general...`/`tokenizer...` elsewhere).
    pub fn vocab_size(&self) -> Option<u64> {
        [
            "llama.vocab_size",
            "tokenizer.ggml.vocab_size",
            "general.vocab_size",
        ]
        .iter()
        .find_map(|k| self.get_u64(k))
    }
}

/// Human-readable name for a ggml dtype enum value.
pub fn dtype_name(t: u32) -> &'static str {
    match t {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        4 => "Q5_0",
        5 => "Q5_1",
        6 => "Q8_0",
        7 => "Q8_1",
        8 => "Q2_K",
        9 => "Q3_K",
        10 => "Q4_K",
        11 => "Q5_K",
        12 => "Q6_K",
        13 => "Q8_K",
        _ => "unknown",
    }
}

struct Reader<R: Read> {
    r: R,
    pos: u64,
}

impl<R: Read> Reader<R> {
    fn new(r: R) -> Self {
        Self { r, pos: 0 }
    }

    fn pos(&self) -> u64 {
        self.pos
    }

    fn take(&mut self, n: usize) -> io::Result<Vec<u8>> {
        let mut v = vec![0u8; n];
        self.r.read_exact(&mut v)?;
        self.pos += n as u64;
        Ok(v)
    }

    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> io::Result<u32> {
        let mut b = [0u8; 4];
        b.copy_from_slice(&self.take(4)?);
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> io::Result<u64> {
        let mut b = [0u8; 8];
        b.copy_from_slice(&self.take(8)?);
        Ok(u64::from_le_bytes(b))
    }

    fn f32(&mut self) -> io::Result<f32> {
        let mut b = [0u8; 4];
        b.copy_from_slice(&self.take(4)?);
        Ok(f32::from_le_bytes(b))
    }

    fn string(&mut self) -> io::Result<String> {
        let n = self.u64()?;
        if n > MAX_ARRAY_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "string too long",
            ));
        }
        let b = self.take(n as usize)?;
        String::from_utf8(b)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-utf8 string"))
    }

    fn value(&mut self, t: u32) -> io::Result<Value> {
        Ok(match t {
            T_U8 => Value::U8(self.u8()?),
            T_I8 => Value::I8(self.u8()? as i8),
            T_U16 => {
                let mut b = [0u8; 2];
                b.copy_from_slice(&self.take(2)?);
                Value::U16(u16::from_le_bytes(b))
            }
            T_I16 => {
                let mut b = [0u8; 2];
                b.copy_from_slice(&self.take(2)?);
                Value::I16(i16::from_le_bytes(b) as i16)
            }
            T_U32 => Value::U32(self.u32()?),
            T_I32 => Value::I32(self.u32()? as i32),
            T_F32 => Value::F32(self.f32()?),
            T_BOOL => Value::Bool(self.u8()? != 0),
            T_STRING => Value::Str(self.string()?),
            T_U64 => Value::U64(self.u64()?),
            T_I64 => Value::I64(self.u64()? as i64),
            T_F64 => {
                let mut b = [0u8; 8];
                b.copy_from_slice(&self.take(8)?);
                Value::F64(f64::from_le_bytes(b))
            }
            T_ARRAY => {
                let et = self.u32()?;
                let n = self.u64()?;
                if n > MAX_ARRAY_LEN {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "array too long"));
                }
                let mut v = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    v.push(self.value(et)?);
                }
                Value::Array(v)
            }
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unknown value type {other}"),
                ))
            }
        })
    }
}

/// Parse GGUF metadata from any reader positioned at the start of a `.gguf`
/// file. Stops after the tensor table; tensor data is never read.
pub fn parse<R: Read>(r: R) -> Result<Gguf, String> {
    let mut r = Reader::new(r);
    let magic = r.u32().map_err(|e| format!("short read (magic): {e}"))?;
    if magic != MAGIC {
        return Err(format!("bad magic {magic:#010x}, not a GGUF file"));
    }
    let version = r.u32().map_err(|e| format!("short read (version): {e}"))?;
    let tensor_count = r
        .u64()
        .map_err(|e| format!("short read (tensor_count): {e}"))?;
    let kv_count = r.u64().map_err(|e| format!("short read (kv_count): {e}"))?;

    let mut kv = BTreeMap::new();
    for i in 0..kv_count {
        let k = r.string().map_err(|e| format!("kv {i} key: {e}"))?;
        let t = r.u32().map_err(|e| format!("kv {i} type: {e}"))?;
        let v = r.value(t).map_err(|e| format!("kv {i} ({k}) value: {e}"))?;
        kv.insert(k, v);
    }

    let mut tensors = Vec::with_capacity(tensor_count.min(1 << 20) as usize);
    for i in 0..tensor_count {
        let name = r.string().map_err(|e| format!("tensor {i} name: {e}"))?;
        let n_dims = r.u32().map_err(|e| format!("tensor {i} n_dims: {e}"))?;
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(r.u64().map_err(|e| format!("tensor {i} dim: {e}"))?);
        }
        let dtype = r.u32().map_err(|e| format!("tensor {i} dtype: {e}"))?;
        let offset = r.u64().map_err(|e| format!("tensor {i} offset: {e}"))?;
        tensors.push(TensorInfo {
            name,
            dims,
            dtype,
            offset,
        });
    }

    let alignment = match kv.get("general.alignment") {
        Some(Value::U32(a)) if *a > 0 => *a as u64,
        Some(Value::U64(a)) if *a > 0 => *a,
        _ => 32,
    };
    let data_start = r.pos().div_ceil(alignment as u64) * alignment;

    Ok(Gguf {
        version,
        kv,
        tensors,
        data_start,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn push_u32(b: &mut Vec<u8>, v: u32) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn push_u64(b: &mut Vec<u8>, v: u64) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn push_str(b: &mut Vec<u8>, s: &str) {
        push_u64(b, s.len() as u64);
        b.extend_from_slice(s.as_bytes());
    }

    /// Build a tiny but structurally-valid GGUF: 2 KV entries, 2 tensors.
    fn synthetic() -> Vec<u8> {
        let mut b = Vec::new();
        push_u32(&mut b, MAGIC);
        push_u32(&mut b, 3); // version
        push_u64(&mut b, 2); // tensor_count
        push_u64(&mut b, 2); // kv_count
                             // kv: general.architecture = "qwen3" (string)
        push_str(&mut b, "general.architecture");
        push_u32(&mut b, T_STRING);
        push_str(&mut b, "qwen3");
        // kv: general.alignment = 32 (u32)
        push_str(&mut b, "general.alignment");
        push_u32(&mut b, T_U32);
        push_u32(&mut b, 32);
        // tensor 0: token_embd.weight [4096, 1024] Q4_K
        push_str(&mut b, "token_embd.weight");
        push_u32(&mut b, 2);
        push_u64(&mut b, 4096);
        push_u64(&mut b, 1024);
        push_u32(&mut b, 10); // Q4_K
        push_u64(&mut b, 0);
        // tensor 1: blk.0.attn_q.weight [1024, 1024] F32
        push_str(&mut b, "blk.0.attn_q.weight");
        push_u32(&mut b, 2);
        push_u64(&mut b, 1024);
        push_u64(&mut b, 1024);
        push_u32(&mut b, 0); // F32
        push_u64(&mut b, 100);
        b
    }

    #[test]
    fn parses_a_synthetic_gguf() {
        let g = parse(Cursor::new(synthetic())).expect("parse");
        assert_eq!(g.version, 3);
        assert_eq!(g.arch(), Some("qwen3"));
        assert_eq!(g.tensors.len(), 2);
        assert_eq!(g.tensors[0].name, "token_embd.weight");
        assert_eq!(g.tensors[0].dims, vec![4096, 1024]);
        assert_eq!(g.tensors[0].dtype, 10);
        assert_eq!(dtype_name(10), "Q4_K");
        assert_eq!(dtype_name(0), "F32");
        assert_eq!(dtype_name(6), "Q8_0");
        assert_eq!(g.tensors[1].name, "blk.0.attn_q.weight");
        // No tensor data appended, so data_start sits at/after the table,
        // aligned to 32.
        assert_eq!(g.data_start % 32, 0);
        assert!(g.data_start >= 50);
    }

    #[test]
    fn rejects_non_gguf() {
        // Too short / wrong magic.
        assert!(parse(Cursor::new(vec![0u8; 8])).is_err());
        // Right length, wrong magic.
        let mut b = synthetic();
        b[0..4].copy_from_slice(b"NOPE");
        assert!(parse(Cursor::new(b)).is_err());
    }
}
