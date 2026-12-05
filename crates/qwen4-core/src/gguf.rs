use anyhow::{Context, Result, bail};
use memmap2::Mmap;
use serde::Serialize;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[repr(u32)]
pub enum GgmlType {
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
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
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
            16 => Self::IQ2XXS,
            17 => Self::IQ2XS,
            18 => Self::IQ3XXS,
            19 => Self::IQ1S,
            20 => Self::IQ4NL,
            21 => Self::IQ3S,
            22 => Self::IQ2S,
            23 => Self::IQ4XS,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::IQ1M,
            30 => Self::BF16,
            34 => Self::TQ1_0,
            35 => Self::TQ2_0,
            39 => Self::MXFP4,
            other => bail!("unsupported GGML tensor type id: {other}"),
        })
    }

    /// Returns `(block_elements, block_bytes)` matching ggml.c `type_traits`.
    pub fn block_layout(self) -> (u64, u64) {
        match self {
            Self::F32 | Self::I32 => (1, 4),
            Self::F16 | Self::BF16 | Self::I16 => (1, 2),
            Self::I8 => (1, 1),
            Self::I64 | Self::F64 => (1, 8),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Q8K => (256, 292),
            Self::IQ2XXS => (256, 66),
            Self::IQ2XS => (256, 74),
            Self::IQ3XXS => (256, 98),
            Self::IQ1S => (256, 50),
            Self::IQ4NL => (32, 18),
            Self::IQ3S => (256, 110),
            Self::IQ2S => (256, 82),
            Self::IQ4XS => (256, 136),
            Self::IQ1M => (256, 56),
            Self::TQ1_0 => (256, 54),
            Self::TQ2_0 => (256, 66),
            Self::MXFP4 => (32, 17),
        }
    }

    pub fn byte_size(self, dims: &[u64]) -> Result<u64> {
        if dims.is_empty() {
            return Ok(0);
        }
        let (blk_elems, blk_bytes) = self.block_layout();
        let row_elems = dims[0];
        if row_elems % blk_elems != 0 {
            bail!(
                "tensor inner dim {row_elems} is not divisible by block size {blk_elems} for {:?}",
                self
            );
        }
        let row_bytes = (row_elems / blk_elems) * blk_bytes;
        let rows: u64 = dims[1..].iter().copied().product::<u64>().max(1);
        row_bytes
            .checked_mul(rows)
            .context("tensor byte size overflow")
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetadataValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetadataValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::I64(v) if v >= 0 => u32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U64(v) => Some(v),
            Self::I64(v) if v >= 0 => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::I64(v) => Some(v),
            Self::U64(v) => i64::try_from(v).ok(),
            Self::I32(v) => Some(v as i64),
            Self::U32(v) => Some(v as i64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetadataValue]> {
        match self {
            Self::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub shard_idx: usize,
    pub data_offset: u64,
    pub byte_size: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Qwen4HParams {
    pub architecture: String,
    pub vocab_size: usize,
    pub context_length: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub rope_sections: [usize; 4],
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub ssm_d_conv: usize,
    pub ssm_d_inner: usize,
    pub ssm_d_state: usize,
    pub ssm_n_group: usize,
    pub ssm_dt_rank: usize,
    pub indexer_n_head: usize,
    pub indexer_head_size: usize,
    pub indexer_top_k: usize,
    pub indexer_compress_ratio: usize,
    pub full_attention_interval: usize,
    pub is_recurrent_layer: Vec<bool>,
    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_n_heads: usize,
    pub ple_head_dim: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token_id: i32,
    pub ple_image_token_id: i32,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u32>,
    pub ple_head_vocab_sizes: Vec<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelSummary {
    pub architecture: String,
    pub model_name: String,
    pub quant: String,
    pub gguf_version: u32,
    pub shard_count: usize,
    pub tensor_count: usize,
    pub total_gguf_bytes: u64,
    pub vocab_size: usize,
    pub context_length: usize,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub has_chat_template: bool,
    pub native_cuda_supported: bool,
    pub estimated_kv_bytes_at_32k: u64,
    pub estimated_vram_at_32k_bytes: u64,
    pub tensor_type_counts: HashMap<String, usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryFootprintReport {
    pub total_gguf_bytes: u64,
    pub main_lm_bytes: u64,
    pub routed_experts_bytes: u64,
    pub shared_experts_bytes: u64,
    pub ple_ngram_bytes: u64,
    pub hyper_connection_bytes: u64,
    pub mtp_bytes: u64,
    pub gpu_resident_weights_bytes: u64,
    pub host_mmap_weights_bytes: u64,
    pub recurrent_state_bytes: u64,
    pub qsa_kv_and_indexer_bytes_at_32k: u64,
    pub scratch_estimate_bytes: u64,
    pub estimated_vram_at_32k_bytes: u64,
    pub fits_32gb_vram: bool,
    pub tensor_type_counts: HashMap<String, usize>,
}

pub struct GgufModel {
    pub shard_paths: Vec<PathBuf>,
    pub mmaps: Vec<Mmap>,
    pub version: u32,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub tensor_order: Vec<String>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            bail!("unexpected EOF in GGUF at offset {} (need {n} bytes)", self.pos);
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }
    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_bytes(1)?[0] as i8)
    }
    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into()?))
    }
    fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into()?))
    }
    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into()?))
    }
    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into()?))
    }
    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into()?))
    }
    fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into()?))
    }
    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into()?))
    }
    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into()?))
    }
    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn read_value(&mut self, vtype: u32) -> Result<MetadataValue> {
        Ok(match vtype {
            0 => MetadataValue::U8(self.read_u8()?),
            1 => MetadataValue::I8(self.read_i8()?),
            2 => MetadataValue::U16(self.read_u16()?),
            3 => MetadataValue::I16(self.read_i16()?),
            4 => MetadataValue::U32(self.read_u32()?),
            5 => MetadataValue::I32(self.read_i32()?),
            6 => MetadataValue::F32(self.read_f32()?),
            7 => MetadataValue::Bool(self.read_u8()? != 0),
            8 => MetadataValue::String(self.read_string()?),
            9 => {
                let elem_type = self.read_u32()?;
                let len = self.read_u64()? as usize;
                let mut arr = Vec::with_capacity(len.min(1 << 20));
                for _ in 0..len {
                    arr.push(self.read_value(elem_type)?);
                }
                MetadataValue::Array(arr)
            }
            10 => MetadataValue::U64(self.read_u64()?),
            11 => MetadataValue::I64(self.read_i64()?),
            12 => MetadataValue::F64(self.read_f64()?),
            other => bail!("unknown GGUF metadata value type {other}"),
        })
    }
}

fn align_up(offset: u64, align: u64) -> u64 {
    let rem = offset % align;
    if rem == 0 {
        offset
    } else {
        offset + (align - rem)
    }
}

/// Discovers multi-shard GGUF files given the first shard path (e.g. `*-00001-of-00003.gguf`).
pub fn discover_shards(path: &Path) -> Result<Vec<PathBuf>> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .context("invalid GGUF file path")?;
    if let Some(pos) = name.rfind("-00001-of-") {
        let prefix = &name[..pos];
        let rest = &name[pos + "-00001-of-".len()..];
        if let Some(total_str) = rest.strip_suffix(".gguf") {
            if let Ok(total) = total_str.parse::<usize>() {
                let parent = path.parent().unwrap_or_else(|| Path::new("."));
                let mut shards = Vec::with_capacity(total);
                for i in 1..=total {
                    let shard_name = format!("{prefix}-{i:05}-of-{total:05}.gguf");
                    let p = parent.join(shard_name);
                    if !p.is_file() {
                        bail!("missing GGUF shard: {}", p.display());
                    }
                    shards.push(p);
                }
                return Ok(shards);
            }
        }
    }
    Ok(vec![path.to_path_buf()])
}

impl GgufModel {
    pub fn open(path: &Path) -> Result<Self> {
        let shard_paths = discover_shards(path)?;
        Self::open_shards(shard_paths)
    }

    /// Opens a single GGUF shard (e.g. shard 1 for metadata/tokenizer inspection without
    /// requiring all weight shards to be present).
    pub fn open_single_shard(path: &Path) -> Result<Self> {
        Self::open_shards(vec![path.to_path_buf()])
    }

    fn open_shards(shard_paths: Vec<PathBuf>) -> Result<Self> {
        let mut mmaps = Vec::with_capacity(shard_paths.len());
        let mut metadata: HashMap<String, MetadataValue> = HashMap::new();
        let mut tensors: HashMap<String, TensorInfo> = HashMap::new();
        let mut tensor_order = Vec::new();
        let mut version = 0u32;

        for (shard_idx, shard_path) in shard_paths.iter().enumerate() {
            let file = File::open(shard_path)
                .with_context(|| format!("failed to open GGUF shard {}", shard_path.display()))?;
            let mmap = unsafe {
                Mmap::map(&file)
                    .with_context(|| format!("failed to mmap {}", shard_path.display()))?
            };

            let mut cur = Cursor::new(&mmap);
            let magic = cur.read_bytes(4)?;
            if magic != GGUF_MAGIC {
                bail!("{} is not a GGUF file", shard_path.display());
            }
            let shard_ver = cur.read_u32()?;
            if shard_ver < 2 || shard_ver > 3 {
                bail!("unsupported GGUF version {shard_ver}");
            }
            if shard_idx == 0 {
                version = shard_ver;
            }
            let tensor_count = cur.read_u64()? as usize;
            let kv_count = cur.read_u64()? as usize;

            let mut shard_align = DEFAULT_ALIGNMENT;
            for _ in 0..kv_count {
                let key = cur.read_string()?;
                let vtype = cur.read_u32()?;
                let val = cur.read_value(vtype)?;
                if key == "general.alignment" {
                    if let Some(a) = val.as_u64() {
                        shard_align = a.max(1);
                    }
                }
                // Shard 0 carries canonical model metadata; keep shard 0 keys authoritative.
                if shard_idx == 0 || !metadata.contains_key(&key) {
                    metadata.insert(key, val);
                }
            }

            let mut pending = Vec::with_capacity(tensor_count);
            for _ in 0..tensor_count {
                let name = cur.read_string()?;
                let n_dims = cur.read_u32()? as usize;
                let mut dims = Vec::with_capacity(n_dims);
                for _ in 0..n_dims {
                    dims.push(cur.read_u64()?);
                }
                let ggml_type = GgmlType::from_u32(cur.read_u32()?)?;
                let rel_offset = cur.read_u64()?;
                let byte_size = ggml_type.byte_size(&dims)?;
                pending.push((name, dims, ggml_type, rel_offset, byte_size));
            }

            let data_start = align_up(cur.pos as u64, shard_align);
            for (name, dims, ggml_type, rel_offset, byte_size) in pending {
                let abs_offset = data_start + rel_offset;
                if abs_offset + byte_size > mmap.len() as u64 {
                    bail!(
                        "tensor {name} exceeds shard {} bounds ({} + {} > {})",
                        shard_path.display(),
                        abs_offset,
                        byte_size,
                        mmap.len()
                    );
                }
                tensor_order.push(name.clone());
                tensors.insert(
                    name.clone(),
                    TensorInfo {
                        name,
                        dims,
                        ggml_type,
                        shard_idx,
                        data_offset: abs_offset,
                        byte_size,
                    },
                );
            }

            mmaps.push(mmap);
        }

        Ok(Self {
            shard_paths,
            mmaps,
            version,
            metadata,
            tensors,
            tensor_order,
        })
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self
            .tensors
            .get(name)
            .with_context(|| format!("missing required tensor: {name}"))?;
        let start = info.data_offset as usize;
        let end = start + info.byte_size as usize;
        Ok(&self.mmaps[info.shard_idx][start..end])
    }

    pub fn get_u32(&self, key: &str) -> Result<u32> {
        self.metadata
            .get(key)
            .and_then(MetadataValue::as_u32)
            .with_context(|| format!("missing or invalid u32 GGUF key: {key}"))
    }

    pub fn get_f32(&self, key: &str) -> Result<f32> {
        self.metadata
            .get(key)
            .and_then(MetadataValue::as_f32)
            .with_context(|| format!("missing or invalid f32 GGUF key: {key}"))
    }

    pub fn architecture(&self) -> Result<&str> {
        self.metadata
            .get("general.architecture")
            .and_then(MetadataValue::as_str)
            .context("missing general.architecture in GGUF")
    }

    /// Model-agnostic GGUF metadata summary (works across Llama, Mistral, Gemma, DeepSeek, Qwen, GPT-OSS, etc.).
    pub fn model_summary(&self) -> Result<ModelSummary> {
        let arch = self.architecture()?.to_string();
        let k = |suffix: &str| format!("{arch}.{suffix}");
        let model_name = self
            .metadata
            .get("general.name")
            .and_then(MetadataValue::as_str)
            .map(|s| s.to_string())
            .unwrap_or_else(|| {
                self.shard_paths
                    .first()
                    .and_then(|p| p.file_stem())
                    .and_then(|s| s.to_str())
                    .unwrap_or(&arch)
                    .to_string()
            });
        let file_type = self
            .metadata
            .get("general.file_type")
            .and_then(MetadataValue::as_u32);
        let quant = file_type_label(file_type).unwrap_or_else(|| {
            // Infer from filename or dominant tensor type
            let fname = self
                .shard_paths
                .first()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .unwrap_or("");
            for q in ["MXFP4", "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q6_K", "Q8_0", "IQ4_XS", "F16", "BF16"] {
                if fname.to_ascii_uppercase().contains(q) {
                    return q.to_string();
                }
            }
            "GGUF".to_string()
        });

        let n_layer = self.get_u32(&k("block_count")).unwrap_or(0) as usize;
        let n_embd = self.get_u32(&k("embedding_length")).unwrap_or(0) as usize;
        let context_length = self.get_u32(&k("context_length")).unwrap_or(32768) as usize;
        let n_head = self.get_u32(&k("attention.head_count")).unwrap_or(0) as usize;
        let n_head_kv = self
            .get_u32(&k("attention.head_count_kv"))
            .unwrap_or(n_head as u32) as usize;
        let head_dim = self
            .get_u32(&k("attention.key_length"))
            .unwrap_or_else(|_| if n_head > 0 { (n_embd / n_head) as u32 } else { 0 })
            as usize;
        let n_expert = self.get_u32(&k("expert_count")).unwrap_or(0) as usize;
        let n_expert_used = self.get_u32(&k("expert_used_count")).unwrap_or(0) as usize;
        let vocab_size = self
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(MetadataValue::as_array)
            .map(|a| a.len())
            .or_else(|| {
                self.tensors
                    .get("token_embd.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .map(|v| v as usize)
            })
            .unwrap_or(0);
        let has_chat_template = self
            .metadata
            .get("tokenizer.chat_template")
            .and_then(MetadataValue::as_str)
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false);
        let total_gguf_bytes: u64 = self.mmaps.iter().map(|m| m.len() as u64).sum();
        let mut tensor_type_counts: HashMap<String, usize> = HashMap::new();
        for t in self.tensors.values() {
            *tensor_type_counts
                .entry(format!("{:?}", t.ggml_type))
                .or_insert(0) += 1;
        }
        let native_cuda_supported = arch == "qwen4exp" || arch == "qwen4_moe";
        let (estimated_kv_bytes_at_32k, estimated_vram_at_32k_bytes) = if native_cuda_supported {
            if let Ok(mem) = self.memory_footprint() {
                (mem.qsa_kv_and_indexer_bytes_at_32k + mem.recurrent_state_bytes, mem.estimated_vram_at_32k_bytes)
            } else {
                (0, total_gguf_bytes)
            }
        } else {
            let ctx = 32_768u64.min(context_length.max(1) as u64);
            let kv = (n_layer as u64) * 2 * ctx * (n_head_kv * head_dim) as u64 * 2;
            let scratch = 512 * 1024 * 1024u64;
            (kv, total_gguf_bytes + kv + scratch)
        };

        Ok(ModelSummary {
            architecture: arch,
            model_name,
            quant,
            gguf_version: self.version,
            shard_count: self.shard_paths.len(),
            tensor_count: self.tensors.len(),
            total_gguf_bytes,
            vocab_size,
            context_length,
            n_layer,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            n_expert,
            n_expert_used,
            has_chat_template,
            native_cuda_supported,
            estimated_kv_bytes_at_32k,
            estimated_vram_at_32k_bytes,
            tensor_type_counts,
        })
    }

    pub fn qwen4_hparams(&self) -> Result<Qwen4HParams> {
        let arch = self.architecture()?.to_string();
        if arch != "qwen4exp" && arch != "qwen4_moe" {
            bail!(
                "unsupported GGUF architecture '{arch}': this runtime only supports Qwen4-35B-A3B (qwen4exp)"
            );
        }
        let k = |suffix: &str| format!("{arch}.{suffix}");

        let n_layer = self.get_u32(&k("block_count"))? as usize;
        let n_embd = self.get_u32(&k("embedding_length"))? as usize;
        let context_length = self.get_u32(&k("context_length")).unwrap_or(1_048_576) as usize;
        let n_head = self.get_u32(&k("attention.head_count"))? as usize;
        let n_head_kv = self.get_u32(&k("attention.head_count_kv"))? as usize;
        let head_dim = self
            .get_u32(&k("attention.key_length"))
            .unwrap_or((n_embd / n_head) as u32) as usize;
        let n_expert = self.get_u32(&k("expert_count")).unwrap_or(0) as usize;
        let n_expert_used = self.get_u32(&k("expert_used_count")).unwrap_or(0) as usize;
        let n_ff_exp = self
            .metadata
            .get(&k("expert_feed_forward_length"))
            .and_then(|v| {
                v.as_u32().or_else(|| {
                    v.as_array()
                        .and_then(|a| a.first())
                        .and_then(MetadataValue::as_u32)
                })
            })
            .unwrap_or(512) as usize;
        let n_ff_shexp = self
            .get_u32(&k("expert_shared_feed_forward_length"))
            .unwrap_or(512) as usize;
        let rms_norm_eps = self
            .get_f32(&k("attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);
        let rope_theta = self.get_f32(&k("rope.freq_base")).unwrap_or(10_000_000.0);
        let rope_dim = self
            .get_u32(&k("rope.dimension_count"))
            .unwrap_or((head_dim / 4) as u32) as usize;

        let mut rope_sections = [11usize, 11, 10, 0];
        if let Some(arr) = self
            .metadata
            .get(&k("rope.dimension_sections"))
            .and_then(MetadataValue::as_array)
        {
            for (i, item) in arr.iter().take(4).enumerate() {
                if let Some(v) = item.as_u32() {
                    rope_sections[i] = v as usize;
                }
            }
        }

        let hc_count = self.get_u32(&k("hyper_connection.count"))? as usize;
        let hc_low_rank = self.get_u32(&k("hyper_connection.low_rank"))? as usize;
        let ssm_d_conv = self.get_u32(&k("ssm.conv_kernel"))? as usize;
        let ssm_d_inner = self.get_u32(&k("ssm.inner_size"))? as usize;
        let ssm_d_state = self.get_u32(&k("ssm.state_size"))? as usize;
        let ssm_n_group = self.get_u32(&k("ssm.group_count"))? as usize;
        let ssm_dt_rank = self.get_u32(&k("ssm.time_step_rank"))? as usize;

        let indexer_n_head = self.get_u32(&k("attention.indexer.head_count"))? as usize;
        let indexer_head_size = self.get_u32(&k("attention.indexer.key_length"))? as usize;
        let indexer_top_k = self.get_u32(&k("attention.indexer.top_k"))? as usize;

        let indexer_compress_ratio = self
            .metadata
            .get(&k("attention.compress_ratios"))
            .and_then(|v| {
                v.as_u32().or_else(|| {
                    v.as_array().and_then(|a| {
                        a.iter()
                            .filter_map(MetadataValue::as_u32)
                            .find(|&r| r > 0)
                    })
                })
            })
            .unwrap_or(4) as usize;

        let full_attention_interval = self
            .get_u32(&k("full_attention_interval"))
            .unwrap_or(4) as usize;

        let is_recurrent_layer = if let Some(arr) = self
            .metadata
            .get(&k("attention.recurrent_layers"))
            .and_then(MetadataValue::as_array)
        {
            arr.iter()
                .take(n_layer)
                .map(|v| match v {
                    MetadataValue::Bool(b) => *b,
                    other => other.as_u32().unwrap_or(0) != 0,
                })
                .collect()
        } else {
            (0..n_layer)
                .map(|i| (i + 1) % full_attention_interval != 0)
                .collect()
        };

        let ple_layers: Vec<usize> = self
            .metadata
            .get(&k("ple.layers"))
            .and_then(MetadataValue::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(MetadataValue::as_u32)
                    .map(|x| x as usize)
                    .collect()
            })
            .unwrap_or_default();

        let ple_ngram_size = self.get_u32(&k("ple.ngram_size")).unwrap_or(0) as usize;
        let ple_heads_per_ngram = self.get_u32(&k("ple.heads_per_ngram")).unwrap_or(0) as usize;
        let ple_n_heads = if ple_ngram_size >= 2 {
            (ple_ngram_size - 1) * ple_heads_per_ngram
        } else {
            0
        };
        let ple_head_dim = self
            .get_u32(&k("embedding_length_per_layer_input"))
            .or_else(|_| self.get_u32(&k("embedding_length_per_layer")))
            .unwrap_or(0) as usize;
        let ple_conv_kernel = self.get_u32(&k("ple.conv_kernel")).unwrap_or(0) as usize;
        let ple_eos_token_id = self
            .metadata
            .get(&k("ple.eos_token_id"))
            .and_then(MetadataValue::as_i64)
            .unwrap_or(248044) as i32;
        let ple_image_token_id = self
            .metadata
            .get(&k("ple.image_token_id"))
            .and_then(MetadataValue::as_i64)
            .unwrap_or(248056) as i32;

        let ple_layer_multipliers = self
            .metadata
            .get(&k("ple.layer_multipliers"))
            .and_then(MetadataValue::as_array)
            .map(|a| a.iter().filter_map(MetadataValue::as_u64).collect())
            .unwrap_or_default();
        let ple_head_offsets = self
            .metadata
            .get(&k("ple.head_offsets"))
            .and_then(MetadataValue::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(MetadataValue::as_u64)
                    .map(|v| v as u32)
                    .collect()
            })
            .unwrap_or_default();
        let ple_head_vocab_sizes = self
            .metadata
            .get(&k("ple.head_vocab_sizes"))
            .and_then(MetadataValue::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(MetadataValue::as_u64)
                    .map(|v| v as u32)
                    .collect()
            })
            .unwrap_or_default();

        let vocab_size = self
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(MetadataValue::as_array)
            .map(|a| a.len())
            .or_else(|| {
                self.tensors
                    .get("token_embd.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .map(|v| v as usize)
            })
            .unwrap_or(248320);

        Ok(Qwen4HParams {
            architecture: arch,
            vocab_size,
            context_length,
            n_embd,
            n_layer,
            n_head,
            n_head_kv,
            head_dim,
            n_expert,
            n_expert_used,
            n_ff_exp,
            n_ff_shexp,
            rms_norm_eps,
            rope_theta,
            rope_dim,
            rope_sections,
            hc_count,
            hc_low_rank,
            ssm_d_conv,
            ssm_d_inner,
            ssm_d_state,
            ssm_n_group,
            ssm_dt_rank,
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            indexer_compress_ratio,
            full_attention_interval,
            is_recurrent_layer,
            ple_layers,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_n_heads,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_image_token_id,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
        })
    }

    pub fn memory_footprint(&self) -> Result<MemoryFootprintReport> {
        let hp = self.qwen4_hparams()?;
        let mut main_lm = 0u64;
        let mut routed_experts = 0u64;
        let mut shared_experts = 0u64;
        let mut ple_ngram = 0u64;
        let mut hc_bytes = 0u64;
        let mut mtp_bytes = 0u64;
        let mut type_counts: HashMap<String, usize> = HashMap::new();

        for t in self.tensors.values() {
            *type_counts.entry(format!("{:?}", t.ggml_type)).or_insert(0) += 1;
            if t.name.contains("nextn") || t.name.starts_with(&format!("blk.{}.", hp.n_layer)) {
                mtp_bytes += t.byte_size;
            } else if t.name.starts_with("per_layer_token_embd") {
                ple_ngram += t.byte_size;
            } else if t.name.contains("_exps.") {
                routed_experts += t.byte_size;
            } else if t.name.contains("_shexp.") {
                shared_experts += t.byte_size;
            } else if t.name.contains("hc_") {
                hc_bytes += t.byte_size;
            } else {
                main_lm += t.byte_size;
            }
        }

        let total_gguf_bytes: u64 = self.mmaps.iter().map(|m| m.len() as u64).sum();
        let gpu_resident_weights_bytes = main_lm + routed_experts + shared_experts + hc_bytes;
        let host_mmap_weights_bytes = ple_ngram + mtp_bytes;

        let n_recr_layers = hp.is_recurrent_layer.iter().filter(|&&b| b).count() as u64;
        let n_qsa_layers = hp.n_layer as u64 - n_recr_layers;
        let conv_channels =
            (hp.ssm_d_state * hp.ssm_n_group * 2 + hp.ssm_d_state * hp.ssm_dt_rank) as u64;
        let ssm_state_per_layer =
            (hp.ssm_d_state * hp.ssm_d_state * hp.ssm_dt_rank * 4) as u64;
        let conv_state_per_layer = ((hp.ssm_d_conv - 1) as u64) * conv_channels * 4;
        let ple_conv_state = if !hp.ple_layers.is_empty() && hp.ple_conv_kernel > 1 {
            let hist = ((hp.ple_conv_kernel - 1) * hp.ple_ngram_size) as u64;
            hist * (hp.hc_count * hp.n_embd) as u64 * 4
        } else {
            0
        };
        let recurrent_state_bytes =
            n_recr_layers * (ssm_state_per_layer + conv_state_per_layer) + ple_conv_state;

        // 32,768 tokens across QSA layers: F16 K+V + F32 raw & pooled indexer keys
        let ctx = 32_768u64;
        let kv_bytes = n_qsa_layers * 2 * ctx * (hp.n_head_kv * hp.head_dim) as u64 * 2;
        let idx_raw_bytes = n_qsa_layers * ctx * (hp.indexer_head_size as u64) * 4;
        let idx_pool_bytes = n_qsa_layers
            * (ctx / hp.indexer_compress_ratio.max(1) as u64)
            * (hp.indexer_head_size as u64)
            * 4;
        let qsa_kv_and_indexer_bytes_at_32k = kv_bytes + idx_raw_bytes + idx_pool_bytes;
        let scratch_estimate_bytes = 512 * 1024 * 1024; // 512 MiB reusable activations + cublas workspace
        let estimated_vram_at_32k_bytes = gpu_resident_weights_bytes
            + recurrent_state_bytes
            + qsa_kv_and_indexer_bytes_at_32k
            + scratch_estimate_bytes;

        Ok(MemoryFootprintReport {
            total_gguf_bytes,
            main_lm_bytes: main_lm,
            routed_experts_bytes: routed_experts,
            shared_experts_bytes: shared_experts,
            ple_ngram_bytes: ple_ngram,
            hyper_connection_bytes: hc_bytes,
            mtp_bytes,
            gpu_resident_weights_bytes,
            host_mmap_weights_bytes,
            recurrent_state_bytes,
            qsa_kv_and_indexer_bytes_at_32k,
            scratch_estimate_bytes,
            estimated_vram_at_32k_bytes,
            fits_32gb_vram: estimated_vram_at_32k_bytes < 31 * 1024 * 1024 * 1024,
            tensor_type_counts: type_counts,
        })
    }
}

fn file_type_label(ft: Option<u32>) -> Option<String> {
    let s = match ft? {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4",
        _ => return None,
    };
    Some(s.to_string())
}
