use crate::gguf::{GgmlType, GgufModel, Qwen4HParams};
use crate::native::cuda_ffi::GpuBuf;
use anyhow::{Context, Result, bail};

pub struct GpuTensor {
    pub buf: GpuBuf,
    pub ggml_type: GgmlType,
    pub dims: Vec<u64>,
}

impl GpuTensor {
    pub fn from_gguf(gguf: &GgufModel, name: &str) -> Result<Self> {
        let info = gguf
            .tensors
            .get(name)
            .with_context(|| format!("missing required Qwen4 tensor: {name}"))?;
        match info.ggml_type {
            GgmlType::F32
            | GgmlType::F16
            | GgmlType::BF16
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Q8_0
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K => {}
            other => bail!(
                "unsupported GPU weight quantization {:?} for tensor '{}' (no silent fallback)",
                other,
                name
            ),
        }
        let bytes = gguf.tensor_bytes(name)?;
        let buf = GpuBuf::from_bytes(bytes)?;
        Ok(Self {
            buf,
            ggml_type: info.ggml_type,
            dims: info.dims.clone(),
        })
    }

    pub fn try_from_gguf(gguf: &GgufModel, name: &str) -> Result<Option<Self>> {
        if !gguf.tensors.contains_key(name) {
            return Ok(None);
        }
        Ok(Some(Self::from_gguf(gguf, name)?))
    }

    pub fn ptr(&self) -> *const std::ffi::c_void {
        self.buf.ptr() as *const std::ffi::c_void
    }

    pub fn f32_ptr(&self) -> *const f32 {
        self.buf.as_f32_ptr() as *const f32
    }

    pub fn type_id(&self) -> i32 {
        self.ggml_type as i32
    }
}

pub enum MergedOrSplit {
    Merged(GpuTensor),
    Split(GpuTensor, GpuTensor),
}

pub struct HcWeights {
    pub norm: GpuTensor,
    pub up: GpuTensor,
    pub down_inject: MergedOrSplit,
}

pub struct DeltaNetWeights {
    pub qkv_z: MergedOrSplit,
    pub beta_alpha: MergedOrSplit,
    pub ssm_conv1d: GpuTensor,
    pub ssm_dt: GpuTensor,
    pub ssm_a: GpuTensor,
    pub ssm_norm: GpuTensor,
    pub ssm_out: GpuTensor,
}

pub struct QsaWeights {
    pub wq: GpuTensor,
    pub wk: GpuTensor,
    pub wv: GpuTensor,
    pub wo: GpuTensor,
    pub attn_q_norm: GpuTensor,
    pub attn_k_norm: GpuTensor,
    pub index_q_proj: GpuTensor,
    pub index_k_proj: GpuTensor,
    pub index_q_norm: GpuTensor,
    pub index_k_norm: GpuTensor,
}

pub enum TokenMixerWeights {
    DeltaNet(DeltaNetWeights),
    Qsa(QsaWeights),
}

pub struct PleLayerWeights {
    pub key: GpuTensor,
    pub value: GpuTensor,
    pub norm_key: GpuTensor,
    pub norm_query: GpuTensor,
    pub norm_conv: GpuTensor,
    pub conv1d: GpuTensor,
}

pub struct MoeFfnWeights {
    pub gate_inp: GpuTensor,
    pub gate_up_exps: MergedOrSplit,
    pub down_exps: GpuTensor,
    pub shexp_gate_inp: GpuTensor,
    pub shexp_gate: GpuTensor,
    pub shexp_up: GpuTensor,
    pub shexp_down: GpuTensor,
}

pub struct Qwen4LayerWeights {
    pub hc_attn: HcWeights,
    pub mixer: TokenMixerWeights,
    pub ple: Option<PleLayerWeights>,
    pub hc_ffn: HcWeights,
    pub ffn: MoeFfnWeights,
}

pub struct Qwen4GpuWeights {
    pub hc_head_norm: GpuTensor,
    pub hc_head_down: GpuTensor,
    pub hc_head_up: GpuTensor,
    pub output: GpuTensor,
    pub layers: Vec<Qwen4LayerWeights>,
    pub total_gpu_bytes: u64,
}

fn load_merged_or_split(
    gguf: &GgufModel,
    merged: &str,
    split_a: &str,
    split_b: &str,
) -> Result<MergedOrSplit> {
    if let Some(m) = GpuTensor::try_from_gguf(gguf, merged)? {
        Ok(MergedOrSplit::Merged(m))
    } else {
        let a = GpuTensor::from_gguf(gguf, split_a)?;
        let b = GpuTensor::from_gguf(gguf, split_b)?;
        Ok(MergedOrSplit::Split(a, b))
    }
}

fn bytes_ms(ms: &MergedOrSplit) -> u64 {
    match ms {
        MergedOrSplit::Merged(t) => t.buf.bytes() as u64,
        MergedOrSplit::Split(a, b) => (a.buf.bytes() + b.buf.bytes()) as u64,
    }
}

impl Qwen4GpuWeights {
    pub fn load(gguf: &GgufModel, hp: &Qwen4HParams) -> Result<Self> {
        let hc_head_norm = GpuTensor::from_gguf(gguf, "output_hc_norm.weight")?;
        let hc_head_down = GpuTensor::from_gguf(gguf, "output_hc_down.weight")?;
        let hc_head_up = GpuTensor::from_gguf(gguf, "output_hc_up.weight")?;
        let output = match GpuTensor::try_from_gguf(gguf, "output.weight")? {
            Some(t) => t,
            None => GpuTensor::from_gguf(gguf, "token_embd.weight")?,
        };

        let mut total_gpu_bytes = (hc_head_norm.buf.bytes()
            + hc_head_down.buf.bytes()
            + hc_head_up.buf.bytes()
            + output.buf.bytes()) as u64;

        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let hc_attn = HcWeights {
                norm: GpuTensor::from_gguf(gguf, &format!("blk.{il}.hc_attn_norm.weight"))?,
                up: GpuTensor::from_gguf(gguf, &format!("blk.{il}.hc_attn_up.weight"))?,
                down_inject: load_merged_or_split(
                    gguf,
                    &format!("blk.{il}.hc_attn_down_inject.weight"),
                    &format!("blk.{il}.hc_attn_down.weight"),
                    &format!("blk.{il}.hc_attn_inject.weight"),
                )?,
            };
            total_gpu_bytes += (hc_attn.norm.buf.bytes() + hc_attn.up.buf.bytes()) as u64
                + bytes_ms(&hc_attn.down_inject);

            let hc_ffn = HcWeights {
                norm: GpuTensor::from_gguf(gguf, &format!("blk.{il}.hc_ffn_norm.weight"))?,
                up: GpuTensor::from_gguf(gguf, &format!("blk.{il}.hc_ffn_up.weight"))?,
                down_inject: load_merged_or_split(
                    gguf,
                    &format!("blk.{il}.hc_ffn_down_inject.weight"),
                    &format!("blk.{il}.hc_ffn_down.weight"),
                    &format!("blk.{il}.hc_ffn_inject.weight"),
                )?,
            };
            total_gpu_bytes += (hc_ffn.norm.buf.bytes() + hc_ffn.up.buf.bytes()) as u64
                + bytes_ms(&hc_ffn.down_inject);

            let mixer = if hp.is_recurrent_layer[il] {
                let qkv_z = load_merged_or_split(
                    gguf,
                    &format!("blk.{il}.attn_qkv_gate.weight"),
                    &format!("blk.{il}.attn_qkv.weight"),
                    &format!("blk.{il}.attn_gate.weight"),
                )?;
                let beta_alpha = load_merged_or_split(
                    gguf,
                    &format!("blk.{il}.ssm_beta_alpha.weight"),
                    &format!("blk.{il}.ssm_beta.weight"),
                    &format!("blk.{il}.ssm_alpha.weight"),
                )?;
                let ssm_conv1d = GpuTensor::from_gguf(gguf, &format!("blk.{il}.ssm_conv1d.weight"))?;
                let ssm_dt = GpuTensor::from_gguf(gguf, &format!("blk.{il}.ssm_dt.bias"))?;
                let ssm_a = GpuTensor::from_gguf(gguf, &format!("blk.{il}.ssm_a"))?;
                let ssm_norm = GpuTensor::from_gguf(gguf, &format!("blk.{il}.ssm_norm.weight"))?;
                let ssm_out = GpuTensor::from_gguf(gguf, &format!("blk.{il}.ssm_out.weight"))?;
                total_gpu_bytes += bytes_ms(&qkv_z)
                    + bytes_ms(&beta_alpha)
                    + (ssm_conv1d.buf.bytes()
                        + ssm_dt.buf.bytes()
                        + ssm_a.buf.bytes()
                        + ssm_norm.buf.bytes()
                        + ssm_out.buf.bytes()) as u64;
                TokenMixerWeights::DeltaNet(DeltaNetWeights {
                    qkv_z,
                    beta_alpha,
                    ssm_conv1d,
                    ssm_dt,
                    ssm_a,
                    ssm_norm,
                    ssm_out,
                })
            } else {
                let wq = GpuTensor::from_gguf(gguf, &format!("blk.{il}.attn_q.weight"))?;
                let wk = GpuTensor::from_gguf(gguf, &format!("blk.{il}.attn_k.weight"))?;
                let wv = GpuTensor::from_gguf(gguf, &format!("blk.{il}.attn_v.weight"))?;
                let wo = GpuTensor::from_gguf(gguf, &format!("blk.{il}.attn_output.weight"))?;
                let attn_q_norm = GpuTensor::from_gguf(gguf, &format!("blk.{il}.attn_q_norm.weight"))?;
                let attn_k_norm = GpuTensor::from_gguf(gguf, &format!("blk.{il}.attn_k_norm.weight"))?;
                let index_q_proj = GpuTensor::from_gguf(gguf, &format!("blk.{il}.indexer.q_proj.weight"))
                    .or_else(|_| GpuTensor::from_gguf(gguf, &format!("blk.{il}.indexer.wq.weight")))?;
                let index_k_proj = GpuTensor::from_gguf(gguf, &format!("blk.{il}.indexer.k_proj.weight"))
                    .or_else(|_| GpuTensor::from_gguf(gguf, &format!("blk.{il}.indexer.wk.weight")))?;
                let index_q_norm = GpuTensor::from_gguf(gguf, &format!("blk.{il}.indexer.q_norm.weight"))?;
                let index_k_norm = GpuTensor::from_gguf(gguf, &format!("blk.{il}.indexer.k_norm.weight"))?;
                total_gpu_bytes += (wq.buf.bytes()
                    + wk.buf.bytes()
                    + wv.buf.bytes()
                    + wo.buf.bytes()
                    + attn_q_norm.buf.bytes()
                    + attn_k_norm.buf.bytes()
                    + index_q_proj.buf.bytes()
                    + index_k_proj.buf.bytes()
                    + index_q_norm.buf.bytes()
                    + index_k_norm.buf.bytes()) as u64;
                TokenMixerWeights::Qsa(QsaWeights {
                    wq,
                    wk,
                    wv,
                    wo,
                    attn_q_norm,
                    attn_k_norm,
                    index_q_proj,
                    index_k_proj,
                    index_q_norm,
                    index_k_norm,
                })
            };

            let ple = if hp.ple_layers.contains(&il) {
                let key = GpuTensor::from_gguf(gguf, &format!("blk.{il}.ple_key.weight"))?;
                let value = GpuTensor::from_gguf(gguf, &format!("blk.{il}.ple_value.weight"))?;
                let norm_key = GpuTensor::from_gguf(gguf, &format!("blk.{il}.ple_norm_key.weight"))?;
                let norm_query = GpuTensor::from_gguf(gguf, &format!("blk.{il}.ple_norm_query.weight"))?;
                let norm_conv = GpuTensor::from_gguf(gguf, &format!("blk.{il}.ple_norm_conv.weight"))?;
                let conv1d = GpuTensor::from_gguf(gguf, &format!("blk.{il}.ple_conv1d.weight"))?;
                total_gpu_bytes += (key.buf.bytes()
                    + value.buf.bytes()
                    + norm_key.buf.bytes()
                    + norm_query.buf.bytes()
                    + norm_conv.buf.bytes()
                    + conv1d.buf.bytes()) as u64;
                Some(PleLayerWeights {
                    key,
                    value,
                    norm_key,
                    norm_query,
                    norm_conv,
                    conv1d,
                })
            } else {
                None
            };

            if hp.n_expert == 0 {
                bail!("dense (non-MoE) Qwen4 layer {il} unsupported in Qwen4-35B-A3B engine");
            }
            let gate_inp = GpuTensor::from_gguf(gguf, &format!("blk.{il}.ffn_gate_inp.weight"))?;
            let gate_up_exps = load_merged_or_split(
                gguf,
                &format!("blk.{il}.ffn_gate_up_exps.weight"),
                &format!("blk.{il}.ffn_gate_exps.weight"),
                &format!("blk.{il}.ffn_up_exps.weight"),
            )?;
            let down_exps = GpuTensor::from_gguf(gguf, &format!("blk.{il}.ffn_down_exps.weight"))?;
            let shexp_gate_inp = GpuTensor::from_gguf(gguf, &format!("blk.{il}.ffn_gate_inp_shexp.weight"))?;
            let shexp_gate = GpuTensor::from_gguf(gguf, &format!("blk.{il}.ffn_gate_shexp.weight"))?;
            let shexp_up = GpuTensor::from_gguf(gguf, &format!("blk.{il}.ffn_up_shexp.weight"))?;
            let shexp_down = GpuTensor::from_gguf(gguf, &format!("blk.{il}.ffn_down_shexp.weight"))?;

            total_gpu_bytes += (gate_inp.buf.bytes()
                + down_exps.buf.bytes()
                + shexp_gate_inp.buf.bytes()
                + shexp_gate.buf.bytes()
                + shexp_up.buf.bytes()
                + shexp_down.buf.bytes()) as u64
                + bytes_ms(&gate_up_exps);

            layers.push(Qwen4LayerWeights {
                hc_attn,
                mixer,
                ple,
                hc_ffn,
                ffn: MoeFfnWeights {
                    gate_inp,
                    gate_up_exps,
                    down_exps,
                    shexp_gate_inp,
                    shexp_gate,
                    shexp_up,
                    shexp_down,
                },
            });
        }

        Ok(Self {
            hc_head_norm,
            hc_head_down,
            hc_head_up,
            output,
            layers,
            total_gpu_bytes,
        })
    }
}
