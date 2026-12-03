//! Qwen4-exp GGUF names, storage and execution metadata.
//!
//! GGUF stores affine norm gammas, negative exponential GDN rates and tiled
//! GDN value heads, conventions that differ from the original IQ_K package.
//! The binding retains them explicitly without rewriting quantized payloads.

use super::{FileSet, TensorSource};
use crate::ggml::Codec;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

#[cfg(test)]
mod tests;
mod tokenizer;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Semantics {
    Plain,
    Gamma,
    NegativeExponential,
}

/// One logical parameter can join complete, identically encoded matrix rows,
/// whose GGUF dimensions run from the contiguous inner axis to the outer axis.
pub struct Parameter {
    pub role: String,
    pub shape: Vec<usize>,
    pub codec: Codec,
    pub semantics: Semantics,
    pub sources: Vec<TensorSource>,
}

impl Parameter {
    pub fn bytes(&self) -> usize {
        self.sources
            .iter()
            .map(|s| (s.tensor().range.end - s.tensor().range.start) as usize)
            .sum()
    }

    #[cfg(unix)]
    pub fn read(&self) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(self.bytes())?;
        for source in &self.sources {
            let begin = bytes.len();
            bytes.resize(
                begin + usize::try_from(source.tensor().range.end - source.tensor().range.start)?,
                0,
            );
            source.read_into(0, &mut bytes[begin..])?;
        }
        Ok(bytes)
    }
}

/// Three original GGUF projection tensors, with each expert contiguous inside
/// each tensor, so reading an expert joins gate/up/down bytes without
/// re-encoding. Q2_K down rows store 768 coefficients for 640 logical inputs,
/// and while the source shape and byte stride retain that padding, execution
/// uses only the 640 inputs.
pub struct Experts {
    pub projections: [TensorSource; 3],
    pub codecs: [Codec; 3],
    pub bytes_per_expert: [usize; 3],
}

pub struct Model {
    pub files: FileSet,
    pub architecture: Value,
    pub parameters: BTreeMap<String, Parameter>,
    pub experts: Vec<Experts>,
    /// Prediction-block bindings from the declared inventory, excluded from
    /// trunk execution and loaded only when speculation is enabled.
    pub prediction_parameters: BTreeMap<String, Parameter>,
    pub prediction_experts: Option<Experts>,
    pub ple: TensorSource,
    pub ple_provider: Value,
}

fn number(metadata: &BTreeMap<String, Value>, name: &str) -> Result<u64> {
    metadata
        .get(name)
        .and_then(Value::as_u64)
        .with_context(|| format!("missing or invalid GGUF {name}"))
}

fn expected(metadata: &BTreeMap<String, Value>, name: &str, value: Value) -> Result<()> {
    ensure!(
        metadata.get(name) == Some(&value),
        "unsupported GGUF {name}"
    );
    Ok(())
}

fn tensor(files: &FileSet, name: &str, shape: &[u64]) -> Result<TensorSource> {
    let source = files
        .tensors
        .get(name)
        .with_context(|| format!("missing GGUF tensor {name}"))?;
    ensure!(
        source.tensor().shape == shape,
        "GGUF tensor {name} shape differs"
    );
    ensure!(
        Codec::from_id(source.tensor().storage.id).is_some(),
        "unsupported Qwen GGUF codec for {name}"
    );
    Ok(source.clone())
}

fn bind(
    files: &FileSet,
    parameters: &mut BTreeMap<String, Parameter>,
    module: &str,
    role: &str,
    name: &str,
    shape: &[usize],
    semantics: Semantics,
) -> Result<()> {
    // GGUF lists axes innermost first, and these files omit unit axes.
    let axes = shape.iter().rev().filter(|&&n| n != 1).map(|&n| n as u64);
    let source = tensor(files, name, &axes.collect::<Vec<_>>())?;
    let codec = Codec::from_id(source.tensor().storage.id).expect("checked codec");
    if semantics != Semantics::Plain {
        ensure!(
            matches!(codec, Codec::F32 | Codec::F16 | Codec::Bf16),
            "GGUF norm or decay parameter must use raw storage"
        );
    }
    ensure!(
        parameters
            .insert(
                module.into(),
                Parameter {
                    role: role.into(),
                    shape: shape.to_vec(),
                    codec,
                    semantics,
                    sources: vec![source],
                }
            )
            .is_none(),
        "duplicate Qwen GGUF module binding"
    );
    Ok(())
}

impl Model {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_files(FileSet::open(path)?)
    }

    fn from_files(files: FileSet) -> Result<Self> {
        let architecture = architecture(&files.metadata)?;
        let mut parameters = BTreeMap::new();
        let mut add = |module: &str, role: &str, name: &str, shape: &[usize], semantics| {
            bind(
                &files,
                &mut parameters,
                module,
                role,
                name,
                shape,
                semantics,
            )
        };
        use Semantics::{Gamma, NegativeExponential, Plain};
        add(
            "embedding",
            "embed_tokens",
            "token_embd.weight",
            &[248320, 2560],
            Plain,
        )?;
        add(
            "lm_head",
            "lm_head",
            "output.weight",
            &[248320, 2560],
            Plain,
        )?;
        add(
            "final_residual.hc_norm",
            "gr.final.hc_norm",
            "output_hc_norm.weight",
            &[10240],
            Gamma,
        )?;
        for (leaf, suffix, shape) in [
            ("input_mix_weight_down", "down", [320, 10240]),
            ("input_mix_weight_up", "up", [10240, 320]),
        ] {
            add(
                &format!("final_residual.{leaf}"),
                &format!("gr.final.{leaf}"),
                &format!("output_hc_{suffix}.weight"),
                &shape,
                Plain,
            )?;
        }
        let has_prediction = number(&files.metadata, "qwen4exp.block_count")? == 49;
        for layer in 0..(48 + usize::from(has_prediction)) {
            let prefix = format!("layers.{layer}");
            let gg = format!("blk.{layer}");
            for (branch, source) in [("attention", "attn"), ("mlp", "ffn")] {
                let target = format!("{prefix}.{branch}_residual");
                add(
                    &format!("{target}.hc_norm"),
                    &format!("gr.{branch}.hc_norm"),
                    &format!("{gg}.hc_{source}_norm.weight"),
                    &[10240],
                    Gamma,
                )?;
                for (leaf, suffix, shape) in [
                    ("input_mix_weight_down", "down", [320, 10240]),
                    ("input_mix_weight_up", "up", [10240, 320]),
                    ("block_inject_weight", "inject", [4, 10240]),
                ] {
                    add(
                        &format!("{target}.{leaf}"),
                        &format!("gr.{branch}.{leaf}"),
                        &format!("{gg}.hc_{source}_{suffix}.weight"),
                        &shape,
                        Plain,
                    )?;
                }
            }
            for (leaf, role, source, shape) in [
                ("gate", "router_gate", "ffn_gate_inp.weight", [512, 2560]),
                (
                    "shared_expert_gate",
                    "shared_expert_gate",
                    "ffn_gate_inp_shexp.weight",
                    [1, 2560],
                ),
                (
                    "shared_expert.gate_proj",
                    "shared_expert.gate_proj",
                    "ffn_gate_shexp.weight",
                    [640, 2560],
                ),
                (
                    "shared_expert.up_proj",
                    "shared_expert.up_proj",
                    "ffn_up_shexp.weight",
                    [640, 2560],
                ),
                (
                    "shared_expert.down_proj",
                    "shared_expert.down_proj",
                    "ffn_down_shexp.weight",
                    [2560, 640],
                ),
            ] {
                add(
                    &format!("{prefix}.mlp.{leaf}"),
                    &format!("moe.{role}"),
                    &format!("{gg}.{source}"),
                    &shape,
                    Plain,
                )?;
            }
            let mixer = format!("{prefix}.mixer.module");
            if layer % 4 != 3 && layer < 48 {
                for (leaf, source, shape, semantics) in [
                    ("in_proj_qkv", "attn_qkv.weight", vec![10240, 2560], Plain),
                    ("in_proj_z", "attn_gate.weight", vec![6144, 2560], Plain),
                    ("in_proj_a", "ssm_alpha.weight", vec![48, 2560], Plain),
                    ("in_proj_b", "ssm_beta.weight", vec![48, 2560], Plain),
                    ("out_proj", "ssm_out.weight", vec![2560, 6144], Plain),
                    ("conv1d", "ssm_conv1d.weight", vec![10240, 1, 4], Plain),
                    ("A_log", "ssm_a", vec![48], NegativeExponential),
                    ("dt_bias", "ssm_dt.bias", vec![48], Plain),
                    ("norm", "ssm_norm.weight", vec![128], Plain),
                ] {
                    add(
                        &format!("{mixer}.{leaf}"),
                        &format!("gdn.{leaf}"),
                        &format!("{gg}.{source}"),
                        &shape,
                        semantics,
                    )?;
                }
            } else {
                for (leaf, source, shape, semantics) in [
                    ("q_proj", "attn_q.weight", vec![12288, 2560], Plain),
                    ("k_proj", "attn_k.weight", vec![512, 2560], Plain),
                    ("v_proj", "attn_v.weight", vec![512, 2560], Plain),
                    ("o_proj", "attn_output.weight", vec![2560, 6144], Plain),
                    ("q_norm", "attn_q_norm.weight", vec![256], Gamma),
                    ("k_norm", "attn_k_norm.weight", vec![256], Gamma),
                    (
                        "indexer.q_layernorm",
                        "indexer.q_norm.weight",
                        vec![128],
                        Gamma,
                    ),
                    (
                        "indexer.k_layernorm",
                        "indexer.k_norm.weight",
                        vec![128],
                        Gamma,
                    ),
                ] {
                    add(
                        &format!("{mixer}.{leaf}"),
                        &format!("qsa.{leaf}"),
                        &format!("{gg}.{source}"),
                        &shape,
                        semantics,
                    )?;
                }
            }
        }
        for (leaf, source, shape, semantics) in [
            ("key_proj", "ple_key.weight", vec![10240, 2560], Plain),
            ("value_proj", "ple_value.weight", vec![2560, 2560], Plain),
            ("conv1d", "ple_conv1d.weight", vec![10240, 1, 4], Plain),
            ("norm_key", "ple_norm_key.weight", vec![10240], Gamma),
            ("norm_query", "ple_norm_query.weight", vec![10240], Gamma),
            ("norm_conv", "ple_norm_conv.weight", vec![10240], Gamma),
        ] {
            add(
                &format!("layers.1.ple.{leaf}"),
                &format!("ple.{leaf}"),
                &format!("blk.1.{source}"),
                &shape,
                semantics,
            )?;
        }
        if has_prediction {
            for (leaf, source, shape, semantics) in [
                ("enorm", "enorm.weight", vec![2560], Plain),
                ("hnorm", "hnorm.weight", vec![10240], Plain),
                ("eh_proj", "eh_proj.weight", vec![2560, 5120], Plain),
                (
                    "residual.hc_norm",
                    "hc_head_norm.weight",
                    vec![10240],
                    Gamma,
                ),
                (
                    "residual.input_mix_weight_down",
                    "hc_head_down.weight",
                    vec![320, 10240],
                    Plain,
                ),
                (
                    "residual.input_mix_weight_up",
                    "hc_head_up.weight",
                    vec![10240, 320],
                    Plain,
                ),
            ] {
                add(
                    &format!("prediction.{leaf}"),
                    &format!("prediction.{leaf}"),
                    &format!("blk.48.nextn.{source}"),
                    &shape,
                    semantics,
                )?;
            }
        }
        let indexer_layers = (3..48).step_by(4).chain(has_prediction.then_some(48));
        for layer in indexer_layers {
            let q = tensor(
                &files,
                &format!("blk.{layer}.indexer.q_proj.weight"),
                &[2560, 512],
            )?;
            let k = tensor(
                &files,
                &format!("blk.{layer}.indexer.k_proj.weight"),
                &[2560, 128],
            )?;
            let codec = Codec::from_id(q.tensor().storage.id).expect("checked codec");
            ensure!(
                q.tensor().storage == k.tensor().storage,
                "GGUF indexer q/k storage differs"
            );
            parameters.insert(
                format!("layers.{layer}.mixer.module.indexer.index_qk_proj"),
                Parameter {
                    role: "qsa.indexer.index_qk_proj".into(),
                    shape: vec![640, 2560],
                    codec,
                    semantics: Plain,
                    sources: vec![q, k],
                },
            );
        }
        let mut experts = Vec::with_capacity(49);
        for layer in 0..(48 + usize::from(has_prediction)) {
            let down_name = format!("blk.{layer}.ffn_down_exps.weight");
            let down_codec = files
                .tensors
                .get(&down_name)
                .context("missing GGUF down projection")?
                .tensor()
                .storage
                .id;
            let down_width = if down_codec == Codec::Q2K as u32 {
                768
            } else {
                640
            };
            let projections = [
                tensor(
                    &files,
                    &format!("blk.{layer}.ffn_gate_exps.weight"),
                    &[2560, 640, 512],
                )?,
                tensor(
                    &files,
                    &format!("blk.{layer}.ffn_up_exps.weight"),
                    &[2560, 640, 512],
                )?,
                tensor(&files, &down_name, &[down_width, 2560, 512])?,
            ];
            let codecs = std::array::from_fn(|i| {
                Codec::from_id(projections[i].tensor().storage.id).expect("checked codec")
            });
            ensure!(codecs[0] == codecs[1], "GGUF expert gate/up codecs differ");
            let bytes_per_expert = std::array::from_fn(|i| {
                usize::try_from(
                    (projections[i].tensor().range.end - projections[i].tensor().range.start) / 512,
                )
                .expect("bounded tensor")
            });
            experts.push(Experts {
                projections,
                codecs,
                bytes_per_expert,
            });
        }
        let sizes = integer_array(&files.metadata, "qwen4exp.ple.head_vocab_sizes", 16)?;
        let offsets = integer_array(&files.metadata, "qwen4exp.ple.head_offsets", 16)?;
        let multipliers = integer_array(&files.metadata, "qwen4exp.ple.layer_multipliers", 3)?;
        let mut rows = 0u64;
        for (&size, &offset) in sizes.iter().zip(&offsets) {
            ensure!(
                size > 0 && offset == rows,
                "GGUF PLE tables are not contiguous"
            );
            rows = rows
                .checked_add(size)
                .context("GGUF PLE row count overflow")?;
        }
        ensure!(
            multipliers.iter().all(|v| *v > 0 && v % 2 == 1),
            "invalid GGUF PLE multipliers"
        );
        let ple = files
            .tensors
            .get("per_layer_token_embd.weight")
            .context("missing GGUF PLE table")?
            .clone();
        ensure!(
            ple.tensor().shape.len() == 2
                && ple.tensor().shape[0] == 160
                && ple.tensor().shape[1] >= rows
                && ple.tensor().shape[1] - rows < 128,
            "GGUF PLE shape or padding differs"
        );
        ensure!(
            ple.tensor().storage.id == Codec::Bf16 as u32,
            "GGUF PLE table must be BF16"
        );
        let ple_provider = json!({"schema": "qwen4_gguf_ple_v1", "layer_index": 1,
            "logical_rows": rows, "padded_rows": ple.tensor().shape[1], "row_width": 160,
            "multipliers": multipliers, "table_sizes": sizes, "table_offsets": offsets});
        let prediction_experts = has_prediction.then(|| experts.pop()).flatten();
        let trunk = parameters.split_off("layers.48.");
        let (prediction_parameters, trunk): (BTreeMap<_, _>, BTreeMap<_, _>) =
            trunk.into_iter().partition(|(name, _)| {
                name.starts_with("layers.48.") || name.starts_with("prediction.")
            });
        parameters.extend(trunk);
        let bound: BTreeSet<_> = parameters
            .values()
            .flat_map(|p| p.sources.iter())
            .chain(experts.iter().flat_map(|e| e.projections.iter()))
            .chain(std::iter::once(&ple))
            .map(|source| source.tensor().range.start)
            .collect();
        for (name, source) in &files.tensors {
            ensure!(
                bound.contains(&source.tensor().range.start)
                    || (has_prediction && name.starts_with("blk.48.")),
                "Qwen GGUF has unbound tensor {name}"
            );
        }
        Ok(Self {
            files,
            architecture,
            parameters,
            experts,
            prediction_parameters,
            prediction_experts,
            ple,
            ple_provider,
        })
    }
}

fn integer_array(
    metadata: &BTreeMap<String, Value>,
    name: &str,
    length: usize,
) -> Result<Vec<u64>> {
    let values = metadata
        .get(name)
        .and_then(Value::as_array)
        .with_context(|| format!("missing GGUF {name}"))?;
    ensure!(values.len() == length, "GGUF {name} length differs");
    values
        .iter()
        .map(|v| {
            v.as_u64()
                .with_context(|| format!("invalid GGUF {name} entry"))
        })
        .collect()
}

fn architecture(m: &BTreeMap<String, Value>) -> Result<Value> {
    expected(m, "general.architecture", json!("qwen4exp"))?;
    let blocks = number(m, "qwen4exp.block_count")?;
    let prediction = m
        .get("qwen4exp.nextn_predict_layers")
        .map(|_| number(m, "qwen4exp.nextn_predict_layers"))
        .transpose()?
        .unwrap_or(0);
    ensure!(
        prediction <= 1 && blocks.checked_sub(prediction) == Some(48),
        "unsupported GGUF qwen4exp.block_count or nextn_predict_layers"
    );
    let fields = [
        ("embedding_length", "hidden_size", 2560),
        ("attention.head_count", "num_attention_heads", 24),
        ("attention.head_count_kv", "num_key_value_heads", 2),
        ("attention.key_length", "head_dim", 256),
        ("attention.value_length", "value_head_dim", 256),
        ("expert_count", "num_experts", 512),
        ("expert_used_count", "num_experts_per_tok", 10),
        ("expert_feed_forward_length", "moe_intermediate_size", 640),
        (
            "expert_shared_feed_forward_length",
            "shared_expert_intermediate_size",
            640,
        ),
        ("ssm.conv_kernel", "linear_conv_kernel_dim", 4),
        ("ssm.state_size", "linear_key_head_dim", 128),
        ("ssm.group_count", "linear_num_key_heads", 16),
        ("ssm.time_step_rank", "linear_num_value_heads", 48),
        ("ssm.inner_size", "linear_inner_size", 6144),
        ("full_attention_interval", "full_attention_interval", 4),
        ("hyper_connection.count", "hc_count", 4),
        ("hyper_connection.low_rank", "hc_lowrank", 320),
        ("attention.indexer.head_count", "indexer_n_heads", 4),
        ("attention.indexer.key_length", "indexer_head_dim", 128),
        ("attention.indexer.top_k", "indexer_budget", 2048),
        ("ple.ngram_size", "ngram_size", 3),
        ("ple.heads_per_ngram", "heads_per_ngram", 8),
        ("ple.conv_kernel", "ple_conv_kernel_size", 4),
        ("ple.eos_token_id", "eos_token_id", 248044),
        ("embedding_length_per_layer_input", "ple_row_width", 160),
        ("rope.dimension_count", "rotary_dimensions", 64),
    ];
    let mut config = serde_json::Map::new();
    config.insert("num_hidden_layers".into(), json!(48));
    for (suffix, field, value) in fields {
        let key = format!("qwen4exp.{suffix}");
        ensure!(number(m, &key)? == value, "unsupported GGUF {key}");
        config.insert(field.into(), json!(value));
    }
    expected(m, "qwen4exp.ple.layers", json!([1]))?;
    // Text positions are shared across all rotary sections, and some text GGUF
    // exports omit the section metadata while retaining the same rotary width.
    if m.contains_key("qwen4exp.rope.dimension_sections") {
        expected(
            m,
            "qwen4exp.rope.dimension_sections",
            json!([11, 11, 10, 0]),
        )?;
    }
    expected(m, "qwen4exp.rope.freq_base", json!(10_000_000.0))?;
    let layer_types: Vec<_> = (0..48)
        .map(|i| {
            if i % 4 == 3 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    let ratios: Vec<_> = (0..blocks)
        .map(|i| if i >= 48 || i % 4 == 3 { 4 } else { 0 })
        .collect();
    expected(m, "qwen4exp.attention.compress_ratios", json!(ratios))?;
    let eps = m
        .get("qwen4exp.attention.layer_norm_rms_epsilon")
        .and_then(Value::as_f64)
        .context("missing GGUF norm epsilon")?;
    ensure!(eps as f32 == 1e-6f32, "unsupported GGUF norm epsilon");
    let context = number(m, "qwen4exp.context_length")?;
    ensure!(
        context > 0 && context <= 262144,
        "unsupported GGUF context limit"
    );
    let vocab = m
        .get("tokenizer.ggml.tokens")
        .and_then(Value::as_array)
        .context("missing GGUF vocabulary")?;
    ensure!(vocab.len() == 248320, "unsupported GGUF vocabulary size");
    config.extend(json!({
        "vocab_size": vocab.len(), "rms_norm_eps": eps, "max_position_embeddings": context,
        "linear_value_head_dim": 128, "indexer_kv_heads": 1, "indexer_compress_ratio": 4,
        "ple_layer_ids": [2], "ple_embed_dim": 2560, "layer_types": layer_types,
        "dtype": "bfloat16", "mamba_ssm_dtype": "float32", "hidden_act": "silu",
        "output_gate_type": "sigmoid", "model_type": "qwen4_exp_text",
        "attention_bias": false, "tie_word_embeddings": false,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25, "mrope_interleaved": true, "mrope_section": [11,11,10]},
        "split_ngram_parts": 128
    }).as_object().expect("literal object").clone());
    Ok(
        json!({"family": "qwen4_exp", "modality": "text", "layer_types": layer_types,
        "config": config, "gguf_tiled_gdn": true}),
    )
}
