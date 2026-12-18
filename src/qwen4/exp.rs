//! Header profile for the observed Qwen4-35B-A3B Uncensored Q8_0 export.
//! Tensor dimensions follow GGUF order. The text forward uses this checked profile.

use crate::{
    gguf::{
        ArrayMetadata, MetadataValue, ModelFile, Tensor, BF16, F32, METADATA_BOOL, METADATA_I32,
        METADATA_STRING, METADATA_U64,
    },
    q8::GGML_TYPE as Q8_0,
};
use std::{collections::BTreeMap, io};

pub(super) const ARCHITECTURE: &str = "qwen4exp";
pub(super) const BLOCK_COUNT_KEY: &str = "qwen4exp.block_count";
pub(super) const PLE_TENSOR: &str = "per_layer_token_embd.weight";

pub(super) const BLOCK_COUNT: u32 = 40;
const FULL_ATTENTION_INTERVAL: u32 = 4;
pub(super) const PLE_LAYER: u32 = 1;
pub(super) const EMBEDDING_WIDTH: u64 = 2048;
pub(super) const VOCAB_SIZE: u64 = 248_320;
pub(super) const EXPERT_COUNT: u64 = 256;
pub(super) const EXPERT_WIDTH: u64 = 512;
pub(super) const SHARED_EXPERT_WIDTH: u64 = 512;
pub(super) const PLE_WIDTH: u64 = 128;
const PLE_ROWS: u64 = 160_003_584;
pub(super) const CONTEXT_LENGTH: u64 = 1_048_576;
pub(super) const EXPERT_USED: usize = 8;
pub(super) const EPSILON: f32 = 1e-6;
pub(super) const ROPE_WIDTH: usize = 64;
pub(super) const ROPE_BASE: f32 = 10_000_000.0;
/// `qwen4exp.rope.dimension_sections` (t, h, w, extra), interleaved.
pub(super) const ROPE_SECTIONS: [usize; 4] = [11, 11, 10, 0];
pub(super) const HC_STREAMS: usize = 4;
pub(super) const HC_RANK: usize = 256;
pub(super) const ATTENTION_HEADS: usize = 16;
pub(super) const ATTENTION_KV_HEADS: usize = 2;
pub(super) const ATTENTION_HEAD_WIDTH: usize = 256;
pub(super) const INDEXER_HEADS: usize = 4;
pub(super) const INDEXER_HEAD_WIDTH: usize = 128;
pub(super) const INDEXER_POOL_WIDTH: usize = 4;
pub(super) const INDEXER_TOKEN_BUDGET: usize = 2048;
pub(super) const DELTA_KEY_HEADS: usize = 16;
pub(super) const DELTA_VALUE_HEADS: usize = 32;
pub(super) const DELTA_HEAD_WIDTH: usize = 128;
pub(super) const PLE_EOS: u32 = 248_044;
pub(super) const PLE_NGRAM: usize = 3;
pub(super) const CONV_TAPS: usize = 4;
pub(super) const PLE_MULTIPLIERS: [u64; PLE_NGRAM] =
    [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];

const INTEGERS: &[(&str, u64)] = &[
    (BLOCK_COUNT_KEY, BLOCK_COUNT as u64),
    ("qwen4exp.context_length", CONTEXT_LENGTH),
    ("qwen4exp.embedding_length", EMBEDDING_WIDTH),
    ("qwen4exp.attention.head_count", ATTENTION_HEADS as u64),
    (
        "qwen4exp.attention.head_count_kv",
        ATTENTION_KV_HEADS as u64,
    ),
    ("qwen4exp.attention.key_length", ATTENTION_HEAD_WIDTH as u64),
    (
        "qwen4exp.attention.value_length",
        ATTENTION_HEAD_WIDTH as u64,
    ),
    ("qwen4exp.expert_count", EXPERT_COUNT),
    ("qwen4exp.expert_used_count", EXPERT_USED as u64),
    ("qwen4exp.expert_feed_forward_length", EXPERT_WIDTH),
    (
        "qwen4exp.expert_shared_feed_forward_length",
        SHARED_EXPERT_WIDTH,
    ),
    ("qwen4exp.ssm.conv_kernel", CONV_TAPS as u64),
    ("qwen4exp.ssm.state_size", DELTA_HEAD_WIDTH as u64),
    ("qwen4exp.ssm.group_count", DELTA_KEY_HEADS as u64),
    ("qwen4exp.ssm.time_step_rank", DELTA_VALUE_HEADS as u64),
    (
        "qwen4exp.ssm.inner_size",
        (DELTA_VALUE_HEADS * DELTA_HEAD_WIDTH) as u64,
    ),
    (
        "qwen4exp.full_attention_interval",
        FULL_ATTENTION_INTERVAL as u64,
    ),
    ("qwen4exp.rope.dimension_count", ROPE_WIDTH as u64),
    ("qwen4exp.hyper_connection.count", HC_STREAMS as u64),
    ("qwen4exp.hyper_connection.low_rank", HC_RANK as u64),
    (
        "qwen4exp.attention.indexer.head_count",
        INDEXER_HEADS as u64,
    ),
    (
        "qwen4exp.attention.indexer.key_length",
        INDEXER_HEAD_WIDTH as u64,
    ),
    (
        "qwen4exp.attention.indexer.top_k",
        INDEXER_TOKEN_BUDGET as u64,
    ),
    ("qwen4exp.ple.ngram_size", PLE_NGRAM as u64),
    ("qwen4exp.ple.heads_per_ngram", 8),
    ("qwen4exp.ple.conv_kernel", CONV_TAPS as u64),
    ("qwen4exp.ple.eos_token_id", PLE_EOS as u64),
    ("qwen4exp.ple.image_token_id", 248_056),
    ("qwen4exp.embedding_length_per_layer_input", PLE_WIDTH),
    ("tokenizer.ggml.eos_token_id", 248_046),
    ("tokenizer.ggml.padding_token_id", 248_044),
    ("general.quantization_version", 2),
    ("general.file_type", 7),
];

pub(super) const PLE_HEAD_VOCAB_SIZES: [u64; 16] = [
    10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169, 10_000_189,
    10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271, 10_000_303, 10_000_339,
];

type TensorSpec = (&'static str, u32, &'static [u64]);

const GLOBAL_TENSORS: &[TensorSpec] = &[
    ("output.weight", Q8_0, &[EMBEDDING_WIDTH, VOCAB_SIZE]),
    ("output_hc_down.weight", BF16, &[8192, 256]),
    ("output_hc_norm.weight", F32, &[8192]),
    ("output_hc_up.weight", BF16, &[256, 8192]),
    (PLE_TENSOR, Q8_0, &[PLE_WIDTH, PLE_ROWS]),
    ("token_embd.weight", Q8_0, &[EMBEDDING_WIDTH, VOCAB_SIZE]),
];

const COMMON_TENSORS: &[TensorSpec] = &[
    (
        "ffn_down_exps.weight",
        Q8_0,
        &[EXPERT_WIDTH, EMBEDDING_WIDTH, EXPERT_COUNT],
    ),
    (
        "ffn_down_shexp.weight",
        Q8_0,
        &[SHARED_EXPERT_WIDTH, EMBEDDING_WIDTH],
    ),
    (
        "ffn_gate_exps.weight",
        Q8_0,
        &[EMBEDDING_WIDTH, EXPERT_WIDTH, EXPERT_COUNT],
    ),
    ("ffn_gate_inp.weight", F32, &[EMBEDDING_WIDTH, EXPERT_COUNT]),
    ("ffn_gate_inp_shexp.weight", F32, &[EMBEDDING_WIDTH]),
    (
        "ffn_gate_shexp.weight",
        Q8_0,
        &[EMBEDDING_WIDTH, SHARED_EXPERT_WIDTH],
    ),
    (
        "ffn_up_exps.weight",
        Q8_0,
        &[EMBEDDING_WIDTH, EXPERT_WIDTH, EXPERT_COUNT],
    ),
    (
        "ffn_up_shexp.weight",
        Q8_0,
        &[EMBEDDING_WIDTH, SHARED_EXPERT_WIDTH],
    ),
    ("hc_attn_down_inject.weight", BF16, &[8192, 260]),
    ("hc_attn_norm.weight", F32, &[8192]),
    ("hc_attn_up.weight", BF16, &[256, 8192]),
    ("hc_ffn_down_inject.weight", BF16, &[8192, 260]),
    ("hc_ffn_norm.weight", F32, &[8192]),
    ("hc_ffn_up.weight", BF16, &[256, 8192]),
];

const RECURRENT_TENSORS: &[TensorSpec] = &[
    ("attn_qkv_gate.weight", Q8_0, &[EMBEDDING_WIDTH, 12288]),
    ("ssm_a", F32, &[32]),
    ("ssm_beta_alpha.weight", BF16, &[EMBEDDING_WIDTH, 64]),
    ("ssm_conv1d.weight", F32, &[4, 8192]),
    ("ssm_dt.bias", F32, &[32]),
    ("ssm_norm.weight", F32, &[128]),
    ("ssm_out.weight", Q8_0, &[4096, EMBEDDING_WIDTH]),
];

const FULL_ATTENTION_TENSORS: &[TensorSpec] = &[
    ("attn_k.weight", Q8_0, &[EMBEDDING_WIDTH, 512]),
    ("attn_k_norm.weight", F32, &[256]),
    ("attn_output.weight", Q8_0, &[4096, EMBEDDING_WIDTH]),
    ("attn_q.weight", Q8_0, &[EMBEDDING_WIDTH, 8192]),
    ("attn_q_norm.weight", F32, &[256]),
    ("attn_v.weight", Q8_0, &[EMBEDDING_WIDTH, 512]),
    ("indexer.k_norm.weight", F32, &[128]),
    ("indexer.k_proj.weight", BF16, &[EMBEDDING_WIDTH, 128]),
    ("indexer.q_norm.weight", F32, &[128]),
    ("indexer.q_proj.weight", BF16, &[EMBEDDING_WIDTH, 512]),
];

const PLE_TENSORS: &[TensorSpec] = &[
    ("ple_conv1d.weight", BF16, &[4, 8192]),
    ("ple_key.weight", Q8_0, &[EMBEDDING_WIDTH, 8192]),
    ("ple_norm_conv.weight", F32, &[8192]),
    ("ple_norm_key.weight", F32, &[8192]),
    ("ple_norm_query.weight", F32, &[8192]),
    (
        "ple_value.weight",
        Q8_0,
        &[EMBEDDING_WIDTH, EMBEDDING_WIDTH],
    ),
];

pub(super) fn validate(model: &ModelFile) -> io::Result<()> {
    validate_metadata(model)?;
    validate_tensors(&model.tensors)
}

fn invalid(message: impl std::fmt::Display) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("qwen4exp Q8_0 profile: {message}"),
    )
}

pub(super) fn full_attention(block: u32) -> bool {
    block % FULL_ATTENTION_INTERVAL == FULL_ATTENTION_INTERVAL - 1
}

fn validate_metadata(model: &ModelFile) -> io::Result<()> {
    for &(key, expected) in INTEGERS {
        let actual = model.integers.get(key).copied();
        if actual != Some(expected) {
            return Err(invalid(format_args!(
                "{key}: expected {expected}, found {actual:?}"
            )));
        }
    }
    for (key, expected) in [
        ("qwen4exp.rope.freq_base", ROPE_BASE),
        ("qwen4exp.attention.layer_norm_rms_epsilon", EPSILON),
    ] {
        if !matches!(model.metadata.get(key), Some(MetadataValue::Float(actual)) if actual.to_bits() == expected.to_bits())
        {
            return Err(invalid(format_args!("{key}: expected f32 {expected}")));
        }
    }
    for (key, expected) in [
        ("tokenizer.ggml.model", "gpt2"),
        ("tokenizer.ggml.pre", "qwen4"),
    ] {
        if !matches!(model.metadata.get(key), Some(MetadataValue::Text(actual)) if actual == expected)
        {
            return Err(invalid(format_args!("{key}: expected {expected}")));
        }
    }
    expect_array(model, "tokenizer.ggml.tokens", METADATA_STRING, VOCAB_SIZE)?;
    expect_array(model, "tokenizer.ggml.token_type", METADATA_I32, VOCAB_SIZE)?;
    expect_array(model, "tokenizer.ggml.merges", METADATA_STRING, 247_587)?;

    expect_values(
        model,
        "qwen4exp.rope.dimension_sections",
        METADATA_I32,
        4,
        [11, 11, 10, 0].into_iter().flat_map(i32::to_le_bytes),
    )?;
    expect_values(
        model,
        "qwen4exp.attention.recurrent_layers",
        METADATA_BOOL,
        BLOCK_COUNT as u64,
        (0..BLOCK_COUNT).map(|block| u8::from(!full_attention(block))),
    )?;
    expect_values(
        model,
        "qwen4exp.attention.compress_ratios",
        METADATA_I32,
        BLOCK_COUNT as u64,
        (0..BLOCK_COUNT).flat_map(|block| {
            i32::to_le_bytes(if full_attention(block) {
                INDEXER_POOL_WIDTH as i32
            } else {
                0
            })
        }),
    )?;
    expect_values(
        model,
        "qwen4exp.ple.layers",
        METADATA_I32,
        1,
        (PLE_LAYER as i32).to_le_bytes(),
    )?;
    expect_values(
        model,
        "qwen4exp.ple.layer_multipliers",
        METADATA_U64,
        PLE_MULTIPLIERS.len() as u64,
        PLE_MULTIPLIERS.into_iter().flat_map(u64::to_le_bytes),
    )?;
    expect_values(
        model,
        "qwen4exp.ple.head_vocab_sizes",
        METADATA_U64,
        PLE_HEAD_VOCAB_SIZES.len() as u64,
        PLE_HEAD_VOCAB_SIZES.into_iter().flat_map(u64::to_le_bytes),
    )?;

    // The exported head offsets are the cumulative sizes, followed by unused rows in the table.
    let mut end = 0;
    let head_offsets = PLE_HEAD_VOCAB_SIZES.map(|size| {
        let offset = end;
        end += size;
        offset
    });
    expect_values(
        model,
        "qwen4exp.ple.head_offsets",
        METADATA_U64,
        head_offsets.len() as u64,
        head_offsets.into_iter().flat_map(u64::to_le_bytes),
    )?;
    if end > PLE_ROWS {
        return Err(invalid("PLE head ranges exceed the table"));
    }
    Ok(())
}

fn expect_array<'a>(
    model: &'a ModelFile,
    key: &str,
    element_type: u32,
    count: u64,
) -> io::Result<&'a ArrayMetadata> {
    match model.metadata.get(key) {
        Some(MetadataValue::Array(array))
            if array.element_type == element_type && array.count == count =>
        {
            Ok(array)
        }
        _ => Err(invalid(format_args!(
            "{key}: expected {count} GGUF elements of type {element_type}"
        ))),
    }
}

fn expect_values(
    model: &ModelFile,
    key: &str,
    element_type: u32,
    count: u64,
    expected: impl IntoIterator<Item = u8>,
) -> io::Result<()> {
    let array = expect_array(model, key, element_type, count)?;
    if !matches!(&array.values, Some(actual) if actual.iter().copied().eq(expected)) {
        return Err(invalid(format_args!("{key}: unexpected array values")));
    }
    Ok(())
}

fn block_tensors(block: u32) -> impl Iterator<Item = &'static TensorSpec> {
    let attention = if full_attention(block) {
        FULL_ATTENTION_TENSORS
    } else {
        RECURRENT_TENSORS
    };
    let ple = if block == PLE_LAYER { PLE_TENSORS } else { &[] };
    COMMON_TENSORS.iter().chain(attention).chain(ple)
}

fn validate_tensors(tensors: &BTreeMap<String, Tensor>) -> io::Result<()> {
    for &(name, kind, dims) in GLOBAL_TENSORS {
        expect_tensor(tensors, name, kind, dims)?;
    }
    let mut count = GLOBAL_TENSORS.len();
    for block in 0..BLOCK_COUNT {
        for &(name, kind, dims) in block_tensors(block) {
            expect_tensor(tensors, &format!("blk.{block}.{name}"), kind, dims)?;
            count += 1;
        }
    }
    if tensors.len() != count {
        return Err(invalid(format_args!(
            "expected {count} tensor entries, found {}",
            tensors.len()
        )));
    }
    Ok(())
}

fn expect_tensor(
    tensors: &BTreeMap<String, Tensor>,
    name: &str,
    kind: u32,
    dims: &[u64],
) -> io::Result<()> {
    let tensor = tensors
        .get(name)
        .ok_or_else(|| invalid(format_args!("missing tensor {name}")))?;
    if tensor.kind != kind || tensor.dims != dims {
        return Err(invalid(format_args!(
            "{name}: expected type {kind} and shape {dims:?}, found type {} and shape {:?}",
            tensor.kind, tensor.dims
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_enforces_exact_tensor_names_shapes_and_kinds() {
        let descriptor = |kind, dims: &[u64]| Tensor {
            dims: dims.to_vec(),
            kind,
            offset: 0,
            bytes: None,
        };
        let mut tensors: BTreeMap<_, _> = GLOBAL_TENSORS
            .iter()
            .map(|&(name, kind, dims)| (name.to_owned(), descriptor(kind, dims)))
            .collect();
        for block in 0..BLOCK_COUNT {
            for &(name, kind, dims) in block_tensors(block) {
                tensors.insert(format!("blk.{block}.{name}"), descriptor(kind, dims));
            }
        }
        assert_eq!(tensors.len(), 882);
        validate_tensors(&tensors).unwrap();

        let expert = tensors.get_mut("blk.0.ffn_gate_exps.weight").unwrap();
        expert.dims[2] = 8;
        assert!(validate_tensors(&tensors).is_err());
        tensors.get_mut("blk.0.ffn_gate_exps.weight").unwrap().dims[2] = EXPERT_COUNT;

        let indexer = "blk.39.indexer.q_proj.weight";
        tensors.get_mut(indexer).unwrap().kind = Q8_0;
        assert!(validate_tensors(&tensors).is_err());
        tensors.get_mut(indexer).unwrap().kind = BF16;

        let tensor = tensors.remove(indexer).unwrap();
        assert!(validate_tensors(&tensors).is_err());
        tensors.insert(indexer.to_owned(), tensor);
        tensors.insert("blk.40.ssm_a".to_owned(), descriptor(F32, &[32]));
        assert!(validate_tensors(&tensors).is_err());
    }
}
