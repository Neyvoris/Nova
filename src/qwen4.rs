use crate::{
    gguf::{FileRange, ModelFile},
    q8,
    weights::WeightCache,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    io,
};

mod exp;
mod forward;

pub use forward::{BatchCounters, Checkpoint, PrefillFallback, DFlashCounters, ExpertStoreStats, Forward, DFLASH_BLOCK, DFLASH_TAP_BLOCKS, MAX_BATCH_LANES};
#[cfg(feature = "cuda")]
pub use forward::{CudaOptions, CudaStats};

#[derive(Debug)]
pub struct Inventory {
    pub declared_blocks: Option<u64>,
    pub indexed_blocks: BTreeSet<u32>,
    pub counts_by_type: BTreeMap<u32, usize>,
    pub ple: Option<String>,
    pub fused_tensors: Vec<String>,
}

impl Inventory {
    pub fn from_file(model: &ModelFile) -> io::Result<Self> {
        let (block_count_key, fused_patterns) = match model.architecture.as_str() {
            "qwen4_moe" => (
                "qwen4_moe.block_count",
                ["attn_qkv_gate", "ssd_beta_alpha", "down_inject"],
            ),
            exp::ARCHITECTURE => {
                exp::validate(model)?;
                (
                    exp::BLOCK_COUNT_KEY,
                    ["attn_qkv_gate", "ssm_beta_alpha", "down_inject"],
                )
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "expected qwen4_moe or qwen4exp",
                ))
            }
        };
        let mut inv = Self {
            declared_blocks: model.integers.get(block_count_key).copied(),
            indexed_blocks: BTreeSet::new(),
            counts_by_type: BTreeMap::new(),
            ple: None,
            fused_tensors: Vec::new(),
        };
        for (name, tensor) in &model.tensors {
            *inv.counts_by_type.entry(tensor.kind).or_default() += 1;
            if let Some(block) = name
                .strip_prefix("blk.")
                .and_then(|s| s.split('.').next())
                .and_then(|i| i.parse::<u32>().ok())
            {
                inv.indexed_blocks.insert(block);
            }
            if name == exp::PLE_TENSOR {
                inv.ple = Some(name.clone());
            }
            if fused_patterns.iter().any(|k| name.contains(*k)) {
                inv.fused_tensors.push(name.clone());
            }
        }
        Ok(inv)
    }
}

pub fn read_q8_row(
    model: &ModelFile,
    name: &str,
    row: u64,
    scratch: &mut [u8],
    output: &mut [f32],
) -> io::Result<()> {
    let range = q8_rows_range(model, name, row, output.len(), 1)?;
    model.read_range(range, scratch)?;
    q8::decode(scratch, output)
}

/// Read a contiguous batch through the RAM cache and multiply its rows directly in Q8_0.
/// Row indices flatten all dimensions after the innermost GGUF dimension.
pub fn dot_cached_q8_rows(
    cache: &mut WeightCache<'_>,
    name: &str,
    first_row: u64,
    activations: &[f32],
    output: &mut [f32],
) -> io::Result<()> {
    let range = q8_rows_range(
        cache.model(),
        name,
        first_row,
        activations.len(),
        output.len(),
    )?;
    q8::dot_rows(cache.get_range(range)?, activations, output)
}

fn q8_rows_range(
    model: &ModelFile,
    name: &str,
    first_row: u64,
    width: usize,
    rows: usize,
) -> io::Result<FileRange> {
    let bad = || io::Error::new(io::ErrorKind::InvalidInput, "unsupported Q8 row request");
    let t = model.tensors.get(name).ok_or_else(bad)?;
    if t.kind != q8::GGML_TYPE || t.dims.first().copied() != Some(width as u64) || rows == 0 {
        return Err(bad());
    }
    let stride = q8::row_bytes(width)?;
    let offset = first_row.checked_mul(stride as u64).ok_or_else(bad)?;
    let size = stride.checked_mul(rows).ok_or_else(bad)?;
    model.tensor_range(t, offset, size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::fixture::*;

    #[test]
    fn requires_exp_metadata_and_preserves_legacy_inventory() {
        let fixture = Fixture::new();
        let mut model = fixture.open();
        let legacy = Inventory::from_file(&model).unwrap();
        assert_eq!(legacy.declared_blocks, None);
        assert_eq!(legacy.counts_by_type.get(&q8::GGML_TYPE), Some(&1));

        model.architecture = exp::ARCHITECTURE.to_owned();
        let error = Inventory::from_file(&model).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains(exp::BLOCK_COUNT_KEY));
    }

    #[test]
    fn cached_rows_use_checked_flattened_ranges() {
        let fixture = Fixture::new();
        let model = fixture.open();
        let mut cache = WeightCache::new(&model, 2 * q8::BLOCK_BYTES, 2 * q8::BLOCK_BYTES).unwrap();
        let a = [1.; q8::BLOCK_ELEMS];
        let mut out = [0.; 2];
        let mut scratch = [0; q8::BLOCK_BYTES];
        let mut decoded = [0.; q8::BLOCK_ELEMS];
        read_q8_row(&model, TENSOR, 2, &mut scratch, &mut decoded).unwrap();
        assert_eq!(decoded, [-1.; q8::BLOCK_ELEMS]);
        assert!(read_q8_row(&model, TENSOR, 2, &mut scratch[1..], &mut decoded).is_err());

        assert!(dot_cached_q8_rows(&mut cache, TENSOR, 2, &a, &mut out).is_err());
        assert!(dot_cached_q8_rows(&mut cache, TENSOR, u64::MAX, &a, &mut out).is_err());
        assert!(dot_cached_q8_rows(&mut cache, TENSOR, 0, &a, &mut [0.; 3]).is_err());
        assert_eq!(out, [0.; 2]);
        assert_eq!(cache.counters().misses, 0);
        dot_cached_q8_rows(&mut cache, TENSOR, 1, &a, &mut out).unwrap();
        assert_eq!(out, [64., -32.]);
        dot_cached_q8_rows(&mut cache, TENSOR, 1, &a, &mut out).unwrap();
        assert_eq!(cache.counters().hits, 1);
        assert_eq!(cache.read_counters().attempts, 1);
    }
}
