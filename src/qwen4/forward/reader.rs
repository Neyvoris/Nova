use crate::{
    gguf::{FileRange, ModelFile, Tensor, BF16, F32},
    pool::Pool,
    q8,
    weights::WeightCache,
};
use std::io;

use super::experts::{available_memory, RAM_RESERVE_BYTES};

#[cfg(feature = "cuda")]
use super::{
    cuda::{Backend, CudaOptions, CudaStats, Projection, WeightClass},
    exp, Expert,
};

pub(super) const CHUNK_BYTES: usize = 2 * 1024 * 1024;

pub(super) struct Reader<'a> {
    model: &'a ModelFile,
    /// Small float tensors decoded once (norm weights, kernels, biases).
    decoded: std::collections::HashMap<u64, Vec<f32>>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fused: Vec<f32>,
    cache: Option<WeightCache<'a>>,
    cache_slice: usize,
    scratch: Vec<u8>,
    parallel_output: bool,
    output_ram_limit: usize,
    output_ram_tried: bool,
    output_ram: Option<(FileRange, Vec<u8>)>,
    #[cfg(feature = "cuda")]
    cuda: Option<Backend>,
}

impl<'a> Reader<'a> {
    pub(super) fn new(model: &'a ModelFile, cache_bytes: usize) -> io::Result<Self> {
        let cache_slice = cache_bytes.min(CHUNK_BYTES);
        let cache = (cache_slice > 0)
            .then(|| WeightCache::new(model, cache_bytes, cache_slice))
            .transpose()?;
        Ok(Self {
            model,
            decoded: std::collections::HashMap::new(),
            fused: Vec::new(),
            cache,
            cache_slice,
            scratch: Vec::new(),
            parallel_output: std::env::var("NOVA_PARALLEL_OUTPUT").is_ok_and(|value| value == "1"),
            output_ram_limit: std::env::var("NOVA_OUTPUT_RAM_MIB")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .and_then(|mib| mib.checked_mul(1024 * 1024))
                .unwrap_or(0),
            output_ram_tried: false,
            output_ram: None,
            #[cfg(feature = "cuda")]
            cuda: None,
        })
    }

    #[cfg(feature = "cuda")]
    pub(super) fn enable_cuda(
        &mut self,
        options: CudaOptions,
        max_columns: usize,
        max_rows: usize,
    ) -> io::Result<()> {
        let output_bytes = self
            .tensor("output.weight")?
            .bytes
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or_else(bad_range)?;
        self.cuda = Some(Backend::new(options, output_bytes, max_columns, max_rows)?);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(super) fn cuda_stats(&self) -> Option<CudaStats> {
        self.cuda.as_ref().map(Backend::stats)
    }

    /// Cheap per-token count of whole experts committed to VRAM.
    #[cfg(feature = "cuda")]
    pub(super) fn cuda_complete_experts(&self) -> usize {
        self.cuda.as_ref().map_or(0, Backend::committed_experts)
    }

    pub(super) fn begin_prefill(&mut self, tile_tokens: usize, rows: usize) {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            cuda.begin_prefill(tile_tokens, rows);
        }
        let _ = (tile_tokens, rows);
    }

    pub(super) fn end_prefill(&mut self) {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            cuda.end_prefill();
        }
    }

    /// r10.5: a prompt tile call ran out of VRAM before it wrote anything.
    /// With the VRAM fallback on, CUDA stays usable (the prompt is rewound
    /// and retried); any other error still turns the GPU off.
    #[cfg(feature = "cuda")]
    fn drop_cuda_unless_oom(&mut self, error: &io::Error) {
        if error.kind() != io::ErrorKind::OutOfMemory || !super::cuda::prefill_fallback_enabled() {
            self.cuda = None;
        }
    }

    /// r10.5: close a prompt that failed (scratch back, allocations resumed).
    pub(super) fn abort_prefill(&mut self) {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            cuda.abort_prefill();
        }
    }

    /// r10.5: free VRAM above the reserve (None without a GPU).
    pub(super) fn vram_above_reserve(&self) -> Option<i64> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &self.cuda {
            return cuda.free_above_reserve();
        }
        None
    }

    /// r10.5: free routed experts and the prompt scratch before a retry.
    pub(super) fn prefill_relieve(&mut self, want_above_reserve: usize) {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            cuda.prefill_relieve(want_above_reserve);
        }
        let _ = want_above_reserve;
    }

    /// r10.5: allocations of the next tile may go down to the reserve floor.
    pub(super) fn prefill_floor(&mut self, on: bool) -> bool {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.set_floor(on);
        }
        let _ = on;
        false
    }

    /// r10.5 preflight: make every fixed GPU matrix a prompt tile uses
    /// resident before the tile changes state. Ok(true) without a GPU or
    /// when all fit; Ok(false) names nothing changed in the sequence.
    pub(super) fn preflight_prefill_gpu(&mut self) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if self.cuda.is_some() {
            for block in 0..exp::BLOCK_COUNT {
                let mut names: Vec<String> = Vec::with_capacity(20);
                for part in ["attn", "ffn"] {
                    for kind in ["norm", "down_inject", "up"] {
                        names.push(format!("hc_{part}_{kind}.weight"));
                    }
                }
                let specific: &[&str] = if exp::full_attention(block) {
                    &[
                        "attn_q.weight",
                        "attn_k.weight",
                        "attn_v.weight",
                        "indexer.k_proj.weight",
                        "indexer.q_proj.weight",
                        "attn_output.weight",
                    ]
                } else {
                    &[
                        "attn_qkv_gate.weight",
                        "ssm_beta_alpha.weight",
                        "ssm_conv1d.weight",
                        "ssm_a",
                        "ssm_dt.bias",
                        "ssm_norm.weight",
                        "ssm_out.weight",
                    ]
                };
                names.extend(specific.iter().map(|name| (*name).to_string()));
                names.extend(
                    [
                        "ffn_gate_inp.weight",
                        "ffn_gate_inp_shexp.weight",
                        "ffn_gate_shexp.weight",
                        "ffn_up_shexp.weight",
                        "ffn_down_shexp.weight",
                    ]
                    .iter()
                    .map(|name| (*name).to_string()),
                );
                let mut requests = Vec::with_capacity(names.len());
                for name in &names {
                    requests.push(projection(self.model, self.layer(block, name)?, None)?);
                }
                let cuda = self.cuda.as_mut().expect("checked above");
                let fits = cuda.ensure_prefill(self.model, &requests, &mut self.scratch);
                if !fits.inspect_err(|error| self.drop_cuda_unless_oom(error))? {
                    eprintln!("cuda vram: prompt preflight: block {block} weights do not fit in VRAM");
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn begin_token(&mut self) {
        if let Some(cuda) = &mut self.cuda {
            cuda.begin_token();
        }
    }

    pub(super) fn model(&self) -> &'a ModelFile {
        self.model
    }

    /// Whether the CUDA backend is active (always false without the feature).
    pub(super) fn has_gpu(&self) -> bool {
        #[cfg(feature = "cuda")]
        return self.cuda.is_some();
        #[cfg(not(feature = "cuda"))]
        false
    }

    pub(super) fn weight_cache_counters(&self) -> Option<crate::weights::Counters> {
        self.cache.as_ref().map(WeightCache::counters)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn attention_gpu(
        &mut self,
        keys: &[f32],
        values: &[f32],
        selection: &[usize],
        query_gate: &[f32],
        output: &mut [f32],
    ) -> bool {
        self.cuda.as_mut().is_some_and(|cuda| {
            cuda.try_attention(keys, values, selection, query_gate, output)
        })
    }

    /// Queue VRAM-resident experts on the GPU. Returns the launched mask.
    pub(super) fn launch_experts(
        &mut self,
        requests: &[[FileRange; 3]],
        middle: usize,
        input: &[f32],
    ) -> io::Result<u32> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.launch_experts(requests, middle, input).inspect_err(|_| {
                self.cuda = None;
            });
        }
        let _ = (requests, middle, input);
        Ok(0)
    }

    /// Wait for `launch_experts`; returns the number of expert outputs written.
    pub(super) fn wait_experts(&mut self, output: &mut [f32]) -> io::Result<usize> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.wait_experts(output).inspect_err(|_| {
                self.cuda = None;
            });
        }
        let _ = output;
        Ok(0)
    }

    /// Round 9: queue several lanes' VRAM-resident experts in one launch.
    /// Writes one launched mask per lane (all zero without CUDA).
    pub(super) fn launch_experts_lanes(
        &mut self,
        requests: &[Vec<[FileRange; 3]>],
        middle: usize,
        inputs: &[f32],
        masks: &mut Vec<u32>,
    ) -> io::Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.launch_experts_lanes(requests, middle, inputs, masks).inspect_err(|_| {
                self.cuda = None;
            });
        }
        let _ = (middle, inputs);
        masks.clear();
        masks.resize(requests.len(), 0);
        Ok(())
    }

    /// Round 9: reserve snapshot VRAM for the verify path up front.
    pub(super) fn reserve_snapshots(&mut self, count: usize) -> io::Result<usize> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.reserve_snapshots(count);
        }
        let _ = count;
        Ok(0)
    }

    /// Round 9: reserve `count` snapshot buffers for a GPU DeltaNet block.
    pub(super) fn ensure_snapshots(&mut self, block: u32, count: usize) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.ensure_snapshots(block, count).inspect_err(|_| self.cuda = None);
        }
        let _ = (block, count);
        Ok(false)
    }

    /// Round 9: snapshot a GPU DeltaNet state into lane slot `slot`.
    pub(super) fn delta_snapshot(&mut self, block: u32, slot: usize) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.delta_snapshot(block, slot).inspect_err(|_| self.cuda = None);
        }
        let _ = (block, slot);
        Ok(false)
    }

    /// Round 9: restore a GPU DeltaNet state from lane slot `slot`.
    pub(super) fn delta_restore(&mut self, block: u32, slot: usize) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.delta_restore(block, slot).inspect_err(|_| self.cuda = None);
        }
        let _ = (block, slot);
        Ok(false)
    }

    /// Round 9: VRAM bytes held by speculative DeltaNet snapshots.
    pub(super) fn reserve_journal(&mut self, block: u32) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.reserve_journal(block);
        }
        let _ = block;
        Ok(false)
    }

    /// Round 10: the CUDA backend, for the DFlash 2 drafter.
    #[cfg(feature = "cuda")]
    pub(super) fn backend(&mut self) -> Option<&mut Backend> {
        self.cuda.as_mut()
    }

    /// Round 10: rows of the last GPU tile's attention-side mixer output.
    pub(super) fn tile_hidden_gpu(&mut self, tokens: usize, first: usize, count: usize, out: &mut [f32]) -> io::Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.tile_hidden(tokens, first, count, out).inspect_err(|_| self.cuda = None);
        }
        let _ = (tokens, first, count, out);
        Err(io::Error::other("tile hidden rows need CUDA"))
    }

    /// Round 10: the attention-side mixer output of the last fused GPU
    /// mixer + DeltaNet call.
    pub(super) fn mixer_hidden_gpu(&mut self, out: &mut [f32]) -> io::Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.mixer_hidden(out).inspect_err(|_| self.cuda = None);
        }
        let _ = out;
        Err(io::Error::other("mixer hidden needs CUDA"))
    }

    pub(super) fn replay_delta(&mut self, block: u32, cursor: usize, tokens: usize, eps: f32) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if self.cuda.is_some() {
            let requests = ["ssm_conv1d.weight", "ssm_a", "ssm_dt.bias", "ssm_norm.weight"]
                .map(|name| projection(self.model, self.layer(block, name)?, None));
            let [a,b,c,d] = requests;
            let requests = [a?,b?,c?,d?];
            return self.cuda.as_mut().expect("checked above").replay_delta(
                self.model, block, cursor, tokens, &requests, eps, &mut self.scratch);
        }
        let _ = (block,cursor,tokens,eps);
        Ok(false)
    }

    pub(super) fn snapshot_bytes(&self) -> usize {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &self.cuda {
            return cuda.snapshot_bytes();
        }
        0
    }

    /// Round 9: free the speculative DeltaNet snapshots.
    pub(super) fn drop_snapshots(&mut self) {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            cuda.drop_snapshots();
        }
    }

    /// Round 9: output head for several lanes in one pass over the weights
    /// (exact warp GEMM, same per-lane sums as the single-token GPU matvec).
    /// False when the head is not on the GPU; the caller then runs `output`
    /// once per lane.
    pub(super) fn output_lanes(&mut self, inputs: &[f32], lanes: usize, logits: &mut [f32]) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if self.cuda.is_some() && std::env::var("NOVA_LANE_OUTPUT").map_or(true, |v| v != "0") {
            let tensor = self.tensor("output.weight")?;
            if lanes == 0 || inputs.len() % lanes != 0 || logits.len() % lanes != 0 {
                return Ok(false);
            }
            let columns = inputs.len() / lanes;
            let rows = logits.len() / lanes;
            if tensor.dims.first() != Some(&(columns as u64)) {
                return Ok(false);
            }
            let stride = if tensor.kind == q8::GGML_TYPE {
                q8::row_bytes(columns)?
            } else {
                columns * float_bytes(tensor.kind)?
            };
            let range = self.model.tensor_range(tensor, 0, rows * stride)?;
            let request = Projection { tensor, start: 0, range, class: WeightClass::Output };
            let started = std::time::Instant::now();
            let cuda = self.cuda.as_mut().expect("checked above");
            return match cuda.project_lanes(self.model, request, inputs, lanes, logits, &mut self.scratch) {
                Ok(done) => {
                    if done {
                        self.output_ram = None;
                        crate::profile::add(crate::profile::Phase::GpuMatvec, started);
                    }
                    Ok(done)
                }
                Err(error) => {
                    self.cuda = None;
                    Err(error)
                }
            };
        }
        let _ = (inputs, lanes, logits);
        Ok(false)
    }

    /// True when all three matrices of an expert are resident in VRAM.
    pub(super) fn expert_resident(&self, ranges: &[FileRange; 3]) -> bool {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &self.cuda {
            return cuda.has_expert(ranges);
        }
        let _ = ranges;
        false
    }

    /// Round 8 hot placement: switch the GPU expert cache to caller-driven
    /// placement. False when there is no CUDA backend.
    pub(super) fn set_hot_placement(&mut self, on: bool) -> bool {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            cuda.hot_placement = on;
            return true;
        }
        let _ = on;
        false
    }

    /// Drop a resident expert from VRAM (hot placement eviction).
    pub(super) fn evict_expert(&mut self, ranges: &[FileRange; 3]) -> bool {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.evict_expert(ranges);
        }
        let _ = ranges;
        false
    }

    /// Move an expert RAM is evicting into VRAM; true when it is resident now.
    pub(super) fn victim_upload(&mut self, ranges: &[FileRange; 3], bytes: [&[u8]; 3]) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.victim_upload(ranges, bytes).inspect_err(|_| {
                self.cuda = None;
            });
        }
        let _ = (ranges, bytes);
        Ok(false)
    }

    /// `victim_upload` with the copy left running (see `Backend::victim_upload_async`).
    /// The host bytes must stay untouched until `finish_uploads`.
    pub(super) fn victim_upload_async(
        &mut self,
        ranges: &[FileRange; 3],
        bytes: [&[u8]; 3],
    ) -> io::Result<super::VictimUpload> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.victim_upload_async(ranges, bytes).inspect_err(|_| {
                self.cuda = None;
            });
        }
        let _ = (ranges, bytes);
        Ok(super::VictimUpload::Rejected)
    }

    /// Make queued victim uploads resident (waits for their copies).
    pub(super) fn finish_uploads(&mut self) -> io::Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.finish_uploads().inspect_err(|_| {
                self.cuda = None;
            });
        }
        Ok(())
    }

    /// Offer an expert computed on the CPU for VRAM promotion.
    pub(super) fn promote_expert(&mut self, ranges: &[FileRange; 3], bytes: [&[u8]; 3]) -> io::Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.promote_expert(ranges, bytes).inspect_err(|_| {
                self.cuda = None;
            });
        }
        let _ = (ranges, bytes);
        Ok(())
    }

    pub(super) fn tensor(&self, name: &str) -> io::Result<&'a Tensor> {
        self.model
            .tensors
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("missing {name}")))
    }

    pub(super) fn layer(&self, block: u32, name: &str) -> io::Result<&'a Tensor> {
        self.tensor(&format!("blk.{block}.{name}"))
    }

    pub(super) fn project_layer(
        &mut self,
        block: u32,
        name: &str,
        input: &[f32],
        out: &mut [f32],
    ) -> io::Result<()> {
        self.project(self.layer(block, name)?, 0, input, out)
    }

    pub(super) fn layer_values(
        &mut self,
        block: u32,
        name: &str,
        out: &mut [f32],
    ) -> io::Result<()> {
        self.values(self.layer(block, name)?, out)
    }

    pub(super) fn values(&mut self, tensor: &Tensor, out: &mut [f32]) -> io::Result<()> {
        let _timer = Timer(std::time::Instant::now(), crate::profile::Phase::Values);
        crate::profile::count(crate::profile::Phase::Values);
        if let Some(values) = self.decoded.get(&tensor.offset) {
            if values.len() != out.len() {
                return Err(bad_range());
            }
            out.copy_from_slice(values);
            return Ok(());
        }
        let element_bytes = float_bytes(tensor.kind)?;
        let size = out.len().checked_mul(element_bytes).ok_or_else(bad_range)?;
        if tensor.bytes != Some(size as u64) || size > CHUNK_BYTES {
            return Err(bad_range());
        }
        let range = self.model.tensor_range(tensor, 0, size)?;
        let bytes = direct_read(self.model, range, &mut self.scratch)?;
        for (dst, src) in out.iter_mut().zip(bytes.chunks_exact(element_bytes)) {
            *dst = float_at(src);
        }
        self.decoded.insert(tensor.offset, out.to_vec());
        Ok(())
    }

    pub(super) fn embedding(&mut self, name: &str, row: u64, out: &mut [f32]) -> io::Result<()> {
        let tensor = self.tensor(name)?;
        if tensor.kind != q8::GGML_TYPE || tensor.dims.first() != Some(&(out.len() as u64)) {
            return Err(bad_range());
        }
        let stride = q8::row_bytes(out.len())?;
        let start = row.checked_mul(stride as u64).ok_or_else(bad_range)?;
        let range = self.model.tensor_range(tensor, start, stride)?;
        q8::decode(self.read(range, true)?, out)
    }

    /// File offsets and the row size of Q8 embedding rows of `name`, for
    /// reads issued elsewhere (the PLE row prefetcher).
    pub(super) fn embedding_offsets(
        &self,
        name: &str,
        rows: &[u64],
        width: usize,
    ) -> io::Result<(Vec<u64>, usize)> {
        let tensor = self.tensor(name)?;
        if tensor.kind != q8::GGML_TYPE || tensor.dims.first() != Some(&(width as u64)) {
            return Err(bad_range());
        }
        let stride = q8::row_bytes(width)?;
        let offsets = rows
            .iter()
            .map(|&row| {
                let start = row.checked_mul(stride as u64).ok_or_else(bad_range)?;
                Ok(self.model.tensor_range(tensor, start, stride)?.offset())
            })
            .collect::<io::Result<Vec<_>>>()?;
        Ok((offsets, stride))
    }

    pub(super) fn model_path(&self) -> std::path::PathBuf {
        self.model.path().to_path_buf()
    }

    /// Decode many Q8 embedding rows of `name` into `out` (rows.len() x
    /// width), issuing the small random reads from many threads at once so
    /// the SSD sees a deep queue instead of one read at a time.
    pub(super) fn embeddings_parallel(
        &self,
        name: &str,
        rows: &[u64],
        width: usize,
        out: &mut [f32],
    ) -> io::Result<()> {
        const THREADS: usize = 32;
        let tensor = self.tensor(name)?;
        if tensor.kind != q8::GGML_TYPE
            || tensor.dims.first() != Some(&(width as u64))
            || out.len() != rows.len() * width
        {
            return Err(bad_range());
        }
        let stride = q8::row_bytes(width)?;
        let model = self.model;
        let per = rows.len().div_ceil(THREADS).max(1);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (rows, out) in rows.chunks(per).zip(out.chunks_mut(per * width)) {
                handles.push(scope.spawn(move || -> io::Result<()> {
                    // Own handle per thread: Windows serializes I/O on one
                    // synchronous handle, which would undo the parallelism.
                    let file = std::fs::File::open(model.path())?;
                    let mut bytes = vec![0u8; stride];
                    for (&row, dst) in rows.iter().zip(out.chunks_exact_mut(width)) {
                        let start = row.checked_mul(stride as u64).ok_or_else(bad_range)?;
                        let range = model.tensor_range(tensor, start, stride)?;
                        read_exact_at(&file, range.offset(), &mut bytes)?;
                        q8::decode(&bytes, dst)?;
                    }
                    Ok(())
                }));
            }
            handles
                .into_iter()
                .try_for_each(|handle| handle.join().map_err(|_| io::Error::other("PLE read panicked"))?)
        })
    }

    pub(super) fn project(
        &mut self,
        tensor: &Tensor,
        first_row: usize,
        input: &[f32],
        out: &mut [f32],
    ) -> io::Result<()> {
        self.project_rows(tensor, first_row, input, out, true, None)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn project_resident_experts(
        &mut self,
        weights: &Expert<'_>,
        indices: &[usize],
        middle: usize,
        input: &[f32],
        output: &mut [f32],
    ) -> io::Result<u8> {
        let Some(cuda) = &mut self.cuda else {
            return Ok(0);
        };
        if [weights.gate, weights.up, weights.down]
            .iter()
            .any(|tensor| tensor.kind != q8::GGML_TYPE)
        {
            return Ok(0);
        }

        let model = self.model;
        let width = input.len();
        let ranges = |index| {
            Ok([
                q8_expert_range(model, weights.gate, index, width, middle)?,
                q8_expert_range(model, weights.up, index, width, middle)?,
                q8_expert_range(model, weights.down, index, middle, width)?,
            ])
        };
        match cuda.project_resident_experts(indices, ranges, middle, input, output) {
            Ok(mask) => Ok(mask),
            Err(error) => {
                self.cuda = None;
                Err(error)
            }
        }
    }

    /// Project several whole matrices that share `input`. On CUDA this is a
    /// single round trip; otherwise each matrix is projected in turn.
    pub(super) fn project_fused(
        &mut self,
        tensors: &[&Tensor],
        input: &[f32],
        outputs: &mut [&mut [f32]],
    ) -> io::Result<()> {
        if tensors.len() != outputs.len() {
            return Err(bad_range());
        }
        #[cfg(feature = "cuda")]
        if self.cuda.is_some() {
            let mut requests = Vec::with_capacity(tensors.len());
            let mut total = 0;
            for (tensor, out) in tensors.iter().zip(outputs.iter()) {
                let stride = row_stride(tensor, input.len())?;
                let size = out.len().checked_mul(stride).ok_or_else(bad_range)?;
                requests.push(Projection {
                    tensor,
                    start: 0,
                    range: self.model.tensor_range(tensor, 0, size)?,
                    class: WeightClass::Dense,
                });
                total += out.len();
            }
            self.fused.resize(total, 0.0);
            let cuda = self.cuda.as_mut().expect("checked above");
            match cuda.project_many(self.model, &requests, input, &mut self.fused, &mut self.scratch) {
                Ok(true) => {
                    let mut at = 0;
                    for out in outputs.iter_mut() {
                        out.copy_from_slice(&self.fused[at..at + out.len()]);
                        at += out.len();
                    }
                    return Ok(());
                }
                Ok(false) => {}
                Err(error) => {
                    self.cuda = None;
                    return Err(error);
                }
            }
        }
        for (tensor, out) in tensors.iter().zip(outputs.iter_mut()) {
            self.project(tensor, 0, input, out)?;
        }
        Ok(())
    }

    /// Attention-side mixer plus DeltaNet block on the GPU in one round trip.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mixer_delta_gpu(
        &mut self,
        block: u32,
        cursor: usize,
        eps: f32,
        streams: &[f32],
        output: &mut [f32],
        inject: &mut [f32],
    ) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if self.cuda.is_some() {
            let mixer = [
                projection(self.model, self.layer(block, "hc_attn_norm.weight")?, None)?,
                projection(self.model, self.layer(block, "hc_attn_down_inject.weight")?, None)?,
                projection(self.model, self.layer(block, "hc_attn_up.weight")?, None)?,
            ];
            let names = [
                "attn_qkv_gate.weight",
                "ssm_beta_alpha.weight",
                "ssm_conv1d.weight",
                "ssm_a",
                "ssm_dt.bias",
                "ssm_norm.weight",
                "ssm_out.weight",
            ];
            let mut delta = Vec::with_capacity(names.len());
            for name in names {
                delta.push(projection(self.model, self.layer(block, name)?, None)?);
            }
            let delta: [Projection<'_>; 7] = delta.try_into().map_err(|_| bad_range())?;
            let cuda = self.cuda.as_mut().expect("checked above");
            let result = cuda.mixer_delta(
                self.model,
                &mixer,
                &delta,
                block,
                cursor,
                eps,
                streams,
                output,
                inject,
                &mut self.scratch,
            );
            return result.inspect_err(|_| self.cuda = None);
        }
        let _ = (block, cursor, eps, streams, output, inject);
        Ok(false)
    }

    /// Mixer (`part` is "attn" or "ffn") for a prompt tile of `tokens` tokens.
    /// Returns false when the GPU path is unavailable; nothing is written then.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mixer_tile_gpu(
        &mut self,
        block: u32,
        part: &str,
        tokens: usize,
        eps: f32,
        streams: &[f32],
        hidden: &mut [f32],
        inject: &mut [f32],
    ) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if self.cuda.is_some() {
            let mixer = self.mixer_projections(block, part)?;
            let cuda = self.cuda.as_mut().expect("checked above");
            let result = cuda.mixer_tile(
                self.model, &mixer, tokens, eps, streams, hidden, inject, &mut self.scratch,
            );
            return result.inspect_err(|error| self.drop_cuda_unless_oom(error));
        }
        let _ = (block, part, tokens, eps, streams, hidden, inject);
        Ok(false)
    }

    /// A DeltaNet layer's attention side and FFN mixer for a prompt tile.
    /// `streams` is updated in place; `hidden` and `inject` get the FFN input.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn delta_tile_gpu(
        &mut self,
        block: u32,
        cursor: usize,
        tokens: usize,
        eps: f32,
        streams: &mut [f32],
        hidden: &mut [f32],
        inject: &mut [f32],
        verify: bool,
    ) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if self.cuda.is_some() {
            let attn = self.mixer_projections(block, "attn")?;
            let ffn = self.mixer_projections(block, "ffn")?;
            let names = [
                "attn_qkv_gate.weight",
                "ssm_beta_alpha.weight",
                "ssm_conv1d.weight",
                "ssm_a",
                "ssm_dt.bias",
                "ssm_norm.weight",
                "ssm_out.weight",
            ];
            let mut delta = Vec::with_capacity(names.len());
            for name in names {
                delta.push(projection(self.model, self.layer(block, name)?, None)?);
            }
            let delta: [Projection<'_>; 7] = delta.try_into().map_err(|_| bad_range())?;
            let cuda = self.cuda.as_mut().expect("checked above");
            let result = cuda.delta_tile(
                self.model, &attn, &delta, &ffn, block, cursor, tokens, eps, streams, hidden,
                inject, &mut self.scratch, verify,
            );
            return result.inspect_err(|error| self.drop_cuda_unless_oom(error));
        }
        let _ = (block, cursor, tokens, eps, streams, hidden, inject, verify);
        Ok(false)
    }

    /// Router logits (tokens x 256), shared-expert gate input (tokens) and
    /// shared-expert output (tokens x 2048) for a tile of FFN inputs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ffn_tile_gpu(
        &mut self,
        block: u32,
        tokens: usize,
        input: &[f32],
        logits: &mut [f32],
        shared_gate: &mut [f32],
        shared_out: &mut [f32],
    ) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if self.cuda.is_some() {
            let names = [
                "ffn_gate_inp.weight",
                "ffn_gate_inp_shexp.weight",
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ];
            let mut requests = Vec::with_capacity(names.len());
            for name in names {
                requests.push(projection(self.model, self.layer(block, name)?, None)?);
            }
            let requests: [Projection<'_>; 5] = requests.try_into().map_err(|_| bad_range())?;
            let router_rows = exp::EXPERT_COUNT as usize;
            let middle = exp::SHARED_EXPERT_WIDTH as usize;
            let cuda = self.cuda.as_mut().expect("checked above");
            let result = cuda.ffn_tile(
                self.model, &requests, router_rows, middle, tokens, input, logits, shared_gate,
                shared_out, &mut self.scratch,
            );
            return result.inspect_err(|error| self.drop_cuda_unless_oom(error));
        }
        let _ = (block, tokens, input, logits, shared_gate, shared_out);
        Ok(false)
    }

    /// Whole matrices over a prompt tile; each token's output row holds every
    /// matrix's rows in order. Returns false when the GPU path is unavailable.
    pub(super) fn project_tile_gpu(
        &mut self,
        tensors: &[&Tensor],
        tokens: usize,
        input: &[f32],
        output: &mut [f32],
    ) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if self.cuda.is_some() {
            let mut requests = Vec::with_capacity(tensors.len());
            for tensor in tensors {
                requests.push(projection(self.model, tensor, None)?);
            }
            let cuda = self.cuda.as_mut().expect("checked above");
            let result =
                cuda.project_tile(self.model, &requests, tokens, input, output, &mut self.scratch);
            return result.inspect_err(|error| self.drop_cuda_unless_oom(error));
        }
        let _ = (tensors, tokens, input, output);
        Ok(false)
    }

    /// Page-lock a host allocation for direct GPU DMA (`bytes` 0 unlocks).
    pub(super) fn pin_host(&mut self, host: *mut u8, bytes: usize) -> bool {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.host_register(host, bytes);
        }
        let _ = (host, bytes);
        false
    }

    /// Resident prompt tile mode (0 off, 1 on for `tokens`, 2 host changed).
    /// Returns false when there is no GPU.
    pub(super) fn resident_gpu(&mut self, tokens: usize, mode: i32) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            cuda.resident(tokens, mode)?;
            return Ok(true);
        }
        let _ = (tokens, mode);
        Ok(false)
    }

    /// Tile GEMMs that match the per-token GPU matvec exactly while on.
    /// Returns false when there is no GPU.
    pub(super) fn exact_gemm_gpu(&mut self, on: bool) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            cuda.exact_gemm(on)?;
            return Ok(true);
        }
        let _ = on;
        Ok(false)
    }

    /// Copy the resident device streams to `streams` (tokens x 8192).
    pub(super) fn streams_download_gpu(&mut self, tokens: usize, streams: &mut [f32]) -> io::Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.streams_download(tokens, streams);
        }
        let _ = (tokens, streams);
        Err(io::Error::other("resident streams need the GPU"))
    }

    /// streams += branch * inject on the resident device streams.
    pub(super) fn residual_tile_gpu(
        &mut self,
        tokens: usize,
        branch: &[f32],
        inject: &[f32],
    ) -> io::Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.residual_tile(tokens, branch, inject);
        }
        let _ = (tokens, branch, inject);
        Err(io::Error::other("resident residual needs the GPU"))
    }

    /// Routed experts for a prompt tile on the GPU. `groups` holds, per
    /// expert, its gate/up/down host pointers and its run of uses; `lanes[u]`
    /// is the token of use `u`. Returns false when the GPU is unavailable.
    pub(super) fn experts_tile_gpu(
        &mut self,
        tokens: usize,
        input: &[f32],
        groups: &[([*const u8; 3], u32, u32)],
        lanes: &[u32],
        mix: Option<(&[f32], &[u32], usize)>,
        staged: Option<&[u32]>,
        output: &mut [f32],
    ) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            let native: Vec<super::cuda::ExpertTileGroup> = groups
                .iter()
                .map(|&([gate, up, down], first, count)| super::cuda::ExpertTileGroup {
                    gate,
                    up,
                    down,
                    first,
                    count,
                })
                .collect();
            let result = cuda.experts_tile(
                tokens,
                input,
                &native,
                lanes,
                super::experts::MATRIX_BYTES,
                mix,
                staged,
                output,
            );
            return result.inspect_err(|error| self.drop_cuda_unless_oom(error));
        }
        let _ = (tokens, input, groups, lanes, mix, staged, output);
        Ok(false)
    }

    /// Start uploading expert matrices into the GPU stage area of `capacity`
    /// experts; the host memory must not change until `stage_wait_gpu`.
    pub(super) fn expert_stage_gpu(&mut self, matrices: &[[*const u8; 3]], capacity: usize) -> bool {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            let native: Vec<super::cuda::ExpertTileGroup> = matrices
                .iter()
                .map(|&[gate, up, down]| super::cuda::ExpertTileGroup {
                    gate,
                    up,
                    down,
                    first: 0,
                    count: 1,
                })
                .collect();
            return cuda.expert_stage(&native, capacity);
        }
        let _ = (matrices, capacity);
        false
    }

    /// Wait for the uploads started by `expert_stage_gpu`.
    pub(super) fn stage_wait_gpu(&mut self, release: bool) -> io::Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.stage_wait(release).inspect_err(|_| self.cuda = None);
        }
        let _ = release;
        Ok(())
    }

    /// Sparse attention and `attn_output` for a prompt tile (see
    /// `Backend::attention_tile`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention_tile_gpu(
        &mut self,
        block: u32,
        tokens: usize,
        keys: &[f32],
        values: &[f32],
        query_gate: &[f32],
        selection: &[u32],
        counts: &[u32],
        output: &mut [f32],
    ) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if self.cuda.is_some() {
            let out = projection(self.model, self.layer(block, "attn_output.weight")?, None)?;
            let cuda = self.cuda.as_mut().expect("checked above");
            let result = cuda.attention_tile(
                self.model, &out, tokens, keys, values, query_gate, selection, counts, output,
                &mut self.scratch,
            );
            return result.inspect_err(|error| self.drop_cuda_unless_oom(error));
        }
        let _ = (block, tokens, keys, values, query_gate, selection, counts, output);
        Ok(false)
    }

    #[cfg(feature = "cuda")]
    fn mixer_projections(&self, block: u32, part: &str) -> io::Result<[Projection<'a>; 3]> {
        Ok([
            projection(self.model, self.layer(block, &format!("hc_{part}_norm.weight"))?, None)?,
            projection(self.model, self.layer(block, &format!("hc_{part}_down_inject.weight"))?, None)?,
            projection(self.model, self.layer(block, &format!("hc_{part}_up.weight"))?, None)?,
        ])
    }

    /// Mixer plus whole-matrix projections of its hidden output in one round
    /// trip. `output` receives hidden, inject and the projections in order.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mixer_many_gpu(
        &mut self,
        norm: &Tensor,
        down: &Tensor,
        up: &Tensor,
        down_rows: usize,
        eps: f32,
        tensors: &[&Tensor],
        streams: &[f32],
        output: &mut [f32],
    ) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if self.cuda.is_some() {
            let mixer = [
                projection(self.model, norm, None)?,
                projection(self.model, down, Some(down_rows))?,
                projection(self.model, up, None)?,
            ];
            let mut requests = Vec::with_capacity(tensors.len());
            for tensor in tensors {
                requests.push(projection(self.model, tensor, None)?);
            }
            let cuda = self.cuda.as_mut().expect("checked above");
            let result = cuda.mixer_many(
                self.model,
                &mixer,
                down_rows,
                eps,
                &requests,
                streams,
                output,
                &mut self.scratch,
            );
            return result.inspect_err(|_| self.cuda = None);
        }
        let _ = (norm, down, up, down_rows, eps, tensors, streams, output);
        Ok(false)
    }

    /// Run a whole DeltaNet block on the GPU when possible.
    pub(super) fn delta_gpu(
        &mut self,
        block: u32,
        cursor: usize,
        eps: f32,
        input: &[f32],
        output: &mut [f32],
    ) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if self.cuda.is_some() {
            let names = [
                "attn_qkv_gate.weight",
                "ssm_beta_alpha.weight",
                "ssm_conv1d.weight",
                "ssm_a",
                "ssm_dt.bias",
                "ssm_norm.weight",
                "ssm_out.weight",
            ];
            let mut requests = Vec::with_capacity(names.len());
            for name in names {
                requests.push(projection(self.model, self.layer(block, name)?, None)?);
            }
            let requests: [Projection<'_>; 7] =
                requests.try_into().map_err(|_| bad_range())?;
            let cuda = self.cuda.as_mut().expect("checked above");
            let result = cuda.delta(
                self.model,
                block,
                &requests,
                cursor,
                eps,
                input,
                output,
                &mut self.scratch,
            );
            return result.inspect_err(|_| self.cuda = None);
        }
        let _ = (block, cursor, eps, input, output);
        Ok(false)
    }

    /// Zero GPU-resident sequence state.
    /// GPU-resident DeltaNet state of `block`, for a chat snapshot.
    pub(super) fn read_gpu_state(&mut self, block: u32) -> io::Result<Option<Vec<u8>>> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.read_state(block);
        }
        let _ = block;
        Ok(None)
    }

    /// Restores a GPU DeltaNet state; false when CUDA cannot hold it.
    pub(super) fn write_gpu_state(&mut self, block: u32, bytes: &[u8]) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.write_state(block, bytes);
        }
        let _ = (block, bytes);
        Ok(false)
    }

    pub(super) fn reset_gpu_state(&mut self) -> io::Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            return cuda.reset_states().inspect_err(|_| self.cuda = None);
        }
        Ok(())
    }

    /// Run a hyper-connection mixer on the GPU when possible.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mixer_gpu(
        &mut self,
        norm: &Tensor,
        down: &Tensor,
        up: &Tensor,
        down_rows: usize,
        eps: f32,
        streams: &[f32],
        hidden: &mut [f32],
        inject: &mut [f32],
    ) -> io::Result<bool> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            let requests = [
                projection(self.model, norm, None)?,
                projection(self.model, down, Some(down_rows))?,
                projection(self.model, up, None)?,
            ];
            let result = cuda.mixer(
                self.model,
                requests,
                down_rows,
                eps,
                streams,
                hidden,
                inject,
                &mut self.scratch,
            );
            return result.inspect_err(|_| self.cuda = None);
        }
        let _ = (norm, down, up, down_rows, eps, streams, hidden, inject);
        Ok(false)
    }

    pub(super) fn output(
        &mut self,
        pool: &Pool,
        input: &[f32],
        logits: &mut [f32],
    ) -> io::Result<()> {
        // The large output projection has a sequential access pattern and would evict hot weights.
        let pool = self.parallel_output.then_some(pool);
        self.project_rows(
            self.tensor("output.weight")?,
            0,
            input,
            logits,
            false,
            pool,
        )
    }

    pub(super) fn output_ram_bytes(&self) -> usize {
        self.output_ram.as_ref().map_or(0, |(_, bytes)| bytes.len())
    }

    fn output_ram_weights(
        &mut self,
        tensor: &Tensor,
        start: u64,
        range: FileRange,
        available: Option<usize>,
    ) -> io::Result<Option<&[u8]>> {
        if available.is_some_and(|free| free < RAM_RESERVE_BYTES) {
            self.output_ram = None;
        }
        if !self.output_ram_tried && range.len() <= self.output_ram_limit {
            self.output_ram_tried = true;
            if available.is_some_and(|free| free.saturating_sub(RAM_RESERVE_BYTES) >= range.len()) {
                let mut bytes = Vec::new();
                if bytes.try_reserve_exact(range.len()).is_ok() {
                    bytes.resize(range.len(), 0);
                    let _read = Timer(std::time::Instant::now(), crate::profile::Phase::OutputRead);
                    for (tile, chunk) in bytes.chunks_mut(CHUNK_BYTES).enumerate() {
                        let at = start + (tile * CHUNK_BYTES) as u64;
                        let part = self.model.tensor_range(tensor, at, chunk.len())?;
                        self.model.read_range(part, chunk)?;
                    }
                    self.output_ram = Some((range, bytes));
                }
            }
        }
        Ok(self
            .output_ram
            .as_ref()
            .filter(|(cached, _)| *cached == range)
            .map(|(_, bytes)| bytes.as_slice()))
    }

    pub(super) fn project_prefill_float<const N: usize>(
        &mut self,
        pool: &Pool,
        tensor: &Tensor,
        inputs: &[[f32; N]],
        outputs: &mut [[f32; N]],
    ) -> io::Result<()> {
        let element_bytes = float_bytes(tensor.kind)?;
        let stride = row_stride(tensor, inputs.len())?;
        if stride == 0 || outputs.is_empty() || stride > CHUNK_BYTES {
            return Err(bad_range());
        }
        let total = stride.checked_mul(outputs.len()).ok_or_else(bad_range)?;
        self.model.tensor_range(tensor, 0, total)?;
        let mut offset = 0;
        for output in outputs.chunks_mut(CHUNK_BYTES / stride) {
            let size = output.len() * stride;
            let range = self.model.tensor_range(tensor, offset, size)?;
            let bytes = self.read(range, size <= self.cache_slice)?;
            project_float_lanes(pool, bytes, stride, element_bytes, inputs, output);
            offset += size as u64;
        }
        Ok(())
    }

    fn project_rows(
        &mut self,
        tensor: &Tensor,
        first_row: usize,
        input: &[f32],
        out: &mut [f32],
        cache: bool,
        output_pool: Option<&Pool>,
    ) -> io::Result<()> {
        if input.is_empty() || out.is_empty() || tensor.dims.first() != Some(&(input.len() as u64))
        {
            return Err(bad_range());
        }
        let quantized = tensor.kind == q8::GGML_TYPE;
        let stride = if quantized {
            q8::row_bytes(input.len())?
        } else {
            input
                .len()
                .checked_mul(float_bytes(tensor.kind)?)
                .ok_or_else(bad_range)?
        };
        let chunk_rows = CHUNK_BYTES / stride;
        if chunk_rows == 0 {
            return Err(bad_range());
        }
        let mut start = (first_row as u64)
            .checked_mul(stride as u64)
            .ok_or_else(bad_range)?;
        let size = out.len().checked_mul(stride).ok_or_else(bad_range)?;
        let full_range = self.model.tensor_range(tensor, start, size)?;
        // Only routed expert tensors have a third dimension in the validated
        // profile. The output head already bypasses the CPU weight cache.
        #[cfg(feature = "cuda")]
        let class = if !cache {
            WeightClass::Output
        } else if tensor.dims.len() == 3 {
            WeightClass::Routed
        } else {
            WeightClass::Dense
        };
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &mut self.cuda {
            let request = Projection {
                tensor,
                start,
                range: full_range,
                class,
            };
            let started = std::time::Instant::now();
            match cuda.project(self.model, request, input, out, &mut self.scratch) {
                Ok(true) => {
                    if !cache {
                        self.output_ram = None;
                    }
                    crate::profile::add(crate::profile::Phase::GpuMatvec, started);
                    crate::profile::count(crate::profile::Phase::GpuMatvec);
                    return Ok(());
                }
                Ok(false) => {}
                Err(error) => {
                    self.cuda = None;
                    return Err(error);
                }
            }
        }

        let started = std::time::Instant::now();
        crate::profile::count(crate::profile::Phase::CpuMatvec);
        if !cache {
            crate::profile::count(crate::profile::Phase::OutputCpu);
        }
        let _output_timer = (!cache).then(|| Timer(started, crate::profile::Phase::OutputCpu));
        let _timer = Timer(started, crate::profile::Phase::CpuMatvec);
        if !cache && quantized && self.output_ram_limit != 0 {
            if let Some(bytes) =
                self.output_ram_weights(tensor, start, full_range, available_memory())?
            {
                return project_q8(output_pool, bytes, input, out);
            }
        }
        for values in out.chunks_mut(chunk_rows) {
            let size = values.len() * stride;
            let range = self.model.tensor_range(tensor, start, size)?;
            let read_started = (!cache).then(std::time::Instant::now);
            let bytes = read_bytes(
                self.model,
                &mut self.cache,
                &mut self.scratch,
                range,
                cache && range.len() <= self.cache_slice,
            )?;
            if let Some(started) = read_started {
                crate::profile::add(crate::profile::Phase::OutputRead, started);
            }
            if quantized {
                project_q8(output_pool, bytes, input, values)?;
            } else {
                let element_bytes = stride / input.len();
                for (value, row) in values.iter_mut().zip(bytes.chunks_exact(stride)) {
                    *value = row
                        .chunks_exact(element_bytes)
                        .zip(input)
                        .map(|(weight, &x)| float_at(weight) * x)
                        .sum();
                }
            }
            #[cfg(feature = "cuda")]
            if class == WeightClass::Routed && range == full_range {
                if let Some(cuda) = &mut self.cuda {
                    if let Err(error) = cuda.promote_after_cpu(range, bytes) {
                        self.cuda = None;
                        return Err(error);
                    }
                }
            }
            start += size as u64;
        }
        Ok(())
    }

    fn read(&mut self, range: FileRange, cache: bool) -> io::Result<&[u8]> {
        read_bytes(
            self.model,
            &mut self.cache,
            &mut self.scratch,
            range,
            cache && range.len() <= self.cache_slice,
        )
    }
}

fn project_q8(pool: Option<&Pool>, bytes: &[u8], input: &[f32], out: &mut [f32]) -> io::Result<()> {
    if let Some(pool) = pool {
        q8::dot_rows_fast_parallel(pool, bytes, input, out)
    } else {
        q8::dot_rows_fast(bytes, input, out)
    }
}

fn project_float_lanes<const N: usize>(
    pool: &Pool,
    bytes: &[u8],
    stride: usize,
    element_bytes: usize,
    inputs: &[[f32; N]],
    output: &mut [[f32; N]],
) {
    let rows = output.len();
    let group = rows.div_ceil(pool.threads()).max(8);
    let target = crate::pool::SyncPtr(output.as_mut_ptr());
    pool.run(rows.div_ceil(group), &|task, _| {
        let start = task * group;
        let end = (start + group).min(rows);
        // SAFETY: workers fill disjoint rows of the one output tile.
        let output = unsafe { std::slice::from_raw_parts_mut(target.get().add(start), end - start) };
        let weights = &bytes[start * stride..end * stride];
        for (values, row) in output.iter_mut().zip(weights.chunks_exact(stride)) {
            // Match the scalar projection's f32 accumulation, including its initial signed zero.
            let mut sums = [-0.0_f32; N];
            for (input, weight) in inputs.iter().zip(row.chunks_exact(element_bytes)) {
                let coefficient = float_at(weight);
                for (sum, &x) in sums.iter_mut().zip(input) {
                    *sum += coefficient * x;
                }
            }
            *values = sums;
        }
    });
}

#[cfg(feature = "cuda")]
fn q8_expert_range(
    model: &ModelFile,
    tensor: &Tensor,
    index: usize,
    columns: usize,
    rows: usize,
) -> io::Result<FileRange> {
    if tensor.dims.get(..2) != Some(&[columns as u64, rows as u64][..]) {
        return Err(bad_range());
    }
    let bytes = q8::row_bytes(columns)?.checked_mul(rows).ok_or_else(bad_range)?;
    let offset = (index as u64).checked_mul(bytes as u64).ok_or_else(bad_range)?;
    model.tensor_range(tensor, offset, bytes)
}

fn read_bytes<'buffer>(
    model: &ModelFile,
    cache: &'buffer mut Option<WeightCache<'_>>,
    scratch: &'buffer mut Vec<u8>,
    range: FileRange,
    use_cache: bool,
) -> io::Result<&'buffer [u8]> {
    if use_cache {
        if let Some(cache) = cache {
            return cache.get_range(range);
        }
    }
    direct_read(model, range, scratch)
}

pub(super) fn direct_read<'buffer>(
    model: &ModelFile,
    range: FileRange,
    scratch: &'buffer mut Vec<u8>,
) -> io::Result<&'buffer [u8]> {
    if range.len() > scratch.len() {
        scratch
            .try_reserve_exact(range.len() - scratch.len())
            .map_err(io::Error::other)?;
        scratch.resize(range.len(), 0);
    }
    let bytes = &mut scratch[..range.len()];
    model.read_range(range, bytes)?;
    Ok(bytes)
}

struct Timer(std::time::Instant, crate::profile::Phase);
impl Drop for Timer {
    fn drop(&mut self) {
        crate::profile::add(self.1, self.0);
    }
}

fn row_stride(tensor: &Tensor, columns: usize) -> io::Result<usize> {
    if tensor.dims.first() != Some(&(columns as u64)) {
        return Err(bad_range());
    }
    if tensor.kind == q8::GGML_TYPE {
        q8::row_bytes(columns)
    } else {
        columns.checked_mul(float_bytes(tensor.kind)?).ok_or_else(bad_range)
    }
}

/// A whole tensor, or its first `rows` rows, as a CUDA projection request.
#[cfg(feature = "cuda")]
fn projection<'t>(model: &ModelFile, tensor: &'t Tensor, rows: Option<usize>) -> io::Result<Projection<'t>> {
    let bytes = tensor
        .bytes
        .and_then(|b| usize::try_from(b).ok())
        .ok_or_else(bad_range)?;
    let size = match rows {
        Some(rows) => {
            let columns = *tensor.dims.first().ok_or_else(bad_range)? as usize;
            rows.checked_mul(row_stride(tensor, columns)?).ok_or_else(bad_range)?
        }
        None => bytes,
    };
    Ok(Projection {
        tensor,
        start: 0,
        range: model.tensor_range(tensor, 0, size)?,
        class: WeightClass::Dense,
    })
}

fn float_bytes(kind: u32) -> io::Result<usize> {
    match kind {
        F32 => Ok(4),
        BF16 => Ok(2),
        _ => Err(bad_range()),
    }
}

fn float_at(bytes: &[u8]) -> f32 {
    match *bytes {
        [lo, hi] => f32::from_bits(u32::from(u16::from_le_bytes([lo, hi])) << 16),
        [a, b, c, d] => f32::from_le_bytes([a, b, c, d]),
        _ => unreachable!("checked F32 or BF16 element width"),
    }
}

fn bad_range() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "invalid projection tensor or row range",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::fixture::{Fixture, TENSOR};

    #[test]
    fn projects_a_slice_without_aliasing_later_rows() {
        let file = Fixture::new();
        let model = file.open();
        let mut reader = Reader::new(&model, 0).unwrap();
        let tensor = reader.tensor(TENSOR).unwrap();
        let mut out = [0.0; 2];
        reader.project(tensor, 1, &[1.0; 32], &mut out).unwrap();
        assert_eq!(out, [64.0, -32.0]);
        assert!(reader.project(tensor, 2, &[1.0; 32], &mut out).is_err());
        assert_eq!(out, [64.0, -32.0]);
        assert_eq!(float_at(&[0x80, 0xbf]), -1.0);
    }

    #[test]
    fn prefill_lanes_match_scalar_float_rows() {
        let pool = Pool::new(4);
        let inputs: [[f32; 8]; 257] = std::array::from_fn(|i| {
            std::array::from_fn(|lane| ((i * 19 + lane * 13) % 161) as f32 * 0.03125 - 2.5)
        });
        for element_bytes in [2, 4] {
            let rows = 77;
            let weights: Vec<u8> = (0..rows * inputs.len())
                .flat_map(|i| {
                    let value = ((i * 11 % 263) as f32 * 0.0625 - 8.0).to_le_bytes();
                    value.into_iter().skip(4 - element_bytes)
                })
                .collect();
            let stride = inputs.len() * element_bytes;
            let mut output = vec![[0.0; 8]; rows];
            project_float_lanes(&pool, &weights, stride, element_bytes, &inputs, &mut output);
            for (row, lanes) in weights.chunks_exact(stride).zip(output) {
                for (lane, actual) in lanes.into_iter().enumerate() {
                    let scalar: f32 = row.chunks_exact(element_bytes).zip(&inputs)
                        .map(|(weight, input)| float_at(weight) * input[lane]).sum();
                    assert_eq!(actual.to_bits(), scalar.to_bits());
                }
            }
        }
    }

    #[test]
    fn dedicated_output_buffer_respects_budget_and_releases_under_pressure() {
        let file = Fixture::new();
        let model = file.open();
        let mut reader = Reader::new(&model, CHUNK_BYTES).unwrap();
        let tensor = reader.tensor(TENSOR).unwrap();
        let size = 3 * q8::BLOCK_BYTES;
        let range = model.tensor_range(tensor, 0, size).unwrap();
        let abundant = Some(RAM_RESERVE_BYTES + size);
        reader.output_ram_limit = size - 1;
        assert!(reader.output_ram_weights(tensor, 0, range, abundant).unwrap().is_none());
        reader.output_ram_limit = size;
        let weights = reader.output_ram_weights(tensor, 0, range, abundant).unwrap().unwrap();
        let mut result = [0.0; 3];
        project_q8(Some(&Pool::new(1)), weights, &[1.0; q8::BLOCK_ELEMS], &mut result).unwrap();
        assert_eq!(result, [32.0, 64.0, -32.0]);
        assert_eq!(reader.output_ram_bytes(), size);
        assert_eq!(reader.weight_cache_counters().unwrap().misses, 0);
        assert!(reader.output_ram_weights(tensor, 0, range, Some(RAM_RESERVE_BYTES - 1)).unwrap().is_none());
        assert!(reader.output_ram_weights(tensor, 0, range, abundant).unwrap().is_none());
    }

    #[cfg(feature = "cuda")]
    fn test_cuda_options(weight_budget_bytes: usize) -> CudaOptions {
        CudaOptions {
            weight_budget_bytes,
            reserve_bytes: 32 * 1024 * 1024,
            ..CudaOptions::default()
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires an Ada CUDA GPU and a build with the cuda feature"]
    fn cuda_output_uses_reserved_budget_and_falls_back_when_too_small() {
        let file = Fixture::new();
        let mut model = file.open();
        let output = model.tensors.remove(TENSOR).unwrap();
        model.tensors.insert("output.weight".into(), output);
        let mut reader = Reader::new(&model, 0).unwrap();
        let pool = Pool::new(1);
        let mut result = [0.0; 3];
        let input = [1.0; q8::BLOCK_ELEMS];

        reader
            .enable_cuda(
                test_cuda_options(4 * q8::BLOCK_BYTES - 2),
                input.len(),
                result.len(),
            )
            .unwrap();
        reader.output(&pool, &input, &mut result).unwrap();
        assert_eq!(result, [32.0, 64.0, -32.0]);
        let stats = reader.cuda_stats().unwrap();
        assert_eq!((stats.resident_weight_bytes, stats.matvecs), (0, 0));

        reader
            .enable_cuda(
                test_cuda_options(4 * q8::BLOCK_BYTES),
                input.len(),
                result.len(),
            )
            .unwrap();
        for value in [2.0, -1.0] {
            reader
                .output(&pool, &[value; q8::BLOCK_ELEMS], &mut result)
                .unwrap();
            assert_eq!(result, [32.0 * value, 64.0 * value, -32.0 * value]);
        }
        let stats = reader.cuda_stats().unwrap();
        assert_eq!(stats.resident_weight_bytes, 3 * q8::BLOCK_BYTES);
        assert_eq!(stats.matvecs, 2);
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires an Ada CUDA GPU and a build with the cuda feature"]
    fn cuda_expert_reuse_promotes_only_after_a_cpu_miss_on_a_later_token() {
        let file = Fixture::new();
        let model = file.open();
        let budget = 4 * q8::BLOCK_BYTES;
        let mut reader = Reader::new(&model, 2 * q8::BLOCK_BYTES).unwrap();
        reader.cuda = Some(Backend::new(test_cuda_options(budget), 0, q8::BLOCK_ELEMS, 1).unwrap());
        let tensor = reader.tensor(TENSOR).unwrap();
        let input = [1.0; q8::BLOCK_ELEMS];
        let mut result = [0.0];

        reader.begin_token();
        for _ in 0..2 {
            reader.project(tensor, 1, &input, &mut result).unwrap();
            assert_eq!(result, [64.0]);
        }
        assert_eq!(reader.cuda_stats().unwrap().routed_promotions, 0);

        reader.begin_token();
        reader.project(tensor, 1, &input, &mut result).unwrap();
        let promoted = reader.cuda_stats().unwrap();
        assert_eq!(promoted.routed_promotions, 1);
        assert_eq!(promoted.matvecs, 0);

        for _ in 0..2 {
            reader.begin_token();
            reader.project(tensor, 2, &input, &mut result).unwrap();
            assert_eq!(result, [-32.0]);
            reader
                .project(tensor, 1, &[2.0; q8::BLOCK_ELEMS], &mut result)
                .unwrap();
            assert_eq!(result, [128.0]);
        }
        let hit = reader.cuda_stats().unwrap();
        assert_eq!(hit.weight_budget_bytes, budget);
        assert_eq!(hit.resident_weight_bytes, q8::BLOCK_BYTES);
        assert_eq!(
            (hit.routed_promotions, hit.routed_hits, hit.matvecs),
            (1, 2, 2)
        );
    }
}

/// Positional read of exactly `buf.len()` bytes.
fn read_exact_at(file: &std::fs::File, mut offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    while !buf.is_empty() {
        #[cfg(windows)]
        let read = std::os::windows::fs::FileExt::seek_read(file, buf, offset);
        #[cfg(unix)]
        let read = std::os::unix::fs::FileExt::read_at(file, buf, offset);
        match read {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                offset += n as u64;
                buf = &mut buf[n..];
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}
