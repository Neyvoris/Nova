#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <unordered_map>
#include <vector>

namespace {
constexpr unsigned WARP = 32;
constexpr unsigned WARPS_PER_BLOCK = 4;
constexpr unsigned Q8_BYTES = 34;
constexpr unsigned GEMV_UNROLL = 8;
constexpr std::size_t MAX_EXPERT_BATCH = 16;
constexpr int NO_CAPACITY = -1;
constexpr unsigned F32 = 0;
constexpr unsigned Q8_0 = 8;
constexpr unsigned BF16 = 30;
constexpr unsigned MIXER_STREAMS = 4;
constexpr std::size_t MIXER_WIDTH = 2048;
constexpr std::size_t MIXER_WIDE = MIXER_STREAMS * MIXER_WIDTH;
constexpr std::size_t MIXER_RANK = 256;
constexpr std::size_t MIXER_SCRATCH = 65536;
// Fused calls keep mixer outputs below this offset and DeltaNet scratch above it.
constexpr std::size_t DELTA_SCRATCH_AT = 20480;
constexpr std::size_t MAX_MANY = 8;
constexpr unsigned ATTENTION_HEADS = 16;
constexpr unsigned ATTENTION_WIDTH = 256;
constexpr unsigned ATTENTION_KV_HEADS = 2;
constexpr unsigned ATTENTION_KV_WIDTH = ATTENTION_WIDTH * ATTENTION_KV_HEADS;
constexpr unsigned ATTENTION_MAX_ROWS = 2051;

struct Workspace {
    cudaStream_t stream = nullptr;
    float* input = nullptr;
    float* output = nullptr;
    float* mixer = nullptr;
    float* host_input = nullptr;
    float* host_output = nullptr;
    void* host_upload = nullptr;
    std::size_t max_columns = 0;
    std::size_t max_rows = 0;
    std::size_t max_upload = 0;
    std::size_t reserve = 0;
    int device = 0;
    // Prompt tiles: device scratch for many tokens and pinned staging, grown on demand.
    float* batch = nullptr;
    float* host_batch = nullptr;
    std::size_t batch_tokens = 0;
    // Resident prompt tile: tile.streams on the device is the authoritative
    // copy for `resident_tokens` tokens; calls skip uploading/downloading it.
    bool resident = false;
    bool streams_valid = false;
    std::size_t resident_tokens = 0;
    // Attention tiles: device and pinned buffers, grown on demand.
    float* attn = nullptr;
    float* host_attn = nullptr;
    std::size_t attn_floats = 0;
    std::size_t host_attn_floats = 0;
    // Routed-expert tiles: a ring of weight slots filled on a copy stream,
    // plus growable float scratch and pinned staging.
    std::uint8_t* ring = nullptr;
    cudaStream_t copy = nullptr;
    cudaEvent_t copied[4] = {};
    cudaEvent_t consumed[4] = {};
    float* moe = nullptr;
    float* host_moe = nullptr;
    std::size_t moe_floats = 0;
    // Experts of the next layer uploaded ahead (while its mixer runs).
    std::uint8_t* stage = nullptr;
    std::size_t stage_cap = 0;
    // Leading ring positions filled by `nova_cuda_expert_stage` for the next tile.
    std::size_t ring_staged = 0;
    // Decode VRAM promotions (NOVA_ASYNC_VICTIM): copies straight from
    // page-locked RAM on their own stream, waited on before first use.
    cudaStream_t promote = nullptr;
    // Decode calls replayed as CUDA graphs, keyed by every argument that
    // shapes the queued work (NOVA_CUDA_GRAPHS=0 disables).
    std::unordered_map<std::uint64_t, struct GraphEntry>* graphs = nullptr;
    // Round 9 small-batch verify: multi-lane expert batches and the batched
    // output head. Device floats and pinned staging, grown on demand.
    float* lanes = nullptr;
    float* host_lanes = nullptr;
    std::size_t lanes_floats = 0;
    // Round 10 verify journal: the next DeltaNet tile copies its qkvg and
    // beta/alpha rows here (device), so a rollback can replay kept lanes.
    float* journal = nullptr;
    // Round 10 DFlash 2 drafter scratch (device), grown on demand.
    float* dflash = nullptr;
    std::size_t dflash_floats = 0;
};

struct GraphEntry {
    std::vector<std::uintptr_t> key;
    cudaGraphExec_t exec = nullptr;
};

struct ExpertWeights {
    const void* gate;
    const void* up;
    const void* down;
    std::size_t gate_bytes;
    std::size_t up_bytes;
    std::size_t down_bytes;
};

struct ExpertPointers {
    const std::uint8_t* gate;
    const std::uint8_t* up;
    const std::uint8_t* down;
};

struct ExpertBatch {
    ExpertPointers weights[MAX_EXPERT_BATCH];
};

__device__ float warp_sum(float value) {
    for (unsigned delta = WARP / 2; delta > 0; delta >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, delta);
    }
    return value;
}

__global__ void attention_scores(const float* keys, const float* query_gate,
                                  unsigned rows, float* scores) {
    const unsigned row = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / WARP;
    if (row >= rows) {
        return;
    }
    const unsigned head = blockIdx.y;
    const unsigned kv = head / (ATTENTION_HEADS / ATTENTION_KV_HEADS);
    const unsigned lane = threadIdx.x % WARP;
    const float* key = keys + row * ATTENTION_KV_WIDTH + kv * ATTENTION_WIDTH;
    const float* query = query_gate + head * 2 * ATTENTION_WIDTH;
    float sum = 0.0f;
    for (unsigned i = lane; i < ATTENTION_WIDTH; i += WARP) {
        sum = __fmaf_rn(query[i], key[i], sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        scores[head * rows + row] = sum * 0.0625f;
    }
}

__global__ void attention_weighted_values(const float* values, const float* query_gate,
                                           const float* scores, unsigned rows, float* output) {
    __shared__ float probabilities[ATTENTION_MAX_ROWS];
    __shared__ float maximum;
    __shared__ float mass;
    const unsigned head = blockIdx.x;
    const unsigned col = threadIdx.x;
    const float* logits = scores + head * rows;
    if (col == 0) {
        maximum = -CUDART_INF_F;
        for (unsigned i = 0; i < rows; ++i) {
            if (!isfinite(logits[i])) {
                maximum = CUDART_NAN_F;
                break;
            }
            maximum = fmaxf(maximum, logits[i]);
        }
    }
    __syncthreads();
    for (unsigned i = col; i < rows; i += ATTENTION_WIDTH) {
        probabilities[i] = expf(logits[i] - maximum);
    }
    __syncthreads();
    if (col == 0) {
        mass = 0.0f;
        for (unsigned i = 0; i < rows; ++i) {
            mass += probabilities[i];
        }
    }
    __syncthreads();
    for (unsigned i = col; i < rows; i += ATTENTION_WIDTH) {
        probabilities[i] /= mass;
    }
    __syncthreads();
    const unsigned kv = head / (ATTENTION_HEADS / ATTENTION_KV_HEADS);
    const float* column = values + kv * ATTENTION_WIDTH + col;
    float sum = 0.0f;
    for (unsigned i = 0; i < rows; ++i) {
        sum = __fadd_rn(sum, __fmul_rn(probabilities[i], column[i * ATTENTION_KV_WIDTH]));
    }
    const float gate = query_gate[(head * 2 + 1) * ATTENTION_WIDTH + col];
    const float e = expf(-fabsf(gate));
    const float sigmoid = gate >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
    output[head * ATTENTION_WIDTH + col] = sum * sigmoid;
}

__device__ float q8_value(const std::uint8_t* block, unsigned lane) {
    const auto scale_bits = static_cast<unsigned short>(
        unsigned(block[0]) | (unsigned(block[1]) << 8));
    const float scale = __half2float(__ushort_as_half(scale_bits));
    const float quant = static_cast<float>(
        reinterpret_cast<const std::int8_t*>(block + 2)[lane]);
    return quant * scale;
}

__device__ float q8_dot(const std::uint8_t* weight, std::size_t blocks,
                        const float* input, unsigned lane) {
    // Loads for GEMV_UNROLL blocks are issued before their FMAs, so more memory
    // requests are in flight; the FMAs keep the original order (same bits).
    float partial = 0.0f;
    std::size_t block = 0;
    for (; block + GEMV_UNROLL <= blocks; block += GEMV_UNROLL) {
        float w[GEMV_UNROLL];
        float x[GEMV_UNROLL];
#pragma unroll
        for (unsigned u = 0; u < GEMV_UNROLL; ++u) {
            w[u] = q8_value(weight + (block + u) * Q8_BYTES, lane);
            x[u] = input[(block + u) * WARP + lane];
        }
#pragma unroll
        for (unsigned u = 0; u < GEMV_UNROLL; ++u) {
            partial = __fmaf_rn(w[u], x[u], partial);
        }
    }
    for (; block < blocks; ++block) {
        partial = __fmaf_rn(q8_value(weight + block * Q8_BYTES, lane), input[block * WARP + lane], partial);
    }
    return warp_sum(partial);
}

__global__ void q8_gemv(const std::uint8_t* weights, std::size_t columns,
                        std::size_t rows, const float* input, float* output) {
    const unsigned lane = threadIdx.x % WARP;
    const std::size_t row = std::size_t(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP;
    if (row >= rows) {
        return;
    }
    const std::size_t blocks = columns / WARP;
    const std::uint8_t* weight = weights + row * blocks * Q8_BYTES;
    const float sum = q8_dot(weight, blocks, input, lane);
    if (lane == 0) {
        output[row] = sum;
    }
}

__device__ float swiglu(float gate, float up) {
    const float e = expf(-fabsf(gate));
    const float sigmoid = gate >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
    return gate * sigmoid * up;
}

__global__ void expert_gate_up(ExpertBatch batch, std::size_t count, std::size_t columns,
                               std::size_t middle, const float* input, float* activation) {
    const unsigned lane = threadIdx.x % WARP;
    const std::size_t row = std::size_t(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP;
    if (row >= count * middle) {
        return;
    }
    const auto& weights = batch.weights[row / middle];
    const std::size_t blocks = columns / WARP;
    const std::size_t at = (row % middle) * blocks * Q8_BYTES;
    const auto* gate = weights.gate + at;
    const auto* up = weights.up + at;
    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    for (std::size_t block = 0; block < blocks; ++block, gate += Q8_BYTES, up += Q8_BYTES) {
        const float x = input[block * WARP + lane];
        gate_sum = __fmaf_rn(q8_value(gate, lane), x, gate_sum);
        up_sum = __fmaf_rn(q8_value(up, lane), x, up_sum);
    }
    gate_sum = warp_sum(gate_sum);
    up_sum = warp_sum(up_sum);
    if (lane == 0) {
        activation[row] = swiglu(gate_sum, up_sum);
    }
}

__global__ void expert_down(ExpertBatch batch, std::size_t count, std::size_t middle,
                            std::size_t rows, const float* activation, float* output) {
    const unsigned lane = threadIdx.x % WARP;
    const std::size_t row = std::size_t(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP;
    if (row >= count * rows) {
        return;
    }
    const std::size_t expert = row / rows;
    const std::size_t blocks = middle / WARP;
    const std::uint8_t* weight = batch.weights[expert].down + (row % rows) * blocks * Q8_BYTES;
    const float value = q8_dot(weight, blocks, activation + expert * middle, lane);
    if (lane == 0) {
        output[row] = value;
    }
}

// ---------------------------------------------------------------------------
// Round 9: multi-lane expert batches for the small-batch verify path.
// Every entry is one (lane, expert) pair. The arithmetic of each entry is the
// arithmetic of expert_gate_up / expert_down (same FMA order, same warp
// reduction); only the input vector is chosen per entry, so each lane's
// expert outputs are bit-identical to a single-token launch.
constexpr std::size_t MAX_LANE_BATCH = 80;
constexpr std::size_t MAX_LANES = 8;

struct LaneBatch {
    ExpertPointers weights[MAX_LANE_BATCH];
    unsigned lane[MAX_LANE_BATCH];
};

__global__ void expert_gate_up_lanes(LaneBatch batch, std::size_t count, std::size_t columns,
                                     std::size_t middle, const float* inputs, float* activation) {
    const unsigned lane = threadIdx.x % WARP;
    const std::size_t row = std::size_t(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP;
    if (row >= count * middle) {
        return;
    }
    const std::size_t entry = row / middle;
    const auto& weights = batch.weights[entry];
    const float* input = inputs + std::size_t(batch.lane[entry]) * columns;
    const std::size_t blocks = columns / WARP;
    const std::size_t at = (row % middle) * blocks * Q8_BYTES;
    const auto* gate = weights.gate + at;
    const auto* up = weights.up + at;
    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    for (std::size_t block = 0; block < blocks; ++block, gate += Q8_BYTES, up += Q8_BYTES) {
        const float x = input[block * WARP + lane];
        gate_sum = __fmaf_rn(q8_value(gate, lane), x, gate_sum);
        up_sum = __fmaf_rn(q8_value(up, lane), x, up_sum);
    }
    gate_sum = warp_sum(gate_sum);
    up_sum = warp_sum(up_sum);
    if (lane == 0) {
        activation[row] = swiglu(gate_sum, up_sum);
    }
}

__global__ void expert_down_lanes(LaneBatch batch, std::size_t count, std::size_t middle,
                                  std::size_t rows, const float* activation, float* output) {
    const unsigned lane = threadIdx.x % WARP;
    const std::size_t row = std::size_t(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP;
    if (row >= count * rows) {
        return;
    }
    const std::size_t expert = row / rows;
    const std::size_t blocks = middle / WARP;
    const std::uint8_t* weight = batch.weights[expert].down + (row % rows) * blocks * Q8_BYTES;
    const float value = q8_dot(weight, blocks, activation + expert * middle, lane);
    if (lane == 0) {
        output[row] = value;
    }
}

__device__ float to_float(float value) {
    return value;
}

__device__ float to_float(std::uint16_t value) {
    return __uint_as_float(std::uint32_t(value) << 16);
}

template <typename Weight>
__global__ void float_gemv(const Weight* weights, std::size_t columns,
                           std::size_t rows, const float* input, float* output) {
    const unsigned lane = threadIdx.x % WARP;
    const std::size_t row = std::size_t(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP;
    if (row >= rows) {
        return;
    }
    const Weight* weight = weights + row * columns;
    float partial = 0.0f;
    std::size_t column = lane;
    for (; column + (GEMV_UNROLL - 1) * WARP < columns; column += GEMV_UNROLL * WARP) {
        float w[GEMV_UNROLL];
        float x[GEMV_UNROLL];
#pragma unroll
        for (unsigned u = 0; u < GEMV_UNROLL; ++u) {
            w[u] = to_float(weight[column + u * WARP]);
            x[u] = input[column + u * WARP];
        }
#pragma unroll
        for (unsigned u = 0; u < GEMV_UNROLL; ++u) {
            partial = __fmaf_rn(w[u], x[u], partial);
        }
    }
    for (; column < columns; column += WARP) {
        partial = __fmaf_rn(to_float(weight[column]), input[column], partial);
    }
    const float sum = warp_sum(partial);
    if (lane == 0) {
        output[row] = sum;
    }
}


// RMS-normalize each stream of `streams` with gamma into `normed`.
__global__ void mixer_norm(const float* streams, const float* gamma, float eps, float* normed) {
    __shared__ float partial[32];
    const float* x = streams + blockIdx.x * MIXER_WIDTH;
    float sum = 0.0f;
    for (std::size_t i = threadIdx.x; i < MIXER_WIDTH; i += blockDim.x) {
        sum += x[i] * x[i];
    }
    sum = warp_sum(sum);
    if (threadIdx.x % WARP == 0) {
        partial[threadIdx.x / WARP] = sum;
    }
    __syncthreads();
    if (threadIdx.x < WARP) {
        float v = threadIdx.x < blockDim.x / WARP ? partial[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) {
            partial[0] = rsqrtf(v / float(MIXER_WIDTH) + eps);
        }
    }
    __syncthreads();
    const float inv = partial[0];
    const float* g = gamma + blockIdx.x * MIXER_WIDTH;
    float* out = normed + blockIdx.x * MIXER_WIDTH;
    for (std::size_t i = threadIdx.x; i < MIXER_WIDTH; i += blockDim.x) {
        out[i] = x[i] * inv * g[i];
    }
}

__device__ float sigmoidf_stable(float x) {
    const float e = expf(-fabsf(x));
    return x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
}

// raw[0..RANK) -> silu(raw/streams); raw[RANK..rows) -> 2*sigmoid(raw/streams).
__global__ void mixer_activate(float* raw, std::size_t rows, float* inject) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows) {
        return;
    }
    const float v = raw[i] / float(MIXER_STREAMS);
    if (i < MIXER_RANK) {
        raw[i] = v * sigmoidf_stable(v);
    } else {
        inject[i - MIXER_RANK] = 2.0f * sigmoidf_stable(v);
    }
}

__global__ void mixer_combine(const float* normed, const float* gates, float* hidden) {
    const std::size_t c = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= MIXER_WIDTH) {
        return;
    }
    float sum = 0.0f;
    for (unsigned s = 0; s < MIXER_STREAMS; ++s) {
        const std::size_t at = s * MIXER_WIDTH + c;
        sum += normed[at] * sigmoidf_stable(gates[at]);
    }
    hidden[c] = sum / float(MIXER_STREAMS);
}


// ---- Gated DeltaNet (recurrent) block ------------------------------------
constexpr std::size_t DELTA_KEY_HEADS = 16;
constexpr std::size_t DELTA_VALUE_HEADS = 32;
constexpr std::size_t DELTA_HEAD = 128;
constexpr std::size_t DELTA_QK = DELTA_KEY_HEADS * DELTA_HEAD;      // 2048
constexpr std::size_t DELTA_INNER = DELTA_VALUE_HEADS * DELTA_HEAD; // 4096
constexpr std::size_t DELTA_QKV = 2 * DELTA_QK + DELTA_INNER;       // 8192
constexpr std::size_t DELTA_TAPS = 4;
constexpr std::size_t DELTA_HISTORY = (DELTA_TAPS - 1) * DELTA_QKV;
constexpr std::size_t DELTA_MEMORY = DELTA_VALUE_HEADS * DELTA_HEAD * DELTA_HEAD;

__global__ void delta_conv(const float* x, const float* kernel, float* history, unsigned cursor,
                           float* out) {
    const std::size_t c = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= DELTA_QKV) {
        return;
    }
    const float* w = kernel + c * DELTA_TAPS;
    float value = 0.0f;
    for (unsigned tap = 0; tap + 1 < DELTA_TAPS; ++tap) {
        value += history[((cursor + tap) % (DELTA_TAPS - 1)) * DELTA_QKV + c] * w[tap];
    }
    value += x[c] * w[DELTA_TAPS - 1];
    history[cursor * DELTA_QKV + c] = x[c];
    out[c] = value * sigmoidf_stable(value);
}

// L2-normalize the 16 query heads and 16 key heads in place.
__global__ void delta_l2(float* qk, float eps) {
    float* head = qk + blockIdx.x * DELTA_HEAD;
    __shared__ float partial[4];
    const float v = head[threadIdx.x];
    float sum = warp_sum(v * v);
    if (threadIdx.x % WARP == 0) {
        partial[threadIdx.x / WARP] = sum;
    }
    __syncthreads();
    const float total = partial[0] + partial[1] + partial[2] + partial[3];
    head[threadIdx.x] = v * rsqrtf(total + eps);
}

__device__ float softplusf(float x) {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

// One block per value head; each warp updates whole rows of the head state
// with a single read and write: decay, delta-rule correction, readout.
__global__ void delta_recur(float* memory, const float* conv, const float* qkvg,
                            const float* beta_alpha, const float* ssm_a, const float* dt_bias,
                            const float* norm, float eps, float* out) {
    const unsigned head = blockIdx.x;
    const unsigned lane = threadIdx.x % WARP;
    const unsigned warp = threadIdx.x / WARP;
    constexpr unsigned WARPS = 8;
    __shared__ float dst[DELTA_HEAD];
    __shared__ float partial[WARPS];
    const std::size_t key_offset = (head % DELTA_KEY_HEADS) * DELTA_HEAD;
    const float* q = conv + key_offset;
    const float* k = conv + DELTA_QK + key_offset;
    const float* v = conv + 2 * DELTA_QK + head * DELTA_HEAD;
    const float decay = expf(ssm_a[head] * softplusf(beta_alpha[DELTA_VALUE_HEADS + head] + dt_bias[head]));
    const float beta = sigmoidf_stable(beta_alpha[head]);
    const float4 k4 = reinterpret_cast<const float4*>(k)[lane];
    const float4 q4 = reinterpret_cast<const float4*>(q)[lane];
    const float scale = rsqrtf(float(DELTA_HEAD));
    float* state = memory + std::size_t(head) * DELTA_HEAD * DELTA_HEAD;
    for (unsigned row = warp; row < DELTA_HEAD; row += WARPS) {
        float4* cells = reinterpret_cast<float4*>(state + row * DELTA_HEAD) + lane;
        float4 w = *cells;
        w.x *= decay; w.y *= decay; w.z *= decay; w.w *= decay;
        const float predicted = warp_sum(w.x * k4.x + w.y * k4.y + w.z * k4.z + w.w * k4.w);
        const float residual = beta * (v[row] - __shfl_sync(0xffffffffu, predicted, 0));
        w.x += residual * k4.x; w.y += residual * k4.y; w.z += residual * k4.z; w.w += residual * k4.w;
        *cells = w;
        const float read = warp_sum(w.x * q4.x + w.y * q4.y + w.z * q4.z + w.w * q4.w);
        if (lane == 0) {
            dst[row] = read * scale;
        }
    }
    __syncthreads();
    float x = threadIdx.x < DELTA_HEAD ? dst[threadIdx.x] : 0.0f;
    const float sum = warp_sum(x * x);
    if (lane == 0) {
        partial[warp] = sum;
    }
    __syncthreads();
    if (threadIdx.x < DELTA_HEAD) {
        float total = 0.0f;
        for (unsigned i = 0; i < WARPS; ++i) {
            total += partial[i];
        }
        const float inv = rsqrtf(total / float(DELTA_HEAD) + eps);
        const float gate = qkvg[DELTA_QKV + head * DELTA_HEAD + threadIdx.x];
        out[head * DELTA_HEAD + threadIdx.x] = x * inv * norm[threadIdx.x] * sigmoidf_stable(gate);
    }
}

// delta_recur over `tokens` consecutive tokens in one launch. The head's
// 128 x 128 state stays in registers (each warp owns 16 rows, each lane 4
// columns of them); per-row arithmetic matches delta_recur.
__global__ void __launch_bounds__(256) delta_recur_seq(
    float* memory, const float* conv, std::size_t conv_stride, const float* qkvg,
    std::size_t qkvg_stride, const float* beta_alpha, std::size_t ba_stride, const float* ssm_a,
    const float* dt_bias, const float* norm, float eps, std::size_t tokens, float* out,
    std::size_t out_stride) {
    constexpr unsigned WARPS = 8;
    constexpr unsigned ROWS = DELTA_HEAD / WARPS;  // 16 per warp
    const unsigned head = blockIdx.x;
    const unsigned lane = threadIdx.x % WARP;
    const unsigned warp = threadIdx.x / WARP;
    __shared__ float dst[DELTA_HEAD];
    __shared__ float partial[WARPS];
    const std::size_t key_offset = (head % DELTA_KEY_HEADS) * DELTA_HEAD;
    float* state = memory + std::size_t(head) * DELTA_HEAD * DELTA_HEAD;
    float4 w[ROWS];
#pragma unroll
    for (unsigned r = 0; r < ROWS; ++r) {
        w[r] = reinterpret_cast<const float4*>(state + (warp + r * WARPS) * DELTA_HEAD)[lane];
    }
    const float scale = rsqrtf(float(DELTA_HEAD));
    for (std::size_t t = 0; t < tokens; ++t) {
        const float* c = conv + t * conv_stride;
        const float* ba = beta_alpha + t * ba_stride;
        const float* q = c + key_offset;
        const float* k = c + DELTA_QK + key_offset;
        const float* v = c + 2 * DELTA_QK + head * DELTA_HEAD;
        const float decay =
            expf(ssm_a[head] * softplusf(ba[DELTA_VALUE_HEADS + head] + dt_bias[head]));
        const float beta = sigmoidf_stable(ba[head]);
        const float4 k4 = reinterpret_cast<const float4*>(k)[lane];
        const float4 q4 = reinterpret_cast<const float4*>(q)[lane];
#pragma unroll
        for (unsigned r = 0; r < ROWS; ++r) {
            const unsigned row = warp + r * WARPS;
            float4 s = w[r];
            s.x *= decay; s.y *= decay; s.z *= decay; s.w *= decay;
            const float predicted = warp_sum(s.x * k4.x + s.y * k4.y + s.z * k4.z + s.w * k4.w);
            const float residual = beta * (v[row] - __shfl_sync(0xffffffffu, predicted, 0));
            s.x += residual * k4.x; s.y += residual * k4.y; s.z += residual * k4.z; s.w += residual * k4.w;
            w[r] = s;
            const float read = warp_sum(s.x * q4.x + s.y * q4.y + s.z * q4.z + s.w * q4.w);
            if (lane == 0) {
                dst[row] = read * scale;
            }
        }
        __syncthreads();
        float x = threadIdx.x < DELTA_HEAD ? dst[threadIdx.x] : 0.0f;
        const float sum = warp_sum(x * x);
        if (lane == 0) {
            partial[warp] = sum;
        }
        __syncthreads();
        if (threadIdx.x < DELTA_HEAD) {
            float total = 0.0f;
            for (unsigned i = 0; i < WARPS; ++i) {
                total += partial[i];
            }
            const float inv = rsqrtf(total / float(DELTA_HEAD) + eps);
            const float gate = qkvg[t * qkvg_stride + DELTA_QKV + head * DELTA_HEAD + threadIdx.x];
            out[t * out_stride + head * DELTA_HEAD + threadIdx.x] =
                x * inv * norm[threadIdx.x] * sigmoidf_stable(gate);
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned r = 0; r < ROWS; ++r) {
        reinterpret_cast<float4*>(state + (warp + r * WARPS) * DELTA_HEAD)[lane] = w[r];
    }
}

struct ManyItem {
    const void* weights;
    std::size_t bytes;
    unsigned kind;
    std::size_t rows;
};

int launch_gemv(cudaStream_t stream, const void* weights, unsigned kind, std::size_t columns,
                std::size_t rows, const float* input, float* output) {
    const auto grid = static_cast<unsigned>((rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    constexpr unsigned threads = WARPS_PER_BLOCK * WARP;
    switch (kind) {
    case Q8_0:
        q8_gemv<<<grid, threads, 0, stream>>>(
            static_cast<const std::uint8_t*>(weights), columns, rows, input, output);
        break;
    case BF16:
        float_gemv<<<grid, threads, 0, stream>>>(
            static_cast<const std::uint16_t*>(weights), columns, rows, input, output);
        break;
    case F32:
        float_gemv<<<grid, threads, 0, stream>>>(
            static_cast<const float*>(weights), columns, rows, input, output);
        break;
    default:
        return cudaErrorInvalidValue;
    }
    return static_cast<int>(cudaGetLastError());
}

std::size_t row_stride(unsigned kind, std::size_t columns) {
    switch (kind) {
    case Q8_0:
        return columns % WARP == 0 ? (columns / WARP) * Q8_BYTES : 0;
    case BF16:
        return columns * sizeof(std::uint16_t);
    case F32:
        return columns * sizeof(float);
    default:
        return 0;
    }
}

void destroy(Workspace* work) {
    if (work == nullptr) {
        return;
    }
    if (cudaSetDevice(work->device) == cudaSuccess) {
        if (work->stream != nullptr) {
            cudaStreamSynchronize(work->stream);
        }
        if (work->input != nullptr) {
            cudaFree(work->input);
        }
        if (work->output != nullptr) {
            cudaFree(work->output);
        }
        if (work->mixer != nullptr) {
            cudaFree(work->mixer);
        }
        if (work->batch != nullptr) {
            cudaFree(work->batch);
        }
        if (work->attn != nullptr) {
            cudaFree(work->attn);
        }
        if (work->lanes != nullptr) {
            cudaFree(work->lanes);
            work->lanes = nullptr;
        }
        if (work->host_lanes != nullptr) {
            cudaFreeHost(work->host_lanes);
            work->host_lanes = nullptr;
        }
        if (work->copy != nullptr) {
            cudaStreamSynchronize(work->copy);
            cudaStreamDestroy(work->copy);
        }
        if (work->promote != nullptr) {
            cudaStreamSynchronize(work->promote);
            cudaStreamDestroy(work->promote);
        }
        for (int i = 0; i < 4; ++i) {
            if (work->copied[i] != nullptr) {
                cudaEventDestroy(work->copied[i]);
            }
            if (work->consumed[i] != nullptr) {
                cudaEventDestroy(work->consumed[i]);
            }
        }
        if (work->ring != nullptr) {
            cudaFree(work->ring);
        }
        if (work->stage != nullptr) {
            cudaFree(work->stage);
        }
        if (work->moe != nullptr) {
            cudaFree(work->moe);
        }
        if (work->dflash != nullptr) {
            cudaFree(work->dflash);
        }
        if (work->graphs != nullptr) {
            for (auto& entry : *work->graphs) {
                cudaGraphExecDestroy(entry.second.exec);
            }
        }
        if (work->stream != nullptr) {
            cudaStreamDestroy(work->stream);
        }
    }
    delete work->graphs;
    work->graphs = nullptr;
    if (work->host_input != nullptr) {
        cudaFreeHost(work->host_input);
    }
    if (work->host_output != nullptr) {
        cudaFreeHost(work->host_output);
    }
    if (work->host_upload != nullptr) {
        cudaFreeHost(work->host_upload);
    }
    if (work->host_batch != nullptr) {
        cudaFreeHost(work->host_batch);
    }
    if (work->host_attn != nullptr) {
        cudaFreeHost(work->host_attn);
    }
    if (work->host_moe != nullptr) {
        cudaFreeHost(work->host_moe);
    }
    delete work;
}

int allocation_result(cudaError_t status) {
    if (status == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return NO_CAPACITY;
    }
    return static_cast<int>(status);
}

// ---- Optional section timing (NOVA_GPU_TIMES=1), printed to stderr at exit.
bool gpu_times() {
    static const bool on = [] {
        const char* value = std::getenv("NOVA_GPU_TIMES");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return on;
}

struct TimeTable {
    const char* name[96] = {};
    double ms[96] = {};
    int count = 0;
    void add(const char* label, double value) {
        for (int i = 0; i < count; ++i) {
            if (std::strcmp(name[i], label) == 0) {
                ms[i] += value;
                return;
            }
        }
        if (count < 96) {
            name[count] = label;
            ms[count++] = value;
        }
    }
    ~TimeTable() {
        if (count == 0) {
            return;
        }
        std::fprintf(stderr, "gpu_times_seconds");
        for (int i = 0; i < count; ++i) {
            std::fprintf(stderr, " %s=%.3f", name[i], ms[i] / 1000.0);
        }
        std::fprintf(stderr, "\n");
    }
};

TimeTable& time_table() {
    static TimeTable table;
    return table;
}

/// Records events between stages on one stream; each label names the stage
/// that ends at its mark. `host` adds wall time of the whole call.
struct Marks {
    static constexpr int MAX = 32;
    cudaStream_t stream;
    const char* label[MAX] = {};
    const char* host = nullptr;
    std::chrono::steady_clock::time_point begun;
    int n = 0;
    bool on;
    Marks(cudaStream_t s, const char* total) : stream(s), host(total), on(gpu_times()) {
        if (on) {
            begun = std::chrono::steady_clock::now();
            mark("start");
        }
    }
    static cudaEvent_t* pool() {
        static cudaEvent_t events[MAX] = {};
        static bool made = false;
        if (!made) {
            for (auto& event : events) {
                cudaEventCreate(&event);
            }
            made = true;
        }
        return events;
    }
    void mark(const char* name) {
        if (!on || n >= MAX) {
            return;
        }
        cudaEventRecord(pool()[n], stream);
        label[n++] = name;
    }
    ~Marks() {
        if (!on) {
            return;
        }
        if (n >= 2 && cudaEventSynchronize(pool()[n - 1]) == cudaSuccess) {
            for (int i = 1; i < n; ++i) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, pool()[i - 1], pool()[i]) == cudaSuccess) {
                    time_table().add(label[i], ms);
                }
            }
        }
        cudaGetLastError();
        const auto wall = std::chrono::steady_clock::now() - begun;
        time_table().add(host, std::chrono::duration<double, std::milli>(wall).count());
    }
};

int finish(cudaStream_t stream, cudaError_t queued) {
    const cudaError_t finished = cudaStreamSynchronize(stream);
    return static_cast<int>(queued == cudaSuccess ? finished : queued);
}

bool graphs_enabled() {
    static int on = -1;
    if (on < 0) {
        const char* graphs = std::getenv("NOVA_CUDA_GRAPHS");
        const char* timing = std::getenv("NOVA_CUDA_TIMING");
        on = !(graphs != nullptr && graphs[0] == '0') &&
             !(timing != nullptr && (timing[0] == '1' || timing[0] == '2'));
    }
    return on == 1;
}

// Queue `enqueue`'s work on work->stream as a replay of a graph captured the
// first time these exact arguments were seen. The kernels, their order and
// their arguments are identical to a direct enqueue, so results are too.
template <typename Enqueue>
cudaError_t run_graph(Workspace* work, const std::vector<std::uintptr_t>& key, Enqueue enqueue) {
    if (!graphs_enabled()) {
        return enqueue();
    }
    std::uint64_t hash = 0xcbf29ce484222325ull;
    for (const auto word : key) {
        hash = (hash ^ static_cast<std::uint64_t>(word)) * 0x100000001b3ull;
    }
    if (work->graphs == nullptr) {
        work->graphs = new (std::nothrow) std::unordered_map<std::uint64_t, GraphEntry>();
        if (work->graphs == nullptr) {
            return enqueue();
        }
    }
    auto found = work->graphs->find(hash);
    if (found != work->graphs->end() && found->second.key == key) {
        return cudaGraphLaunch(found->second.exec, work->stream);
    }
    if (work->graphs->size() >= 4096) {
        for (auto& entry : *work->graphs) {
            cudaGraphExecDestroy(entry.second.exec);
        }
        work->graphs->clear();
        found = work->graphs->end();
    }
    cudaError_t status = cudaStreamBeginCapture(work->stream, cudaStreamCaptureModeRelaxed);
    if (status != cudaSuccess) {
        return enqueue();
    }
    const cudaError_t queued = enqueue();
    cudaGraph_t graph = nullptr;
    status = cudaStreamEndCapture(work->stream, &graph);
    if (queued != cudaSuccess || status != cudaSuccess || graph == nullptr) {
        if (graph != nullptr) {
            cudaGraphDestroy(graph);
        }
        cudaGetLastError();
        return enqueue();
    }
    cudaGraphExec_t exec = nullptr;
    status = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (status != cudaSuccess) {
        cudaGetLastError();
        return enqueue();
    }
    if (found != work->graphs->end()) {
        cudaGraphExecDestroy(found->second.exec);
        work->graphs->erase(found);
    }
    (*work->graphs)[hash] = GraphEntry{key, exec};
    return cudaGraphLaunch(exec, work->stream);
}

std::uintptr_t word(const void* pointer) {
    return reinterpret_cast<std::uintptr_t>(pointer);
}

std::uintptr_t float_word(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof bits);
    return bits;
}

// NOVA_CUDA_TIMING=1: per decode call kind, host wall time vs GPU span
// (cudaEvent from first to last queued op), printed every 4000 calls.
struct CallTimer {
    const char* name;
    bool on;
    cudaEvent_t start{}, stop{};
    std::chrono::steady_clock::time_point host{};
    double host_ms = 0, gpu_ms = 0;
    long calls = 0;
};
CallTimer* call_timer(int kind) {
    static CallTimer timers[2] = {{"mixer_delta", false}, {"mixer_many", false}};
    static bool init = false;
    if (!init) {
        init = true;
        const char* env = std::getenv("NOVA_CUDA_TIMING");
        for (auto& t : timers) {
            t.on = env != nullptr && env[0] == '1';
            if (t.on) { cudaEventCreate(&t.start); cudaEventCreate(&t.stop); }
        }
    }
    return timers[kind].on ? &timers[kind] : nullptr;
}
void timer_begin(CallTimer* t, cudaStream_t stream) {
    if (!t) return;
    t->host = std::chrono::steady_clock::now();
    cudaEventRecord(t->start, stream);
}
void timer_mark(CallTimer* t, cudaStream_t stream) {
    if (t) cudaEventRecord(t->stop, stream);
}
void timer_end(CallTimer* t) {
    if (!t) return;
    float gpu = 0;
    cudaEventElapsedTime(&gpu, t->start, t->stop);
    t->gpu_ms += gpu;
    t->host_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t->host).count();
    if (++t->calls % 1000 == 0) {
        std::fprintf(stderr, "cuda timing %s: %ld calls, host %.3f ms/call, gpu span %.3f ms/call\n",
                     t->name, t->calls, t->host_ms / t->calls, t->gpu_ms / t->calls);
    }
}
}  // namespace

extern "C" int nova_cuda_create(int device, std::size_t max_columns, std::size_t max_rows,
                               std::size_t max_upload, std::size_t reserve,
                               void** handle, std::size_t* room) {
    if (handle == nullptr || room == nullptr) {
        return cudaErrorInvalidValue;
    }
    *handle = nullptr;
    *room = 0;
    const std::size_t max_dimension = (std::numeric_limits<int>::max)();
    if (max_columns == 0 || max_rows == 0 || max_upload == 0 ||
        max_columns > max_dimension || max_rows > max_dimension) {
        return cudaErrorInvalidValue;
    }
    cudaError_t status = cudaSetDevice(device);
    if (status != cudaSuccess) {
        return status;
    }
    const std::size_t scratch_bytes = (max_columns + max_rows) * sizeof(float);
    std::size_t free = 0;
    std::size_t total = 0;
    status = cudaMemGetInfo(&free, &total);
    if (status != cudaSuccess) {
        return status;
    }
    if (free < scratch_bytes || free - scratch_bytes < reserve) {
        return NO_CAPACITY;
    }

    auto* work = new (std::nothrow) Workspace{};
    if (work == nullptr) {
        return NO_CAPACITY;
    }
    work->device = device;
    work->max_columns = max_columns;
    work->max_rows = max_rows;
    work->max_upload = max_upload;
    work->reserve = reserve;
    status = cudaStreamCreateWithFlags(&work->stream, cudaStreamNonBlocking);
    if (status == cudaSuccess) {
        status = cudaMalloc(reinterpret_cast<void**>(&work->input), max_columns * sizeof(float));
    }
    if (status == cudaSuccess) {
        status = cudaMalloc(reinterpret_cast<void**>(&work->output), max_rows * sizeof(float));
    }
    if (status == cudaSuccess) {
        status = cudaMalloc(reinterpret_cast<void**>(&work->mixer), MIXER_SCRATCH * sizeof(float));
    }
    if (status == cudaSuccess) {
        status = cudaMallocHost(reinterpret_cast<void**>(&work->host_input), max_columns * sizeof(float));
    }
    if (status == cudaSuccess) {
        status = cudaMallocHost(reinterpret_cast<void**>(&work->host_output), max_rows * sizeof(float));
    }
    if (status == cudaSuccess) {
        status = cudaMallocHost(&work->host_upload, max_upload);
    }
    if (status == cudaSuccess) {
        status = cudaMemGetInfo(&free, &total);
    }
    if (status != cudaSuccess) {
        destroy(work);
        return allocation_result(status);
    }
    if (free < reserve) {
        destroy(work);
        return NO_CAPACITY;
    }
    *room = free - reserve;
    *handle = work;
    return cudaSuccess;
}

extern "C" void nova_cuda_destroy(void* handle) {
    destroy(static_cast<Workspace*>(handle));
}

extern "C" int nova_cuda_allocate(void* handle, std::size_t bytes, void** weights) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || weights == nullptr || bytes == 0) {
        return cudaErrorInvalidValue;
    }
    *weights = nullptr;
    cudaError_t status = cudaSetDevice(work->device);
    if (status != cudaSuccess) {
        return status;
    }
    std::size_t free = 0;
    std::size_t total = 0;
    status = cudaMemGetInfo(&free, &total);
    if (status != cudaSuccess) {
        return status;
    }
    if (free < bytes || free - bytes < work->reserve) {
        return NO_CAPACITY;
    }
    return allocation_result(cudaMalloc(weights, bytes));
}

// VRAM fallback (r10.5): change the free-VRAM reserve that nova_cuda_allocate
// keeps. The Rust side lowers it to a floor for one prompt tile when a fixed
// weight could not be made resident otherwise, then puts it back.
extern "C" int nova_cuda_set_reserve(void* handle, std::size_t reserve) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr) {
        return cudaErrorInvalidValue;
    }
    work->reserve = reserve;
    return cudaSuccess;
}

extern "C" void nova_cuda_free(int device, void* weights) {
    if (cudaSetDevice(device) == cudaSuccess) {
        cudaFree(weights);
    }
}

extern "C" int nova_cuda_upload(void* handle, void* weights, std::size_t capacity,
                               std::size_t at, const void* host, std::size_t bytes) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || weights == nullptr || host == nullptr || at > capacity ||
        bytes > capacity - at || bytes > work->max_upload) {
        return cudaErrorInvalidValue;
    }
    const auto status = cudaSetDevice(work->device);
    if (status != cudaSuccess) {
        return status;
    }
    auto* dst = static_cast<std::uint8_t*>(weights) + at;
    std::memcpy(work->host_upload, host, bytes);
    return finish(work->stream, cudaMemcpyAsync(
        dst, work->host_upload, bytes, cudaMemcpyHostToDevice, work->stream));
}

// Queue a weight upload on the promote stream when `host` is page-locked and
// return 0; return NO_CAPACITY (nothing queued) for pageable memory, which the
// caller then uploads with nova_cuda_upload. The host bytes and the target
// must stay untouched until nova_cuda_upload_wait returns.
extern "C" int nova_cuda_upload_async(void* handle, void* weights, std::size_t capacity,
                                      std::size_t at, const void* host, std::size_t bytes) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || weights == nullptr || host == nullptr || at > capacity ||
        bytes > capacity - at) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    if (status != cudaSuccess) {
        return status;
    }
    cudaPointerAttributes attributes{};
    status = cudaPointerGetAttributes(&attributes, host);
    if (status != cudaSuccess) {
        cudaGetLastError();
        return NO_CAPACITY;
    }
    if (attributes.type != cudaMemoryTypeHost) {
        return NO_CAPACITY;
    }
    if (work->promote == nullptr) {
        status = cudaStreamCreateWithFlags(&work->promote, cudaStreamNonBlocking);
        if (status != cudaSuccess) {
            work->promote = nullptr;
            return status;
        }
    }
    auto* dst = static_cast<std::uint8_t*>(weights) + at;
    return cudaMemcpyAsync(dst, host, bytes, cudaMemcpyHostToDevice, work->promote);
}

// Wait for every upload queued by nova_cuda_upload_async.
extern "C" int nova_cuda_upload_wait(void* handle) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (work->promote == nullptr) {
        return cudaSuccess;
    }
    const auto status = cudaSetDevice(work->device);
    if (status != cudaSuccess) {
        return status;
    }
    return cudaStreamSynchronize(work->promote);
}

extern "C" std::size_t nova_cuda_attention_bytes() {
    return ATTENTION_MAX_ROWS * (2 * ATTENTION_KV_WIDTH + ATTENTION_HEADS) * sizeof(float);
}

extern "C" int nova_cuda_attention(void* handle, float* scratch, std::size_t scratch_bytes,
                                   unsigned rows, const float* packed, const float* query_gate,
                                   float* output) {
    auto* work = static_cast<Workspace*>(handle);
    constexpr std::size_t output_width = ATTENTION_HEADS * ATTENTION_WIDTH;
    constexpr std::size_t query_width = 2 * output_width;
    if (work == nullptr || scratch == nullptr || packed == nullptr || query_gate == nullptr ||
        output == nullptr || rows == 0 || rows > ATTENTION_MAX_ROWS ||
        scratch_bytes < nova_cuda_attention_bytes() ||
        work->max_columns < query_width || work->max_rows < output_width) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    if (status != cudaSuccess) {
        return status;
    }
    const auto plane = std::size_t(rows) * ATTENTION_KV_WIDTH;
    auto* values = scratch + plane;
    auto* scores = values + plane;
    std::memcpy(work->host_input, query_gate, query_width * sizeof(float));
    status = cudaMemcpyAsync(work->input, work->host_input, query_width * sizeof(float),
                             cudaMemcpyHostToDevice, work->stream);
    if (status == cudaSuccess) {
        status = cudaMemcpyAsync(scratch, packed, 2 * plane * sizeof(float),
                                 cudaMemcpyHostToDevice, work->stream);
    }
    if (status == cudaSuccess) {
        const dim3 grid((rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, ATTENTION_HEADS);
        attention_scores<<<grid, WARPS_PER_BLOCK * WARP, 0, work->stream>>>(
            scratch, work->input, rows, scores);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) {
        attention_weighted_values<<<ATTENTION_HEADS, ATTENTION_WIDTH, 0, work->stream>>>(
            values, work->input, scores, rows, work->output);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) {
        status = cudaMemcpyAsync(work->host_output, work->output, output_width * sizeof(float),
                                 cudaMemcpyDeviceToHost, work->stream);
    }
    const int result = finish(work->stream, status);
    if (result == cudaSuccess) {
        std::memcpy(output, work->host_output, output_width * sizeof(float));
    }
    return result;
}

extern "C" int nova_cuda_matvec(void* handle, const void* weights, std::size_t capacity,
                               unsigned kind, std::size_t columns, std::size_t rows,
                               const float* input, float* output) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || weights == nullptr || input == nullptr || output == nullptr ||
        columns == 0 || columns > work->max_columns || rows == 0 || rows > work->max_rows) {
        return cudaErrorInvalidValue;
    }
    std::size_t stride = 0;
    switch (kind) {
    case Q8_0:
        if (columns % WARP != 0) {
            return cudaErrorInvalidValue;
        }
        stride = (columns / WARP) * Q8_BYTES;
        break;
    case BF16:
        stride = columns * sizeof(std::uint16_t);
        break;
    case F32:
        stride = columns * sizeof(float);
        break;
    default:
        return cudaErrorInvalidValue;
    }
    if (rows > capacity / stride || capacity != rows * stride) {
        return cudaErrorInvalidValue;
    }

    auto status = cudaSetDevice(work->device);
    if (status != cudaSuccess) {
        return status;
    }
    std::memcpy(work->host_input, input, columns * sizeof(float));
    status = cudaMemcpyAsync(work->input, work->host_input, columns * sizeof(float),
                             cudaMemcpyHostToDevice, work->stream);
    if (status != cudaSuccess) {
        return finish(work->stream, status);
    }
    const auto grid = static_cast<unsigned>((rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    constexpr unsigned threads = WARPS_PER_BLOCK * WARP;
    switch (kind) {
    case Q8_0:
        q8_gemv<<<grid, threads, 0, work->stream>>>(
            static_cast<const std::uint8_t*>(weights), columns, rows, work->input, work->output);
        break;
    case BF16:
        float_gemv<<<grid, threads, 0, work->stream>>>(
            static_cast<const std::uint16_t*>(weights), columns, rows, work->input, work->output);
        break;
    case F32:
        float_gemv<<<grid, threads, 0, work->stream>>>(
            static_cast<const float*>(weights), columns, rows, work->input, work->output);
        break;
    }
    status = cudaGetLastError();
    if (status == cudaSuccess) {
        status = cudaMemcpyAsync(work->host_output, work->output, rows * sizeof(float),
                                 cudaMemcpyDeviceToHost, work->stream);
    }
    const int result = finish(work->stream, status);
    if (result == cudaSuccess) {
        std::memcpy(output, work->host_output, rows * sizeof(float));
    }
    return result;
}

extern "C" int nova_cuda_experts_q8_launch(void* handle, const ExpertWeights* weights,
                                           std::size_t count, std::size_t columns,
                                           std::size_t middle, std::size_t rows,
                                           const float* input) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || weights == nullptr || input == nullptr ||
        count == 0 || count > MAX_EXPERT_BATCH || columns == 0 || middle == 0 || rows == 0 ||
        columns % WARP != 0 || middle % WARP != 0 || columns > work->max_columns ||
        middle > (work->max_columns - columns) / count || rows > work->max_rows / count) {
        return cudaErrorInvalidValue;
    }
    const std::size_t input_stride = (columns / WARP) * Q8_BYTES;
    const std::size_t down_stride = (middle / WARP) * Q8_BYTES;
    ExpertBatch batch{};
    for (std::size_t index = 0; index < count; ++index) {
        const auto& expert = weights[index];
        if (expert.gate == nullptr || expert.up == nullptr || expert.down == nullptr ||
            expert.gate_bytes != input_stride * middle || expert.up_bytes != input_stride * middle ||
            expert.down_bytes != down_stride * rows) {
            return cudaErrorInvalidValue;
        }
        batch.weights[index] = {
            static_cast<const std::uint8_t*>(expert.gate),
            static_cast<const std::uint8_t*>(expert.up),
            static_cast<const std::uint8_t*>(expert.down)
        };
    }

    auto status = cudaSetDevice(work->device);
    if (status != cudaSuccess) {
        return status;
    }
    std::memcpy(work->host_input, input, columns * sizeof(float));
    status = cudaMemcpyAsync(work->input, work->host_input, columns * sizeof(float),
                             cudaMemcpyHostToDevice, work->stream);
    // Both kernels share the existing workspace. The gate/up kernel writes
    // past the input vector, and the down kernel reads that same region.
    float* activation = work->input + columns;
    constexpr unsigned threads = WARPS_PER_BLOCK * WARP;
    if (status == cudaSuccess) {
        const auto grid = static_cast<unsigned>((count * middle + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
        expert_gate_up<<<grid, threads, 0, work->stream>>>(
            batch, count, columns, middle, work->input, activation);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) {
        const auto grid = static_cast<unsigned>((count * rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
        expert_down<<<grid, threads, 0, work->stream>>>(
            batch, count, middle, rows, activation, work->output);
        status = cudaGetLastError();
    }
    const std::size_t output_bytes = count * rows * sizeof(float);
    if (status == cudaSuccess) {
        status = cudaMemcpyAsync(work->host_output, work->output, output_bytes,
                                 cudaMemcpyDeviceToHost, work->stream);
    }
    if (status != cudaSuccess) {
        return finish(work->stream, status);
    }
    return cudaSuccess;
}

// Wait for the batch queued by nova_cuda_experts_q8_launch and copy its output.
extern "C" int nova_cuda_experts_q8_wait(void* handle, std::size_t count, std::size_t rows,
                                         float* output) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || output == nullptr || count == 0 || count > MAX_EXPERT_BATCH ||
        rows == 0 || rows > work->max_rows / count) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    if (status != cudaSuccess) {
        return status;
    }
    const int result = finish(work->stream, cudaSuccess);
    if (result == cudaSuccess) {
        std::memcpy(output, work->host_output, count * rows * sizeof(float));
    }
    return result;
}

extern "C" int nova_cuda_experts_q8(void* handle, const ExpertWeights* weights, std::size_t count,
                                    std::size_t columns, std::size_t middle, std::size_t rows,
                                    const float* input, float* output) {
    if (output == nullptr) {
        return cudaErrorInvalidValue;
    }
    const int launched = nova_cuda_experts_q8_launch(handle, weights, count, columns, middle,
                                                     rows, input);
    if (launched != cudaSuccess) {
        return launched;
    }
    return nova_cuda_experts_q8_wait(handle, count, rows, output);
}


namespace {
// Grow the lane scratch (device + pinned) to at least `floats` floats each.
cudaError_t ensure_lanes(Workspace* work, std::size_t floats) {
    if (work->lanes_floats >= floats) {
        return cudaSuccess;
    }
    if (work->lanes != nullptr) {
        cudaStreamSynchronize(work->stream);
        cudaFree(work->lanes);
        work->lanes = nullptr;
    }
    if (work->host_lanes != nullptr) {
        cudaFreeHost(work->host_lanes);
        work->host_lanes = nullptr;
    }
    work->lanes_floats = 0;
    auto status = cudaMalloc(reinterpret_cast<void**>(&work->lanes), floats * sizeof(float));
    if (status != cudaSuccess) {
        work->lanes = nullptr;
        return status;
    }
    status = cudaMallocHost(reinterpret_cast<void**>(&work->host_lanes), floats * sizeof(float));
    if (status != cudaSuccess) {
        cudaFree(work->lanes);
        work->lanes = nullptr;
        work->host_lanes = nullptr;
        return status;
    }
    work->lanes_floats = floats;
    return cudaSuccess;
}
}  // namespace

// Round 9: queue (lane, expert) pairs for `lanes` input vectors. Entry i uses
// weights[i] on input lane lane_of[i]. Outputs arrive from
// nova_cuda_experts_lanes_wait as count * rows floats in entry order.
extern "C" int nova_cuda_experts_lanes_launch(void* handle, const ExpertWeights* weights,
                                              const unsigned* lane_of, std::size_t count,
                                              std::size_t lanes, std::size_t columns,
                                              std::size_t middle, std::size_t rows,
                                              const float* inputs) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || weights == nullptr || lane_of == nullptr || inputs == nullptr ||
        count == 0 || count > MAX_LANE_BATCH || lanes == 0 || lanes > MAX_LANES ||
        columns == 0 || middle == 0 || rows == 0 || columns % WARP != 0 || middle % WARP != 0) {
        return cudaErrorInvalidValue;
    }
    const std::size_t input_stride = (columns / WARP) * Q8_BYTES;
    const std::size_t down_stride = (middle / WARP) * Q8_BYTES;
    LaneBatch batch{};
    for (std::size_t index = 0; index < count; ++index) {
        const auto& expert = weights[index];
        if (expert.gate == nullptr || expert.up == nullptr || expert.down == nullptr ||
            expert.gate_bytes != input_stride * middle || expert.up_bytes != input_stride * middle ||
            expert.down_bytes != down_stride * rows || lane_of[index] >= lanes) {
            return cudaErrorInvalidValue;
        }
        batch.weights[index] = {
            static_cast<const std::uint8_t*>(expert.gate),
            static_cast<const std::uint8_t*>(expert.up),
            static_cast<const std::uint8_t*>(expert.down)
        };
        batch.lane[index] = lane_of[index];
    }
    auto status = cudaSetDevice(work->device);
    if (status != cudaSuccess) {
        return status;
    }
    // Layout: inputs | activation | output. The pinned buffer mirrors it.
    const std::size_t in_floats = lanes * columns;
    const std::size_t act_floats = count * middle;
    const std::size_t out_floats = count * rows;
    status = ensure_lanes(work, in_floats + act_floats + out_floats);
    if (status != cudaSuccess) {
        return status;
    }
    float* d_in = work->lanes;
    float* d_act = d_in + in_floats;
    float* d_out = d_act + act_floats;
    std::memcpy(work->host_lanes, inputs, in_floats * sizeof(float));
    status = cudaMemcpyAsync(d_in, work->host_lanes, in_floats * sizeof(float),
                             cudaMemcpyHostToDevice, work->stream);
    constexpr unsigned threads = WARPS_PER_BLOCK * WARP;
    if (status == cudaSuccess) {
        const auto grid = static_cast<unsigned>((count * middle + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
        expert_gate_up_lanes<<<grid, threads, 0, work->stream>>>(batch, count, columns, middle, d_in, d_act);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) {
        const auto grid = static_cast<unsigned>((count * rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
        expert_down_lanes<<<grid, threads, 0, work->stream>>>(batch, count, middle, rows, d_act, d_out);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) {
        status = cudaMemcpyAsync(work->host_lanes + in_floats + act_floats, d_out,
                                 out_floats * sizeof(float), cudaMemcpyDeviceToHost, work->stream);
    }
    if (status != cudaSuccess) {
        return finish(work->stream, status);
    }
    return cudaSuccess;
}

extern "C" int nova_cuda_experts_lanes_wait(void* handle, std::size_t count, std::size_t lanes,
                                            std::size_t columns, std::size_t middle,
                                            std::size_t rows, float* output) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || output == nullptr || count == 0 || count > MAX_LANE_BATCH ||
        lanes == 0 || lanes > MAX_LANES || work->host_lanes == nullptr) {
        return cudaErrorInvalidValue;
    }
    const std::size_t at = lanes * columns + count * middle;
    if (at + count * rows > work->lanes_floats) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    if (status != cudaSuccess) {
        return status;
    }
    const int result = finish(work->stream, cudaSuccess);
    if (result == cudaSuccess) {
        std::memcpy(output, work->host_lanes + at, count * rows * sizeof(float));
    }
    return result;
}

// Round 9: device-to-device copy queued on the decode stream (DeltaNet state
// checkpoints for speculative verification). Ordered with the kernels that
// read and write the state; does not wait.
extern "C" int nova_cuda_device_copy(void* handle, void* dst, const void* src, std::size_t bytes) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || dst == nullptr || src == nullptr || bytes == 0) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    if (status != cudaSuccess) {
        return status;
    }
    status = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, work->stream);
    if (status != cudaSuccess) {
        return finish(work->stream, status);
    }
    return cudaSuccess;
}

// Several matrices that share one input; outputs are concatenated in order.
extern "C" int nova_cuda_matvec_many(void* handle, const ManyItem* items, std::size_t count,
                                    std::size_t columns, const float* input, float* output) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || items == nullptr || input == nullptr || output == nullptr ||
        count == 0 || count > MAX_MANY || columns == 0 || columns > work->max_columns) {
        return cudaErrorInvalidValue;
    }
    std::size_t total = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t stride = row_stride(items[i].kind, columns);
        if (items[i].weights == nullptr || stride == 0 || items[i].rows == 0 ||
            items[i].bytes != items[i].rows * stride || items[i].rows > work->max_rows - total) {
            return cudaErrorInvalidValue;
        }
        total += items[i].rows;
    }
    auto status = cudaSetDevice(work->device);
    if (status != cudaSuccess) {
        return status;
    }
    std::memcpy(work->host_input, input, columns * sizeof(float));
    status = cudaMemcpyAsync(work->input, work->host_input, columns * sizeof(float),
                             cudaMemcpyHostToDevice, work->stream);
    std::size_t at = 0;
    for (std::size_t i = 0; i < count && status == cudaSuccess; ++i) {
        status = static_cast<cudaError_t>(launch_gemv(work->stream, items[i].weights, items[i].kind,
                                                      columns, items[i].rows, work->input,
                                                      work->output + at));
        at += items[i].rows;
    }
    if (status == cudaSuccess) {
        status = cudaMemcpyAsync(work->host_output, work->output, total * sizeof(float),
                                 cudaMemcpyDeviceToHost, work->stream);
    }
    const int result = finish(work->stream, status);
    if (result == cudaSuccess) {
        std::memcpy(output, work->host_output, total * sizeof(float));
    }
    return result;
}

// Hyper-connection mixer: per-stream RMS norm, low-rank down projection,
// activations, up projection and gated stream average, in one round trip.
// `down_rows` is RANK (no residual injection) or RANK + STREAMS.
extern "C" int nova_cuda_mixer(void* handle, const float* gamma, const std::uint16_t* down,
                               std::size_t down_rows, const std::uint16_t* up, float eps,
                               const float* streams, float* hidden, float* inject) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || gamma == nullptr || down == nullptr || up == nullptr ||
        streams == nullptr || hidden == nullptr ||
        (down_rows != MIXER_RANK && down_rows != MIXER_RANK + MIXER_STREAMS) ||
        work->max_columns < MIXER_WIDE || work->max_rows < MIXER_WIDE) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    if (status != cudaSuccess) {
        return status;
    }
    float* normed = work->mixer;
    float* raw = normed + MIXER_WIDE;
    float* gates = raw + 512;
    float* outputs = gates + MIXER_WIDE;  // hidden then inject
    std::memcpy(work->host_input, streams, MIXER_WIDE * sizeof(float));
    status = cudaMemcpyAsync(work->input, work->host_input, MIXER_WIDE * sizeof(float),
                             cudaMemcpyHostToDevice, work->stream);
    if (status == cudaSuccess) {
        mixer_norm<<<MIXER_STREAMS, 256, 0, work->stream>>>(work->input, gamma, eps, normed);
        status = static_cast<cudaError_t>(
            launch_gemv(work->stream, down, BF16, MIXER_WIDE, down_rows, normed, raw));
    }
    if (status == cudaSuccess) {
        mixer_activate<<<1, 512, 0, work->stream>>>(raw, down_rows, outputs + MIXER_WIDTH);
        status = static_cast<cudaError_t>(
            launch_gemv(work->stream, up, BF16, MIXER_RANK, MIXER_WIDE, raw, gates));
    }
    if (status == cudaSuccess) {
        mixer_combine<<<MIXER_WIDTH / 256, 256, 0, work->stream>>>(normed, gates, outputs);
        status = cudaGetLastError();
    }
    const std::size_t count = MIXER_WIDTH + MIXER_STREAMS;
    if (status == cudaSuccess) {
        status = cudaMemcpyAsync(work->host_output, outputs, count * sizeof(float),
                                 cudaMemcpyDeviceToHost, work->stream);
    }
    const int result = finish(work->stream, status);
    if (result == cudaSuccess) {
        std::memcpy(hidden, work->host_output, MIXER_WIDTH * sizeof(float));
        if (inject != nullptr && down_rows > MIXER_RANK) {
            std::memcpy(inject, work->host_output + MIXER_WIDTH, MIXER_STREAMS * sizeof(float));
        }
    }
    return result;
}


extern "C" int nova_cuda_zero(void* handle, void* device, std::size_t bytes) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || device == nullptr) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    if (status != cudaSuccess) {
        return status;
    }
    return finish(work->stream, cudaMemsetAsync(device, 0, bytes, work->stream));
}

// Copy a recurrent state between device and host (chat snapshots). Waits for
// queued work first so the state is final.
extern "C" int nova_cuda_state_copy(void* handle, void* device, void* host, std::size_t bytes,
                                    int to_device) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || device == nullptr || host == nullptr) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    if (status != cudaSuccess) {
        return status;
    }
    status = cudaStreamSynchronize(work->stream);
    if (status != cudaSuccess) {
        return status;
    }
    return to_device ? cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice)
                     : cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost);
}

extern "C" std::size_t nova_cuda_delta_state_bytes() {
    return (DELTA_HISTORY + DELTA_MEMORY) * sizeof(float);
}

namespace {
// Queue a DeltaNet block reading `d_input` (device, 2048) and writing work->output.
struct StageTimer {
    bool on = false, init = false, armed = false;
    cudaEvent_t ev[16]{};
    int n = 0;
    double ms[16]{};
    long calls = 0;
};
StageTimer& stage_timer() {
    static StageTimer t;
    if (!t.init) {
        t.init = true;
        const char* env = std::getenv("NOVA_CUDA_TIMING");
        t.on = env != nullptr && env[0] == '2';
        if (t.on) for (auto& e : t.ev) cudaEventCreate(&e);
    }
    return t;
}
void stage(cudaStream_t stream) {
    auto& t = stage_timer();
    if (t.on && t.armed && t.n < 16) cudaEventRecord(t.ev[t.n++], stream);
}
void stage_arm(cudaStream_t stream) {
    auto& t = stage_timer();
    if (!t.on) return;
    t.armed = true; t.n = 0;
    stage(stream);
}
void stage_report() {
    auto& t = stage_timer();
    if (!t.on || !t.armed) return;
    t.armed = false;
    cudaEventSynchronize(t.ev[t.n - 1]);
    for (int i = 1; i < t.n; ++i) { float v = 0; cudaEventElapsedTime(&v, t.ev[i - 1], t.ev[i]); t.ms[i] += v; }
    if (++t.calls % 1000 == 0) {
        std::fprintf(stderr, "stage ms/call:");
        for (int i = 1; i < t.n; ++i) std::fprintf(stderr, " s%d=%.4f", i, t.ms[i] / t.calls);
        std::fprintf(stderr, "\n");
    }
}

cudaError_t enqueue_delta(Workspace* work, float* state, unsigned cursor,
                          const std::uint8_t* qkv_gate, const std::uint16_t* beta_alpha,
                          const float* conv_kernel, const float* ssm_a, const float* dt_bias,
                          const float* norm, const std::uint8_t* ssm_out, float eps,
                          const float* d_input) {
    constexpr std::size_t WIDTH = 2048;
    float* qkvg = work->mixer + DELTA_SCRATCH_AT;    // 12288
    float* ba = qkvg + DELTA_QKV + DELTA_INNER;      // 64
    float* conv = ba + 64;                           // 8192
    float* heads = conv + DELTA_QKV;                 // 4096
    auto status = static_cast<cudaError_t>(launch_gemv(work->stream, qkv_gate, Q8_0, WIDTH,
                                                       DELTA_QKV + DELTA_INNER, d_input, qkvg));
    stage(work->stream);
    if (status == cudaSuccess) {
        status = static_cast<cudaError_t>(launch_gemv(work->stream, beta_alpha, BF16, WIDTH,
                                                      2 * DELTA_VALUE_HEADS, d_input, ba));
    }
    stage(work->stream);
    if (status == cudaSuccess) {
        delta_conv<<<DELTA_QKV / 256, 256, 0, work->stream>>>(qkvg, conv_kernel, state, cursor, conv);
        delta_l2<<<2 * DELTA_KEY_HEADS, DELTA_HEAD, 0, work->stream>>>(conv, eps);
        stage(work->stream);
        delta_recur<<<DELTA_VALUE_HEADS, 256, 0, work->stream>>>(
            state + DELTA_HISTORY, conv, qkvg, ba, ssm_a, dt_bias, norm, eps, heads);
        status = cudaGetLastError();
    }
    stage(work->stream);
    if (status == cudaSuccess) {
        status = static_cast<cudaError_t>(
            launch_gemv(work->stream, ssm_out, Q8_0, DELTA_INNER, WIDTH, heads, work->output));
    }
    stage(work->stream);
    return status;
}

// Queue a mixer reading work->input (8192 streams). Writes hidden (2048)
// then inject (4) at the returned device pointer.
cudaError_t enqueue_mixer(Workspace* work, const float* gamma, const std::uint16_t* down,
                          std::size_t down_rows, const std::uint16_t* up, float eps,
                          float** outputs_out) {
    float* normed = work->mixer;
    float* raw = normed + MIXER_WIDE;
    float* gates = raw + 512;
    float* outputs = gates + MIXER_WIDE;
    *outputs_out = outputs;
    mixer_norm<<<MIXER_STREAMS, 256, 0, work->stream>>>(work->input, gamma, eps, normed);
    stage(work->stream);
    auto status = static_cast<cudaError_t>(
        launch_gemv(work->stream, down, BF16, MIXER_WIDE, down_rows, normed, raw));
    stage(work->stream);
    if (status == cudaSuccess) {
        mixer_activate<<<1, 512, 0, work->stream>>>(raw, down_rows, outputs + MIXER_WIDTH);
        stage(work->stream);
        status = static_cast<cudaError_t>(
            launch_gemv(work->stream, up, BF16, MIXER_RANK, MIXER_WIDE, raw, gates));
        stage(work->stream);
    }
    if (status == cudaSuccess) {
        mixer_combine<<<MIXER_WIDTH / 256, 256, 0, work->stream>>>(normed, gates, outputs);
        status = cudaGetLastError();
    }
    return status;
}

bool valid_mixer(Workspace* work, const void* gamma, const void* down, std::size_t down_rows,
                 const void* up) {
    return gamma != nullptr && down != nullptr && up != nullptr &&
           (down_rows == MIXER_RANK || down_rows == MIXER_RANK + MIXER_STREAMS) &&
           work->max_columns >= MIXER_WIDE && work->max_rows >= MIXER_WIDE;
}
}  // namespace

// Full Gated DeltaNet block for one token. `state` holds the convolution
// history followed by the head memories; `cursor` is the oldest history slot.
extern "C" int nova_cuda_delta(void* handle, float* state, unsigned cursor,
                               const std::uint8_t* qkv_gate, const std::uint16_t* beta_alpha,
                               const float* conv_kernel, const float* ssm_a, const float* dt_bias,
                               const float* norm, const std::uint8_t* ssm_out, float eps,
                               const float* input, float* output) {
    auto* work = static_cast<Workspace*>(handle);
    constexpr std::size_t WIDTH = 2048;
    if (work == nullptr || state == nullptr || qkv_gate == nullptr || beta_alpha == nullptr ||
        conv_kernel == nullptr || ssm_a == nullptr || dt_bias == nullptr || norm == nullptr ||
        ssm_out == nullptr || input == nullptr || output == nullptr ||
        cursor >= DELTA_TAPS - 1 || work->max_columns < WIDTH || work->max_rows < WIDTH) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    if (status != cudaSuccess) {
        return status;
    }
    std::memcpy(work->host_input, input, WIDTH * sizeof(float));
    status = cudaMemcpyAsync(work->input, work->host_input, WIDTH * sizeof(float),
                             cudaMemcpyHostToDevice, work->stream);
    if (status == cudaSuccess) {
        status = enqueue_delta(work, state, cursor, qkv_gate, beta_alpha, conv_kernel, ssm_a,
                               dt_bias, norm, ssm_out, eps, work->input);
    }
    if (status == cudaSuccess) {
        status = cudaMemcpyAsync(work->host_output, work->output, WIDTH * sizeof(float),
                                 cudaMemcpyDeviceToHost, work->stream);
    }
    const int result = finish(work->stream, status);
    if (result == cudaSuccess) {
        std::memcpy(output, work->host_output, WIDTH * sizeof(float));
    }
    return result;
}

// Mixer followed by a DeltaNet block on its hidden output: one round trip.
// Writes the block output (2048) and the residual injection (4).
extern "C" int nova_cuda_mixer_delta(void* handle, const float* gamma, const std::uint16_t* down,
                                     std::size_t down_rows, const std::uint16_t* up,
                                     float* state, unsigned cursor, const std::uint8_t* qkv_gate,
                                     const std::uint16_t* beta_alpha, const float* conv_kernel,
                                     const float* ssm_a, const float* dt_bias, const float* norm,
                                     const std::uint8_t* ssm_out, float eps, const float* streams,
                                     float* output, float* inject) {
    auto* work = static_cast<Workspace*>(handle);
    constexpr std::size_t WIDTH = 2048;
    if (work == nullptr || !valid_mixer(work, gamma, down, down_rows, up) || state == nullptr ||
        qkv_gate == nullptr || beta_alpha == nullptr || conv_kernel == nullptr ||
        ssm_a == nullptr || dt_bias == nullptr || norm == nullptr || ssm_out == nullptr ||
        streams == nullptr || output == nullptr || inject == nullptr ||
        down_rows != MIXER_RANK + MIXER_STREAMS || cursor >= DELTA_TAPS - 1) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    if (status != cudaSuccess) {
        return status;
    }
    CallTimer* timer = call_timer(0);
    timer_begin(timer, work->stream);
    stage_arm(work->stream);
    std::memcpy(work->host_input, streams, MIXER_WIDE * sizeof(float));
    const std::vector<std::uintptr_t> key = {
        1, word(gamma), word(down), down_rows, word(up), word(state), cursor, word(qkv_gate),
        word(beta_alpha), word(conv_kernel), word(ssm_a), word(dt_bias), word(norm),
        word(ssm_out), float_word(eps)};
    status = run_graph(work, key, [&]() -> cudaError_t {
        cudaError_t queued = cudaMemcpyAsync(work->input, work->host_input,
                                             MIXER_WIDE * sizeof(float),
                                             cudaMemcpyHostToDevice, work->stream);
        float* mixed = nullptr;
        if (queued == cudaSuccess) {
            queued = enqueue_mixer(work, gamma, down, down_rows, up, eps, &mixed);
        }
        if (queued == cudaSuccess) {
            stage(work->stream);
            queued = enqueue_delta(work, state, cursor, qkv_gate, beta_alpha, conv_kernel, ssm_a,
                                   dt_bias, norm, ssm_out, eps, mixed);
        }
        if (queued == cudaSuccess) {
            queued = cudaMemcpyAsync(work->host_output, work->output, WIDTH * sizeof(float),
                                     cudaMemcpyDeviceToHost, work->stream);
        }
        if (queued == cudaSuccess) {
            queued = cudaMemcpyAsync(work->host_output + WIDTH, mixed + MIXER_WIDTH,
                                     MIXER_STREAMS * sizeof(float), cudaMemcpyDeviceToHost,
                                     work->stream);
        }
        return queued;
    });
    timer_mark(timer, work->stream);
    const int result = finish(work->stream, status);
    if (result == cudaSuccess) {
        std::memcpy(output, work->host_output, WIDTH * sizeof(float));
        std::memcpy(inject, work->host_output + WIDTH, MIXER_STREAMS * sizeof(float));
    }
    timer_end(timer);
    stage_report();
    return result;
}

// Mixer followed by several matrices applied to its hidden output. Writes
// hidden (2048), inject (4), then the concatenated projections.
extern "C" int nova_cuda_mixer_many(void* handle, const float* gamma, const std::uint16_t* down,
                                    std::size_t down_rows, const std::uint16_t* up, float eps,
                                    const ManyItem* items, std::size_t count,
                                    const float* streams, float* output) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || !valid_mixer(work, gamma, down, down_rows, up) || items == nullptr ||
        count > MAX_MANY || streams == nullptr || output == nullptr) {
        return cudaErrorInvalidValue;
    }
    const std::size_t head = MIXER_WIDTH + MIXER_STREAMS;
    std::size_t total = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t stride = row_stride(items[i].kind, MIXER_WIDTH);
        if (items[i].weights == nullptr || stride == 0 || items[i].rows == 0 ||
            items[i].bytes != items[i].rows * stride ||
            items[i].rows > work->max_rows - head - total) {
            return cudaErrorInvalidValue;
        }
        total += items[i].rows;
    }
    auto status = cudaSetDevice(work->device);
    if (status != cudaSuccess) {
        return status;
    }
    CallTimer* timer = call_timer(1);
    timer_begin(timer, work->stream);
    std::memcpy(work->host_input, streams, MIXER_WIDE * sizeof(float));
    std::vector<std::uintptr_t> key = {2, word(gamma), word(down), down_rows, word(up),
                                       float_word(eps), count};
    for (std::size_t i = 0; i < count; ++i) {
        key.push_back(word(items[i].weights));
        key.push_back(items[i].kind);
        key.push_back(items[i].rows);
    }
    status = run_graph(work, key, [&]() -> cudaError_t {
        cudaError_t queued = cudaMemcpyAsync(work->input, work->host_input,
                                             MIXER_WIDE * sizeof(float),
                                             cudaMemcpyHostToDevice, work->stream);
        float* mixed = nullptr;
        if (queued == cudaSuccess) {
            queued = enqueue_mixer(work, gamma, down, down_rows, up, eps, &mixed);
        }
        std::size_t at = 0;
        for (std::size_t i = 0; i < count && queued == cudaSuccess; ++i) {
            queued = static_cast<cudaError_t>(launch_gemv(work->stream, items[i].weights,
                                                          items[i].kind, MIXER_WIDTH,
                                                          items[i].rows, mixed,
                                                          work->output + at));
            at += items[i].rows;
        }
        if (queued == cudaSuccess) {
            queued = cudaMemcpyAsync(work->host_output, mixed, head * sizeof(float),
                                     cudaMemcpyDeviceToHost, work->stream);
        }
        if (queued == cudaSuccess && total > 0) {
            queued = cudaMemcpyAsync(work->host_output + head, work->output,
                                     total * sizeof(float), cudaMemcpyDeviceToHost,
                                     work->stream);
        }
        return queued;
    });
    timer_mark(timer, work->stream);
    const int result = finish(work->stream, status);
    if (result == cudaSuccess) {
        std::memcpy(output, work->host_output, (head + total) * sizeof(float));
    }
    timer_end(timer);
    return result;
}

// ---- Prompt tiles: many tokens per launch ---------------------------------
// Each kernel applies the single-token kernel's arithmetic, in the same order,
// to every token of a tile, so a tile matches token-by-token GPU results.
namespace {
constexpr unsigned GEMM_TOKENS = 16;
constexpr std::size_t RAW_STRIDE = 264;  // MIXER_RANK + MIXER_STREAMS, padded
constexpr std::size_t DELTA_QKVG = DELTA_QKV + DELTA_INNER;
// Round 10: lanes a DeltaNet rollback journal holds (qkvg rows, then ba rows
// at JOURNAL_LANES * DELTA_QKVG).
constexpr std::size_t JOURNAL_LANES = 9;
constexpr std::size_t JOURNAL_FLOATS = JOURNAL_LANES * (DELTA_QKVG + 64);

bool delta_per_token() {
    static const bool per_token = [] {
        const char* value = std::getenv("NOVA_DELTA_SEQ");
        return value != nullptr && std::strcmp(value, "0") == 0;
    }();
    return per_token;
}

// One warp per weight row; each decoded weight is applied to up to
// GEMM_TOKENS tokens. Per-token sums follow q8_gemv exactly.
__global__ void q8_gemm(const std::uint8_t* weights, std::size_t columns, std::size_t rows,
                        const float* input, std::size_t in_stride, std::size_t tokens,
                        float* output, std::size_t out_stride) {
    const unsigned lane = threadIdx.x % WARP;
    const std::size_t row = std::size_t(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP;
    if (row >= rows) {
        return;
    }
    const std::size_t blocks = columns / WARP;
    const std::uint8_t* base = weights + row * blocks * Q8_BYTES;
    for (std::size_t first = 0; first < tokens; first += GEMM_TOKENS) {
        const std::size_t count = tokens - first < GEMM_TOKENS ? tokens - first : GEMM_TOKENS;
        float partial[GEMM_TOKENS];
#pragma unroll
        for (unsigned t = 0; t < GEMM_TOKENS; ++t) {
            partial[t] = 0.0f;
        }
        const std::uint8_t* weight = base;
        const float* x = input + first * in_stride + lane;
        for (std::size_t block = 0; block < blocks; ++block, weight += Q8_BYTES) {
            const float w = q8_value(weight, lane);
#pragma unroll
            for (unsigned t = 0; t < GEMM_TOKENS; ++t) {
                if (t < count) {
                    partial[t] = __fmaf_rn(w, x[t * in_stride + block * WARP], partial[t]);
                }
            }
        }
#pragma unroll
        for (unsigned t = 0; t < GEMM_TOKENS; ++t) {
            const float sum = warp_sum(partial[t]);
            if (lane == 0 && t < count) {
                output[(first + t) * out_stride + row] = sum;
            }
        }
    }
}

// BF16 or F32 rows, same pattern; per-token sums follow float_gemv exactly.
template <typename Weight>
__global__ void float_gemm(const Weight* weights, std::size_t columns, std::size_t rows,
                           const float* input, std::size_t in_stride, std::size_t tokens,
                           float* output, std::size_t out_stride) {
    const unsigned lane = threadIdx.x % WARP;
    const std::size_t row = std::size_t(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP;
    if (row >= rows) {
        return;
    }
    const Weight* weight = weights + row * columns;
    for (std::size_t first = 0; first < tokens; first += GEMM_TOKENS) {
        const std::size_t count = tokens - first < GEMM_TOKENS ? tokens - first : GEMM_TOKENS;
        float partial[GEMM_TOKENS];
#pragma unroll
        for (unsigned t = 0; t < GEMM_TOKENS; ++t) {
            partial[t] = 0.0f;
        }
        const float* x = input + first * in_stride;
        for (std::size_t column = lane; column < columns; column += WARP) {
            const float w = to_float(weight[column]);
#pragma unroll
            for (unsigned t = 0; t < GEMM_TOKENS; ++t) {
                if (t < count) {
                    partial[t] = __fmaf_rn(w, x[t * in_stride + column], partial[t]);
                }
            }
        }
#pragma unroll
        for (unsigned t = 0; t < GEMM_TOKENS; ++t) {
            const float sum = warp_sum(partial[t]);
            if (lane == 0 && t < count) {
                output[(first + t) * out_stride + row] = sum;
            }
        }
    }
}

// mixer_norm with the token in blockIdx.y.
__global__ void mixer_norm_batch(const float* streams, const float* gamma, float eps,
                                 float* normed) {
    __shared__ float partial[32];
    const std::size_t token = blockIdx.y;
    const float* x = streams + token * MIXER_WIDE + blockIdx.x * MIXER_WIDTH;
    float sum = 0.0f;
    for (std::size_t i = threadIdx.x; i < MIXER_WIDTH; i += blockDim.x) {
        sum += x[i] * x[i];
    }
    sum = warp_sum(sum);
    if (threadIdx.x % WARP == 0) {
        partial[threadIdx.x / WARP] = sum;
    }
    __syncthreads();
    if (threadIdx.x < WARP) {
        float v = threadIdx.x < blockDim.x / WARP ? partial[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) {
            partial[0] = rsqrtf(v / float(MIXER_WIDTH) + eps);
        }
    }
    __syncthreads();
    const float inv = partial[0];
    const float* g = gamma + blockIdx.x * MIXER_WIDTH;
    float* out = normed + token * MIXER_WIDE + blockIdx.x * MIXER_WIDTH;
    for (std::size_t i = threadIdx.x; i < MIXER_WIDTH; i += blockDim.x) {
        out[i] = x[i] * inv * g[i];
    }
}

// mixer_activate per token: raw rows have RAW_STRIDE, inject has 4 per token.
__global__ void mixer_activate_batch(float* raw, std::size_t rows, float* inject) {
    const std::size_t i = threadIdx.x;
    if (i >= rows) {
        return;
    }
    float* r = raw + std::size_t(blockIdx.y) * RAW_STRIDE;
    const float v = r[i] / float(MIXER_STREAMS);
    if (i < MIXER_RANK) {
        r[i] = v * sigmoidf_stable(v);
    } else {
        inject[std::size_t(blockIdx.y) * MIXER_STREAMS + i - MIXER_RANK] = 2.0f * sigmoidf_stable(v);
    }
}

__global__ void mixer_combine_batch(const float* normed, const float* gates, float* hidden) {
    const std::size_t c = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= MIXER_WIDTH) {
        return;
    }
    const std::size_t token = blockIdx.y;
    float sum = 0.0f;
    for (unsigned s = 0; s < MIXER_STREAMS; ++s) {
        const std::size_t at = token * MIXER_WIDE + s * MIXER_WIDTH + c;
        sum += normed[at] * sigmoidf_stable(gates[at]);
    }
    hidden[token * MIXER_WIDTH + c] = sum / float(MIXER_STREAMS);
}

// delta_conv for consecutive tokens: one thread per channel walks the tile in order.
__global__ void delta_conv_batch(const float* qkvg, const float* kernel, float* history,
                                 unsigned cursor, std::size_t tokens, float* out) {
    const std::size_t c = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= DELTA_QKV) {
        return;
    }
    const float* w = kernel + c * DELTA_TAPS;
    for (std::size_t t = 0; t < tokens; ++t) {
        const unsigned at = unsigned((cursor + t) % (DELTA_TAPS - 1));
        const float x = qkvg[t * DELTA_QKVG + c];
        float value = 0.0f;
        for (unsigned tap = 0; tap + 1 < DELTA_TAPS; ++tap) {
            value += history[((at + tap) % (DELTA_TAPS - 1)) * DELTA_QKV + c] * w[tap];
        }
        value += x * w[DELTA_TAPS - 1];
        history[at * DELTA_QKV + c] = x;
        out[t * DELTA_QKV + c] = value * sigmoidf_stable(value);
    }
}

__global__ void delta_l2_batch(float* qk, float eps) {
    float* head = qk + std::size_t(blockIdx.y) * DELTA_QKV + blockIdx.x * DELTA_HEAD;
    __shared__ float partial[4];
    const float v = head[threadIdx.x];
    float sum = warp_sum(v * v);
    if (threadIdx.x % WARP == 0) {
        partial[threadIdx.x / WARP] = sum;
    }
    __syncthreads();
    const float total = partial[0] + partial[1] + partial[2] + partial[3];
    head[threadIdx.x] = v * rsqrtf(total + eps);
}

// streams += branch * inject, multiply then add, as the CPU residual does.
__global__ void residual_batch(float* streams, const float* branch, const float* inject) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= MIXER_WIDE) {
        return;
    }
    const std::size_t token = blockIdx.y;
    float* value = streams + token * MIXER_WIDE + i;
    const float update = __fmul_rn(branch[token * MIXER_WIDTH + i % MIXER_WIDTH],
                                   inject[token * MIXER_STREAMS + i / MIXER_WIDTH]);
    *value = __fadd_rn(*value, update);
}

// ---- Shared-memory tiled GEMM for prompt tiles ------------------------------
// A block computes TILE_ROWS weight rows x TILE_TOKENS tokens; each of the
// 256 threads owns a 4 x 4 micro-tile. Weights are decoded to fp32 in shared
// memory one 32-column step at a time, so inputs are read once per 64 rows
// instead of once per row. Plain fp32 FMA, no activation quantization.
constexpr unsigned TILE_ROWS = 64;
constexpr unsigned TILE_TOKENS = 64;
constexpr unsigned TILE_K = 32;
constexpr unsigned TILE_THREADS = 256;
constexpr unsigned TILE_PAD = TILE_ROWS + 4;

template <unsigned KIND>
__device__ void load_weight_step(const void* weights, std::size_t columns, std::size_t rows,
                                 std::size_t row0, std::size_t k0, float (*ws)[TILE_PAD]) {
    const unsigned r = threadIdx.x >> 2;
    const unsigned c0 = (threadIdx.x & 3) * 8;
    const std::size_t row = row0 + r;
    float v[8];
    if (row < rows) {
        if constexpr (KIND == Q8_0) {
            const auto* block = static_cast<const std::uint8_t*>(weights) +
                                (row * (columns / WARP) + k0 / WARP) * Q8_BYTES;
            const auto scale_bits =
                static_cast<unsigned short>(unsigned(block[0]) | (unsigned(block[1]) << 8));
            const float scale = __half2float(__ushort_as_half(scale_bits));
            const auto* q = reinterpret_cast<const std::int8_t*>(block + 2) + c0;
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                v[i] = static_cast<float>(q[i]) * scale;
            }
        } else if constexpr (KIND == BF16) {
            const auto* w = static_cast<const std::uint16_t*>(weights) + row * columns + k0 + c0;
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                v[i] = to_float(w[i]);
            }
        } else {
            const auto* w = static_cast<const float*>(weights) + row * columns + k0 + c0;
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                v[i] = w[i];
            }
        }
    } else {
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            v[i] = 0.0f;
        }
    }
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        ws[c0 + i][r] = v[i];
    }
}

// One output tile. Token j (< count) reads input row `index ? index[j] : j`
// and writes output row j.
template <unsigned KIND>
__device__ void gemm_tile(const void* weights, std::size_t columns, std::size_t rows,
                          std::size_t row0, const float* input, std::size_t in_stride,
                          const unsigned* index, unsigned count, float* output,
                          std::size_t out_stride) {
    __shared__ __align__(16) float ws[TILE_K][TILE_PAD];
    __shared__ __align__(16) float xs[TILE_K][TILE_PAD];
    const unsigned ty = threadIdx.x / 16;  // row group
    const unsigned tx = threadIdx.x % 16;  // token group
    const unsigned lt = threadIdx.x >> 2;  // token this thread loads
    const unsigned lc = (threadIdx.x & 3) * 8;
    const float* x_row = nullptr;
    if (lt < count) {
        x_row = input + std::size_t(index != nullptr ? index[lt] : lt) * in_stride;
    }
    float acc[4][4] = {};
    for (std::size_t k0 = 0; k0 < columns; k0 += TILE_K) {
        load_weight_step<KIND>(weights, columns, rows, row0, k0, ws);
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            xs[lc + i][lt] = x_row != nullptr ? x_row[k0 + lc + i] : 0.0f;
        }
        __syncthreads();
        // Blocked summation: each 32-column step is summed on its own, then
        // added to the total, keeping rounding error close to the warp tree.
        float step[4][4] = {};
#pragma unroll 8
        for (unsigned k = 0; k < TILE_K; ++k) {
            const float4 a = *reinterpret_cast<const float4*>(&ws[k][ty * 4]);
            const float4 b = *reinterpret_cast<const float4*>(&xs[k][tx * 4]);
            const float av[4] = {a.x, a.y, a.z, a.w};
            const float bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    step[i][j] = __fmaf_rn(av[i], bv[j], step[i][j]);
                }
            }
        }
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                acc[i][j] = __fadd_rn(acc[i][j], step[i][j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned token = tx * 4 + j;
        if (token >= count) {
            continue;
        }
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const std::size_t row = row0 + ty * 4 + i;
            if (row < rows) {
                output[std::size_t(token) * out_stride + row] = acc[i][j];
            }
        }
    }
}

// ---- Large tile: 128 rows x 128 tokens, 8 x 8 per thread -------------------
// Same per-output summation order as gemm_tile (32-column steps summed on
// their own, then added in order), so results are bit-identical; the next
// step's global loads are held in registers while the current step computes.
constexpr unsigned BIG = 128;
constexpr unsigned BIG_PAD = BIG + 4;

template <unsigned KIND>
__device__ void load_weight_regs(const void* weights, std::size_t columns, std::size_t rows,
                                 std::size_t row0, std::size_t k0, float (&v)[16]) {
    const unsigned r = threadIdx.x >> 1;
    const unsigned c0 = (threadIdx.x & 1) * 16;
    const std::size_t row = row0 + r;
    if (row >= rows) {
#pragma unroll
        for (unsigned i = 0; i < 16; ++i) {
            v[i] = 0.0f;
        }
        return;
    }
    if constexpr (KIND == Q8_0) {
        const auto* block = static_cast<const std::uint8_t*>(weights) +
                            (row * (columns / WARP) + k0 / WARP) * Q8_BYTES;
        const auto scale_bits =
            static_cast<unsigned short>(unsigned(block[0]) | (unsigned(block[1]) << 8));
        const float scale = __half2float(__ushort_as_half(scale_bits));
        const auto* q = reinterpret_cast<const std::int8_t*>(block + 2) + c0;
#pragma unroll
        for (unsigned i = 0; i < 16; ++i) {
            v[i] = static_cast<float>(q[i]) * scale;
        }
    } else if constexpr (KIND == BF16) {
        const auto* w = static_cast<const std::uint16_t*>(weights) + row * columns + k0 + c0;
#pragma unroll
        for (unsigned i = 0; i < 16; ++i) {
            v[i] = to_float(w[i]);
        }
    } else {
        const auto* w = static_cast<const float*>(weights) + row * columns + k0 + c0;
#pragma unroll
        for (unsigned i = 0; i < 16; ++i) {
            v[i] = w[i];
        }
    }
}

// Input slice for a tile of 16*NJ tokens: each thread loads XPER floats of
// one token's 32-column step.
template <unsigned NJ>
__device__ void load_input_regs(const float* x_row, std::size_t k0, float (&v)[2 * NJ]) {
    constexpr unsigned XPER = 2 * NJ;
    const unsigned c0 = (threadIdx.x % (TILE_K / XPER)) * XPER;
    if (x_row == nullptr) {
#pragma unroll
        for (unsigned i = 0; i < XPER; ++i) {
            v[i] = 0.0f;
        }
        return;
    }
#pragma unroll
    for (unsigned i = 0; i < XPER; ++i) {
        v[i] = x_row[k0 + c0 + i];
    }
}

// 128 rows x 16*NJ tokens; each thread owns 8 rows x NJ tokens.
template <unsigned KIND, unsigned NJ>
__device__ void gemm_tile_big(const void* weights, std::size_t columns, std::size_t rows,
                              std::size_t row0, const float* input, std::size_t in_stride,
                              const unsigned* index, unsigned count, float* output,
                              std::size_t out_stride) {
    constexpr unsigned BN = 16 * NJ;
    constexpr unsigned XPER = 2 * NJ;
    __shared__ __align__(16) float ws[TILE_K][BIG_PAD];
    __shared__ __align__(16) float xs[TILE_K][BN + 4];
    const unsigned ty = threadIdx.x / 16;  // rows ty*4 .. +4 and +64
    const unsigned tx = threadIdx.x % 16;  // tokens tx*4 .. +4 (and +64 when NJ == 8)
    const unsigned lr = threadIdx.x >> 1;  // weight row this thread loads
    const unsigned lc = (threadIdx.x & 1) * 16;
    const unsigned xt = threadIdx.x / (TILE_K / XPER);  // token this thread loads
    const unsigned xc = (threadIdx.x % (TILE_K / XPER)) * XPER;
    const float* x_row = nullptr;
    if (xt < count) {
        x_row = input + std::size_t(index != nullptr ? index[xt] : xt) * in_stride;
    }
    float acc[8][NJ] = {};
    float wv[16];
    float xv[XPER];
    load_weight_regs<KIND>(weights, columns, rows, row0, 0, wv);
    load_input_regs<NJ>(x_row, 0, xv);
    for (std::size_t k0 = 0; k0 < columns; k0 += TILE_K) {
#pragma unroll
        for (unsigned i = 0; i < 16; ++i) {
            ws[lc + i][lr] = wv[i];
        }
#pragma unroll
        for (unsigned i = 0; i < XPER; ++i) {
            xs[xc + i][xt] = xv[i];
        }
        __syncthreads();
        if (k0 + TILE_K < columns) {
            load_weight_regs<KIND>(weights, columns, rows, row0, k0 + TILE_K, wv);
            load_input_regs<NJ>(x_row, k0 + TILE_K, xv);
        }
        float step[8][NJ] = {};
#pragma unroll 4
        for (unsigned k = 0; k < TILE_K; ++k) {
            const float4 a0 = *reinterpret_cast<const float4*>(&ws[k][ty * 4]);
            const float4 a1 = *reinterpret_cast<const float4*>(&ws[k][64 + ty * 4]);
            const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            float bv[NJ];
            const float4 b0 = *reinterpret_cast<const float4*>(&xs[k][tx * 4]);
            bv[0] = b0.x; bv[1] = b0.y; bv[2] = b0.z; bv[3] = b0.w;
            if constexpr (NJ == 8) {
                const float4 b1 = *reinterpret_cast<const float4*>(&xs[k][64 + tx * 4]);
                bv[4] = b1.x; bv[5] = b1.y; bv[6] = b1.z; bv[7] = b1.w;
            }
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
#pragma unroll
                for (unsigned j = 0; j < NJ; ++j) {
                    step[i][j] = __fmaf_rn(av[i], bv[j], step[i][j]);
                }
            }
        }
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
#pragma unroll
            for (unsigned j = 0; j < NJ; ++j) {
                acc[i][j] = __fadd_rn(acc[i][j], step[i][j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned j = 0; j < NJ; ++j) {
        const unsigned token = (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
        if (token >= count) {
            continue;
        }
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const std::size_t row = row0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + i - 4);
            if (row < rows) {
                output[std::size_t(token) * out_stride + row] = acc[i][j];
            }
        }
    }
}

// Token width of the big tile (8 -> 128 tokens; 4 -> 64 measured slower).
constexpr unsigned BIG_NJ = 8;
constexpr unsigned BIG_TOKENS = 16 * BIG_NJ;

template <unsigned KIND>
__global__ void __launch_bounds__(256) tiled_gemm_big(const void* weights, std::size_t columns,
                                                      std::size_t rows, const float* input,
                                                      std::size_t in_stride, std::size_t tokens,
                                                      float* output, std::size_t out_stride) {
    const std::size_t t0 = std::size_t(blockIdx.y) * BIG_TOKENS;
    const unsigned count =
        static_cast<unsigned>(tokens - t0 < BIG_TOKENS ? tokens - t0 : BIG_TOKENS);
    gemm_tile_big<KIND, BIG_NJ>(weights, columns, rows, std::size_t(blockIdx.x) * BIG,
                                input + t0 * in_stride, in_stride, nullptr, count,
                                output + t0 * out_stride, out_stride);
}

template <unsigned KIND>
__global__ void tiled_gemm(const void* weights, std::size_t columns, std::size_t rows,
                           const float* input, std::size_t in_stride, std::size_t tokens,
                           float* output, std::size_t out_stride) {
    const std::size_t t0 = std::size_t(blockIdx.y) * TILE_TOKENS;
    const unsigned count =
        static_cast<unsigned>(tokens - t0 < TILE_TOKENS ? tokens - t0 : TILE_TOKENS);
    gemm_tile<KIND>(weights, columns, rows, std::size_t(blockIdx.x) * TILE_ROWS,
                    input + t0 * in_stride, in_stride, nullptr, count, output + t0 * out_stride,
                    out_stride);
}

bool tiled_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("NOVA_TILED_GEMM");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

bool big_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("NOVA_BIG_GEMM");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

// Set around calls whose results must match the per-token q8_gemv (warp
// kernels only; see nova_cuda_exact_gemm).
bool g_exact_gemm = false;

// Exact-integer tensor-core Q8_0 GEMM (defined with the expert kernels); returns
// -1 when it does not apply, so the caller runs the FP32 kernels.
int launch_gemm_tc(cudaStream_t stream, const void* weights, std::size_t columns,
                   std::size_t rows, const float* input, std::size_t in_stride,
                   std::size_t tokens, float* output, std::size_t out_stride);

// ---- Round 10: exact multi-lane GEMM for small verify batches -------------
// One warp per weight row, NT tokens (1..MAX_EXACT_LANES) known at compile
// time. Per token the FMA sequence is the one of q8_dot / float_gemv (one
// partial per warp lane, columns in order), so every result has the same
// bits as the single-token GPU matvec. What changes against q8_gemm: the
// loads of GEMV_UNROLL weight blocks are issued before their FMAs (as in
// q8_dot) and the token loop is unrolled, so each decoded weight is reused
// NT times from registers and more memory requests are in flight.
constexpr unsigned MAX_EXACT_LANES = 9;

template <unsigned NT>
__global__ void q8_gemm_lanes(const std::uint8_t* weights, std::size_t columns, std::size_t rows,
                              const float* input, std::size_t in_stride, float* output,
                              std::size_t out_stride) {
    const unsigned lane = threadIdx.x % WARP;
    const std::size_t row = std::size_t(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP;
    if (row >= rows) {
        return;
    }
    const std::size_t blocks = columns / WARP;
    const std::uint8_t* weight = weights + row * blocks * Q8_BYTES;
    float partial[NT];
#pragma unroll
    for (unsigned t = 0; t < NT; ++t) {
        partial[t] = 0.0f;
    }
    std::size_t block = 0;
    for (; block + GEMV_UNROLL <= blocks; block += GEMV_UNROLL) {
        float w[GEMV_UNROLL];
#pragma unroll
        for (unsigned u = 0; u < GEMV_UNROLL; ++u) {
            w[u] = q8_value(weight + (block + u) * Q8_BYTES, lane);
        }
#pragma unroll
        for (unsigned t = 0; t < NT; ++t) {
            const float* x = input + t * in_stride + block * WARP + lane;
            float xv[GEMV_UNROLL];
#pragma unroll
            for (unsigned u = 0; u < GEMV_UNROLL; ++u) {
                xv[u] = x[u * WARP];
            }
#pragma unroll
            for (unsigned u = 0; u < GEMV_UNROLL; ++u) {
                partial[t] = __fmaf_rn(w[u], xv[u], partial[t]);
            }
        }
    }
    for (; block < blocks; ++block) {
        const float w = q8_value(weight + block * Q8_BYTES, lane);
#pragma unroll
        for (unsigned t = 0; t < NT; ++t) {
            partial[t] = __fmaf_rn(w, input[t * in_stride + block * WARP + lane], partial[t]);
        }
    }
#pragma unroll
    for (unsigned t = 0; t < NT; ++t) {
        const float sum = warp_sum(partial[t]);
        if (lane == 0) {
            output[t * out_stride + row] = sum;
        }
    }
}

template <unsigned NT, typename Weight>
__global__ void float_gemm_lanes(const Weight* weights, std::size_t columns, std::size_t rows,
                                 const float* input, std::size_t in_stride, float* output,
                                 std::size_t out_stride) {
    const unsigned lane = threadIdx.x % WARP;
    const std::size_t row = std::size_t(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP;
    if (row >= rows) {
        return;
    }
    const Weight* weight = weights + row * columns;
    float partial[NT];
#pragma unroll
    for (unsigned t = 0; t < NT; ++t) {
        partial[t] = 0.0f;
    }
    for (std::size_t column = lane; column < columns; column += WARP) {
        const float w = to_float(weight[column]);
#pragma unroll
        for (unsigned t = 0; t < NT; ++t) {
            partial[t] = __fmaf_rn(w, input[t * in_stride + column], partial[t]);
        }
    }
#pragma unroll
    for (unsigned t = 0; t < NT; ++t) {
        const float sum = warp_sum(partial[t]);
        if (lane == 0) {
            output[t * out_stride + row] = sum;
        }
    }
}

template <unsigned NT>
int launch_lanes_nt(cudaStream_t stream, const void* weights, unsigned kind, std::size_t columns,
                    std::size_t rows, const float* input, std::size_t in_stride, float* output,
                    std::size_t out_stride) {
    const auto grid = static_cast<unsigned>((rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    constexpr unsigned threads = WARPS_PER_BLOCK * WARP;
    switch (kind) {
    case Q8_0:
        if (columns % WARP != 0) {
            return cudaErrorInvalidValue;
        }
        q8_gemm_lanes<NT><<<grid, threads, 0, stream>>>(static_cast<const std::uint8_t*>(weights),
                                                         columns, rows, input, in_stride, output,
                                                         out_stride);
        break;
    case BF16:
        float_gemm_lanes<NT><<<grid, threads, 0, stream>>>(
            static_cast<const std::uint16_t*>(weights), columns, rows, input, in_stride, output,
            out_stride);
        break;
    case F32:
        float_gemm_lanes<NT><<<grid, threads, 0, stream>>>(static_cast<const float*>(weights),
                                                            columns, rows, input, in_stride,
                                                            output, out_stride);
        break;
    default:
        return cudaErrorInvalidValue;
    }
    return static_cast<int>(cudaGetLastError());
}

bool lane_gemm_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("NOVA_LANE_GEMM");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

// Exact GEMM for 1..MAX_EXACT_LANES tokens; -1 when it does not apply.
int launch_exact_lanes(cudaStream_t stream, const void* weights, unsigned kind,
                       std::size_t columns, std::size_t rows, const float* input,
                       std::size_t in_stride, std::size_t tokens, float* output,
                       std::size_t out_stride) {
    if (!lane_gemm_enabled()) {
        return -1;
    }
    switch (tokens) {
    case 1: return launch_lanes_nt<1>(stream, weights, kind, columns, rows, input, in_stride, output, out_stride);
    case 2: return launch_lanes_nt<2>(stream, weights, kind, columns, rows, input, in_stride, output, out_stride);
    case 3: return launch_lanes_nt<3>(stream, weights, kind, columns, rows, input, in_stride, output, out_stride);
    case 4: return launch_lanes_nt<4>(stream, weights, kind, columns, rows, input, in_stride, output, out_stride);
    case 5: return launch_lanes_nt<5>(stream, weights, kind, columns, rows, input, in_stride, output, out_stride);
    case 6: return launch_lanes_nt<6>(stream, weights, kind, columns, rows, input, in_stride, output, out_stride);
    case 7: return launch_lanes_nt<7>(stream, weights, kind, columns, rows, input, in_stride, output, out_stride);
    case 8: return launch_lanes_nt<8>(stream, weights, kind, columns, rows, input, in_stride, output, out_stride);
    case 9: return launch_lanes_nt<9>(stream, weights, kind, columns, rows, input, in_stride, output, out_stride);
    default: return -1;
    }
}

int launch_gemm(cudaStream_t stream, const void* weights, unsigned kind, std::size_t columns,
                std::size_t rows, const float* input, std::size_t in_stride, std::size_t tokens,
                float* output, std::size_t out_stride) {
    if (g_exact_gemm && tokens <= MAX_EXACT_LANES) {
        const int lanes = launch_exact_lanes(stream, weights, kind, columns, rows, input,
                                             in_stride, tokens, output, out_stride);
        if (lanes >= 0) {
            return lanes;
        }
    }
    if (kind == Q8_0 && !g_exact_gemm) {
        const int tc = launch_gemm_tc(stream, weights, columns, rows, input, in_stride, tokens,
                                      output, out_stride);
        if (tc >= 0) {
            return tc;
        }
    }
    if (tokens >= 96 && rows >= 96 && columns % TILE_K == 0 && tiled_enabled() && !g_exact_gemm &&
        big_enabled()) {
        const dim3 tiles(static_cast<unsigned>((rows + BIG - 1) / BIG),
                         static_cast<unsigned>((tokens + BIG_TOKENS - 1) / BIG_TOKENS));
        switch (kind) {
        case Q8_0:
            tiled_gemm_big<Q8_0><<<tiles, TILE_THREADS, 0, stream>>>(
                weights, columns, rows, input, in_stride, tokens, output, out_stride);
            break;
        case BF16:
            tiled_gemm_big<BF16><<<tiles, TILE_THREADS, 0, stream>>>(
                weights, columns, rows, input, in_stride, tokens, output, out_stride);
            break;
        case F32:
            tiled_gemm_big<F32><<<tiles, TILE_THREADS, 0, stream>>>(
                weights, columns, rows, input, in_stride, tokens, output, out_stride);
            break;
        default:
            return cudaErrorInvalidValue;
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (tokens >= 8 && columns % TILE_K == 0 && tiled_enabled() && !g_exact_gemm) {
        const dim3 tiles(static_cast<unsigned>((rows + TILE_ROWS - 1) / TILE_ROWS),
                         static_cast<unsigned>((tokens + TILE_TOKENS - 1) / TILE_TOKENS));
        switch (kind) {
        case Q8_0:
            tiled_gemm<Q8_0><<<tiles, TILE_THREADS, 0, stream>>>(weights, columns, rows, input,
                                                                 in_stride, tokens, output,
                                                                 out_stride);
            break;
        case BF16:
            tiled_gemm<BF16><<<tiles, TILE_THREADS, 0, stream>>>(weights, columns, rows, input,
                                                                 in_stride, tokens, output,
                                                                 out_stride);
            break;
        case F32:
            tiled_gemm<F32><<<tiles, TILE_THREADS, 0, stream>>>(weights, columns, rows, input,
                                                                in_stride, tokens, output,
                                                                out_stride);
            break;
        default:
            return cudaErrorInvalidValue;
        }
        return static_cast<int>(cudaGetLastError());
    }
    const auto grid = static_cast<unsigned>((rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    constexpr unsigned threads = WARPS_PER_BLOCK * WARP;
    switch (kind) {
    case Q8_0:
        q8_gemm<<<grid, threads, 0, stream>>>(static_cast<const std::uint8_t*>(weights), columns,
                                              rows, input, in_stride, tokens, output, out_stride);
        break;
    case BF16:
        float_gemm<<<grid, threads, 0, stream>>>(static_cast<const std::uint16_t*>(weights),
                                                 columns, rows, input, in_stride, tokens, output,
                                                 out_stride);
        break;
    case F32:
        float_gemm<<<grid, threads, 0, stream>>>(static_cast<const float*>(weights), columns,
                                                 rows, input, in_stride, tokens, output,
                                                 out_stride);
        break;
    default:
        return cudaErrorInvalidValue;
    }
    return static_cast<int>(cudaGetLastError());
}

// Per-token floats of the tile scratch, laid out as separate arrays of `tokens` rows.
struct Tile {
    float* streams;  // WIDE
    float* normed;   // WIDE
    float* raw;      // RAW_STRIDE
    float* gates;    // WIDE
    float* hidden;   // WIDTH (attention-side mixer)
    float* inject;   // STREAMS (attention-side mixer)
    float* qkvg;     // DELTA_QKVG
    float* ba;       // 64
    float* conv;     // DELTA_QKV
    float* heads;    // DELTA_INNER
    float* branch;   // WIDTH
    float* ffn_hidden;  // WIDTH
    float* ffn_inject;  // STREAMS
};
constexpr std::size_t TILE_FLOATS = 3 * MIXER_WIDE + RAW_STRIDE + 4 * MIXER_WIDTH +
                                    2 * MIXER_STREAMS + DELTA_QKVG + 64 + DELTA_QKV + DELTA_INNER;
constexpr std::size_t TILE_HOST_FLOATS = MIXER_WIDE + MIXER_WIDTH + MIXER_STREAMS;

cudaError_t ensure_tile(Workspace* work, std::size_t tokens, Tile* tile) {
    if (tokens > work->batch_tokens) {
        cudaStreamSynchronize(work->stream);
        if (work->batch != nullptr) {
            cudaFree(work->batch);
            work->batch = nullptr;
        }
        if (work->host_batch != nullptr) {
            cudaFreeHost(work->host_batch);
            work->host_batch = nullptr;
        }
        work->batch_tokens = 0;
        auto status = cudaMalloc(reinterpret_cast<void**>(&work->batch),
                                 tokens * TILE_FLOATS * sizeof(float));
        if (status == cudaSuccess) {
            status = cudaMallocHost(reinterpret_cast<void**>(&work->host_batch),
                                    tokens * TILE_HOST_FLOATS * sizeof(float));
        }
        if (status != cudaSuccess) {
            return status;
        }
        work->batch_tokens = tokens;
    }
    float* at = work->batch;
    auto take = [&](std::size_t per_token) {
        float* p = at;
        at += per_token * tokens;
        return p;
    };
    tile->streams = take(MIXER_WIDE);
    tile->normed = take(MIXER_WIDE);
    tile->raw = take(RAW_STRIDE);
    tile->gates = take(MIXER_WIDE);
    tile->hidden = take(MIXER_WIDTH);
    tile->inject = take(MIXER_STREAMS);
    tile->qkvg = take(DELTA_QKVG);
    tile->ba = take(64);
    tile->conv = take(DELTA_QKV);
    tile->heads = take(DELTA_INNER);
    tile->branch = take(MIXER_WIDTH);
    tile->ffn_hidden = take(MIXER_WIDTH);
    tile->ffn_inject = take(MIXER_STREAMS);
    return cudaSuccess;
}

// Mixer over tile->streams writing `hidden` and `inject` for every token.
cudaError_t enqueue_mixer_tile(Workspace* work, const Tile& tile, std::size_t tokens,
                               const float* gamma, const std::uint16_t* down,
                               std::size_t down_rows, const std::uint16_t* up, float eps,
                               float* hidden, float* inject) {
    const auto n = static_cast<unsigned>(tokens);
    mixer_norm_batch<<<dim3(MIXER_STREAMS, n), 256, 0, work->stream>>>(tile.streams, gamma, eps,
                                                                       tile.normed);
    auto status = static_cast<cudaError_t>(launch_gemm(work->stream, down, BF16, MIXER_WIDE,
                                                       down_rows, tile.normed, MIXER_WIDE, tokens,
                                                       tile.raw, RAW_STRIDE));
    if (status == cudaSuccess) {
        mixer_activate_batch<<<dim3(1, n), 512, 0, work->stream>>>(tile.raw, down_rows, inject);
        status = static_cast<cudaError_t>(launch_gemm(work->stream, up, BF16, MIXER_RANK,
                                                      MIXER_WIDE, tile.raw, RAW_STRIDE, tokens,
                                                      tile.gates, MIXER_WIDE));
    }
    if (status == cudaSuccess) {
        mixer_combine_batch<<<dim3(MIXER_WIDTH / 256, n), 256, 0, work->stream>>>(
            tile.normed, tile.gates, hidden);
        status = cudaGetLastError();
    }
    return status;
}

bool streams_resident(const Workspace* work, std::size_t tokens) {
    return work->resident && work->resident_tokens == tokens;
}

cudaError_t upload_streams(Workspace* work, const Tile& tile, std::size_t tokens,
                           const float* streams) {
    if (streams_resident(work, tokens) && work->streams_valid) {
        return cudaSuccess;
    }
    std::memcpy(work->host_batch, streams, tokens * MIXER_WIDE * sizeof(float));
    const auto status =
        cudaMemcpyAsync(tile.streams, work->host_batch, tokens * MIXER_WIDE * sizeof(float),
                        cudaMemcpyHostToDevice, work->stream);
    if (status == cudaSuccess && streams_resident(work, tokens)) {
        work->streams_valid = true;
    }
    return status;
}

cudaError_t download(Workspace* work, std::size_t at, const float* device, std::size_t count,
                     cudaError_t status) {
    if (status != cudaSuccess) {
        return status;
    }
    return cudaMemcpyAsync(work->host_batch + at, device, count * sizeof(float),
                           cudaMemcpyDeviceToHost, work->stream);
}
}  // namespace

// Mixer for a tile of tokens. `streams` holds `tokens` x 8192 floats; writes
// `tokens` x 2048 hidden values and `tokens` x 4 injections.
extern "C" int nova_cuda_mixer_tile(void* handle, std::size_t tokens, const float* gamma,
                                    const std::uint16_t* down, std::size_t down_rows,
                                    const std::uint16_t* up, float eps, const float* streams,
                                    float* hidden, float* inject) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || tokens == 0 || tokens > 65535 || gamma == nullptr ||
        down == nullptr || up == nullptr || streams == nullptr || hidden == nullptr ||
        inject == nullptr || down_rows != MIXER_RANK + MIXER_STREAMS) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    Marks marks(work->stream, "mixer_call");
    Tile tile{};
    if (status == cudaSuccess) {
        status = ensure_tile(work, tokens, &tile);
    }
    if (status == cudaSuccess) {
        status = upload_streams(work, tile, tokens, streams);
    }
    if (status == cudaSuccess) {
        status = enqueue_mixer_tile(work, tile, tokens, gamma, down, down_rows, up, eps,
                                    tile.hidden, tile.inject);
    }
    status = download(work, 0, tile.hidden, tokens * MIXER_WIDTH, status);
    status = download(work, tokens * MIXER_WIDTH, tile.inject, tokens * MIXER_STREAMS, status);
    const int result = finish(work->stream, status);
    if (result == cudaSuccess) {
        std::memcpy(hidden, work->host_batch, tokens * MIXER_WIDTH * sizeof(float));
        std::memcpy(inject, work->host_batch + tokens * MIXER_WIDTH,
                    tokens * MIXER_STREAMS * sizeof(float));
    }
    return result;
}

// A whole DeltaNet layer's attention side for a tile, plus its FFN mixer:
// attention mixer, DeltaNet block (tokens in order through the recurrent
// state), residual update of the streams, and the FFN mixer. `streams` is
// updated in place; `hidden` and `inject` receive the FFN mixer outputs.
extern "C" int nova_cuda_delta_tile(void* handle, std::size_t tokens, const float* a_gamma,
                                    const std::uint16_t* a_down, const std::uint16_t* a_up,
                                    float* state, unsigned cursor, const std::uint8_t* qkv_gate,
                                    const std::uint16_t* beta_alpha, const float* conv_kernel,
                                    const float* ssm_a, const float* dt_bias, const float* norm,
                                    const std::uint8_t* ssm_out, const float* f_gamma,
                                    const std::uint16_t* f_down, const std::uint16_t* f_up,
                                    float eps, float* streams, float* hidden, float* inject) {
    auto* work = static_cast<Workspace*>(handle);
    constexpr std::size_t WIDTH = MIXER_WIDTH;
    constexpr std::size_t ROWS = MIXER_RANK + MIXER_STREAMS;
    if (work == nullptr || tokens == 0 || tokens > 65535 || a_gamma == nullptr ||
        a_down == nullptr || a_up == nullptr || state == nullptr || qkv_gate == nullptr ||
        beta_alpha == nullptr || conv_kernel == nullptr || ssm_a == nullptr ||
        dt_bias == nullptr || norm == nullptr || ssm_out == nullptr || f_gamma == nullptr ||
        f_down == nullptr || f_up == nullptr || streams == nullptr || hidden == nullptr ||
        inject == nullptr || cursor >= DELTA_TAPS - 1) {
        if (work != nullptr) {
            work->journal = nullptr;
        }
        return cudaErrorInvalidValue;
    }
    float* journal = work->journal;
    work->journal = nullptr;
    if (journal != nullptr && tokens > JOURNAL_LANES) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    Tile tile{};
    Marks marks(work->stream, "delta_call");
    if (status == cudaSuccess) {
        status = ensure_tile(work, tokens, &tile);
    }
    if (status == cudaSuccess) {
        status = upload_streams(work, tile, tokens, streams);
    }
    marks.mark("d_upload");
    if (status == cudaSuccess) {
        status = enqueue_mixer_tile(work, tile, tokens, a_gamma, a_down, ROWS, a_up, eps,
                                    tile.hidden, tile.inject);
    }
    marks.mark("d_mixer");
    if (status == cudaSuccess) {
        status = static_cast<cudaError_t>(launch_gemm(work->stream, qkv_gate, Q8_0, WIDTH,
                                                      DELTA_QKVG, tile.hidden, WIDTH, tokens,
                                                      tile.qkvg, DELTA_QKVG));
    }
    if (status == cudaSuccess) {
        status = static_cast<cudaError_t>(launch_gemm(work->stream, beta_alpha, BF16, WIDTH,
                                                      2 * DELTA_VALUE_HEADS, tile.hidden, WIDTH,
                                                      tokens, tile.ba, 64));
    }
    marks.mark("d_in_gemm");
    if (status == cudaSuccess) {
        const auto n = static_cast<unsigned>(tokens);
        delta_conv_batch<<<DELTA_QKV / 256, 256, 0, work->stream>>>(tile.qkvg, conv_kernel, state,
                                                                    cursor, tokens, tile.conv);
        delta_l2_batch<<<dim3(2 * DELTA_KEY_HEADS, n), DELTA_HEAD, 0, work->stream>>>(tile.conv,
                                                                                      eps);
        if (delta_per_token()) {
            for (std::size_t t = 0; t < tokens; ++t) {
                delta_recur<<<DELTA_VALUE_HEADS, 256, 0, work->stream>>>(
                    state + DELTA_HISTORY, tile.conv + t * DELTA_QKV,
                    tile.qkvg + t * DELTA_QKVG, tile.ba + t * 64, ssm_a, dt_bias, norm, eps,
                    tile.heads + t * DELTA_INNER);
            }
        } else {
            delta_recur_seq<<<DELTA_VALUE_HEADS, 256, 0, work->stream>>>(
                state + DELTA_HISTORY, tile.conv, DELTA_QKV, tile.qkvg, DELTA_QKVG, tile.ba, 64,
                ssm_a, dt_bias, norm, eps, tokens, tile.heads, DELTA_INNER);
        }
        status = cudaGetLastError();
    }
    marks.mark("d_recur");
    // Round 10: keep this tile's recurrence inputs for a verify rollback.
    if (status == cudaSuccess && journal != nullptr) {
        status = cudaMemcpyAsync(journal, tile.qkvg, tokens * DELTA_QKVG * sizeof(float),
                                 cudaMemcpyDeviceToDevice, work->stream);
        if (status == cudaSuccess) {
            status = cudaMemcpyAsync(journal + JOURNAL_LANES * DELTA_QKVG, tile.ba,
                                     tokens * 64 * sizeof(float), cudaMemcpyDeviceToDevice,
                                     work->stream);
        }
    }
    if (status == cudaSuccess) {
        status = static_cast<cudaError_t>(launch_gemm(work->stream, ssm_out, Q8_0, DELTA_INNER,
                                                      WIDTH, tile.heads, DELTA_INNER, tokens,
                                                      tile.branch, WIDTH));
    }
    marks.mark("d_out_gemm");
    if (status == cudaSuccess) {
        residual_batch<<<dim3(MIXER_WIDE / 256, static_cast<unsigned>(tokens)), 256, 0,
                         work->stream>>>(tile.streams, tile.branch, tile.inject);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) {
        status = enqueue_mixer_tile(work, tile, tokens, f_gamma, f_down, ROWS, f_up, eps,
                                    tile.ffn_hidden, tile.ffn_inject);
    }
    marks.mark("d_ffn_mixer");
    // Resident tiles keep the updated streams on the device only.
    const bool keep = streams_resident(work, tokens);
    if (!keep) {
        status = download(work, 0, tile.streams, tokens * MIXER_WIDE, status);
    }
    status = download(work, tokens * MIXER_WIDE, tile.ffn_hidden, tokens * WIDTH, status);
    status = download(work, tokens * (MIXER_WIDE + WIDTH), tile.ffn_inject,
                      tokens * MIXER_STREAMS, status);
    marks.mark("d_download");
    const int result = finish(work->stream, status);
    if (result == cudaSuccess) {
        if (!keep) {
            std::memcpy(streams, work->host_batch, tokens * MIXER_WIDE * sizeof(float));
        }
        std::memcpy(hidden, work->host_batch + tokens * MIXER_WIDE, tokens * WIDTH * sizeof(float));
        std::memcpy(inject, work->host_batch + tokens * (MIXER_WIDE + WIDTH),
                    tokens * MIXER_STREAMS * sizeof(float));
    }
    return result;
}

namespace {
__global__ void swiglu_batch(const float* gate, const float* up, std::size_t middle, float* out) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= middle) {
        return;
    }
    const std::size_t at = std::size_t(blockIdx.y) * middle + i;
    out[at] = swiglu(gate[at], up[at]);
}
}  // namespace

// Router logits, the shared expert's gate input and the shared expert output
// for a tile of FFN inputs (`tokens` x 2048). Writes `tokens` x `router_rows`
// logits, `tokens` shared gate values and `tokens` x 2048 shared outputs.
extern "C" int nova_cuda_ffn_tile(void* handle, std::size_t tokens, const void* router,
                                  unsigned router_kind, std::size_t router_rows,
                                  const void* gate_inp, unsigned gate_inp_kind, const void* gate,
                                  unsigned gate_kind, const void* up, unsigned up_kind,
                                  const void* down, unsigned down_kind, std::size_t middle,
                                  const float* input, float* logits, float* shared_gate,
                                  float* shared_out) {
    auto* work = static_cast<Workspace*>(handle);
    constexpr std::size_t WIDTH = MIXER_WIDTH;
    if (work == nullptr || tokens == 0 || tokens > 65535 || router == nullptr ||
        gate_inp == nullptr || gate == nullptr || up == nullptr || down == nullptr ||
        input == nullptr || logits == nullptr || shared_gate == nullptr ||
        shared_out == nullptr || router_rows == 0 || router_rows > DELTA_QKVG ||
        middle == 0 || middle > MIXER_WIDE || middle % WARP != 0) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    Marks marks(work->stream, "ffn_call");
    Tile tile{};
    if (status == cudaSuccess) {
        status = ensure_tile(work, tokens, &tile);
    }
    if (status == cudaSuccess) {
        std::memcpy(work->host_batch, input, tokens * WIDTH * sizeof(float));
        status = cudaMemcpyAsync(tile.hidden, work->host_batch, tokens * WIDTH * sizeof(float),
                                 cudaMemcpyHostToDevice, work->stream);
    }
    float* g = tile.conv;    // middle per token
    float* u = tile.heads;   // middle per token (middle <= DELTA_INNER checked below)
    float* a = tile.gates;   // middle per token
    if (middle > DELTA_INNER) {
        status = cudaErrorInvalidValue;
    }
    if (status == cudaSuccess) {
        status = static_cast<cudaError_t>(launch_gemm(work->stream, router, router_kind, WIDTH,
                                                      router_rows, tile.hidden, WIDTH, tokens,
                                                      tile.qkvg, router_rows));
    }
    if (status == cudaSuccess) {
        status = static_cast<cudaError_t>(launch_gemm(work->stream, gate_inp, gate_inp_kind, WIDTH,
                                                      1, tile.hidden, WIDTH, tokens, tile.ba, 1));
    }
    if (status == cudaSuccess) {
        status = static_cast<cudaError_t>(launch_gemm(work->stream, gate, gate_kind, WIDTH, middle,
                                                      tile.hidden, WIDTH, tokens, g, middle));
    }
    if (status == cudaSuccess) {
        status = static_cast<cudaError_t>(launch_gemm(work->stream, up, up_kind, WIDTH, middle,
                                                      tile.hidden, WIDTH, tokens, u, middle));
    }
    if (status == cudaSuccess) {
        swiglu_batch<<<dim3(static_cast<unsigned>((middle + 255) / 256),
                            static_cast<unsigned>(tokens)),
                       256, 0, work->stream>>>(g, u, middle, a);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) {
        status = static_cast<cudaError_t>(launch_gemm(work->stream, down, down_kind, middle, WIDTH,
                                                      a, middle, tokens, tile.branch, WIDTH));
    }
    status = download(work, 0, tile.qkvg, tokens * router_rows, status);
    status = download(work, tokens * router_rows, tile.ba, tokens, status);
    status = download(work, tokens * (router_rows + 1), tile.branch, tokens * WIDTH, status);
    const int result = finish(work->stream, status);
    if (result == cudaSuccess) {
        std::memcpy(logits, work->host_batch, tokens * router_rows * sizeof(float));
        std::memcpy(shared_gate, work->host_batch + tokens * router_rows, tokens * sizeof(float));
        std::memcpy(shared_out, work->host_batch + tokens * (router_rows + 1),
                    tokens * WIDTH * sizeof(float));
    }
    return result;
}

// Several matrices applied to a tile of inputs (`tokens` x `columns`, at most
// 8192 columns: the attention output projection reads 4096). Each token's output row holds the matrices' rows in order.
extern "C" int nova_cuda_project_tile(void* handle, std::size_t tokens, const ManyItem* items,
                                      std::size_t count, std::size_t columns,
                                      const float* input, float* output) {
    auto* work = static_cast<Workspace*>(handle);
    constexpr std::size_t REGION = DELTA_QKVG + 64 + DELTA_QKV + DELTA_INNER + 2 * MIXER_WIDTH +
                                   MIXER_STREAMS;
    if (work == nullptr || tokens == 0 || tokens > 65535 || items == nullptr || count == 0 ||
        count > MAX_MANY || columns == 0 || columns > MIXER_WIDE || input == nullptr ||
        output == nullptr) {
        return cudaErrorInvalidValue;
    }
    std::size_t total = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t stride = row_stride(items[i].kind, columns);
        if (items[i].weights == nullptr || stride == 0 || items[i].rows == 0 ||
            items[i].bytes != items[i].rows * stride) {
            return cudaErrorInvalidValue;
        }
        total += items[i].rows;
    }
    if (total > REGION || total > TILE_HOST_FLOATS) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    Marks marks(work->stream, "project_call");
    Tile tile{};
    float* d_input = nullptr;
    if (status == cudaSuccess) {
        status = ensure_tile(work, tokens, &tile);
    }
    if (status == cudaSuccess) {
        // Inputs wider than tile.hidden go to the 8192-wide mixer scratch.
        d_input = columns > MIXER_WIDTH ? tile.normed : tile.hidden;
        std::memcpy(work->host_batch, input, tokens * columns * sizeof(float));
        status = cudaMemcpyAsync(d_input, work->host_batch, tokens * columns * sizeof(float),
                                 cudaMemcpyHostToDevice, work->stream);
    }
    // Everything from tile.qkvg on is one contiguous region of REGION floats per token.
    float* region = tile.qkvg;
    std::size_t at = 0;
    for (std::size_t i = 0; i < count && status == cudaSuccess; ++i) {
        status = static_cast<cudaError_t>(launch_gemm(work->stream, items[i].weights,
                                                      items[i].kind, columns, items[i].rows,
                                                      d_input, columns, tokens, region + at,
                                                      total));
        at += items[i].rows;
    }
    status = download(work, 0, region, tokens * total, status);
    const int result = finish(work->stream, status);
    if (result == cudaSuccess) {
        std::memcpy(output, work->host_batch, tokens * total * sizeof(float));
    }
    return result;
}

namespace {
constexpr std::size_t ATTENTION_QG = 2 * ATTENTION_HEADS * ATTENTION_WIDTH;   // 8192
constexpr std::size_t ATTENTION_OUT = ATTENTION_HEADS * ATTENTION_WIDTH;      // 4096

// attention_scores for every token of a tile; each token reads its own rows.
__global__ void attention_scores_tile(const float* keys, const float* query_gate,
                                      const unsigned* selection, const unsigned* counts,
                                      float* scores) {
    const unsigned token = blockIdx.z;
    const unsigned head = blockIdx.y;
    const unsigned j = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / WARP;
    if (j >= counts[token]) {
        return;
    }
    const unsigned kv = head / (ATTENTION_HEADS / ATTENTION_KV_HEADS);
    const unsigned lane = threadIdx.x % WARP;
    const std::size_t row = selection[std::size_t(token) * ATTENTION_MAX_ROWS + j];
    const float* key = keys + row * ATTENTION_KV_WIDTH + kv * ATTENTION_WIDTH;
    const float* query = query_gate + std::size_t(token) * ATTENTION_QG + head * 2 * ATTENTION_WIDTH;
    float sum = 0.0f;
    for (unsigned i = lane; i < ATTENTION_WIDTH; i += WARP) {
        sum = __fmaf_rn(query[i], key[i], sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        scores[(std::size_t(token) * ATTENTION_HEADS + head) * ATTENTION_MAX_ROWS + j] =
            sum * 0.0625f;
    }
}

// attention_weighted_values for every token of a tile.
__global__ void attention_values_tile(const float* values, const float* query_gate,
                                      const float* scores, const unsigned* selection,
                                      const unsigned* counts, float* output) {
    __shared__ float probabilities[ATTENTION_MAX_ROWS];
    __shared__ float maximum;
    __shared__ float mass;
    const unsigned head = blockIdx.x;
    const unsigned token = blockIdx.y;
    const unsigned col = threadIdx.x;
    const unsigned rows = counts[token];
    const float* logits = scores + (std::size_t(token) * ATTENTION_HEADS + head) * ATTENTION_MAX_ROWS;
    const unsigned* picked = selection + std::size_t(token) * ATTENTION_MAX_ROWS;
    if (col == 0) {
        maximum = -CUDART_INF_F;
        for (unsigned i = 0; i < rows; ++i) {
            if (!isfinite(logits[i])) {
                maximum = CUDART_NAN_F;
                break;
            }
            maximum = fmaxf(maximum, logits[i]);
        }
    }
    __syncthreads();
    for (unsigned i = col; i < rows; i += ATTENTION_WIDTH) {
        probabilities[i] = expf(logits[i] - maximum);
    }
    __syncthreads();
    if (col == 0) {
        mass = 0.0f;
        for (unsigned i = 0; i < rows; ++i) {
            mass += probabilities[i];
        }
    }
    __syncthreads();
    for (unsigned i = col; i < rows; i += ATTENTION_WIDTH) {
        probabilities[i] /= mass;
    }
    __syncthreads();
    const unsigned kv = head / (ATTENTION_HEADS / ATTENTION_KV_HEADS);
    const float* column = values + kv * ATTENTION_WIDTH + col;
    float sum = 0.0f;
    for (unsigned i = 0; i < rows; ++i) {
        sum = __fadd_rn(sum, __fmul_rn(probabilities[i],
                                       column[std::size_t(picked[i]) * ATTENTION_KV_WIDTH]));
    }
    const float* qg = query_gate + std::size_t(token) * ATTENTION_QG;
    const float gate = qg[(head * 2 + 1) * ATTENTION_WIDTH + col];
    const float e = expf(-fabsf(gate));
    const float sigmoid = gate >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
    output[std::size_t(token) * ATTENTION_OUT + head * ATTENTION_WIDTH + col] = sum * sigmoid;
}

// Grouped-query versions of the two kernels above: the 8 query heads that
// share a KV head read each key/value row once. Per-head arithmetic and its
// order are unchanged, so results are bit-identical.
constexpr unsigned GQA_GROUP = ATTENTION_HEADS / ATTENTION_KV_HEADS;  // 8

// grid (tokens, KV heads), 8 warps; scores as attention_scores_tile.
__global__ void attention_scores_gqa(const float* keys, const float* query_gate,
                                     const unsigned* selection, const unsigned* counts,
                                     float* scores) {
    __shared__ float queries[GQA_GROUP][ATTENTION_WIDTH];
    const unsigned token = blockIdx.x;
    const unsigned kv = blockIdx.y;
    const unsigned lane = threadIdx.x % WARP;
    const unsigned warp = threadIdx.x / WARP;
    const unsigned warps = blockDim.x / WARP;
    const float* qg = query_gate + std::size_t(token) * ATTENTION_QG;
    for (unsigned i = threadIdx.x; i < GQA_GROUP * ATTENTION_WIDTH; i += blockDim.x) {
        const unsigned h = i / ATTENTION_WIDTH;
        const unsigned c = i % ATTENTION_WIDTH;
        queries[h][c] = qg[(kv * GQA_GROUP + h) * 2 * ATTENTION_WIDTH + c];
    }
    __syncthreads();
    const unsigned rows = counts[token];
    const unsigned* picked = selection + std::size_t(token) * ATTENTION_MAX_ROWS;
    constexpr unsigned PER_LANE = ATTENTION_WIDTH / WARP;  // 8
    for (unsigned j = warp; j < rows; j += warps) {
        const float* key = keys + std::size_t(picked[j]) * ATTENTION_KV_WIDTH + kv * ATTENTION_WIDTH;
        float k[PER_LANE];
#pragma unroll
        for (unsigned m = 0; m < PER_LANE; ++m) {
            k[m] = key[lane + m * WARP];
        }
#pragma unroll
        for (unsigned h = 0; h < GQA_GROUP; ++h) {
            float sum = 0.0f;
#pragma unroll
            for (unsigned m = 0; m < PER_LANE; ++m) {
                sum = __fmaf_rn(queries[h][lane + m * WARP], k[m], sum);
            }
            sum = warp_sum(sum);
            if (lane == 0) {
                scores[(std::size_t(token) * ATTENTION_HEADS + kv * GQA_GROUP + h) *
                           ATTENTION_MAX_ROWS + j] = sum * 0.0625f;
            }
        }
    }
}

// grid (tokens, heads), one warp: scores -> probabilities in place, with the
// same max, exp, sequential mass and division as attention_values_tile.
__global__ void attention_softmax_rows(float* scores, const unsigned* counts) {
    __shared__ float probabilities[ATTENTION_MAX_ROWS];
    __shared__ float mass;
    const unsigned token = blockIdx.x;
    const unsigned head = blockIdx.y;
    const unsigned lane = threadIdx.x;
    const unsigned rows = counts[token];
    float* logits = scores + (std::size_t(token) * ATTENTION_HEADS + head) * ATTENTION_MAX_ROWS;
    // Max is order-independent; any non-finite score poisons it like before.
    float maximum = -CUDART_INF_F;
    bool bad = false;
    for (unsigned i = lane; i < rows; i += WARP) {
        const float value = logits[i];
        bad |= !isfinite(value);
        maximum = fmaxf(maximum, value);
    }
#pragma unroll
    for (unsigned offset = WARP / 2; offset > 0; offset /= 2) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
    }
    if (__any_sync(0xffffffffu, bad)) {
        maximum = CUDART_NAN_F;
    }
    for (unsigned i = lane; i < rows; i += WARP) {
        probabilities[i] = expf(logits[i] - maximum);
    }
    __syncwarp();
    if (lane == 0) {
        float total = 0.0f;
        for (unsigned i = 0; i < rows; ++i) {
            total += probabilities[i];
        }
        mass = total;
    }
    __syncwarp();
    const float m = mass;
    for (unsigned i = lane; i < rows; i += WARP) {
        logits[i] = probabilities[i] / m;
    }
}

// grid (tokens, KV heads), ATTENTION_WIDTH threads; weighted values and gate
// as attention_values_tile, from the probabilities written above.
__global__ void attention_values_gqa(const float* values, const float* query_gate,
                                     const float* probabilities, const unsigned* selection,
                                     const unsigned* counts, float* output) {
    const unsigned token = blockIdx.x;
    const unsigned kv = blockIdx.y;
    const unsigned col = threadIdx.x;
    const unsigned rows = counts[token];
    const unsigned* picked = selection + std::size_t(token) * ATTENTION_MAX_ROWS;
    const float* p = probabilities +
                     (std::size_t(token) * ATTENTION_HEADS + kv * GQA_GROUP) * ATTENTION_MAX_ROWS;
    const float* column = values + kv * ATTENTION_WIDTH + col;
    float sum[GQA_GROUP] = {};
    for (unsigned i = 0; i < rows; ++i) {
        const float v = column[std::size_t(picked[i]) * ATTENTION_KV_WIDTH];
#pragma unroll
        for (unsigned h = 0; h < GQA_GROUP; ++h) {
            sum[h] = __fadd_rn(sum[h], __fmul_rn(__ldg(p + h * ATTENTION_MAX_ROWS + i), v));
        }
    }
    const float* qg = query_gate + std::size_t(token) * ATTENTION_QG;
#pragma unroll
    for (unsigned h = 0; h < GQA_GROUP; ++h) {
        const unsigned head = kv * GQA_GROUP + h;
        const float gate = qg[(head * 2 + 1) * ATTENTION_WIDTH + col];
        const float e = expf(-fabsf(gate));
        const float sigmoid = gate >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
        output[std::size_t(token) * ATTENTION_OUT + head * ATTENTION_WIDTH + col] = sum[h] * sigmoid;
    }
}

cudaError_t ensure_attention(Workspace* work, std::size_t device_floats,
                             std::size_t host_floats) {
    if (device_floats <= work->attn_floats && host_floats <= work->host_attn_floats) {
        return cudaSuccess;
    }
    auto status = cudaStreamSynchronize(work->stream);
    if (status != cudaSuccess) {
        return status;
    }
    if (work->attn != nullptr) {
        cudaFree(work->attn);
        work->attn = nullptr;
    }
    if (work->host_attn != nullptr) {
        cudaFreeHost(work->host_attn);
        work->host_attn = nullptr;
    }
    work->attn_floats = 0;
    work->host_attn_floats = 0;
    const std::size_t device_capacity = device_floats + device_floats / 4;
    const std::size_t host_capacity = host_floats + host_floats / 4;
    status = cudaMalloc(reinterpret_cast<void**>(&work->attn), device_capacity * sizeof(float));
    if (status == cudaSuccess) {
        status = cudaMallocHost(reinterpret_cast<void**>(&work->host_attn), host_capacity * sizeof(float));
    }
    if (status == cudaSuccess) {
        work->attn_floats = device_capacity;
        work->host_attn_floats = host_capacity;
    } else if (work->attn != nullptr) {
        cudaFree(work->attn);
        work->attn = nullptr;
    }
    return status;
}
}  // namespace

// Sparse attention for a tile of tokens plus the output projection.
// `keys`/`values` hold `rows` packed KV rows (the union of every token's
// selection); `selection` holds, per token, ATTENTION_MAX_ROWS indices into
// them (the first `counts[t]` used). Writes `tokens` x 2048 outputs.
extern "C" int nova_cuda_attention_tile(void* handle, std::size_t tokens, std::size_t rows,
                                        const float* keys, const float* values,
                                        const float* query_gate, const unsigned* selection,
                                        const unsigned* counts, const std::uint8_t* out_weights,
                                        float* output) {
    auto* work = static_cast<Workspace*>(handle);
    constexpr std::size_t WIDTH = MIXER_WIDTH;
    if (work == nullptr || tokens == 0 || tokens > 65535 || rows == 0 || keys == nullptr ||
        values == nullptr || query_gate == nullptr || selection == nullptr ||
        counts == nullptr || out_weights == nullptr || output == nullptr) {
        return cudaErrorInvalidValue;
    }
    for (std::size_t t = 0; t < tokens; ++t) {
        if (counts[t] == 0 || counts[t] > ATTENTION_MAX_ROWS) {
            return cudaErrorInvalidValue;
        }
    }
    // Upload layout: keys, values, query_gate, selection, counts (all 4-byte cells).
    const std::size_t kv = rows * ATTENTION_KV_WIDTH;
    const std::size_t sel = tokens * ATTENTION_MAX_ROWS;
    const std::size_t upload = 2 * kv + tokens * ATTENTION_QG + sel + tokens;
    const std::size_t scores = tokens * ATTENTION_HEADS * ATTENTION_MAX_ROWS;
    const std::size_t device = upload + scores + tokens * ATTENTION_OUT + tokens * WIDTH;
    auto status = cudaSetDevice(work->device);
    Marks marks(work->stream, "attention_call");
    if (status == cudaSuccess) {
        status = ensure_attention(work, device, upload);
    }
    if (status != cudaSuccess) {
        return allocation_result(status);
    }
    float* host = work->host_attn;
    std::memcpy(host, keys, kv * sizeof(float));
    std::memcpy(host + kv, values, kv * sizeof(float));
    std::memcpy(host + 2 * kv, query_gate, tokens * ATTENTION_QG * sizeof(float));
    std::memcpy(host + 2 * kv + tokens * ATTENTION_QG, selection, sel * sizeof(unsigned));
    std::memcpy(host + 2 * kv + tokens * ATTENTION_QG + sel, counts, tokens * sizeof(unsigned));
    float* d = work->attn;
    float* d_keys = d;
    float* d_values = d + kv;
    float* d_qg = d + 2 * kv;
    auto* d_sel = reinterpret_cast<unsigned*>(d_qg + tokens * ATTENTION_QG);
    auto* d_counts = d_sel + sel;
    float* d_scores = d + upload;
    float* d_out = d_scores + scores;
    float* d_proj = d_out + tokens * ATTENTION_OUT;
    status = cudaMemcpyAsync(d, host, upload * sizeof(float), cudaMemcpyHostToDevice,
                             work->stream);
    marks.mark("a_upload");
    static const bool gqa = [] {
        const char* value = std::getenv("NOVA_ATTN_GQA");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    if (status == cudaSuccess && gqa) {
        const auto n = static_cast<unsigned>(tokens);
        attention_scores_gqa<<<dim3(n, ATTENTION_KV_HEADS), 8 * WARP, 0, work->stream>>>(
            d_keys, d_qg, d_sel, d_counts, d_scores);
        attention_softmax_rows<<<dim3(n, ATTENTION_HEADS), WARP, 0, work->stream>>>(d_scores,
                                                                                  d_counts);
        attention_values_gqa<<<dim3(n, ATTENTION_KV_HEADS), ATTENTION_WIDTH, 0, work->stream>>>(
            d_values, d_qg, d_scores, d_sel, d_counts, d_out);
        status = cudaGetLastError();
    } else if (status == cudaSuccess) {
        const dim3 grid((ATTENTION_MAX_ROWS + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK,
                        ATTENTION_HEADS, static_cast<unsigned>(tokens));
        attention_scores_tile<<<grid, WARPS_PER_BLOCK * WARP, 0, work->stream>>>(
            d_keys, d_qg, d_sel, d_counts, d_scores);
        attention_values_tile<<<dim3(ATTENTION_HEADS, static_cast<unsigned>(tokens)),
                                ATTENTION_WIDTH, 0, work->stream>>>(d_values, d_qg, d_scores,
                                                                    d_sel, d_counts, d_out);
        status = cudaGetLastError();
    }
    marks.mark("a_kernels");
    if (status == cudaSuccess) {
        status = static_cast<cudaError_t>(launch_gemm(work->stream, out_weights, Q8_0,
                                                      ATTENTION_OUT, WIDTH, d_out, ATTENTION_OUT,
                                                      tokens, d_proj, WIDTH));
    }
    marks.mark("a_out_gemm");
    // Resident tiles: add the branch to the device streams with the injection
    // left in tile.inject by the attention-side mixer; nothing comes back.
    const bool keep = streams_resident(work, tokens) && work->streams_valid;
    if (status == cudaSuccess && keep) {
        Tile tile{};
        status = ensure_tile(work, tokens, &tile);
        if (status == cudaSuccess) {
            residual_batch<<<dim3(MIXER_WIDE / 256, static_cast<unsigned>(tokens)), 256, 0,
                             work->stream>>>(tile.streams, d_proj, tile.inject);
            status = cudaGetLastError();
        }
    } else if (status == cudaSuccess) {
        status = cudaMemcpyAsync(host, d_proj, tokens * WIDTH * sizeof(float),
                                 cudaMemcpyDeviceToHost, work->stream);
    }
    const int result = finish(work->stream, status);
    if (result == cudaSuccess && !keep) {
        std::memcpy(output, host, tokens * WIDTH * sizeof(float));
    }
    return result;
}

namespace {
constexpr std::size_t EXPERT_COLUMNS = MIXER_WIDTH;  // 2048
constexpr std::size_t EXPERT_MIDDLE = 512;
constexpr std::size_t EXPERT_MATRIX = EXPERT_MIDDLE * EXPERT_COLUMNS / WARP * Q8_BYTES;
constexpr std::size_t RING_SLOTS = 3;
constexpr std::size_t RING_GROUPS = 32;  // experts per slot
constexpr unsigned EXPERT_TOKENS = 16;

struct TileGroup {
    unsigned first;  // first use
    unsigned count;  // uses
};

// Host description of one expert of a routed tile.
struct ExpertTileGroup {
    const std::uint8_t* gate;
    const std::uint8_t* up;
    const std::uint8_t* down;
    unsigned first;
    unsigned count;
};

// One warp per (expert, middle row): gate and up for every use of that
// expert, read through the use's lane; sums follow expert_gate_up.
__global__ void expert_gate_up_tile(const std::uint8_t* slot, const TileGroup* groups,
                                    const unsigned* lanes, const float* input,
                                    float* activation) {
    const unsigned lane = threadIdx.x % WARP;
    const std::size_t row = std::size_t(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP;
    const TileGroup group = groups[blockIdx.y];
    const std::uint8_t* weights = slot + std::size_t(blockIdx.y) * 3 * EXPERT_MATRIX;
    constexpr std::size_t blocks = EXPERT_COLUMNS / WARP;
    const std::uint8_t* gate_row = weights + row * blocks * Q8_BYTES;
    const std::uint8_t* up_row = weights + EXPERT_MATRIX + row * blocks * Q8_BYTES;
    for (unsigned first = 0; first < group.count; first += EXPERT_TOKENS) {
        const unsigned count = min(group.count - first, EXPERT_TOKENS);
        const float* x[EXPERT_TOKENS];
        float g[EXPERT_TOKENS];
        float u[EXPERT_TOKENS];
#pragma unroll
        for (unsigned t = 0; t < EXPERT_TOKENS; ++t) {
            g[t] = 0.0f;
            u[t] = 0.0f;
            x[t] = input + std::size_t(lanes[group.first + first + (t < count ? t : 0)]) *
                               EXPERT_COLUMNS + lane;
        }
        const std::uint8_t* gw = gate_row;
        const std::uint8_t* uw = up_row;
        for (std::size_t block = 0; block < blocks; ++block, gw += Q8_BYTES, uw += Q8_BYTES) {
            const float wg = q8_value(gw, lane);
            const float wu = q8_value(uw, lane);
#pragma unroll
            for (unsigned t = 0; t < EXPERT_TOKENS; ++t) {
                if (t < count) {
                    const float v = x[t][block * WARP];
                    g[t] = __fmaf_rn(wg, v, g[t]);
                    u[t] = __fmaf_rn(wu, v, u[t]);
                }
            }
        }
#pragma unroll
        for (unsigned t = 0; t < EXPERT_TOKENS; ++t) {
            const float gs = warp_sum(g[t]);
            const float us = warp_sum(u[t]);
            if (lane == 0 && t < count) {
                activation[std::size_t(group.first + first + t) * EXPERT_MIDDLE + row] =
                    swiglu(gs, us);
            }
        }
    }
}

// One warp per (expert, output row): down projection of every use's activation.
__global__ void expert_down_tile(const std::uint8_t* slot, const TileGroup* groups,
                                 const float* activation, float* output) {
    const unsigned lane = threadIdx.x % WARP;
    const std::size_t row = std::size_t(blockIdx.x) * WARPS_PER_BLOCK + threadIdx.x / WARP;
    const TileGroup group = groups[blockIdx.y];
    constexpr std::size_t blocks = EXPERT_MIDDLE / WARP;
    const std::uint8_t* base =
        slot + std::size_t(blockIdx.y) * 3 * EXPERT_MATRIX + 2 * EXPERT_MATRIX +
        row * blocks * Q8_BYTES;
    for (unsigned first = 0; first < group.count; first += EXPERT_TOKENS) {
        const unsigned count = min(group.count - first, EXPERT_TOKENS);
        const float* x = activation + std::size_t(group.first + first) * EXPERT_MIDDLE + lane;
        float partial[EXPERT_TOKENS];
#pragma unroll
        for (unsigned t = 0; t < EXPERT_TOKENS; ++t) {
            partial[t] = 0.0f;
        }
        const std::uint8_t* weight = base;
        for (std::size_t block = 0; block < blocks; ++block, weight += Q8_BYTES) {
            const float w = q8_value(weight, lane);
#pragma unroll
            for (unsigned t = 0; t < EXPERT_TOKENS; ++t) {
                if (t < count) {
                    partial[t] = __fmaf_rn(w, x[t * EXPERT_MIDDLE + block * WARP], partial[t]);
                }
            }
        }
#pragma unroll
        for (unsigned t = 0; t < EXPERT_TOKENS; ++t) {
            const float sum = warp_sum(partial[t]);
            if (lane == 0 && t < count) {
                output[std::size_t(group.first + first + t) * EXPERT_COLUMNS + row] = sum;
            }
        }
    }
}

// Tiled expert matrix `matrix` (0 gate, 1 up, 2 down) for every group of a
// ring slot: blockIdx.z is the group, blockIdx.y its 64-use tile.
// BIGT selects the 128 x 128 tile (same summation order, bit-identical).
template <bool BIGT>
__global__ void __launch_bounds__(256) expert_tiled(const std::uint8_t* slot,
                                                    const TileGroup* groups,
                                                    const unsigned* lanes, const float* input,
                                                    std::size_t in_stride, unsigned matrix,
                                                    std::size_t columns, std::size_t rows,
                                                    float* output, std::size_t out_stride,
                                                    float* second = nullptr) {
    constexpr unsigned TOKENS = BIGT ? BIG_TOKENS : TILE_TOKENS;
    constexpr unsigned ROWS = BIGT ? BIG : TILE_ROWS;
    const TileGroup group = groups[blockIdx.z];
    const unsigned t0 = blockIdx.y * TOKENS;
    if (t0 >= group.count) {
        return;
    }
    const unsigned count = min(group.count - t0, TOKENS);
    // matrix 3: gate and up in one launch; blockIdx.x covers both, and the
    // up rows write to `second`.
    unsigned which = matrix;
    unsigned row_tile = blockIdx.x;
    if (matrix == 3) {
        const unsigned per = static_cast<unsigned>((rows + ROWS - 1) / ROWS);
        which = row_tile / per;
        row_tile %= per;
        if (which == 1) {
            output = second;
        }
    }
    const std::uint8_t* weights =
        slot + std::size_t(blockIdx.z) * 3 * EXPERT_MATRIX + which * EXPERT_MATRIX;
    const std::size_t first = std::size_t(group.first) + t0;
    const float* x = lanes != nullptr ? input : input + first * in_stride;
    const unsigned* index = lanes != nullptr ? lanes + first : nullptr;
    if constexpr (BIGT) {
        gemm_tile_big<Q8_0, BIG_NJ>(weights, columns, rows, std::size_t(row_tile) * ROWS, x,
                                    in_stride, index, count, output + first * out_stride,
                                    out_stride);
    } else {
        gemm_tile<Q8_0>(weights, columns, rows, std::size_t(row_tile) * ROWS, x, in_stride,
                        index, count, output + first * out_stride, out_stride);
    }
}

__global__ void swiglu_uses(const float* gate, const float* up, std::size_t count,
                            float* activation);

// The three expert matrices of one ring chunk: gate, up, SwiGLU, down.
template <bool BIGT>
void launch_expert_chunk(cudaStream_t stream, const std::uint8_t* ring, const TileGroup* groups,
                         unsigned count, unsigned most, const unsigned* lanes, const float* input,
                         float* gate, float* up, float* act, std::size_t u0, std::size_t uses,
                         float* out) {
    constexpr unsigned TOKENS = BIGT ? BIG_TOKENS : TILE_TOKENS;
    constexpr unsigned ROWS = BIGT ? BIG : TILE_ROWS;
    const unsigned token_tiles = (most + TOKENS - 1) / TOKENS;
    // Gate and up in one launch (twice the blocks, fewer idle tail waves).
    const dim3 up_grid(2 * (EXPERT_MIDDLE / ROWS), token_tiles, count);
    auto* const kernel = &expert_tiled<BIGT>;
    kernel<<<up_grid, TILE_THREADS, 0, stream>>>(
        ring, groups, lanes, input, EXPERT_COLUMNS, 3, EXPERT_COLUMNS, EXPERT_MIDDLE, gate,
        EXPERT_MIDDLE, up);
    const std::size_t cells = uses * EXPERT_MIDDLE;

    swiglu_uses<<<static_cast<unsigned>((cells + 255) / 256), 256, 0, stream>>>(
        gate + u0 * EXPERT_MIDDLE, up + u0 * EXPERT_MIDDLE, cells, act + u0 * EXPERT_MIDDLE);
    const dim3 down_grid(EXPERT_COLUMNS / ROWS, token_tiles, count);
    kernel<<<down_grid, TILE_THREADS, 0, stream>>>(
        ring, groups, nullptr, act, EXPERT_MIDDLE, 2, EXPERT_MIDDLE, EXPERT_COLUMNS, out,
        EXPERT_COLUMNS, nullptr);
}

// Weighted sum of each token's expert outputs in rank order, matching the
// CPU's `fill(0); dst += x * w` per rank (multiply, then add; no FMA).
__global__ void expert_mix(const float* outputs, const float* weights, const unsigned* slot_use,
                           unsigned picks, float* mixed) {
    const unsigned token = blockIdx.y;
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    for (unsigned rank = 0; rank < picks; ++rank) {
        const std::size_t slot = std::size_t(token) * picks + rank;
        const float x = outputs[std::size_t(slot_use[slot]) * EXPERT_COLUMNS + col];
        sum = __fadd_rn(sum, __fmul_rn(x, weights[slot]));
    }
    mixed[std::size_t(token) * EXPERT_COLUMNS + col] = sum;
}

__global__ void swiglu_uses(const float* gate, const float* up, std::size_t count,
                            float* activation) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        activation[i] = swiglu(gate[i], up[i]);
    }
}

// ---- Exact-integer tensor-core expert GEMM (FP32-level, lossless) ----
// Each 32-wide block of an activation row is scaled by a power of two so its
// largest value is below 2^22, rounded to an integer V (error <= 2^-23 of the
// block max) and split into three int8 digits: V = a1*2^16 + a2*2^8 + a3.
// Q8_0 weights are int8 already, so every product and every 32-deep sum is an
// exact integer (int8 MMA, int32 accumulation); only the per-block scaling and
// the sum over blocks round, in FP32.
constexpr int TC_BM = 128;  // weight rows per block
constexpr int TC_BN = 64;   // uses (tokens) per block
constexpr int TC_AP = 80;   // A smem pitch in bytes (64 + 16)
constexpr int TC_BP = 80;   // B smem pitch in bytes

__device__ __forceinline__ void mma_s8_16832(int* c, unsigned a0, unsigned a1, unsigned a2,
                                             unsigned a3, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// One block per row, one warp per 32-wide block: three int8 digit planes of
// the row (plane p at digits + p * plane) and one scale per 32 values.
__global__ void __launch_bounds__(256) split_rows(const float* x, std::size_t cols,
                                                  std::size_t in_stride, std::int8_t* digits, std::size_t plane,
                                                  float* scales) {
    const std::size_t row = blockIdx.x;
    const unsigned lane = threadIdx.x & 31;
    const std::size_t blocks = cols / 32;
    for (std::size_t b = threadIdx.x >> 5; b < blocks; b += blockDim.x >> 5) {
        const std::size_t at = row * cols + b * 32 + lane;
        const float v = x[row * in_stride + b * 32 + lane];
        float m = fabsf(v);
        for (int o = 16; o > 0; o >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        }
        int me = 0;
        if (m > 0.0f && isfinite(m)) {
            frexpf(m, &me);  // m < 2^me
        }
        const int V = m > 0.0f ? __float2int_rn(ldexpf(v, 22 - me)) : 0;
        const int a3 = ((V + 128) & 255) - 128;
        const int v2 = (V - a3) >> 8;
        const int a2 = ((v2 + 128) & 255) - 128;
        const int a1 = (v2 - a2) >> 8;
        digits[at] = static_cast<std::int8_t>(a1);
        digits[plane + at] = static_cast<std::int8_t>(a2);
        digits[2 * plane + at] = static_cast<std::int8_t>(a3);
        if (lane == 0) {
            scales[row * blocks + b] = ldexpf(1.0f, me - 22);
        }
    }
}

// Grid: (row tiles [x2 for gate+up when matrix == 3], use tiles, groups).
// B row of use u is `lanes[u]` (gate/up: the token) or u itself (down).
// 256 threads = 8 warps (4 row x 2 use), 128 weight rows x 64 uses, 64-deep
// k steps (two Q8 blocks); the next step is loaded while this one computes.
__global__ void __launch_bounds__(256) expert_tc(const std::uint8_t* slot, const TileGroup* groups,
                                                 const unsigned* lanes, const std::int8_t* xd,
                                                 std::size_t plane, const float* xs,
                                                 std::size_t cols, unsigned matrix,
                                                 std::size_t rows, float* out,
                                                 std::size_t out_stride, float* second, unsigned dense = 0) {
    constexpr int BM = TC_BM, BN = TC_BN;
    __shared__ __align__(16) std::uint8_t As[BM * TC_AP];
    __shared__ __align__(16) std::uint8_t Bs[3][BN * TC_BP];
    __shared__ float Ds[2][BM];
    __shared__ float Sx[2][BN];
    __shared__ unsigned Rows[BN];
    // groups == nullptr: one dense matrix at `slot` over `dense` rows of x.
    const TileGroup group = groups != nullptr ? groups[blockIdx.z] : TileGroup{0, dense};
    const unsigned t0 = blockIdx.y * BN;
    if (t0 >= group.count) {
        return;
    }
    const unsigned count = min(group.count - t0, static_cast<unsigned>(BN));
    unsigned which = matrix;
    unsigned row_tile = blockIdx.x;
    if (matrix == 3) {
        const unsigned per = static_cast<unsigned>(rows / BM);
        which = row_tile / per;
        row_tile %= per;
        if (which == 1) {
            out = second;
        }
    }
    const std::uint8_t* weights =
        slot + std::size_t(blockIdx.z) * 3 * EXPERT_MATRIX + which * EXPERT_MATRIX;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31;
    const unsigned warp = tid >> 5;
    if (tid < BN) {
        const unsigned u = group.first + t0 + tid;
        Rows[tid] = tid < count ? (lanes != nullptr ? lanes[u] : u) : 0xffffffffu;
    }
    __syncthreads();
    const unsigned wm = warp >> 1;
    const unsigned wn = warp & 1;
    const std::size_t nb = cols / 32;
    const std::size_t row_base = std::size_t(row_tile) * BM;
    // A loader: (row, Q8 block of the step). B loader: (use, quarter of its 12 uint4).
    const unsigned ar = tid >> 1, ab = tid & 1;
    const unsigned bu = tid >> 2, bq = tid & 3;
    const std::uint8_t* a_src = weights + (row_base + ar) * nb * 34 + ab * 34;
    const unsigned brow = Rows[bu];
    const bool b_live = brow != 0xffffffffu;
    const std::int8_t* b_src = b_live ? xd + std::size_t(brow) * cols : nullptr;
    const float* s_src = b_live ? xs + std::size_t(brow) * nb : nullptr;
    std::uint16_t a_reg[17];
    uint4 b_reg[3];
    float s_reg[2];
    auto load = [&](std::size_t step) {
        const auto* q = reinterpret_cast<const std::uint16_t*>(a_src + step * 2 * 34);
#pragma unroll
        for (int i = 0; i < 17; ++i) a_reg[i] = q[i];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const unsigned idx = bq * 3 + i;  // 0..11: plane idx / 4, 16-byte piece idx % 4
            b_reg[i] = b_live ? *reinterpret_cast<const uint4*>(b_src + (idx >> 2) * plane +
                                                                step * 64 + (idx & 3) * 16)
                              : make_uint4(0, 0, 0, 0);
        }
        if (bq == 0) {
            s_reg[0] = b_live ? s_src[step * 2] : 0.0f;
            s_reg[1] = b_live ? s_src[step * 2 + 1] : 0.0f;
        }
    };
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.0f;
    const std::size_t steps = nb / 2;
    load(0);
    for (std::size_t step = 0; step < steps; ++step) {
        {
            Ds[ab][ar] = __half2float(__ushort_as_half(a_reg[0]));
            auto* dst = reinterpret_cast<unsigned*>(As + ar * TC_AP + ab * 32);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dst[i] = unsigned(a_reg[1 + 2 * i]) | (unsigned(a_reg[2 + 2 * i]) << 16);
            }
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const unsigned idx = bq * 3 + i;
                *reinterpret_cast<uint4*>(Bs[idx >> 2] + bu * TC_BP + (idx & 3) * 16) = b_reg[i];
            }
            if (bq == 0) {
                Sx[0][bu] = s_reg[0];
                Sx[1][bu] = s_reg[1];
            }
        }
        __syncthreads();
        if (step + 1 < steps) {
            load(step + 1);
        }
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const unsigned k0 = blk * 32 + (lane & 3) * 4;
            unsigned a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const unsigned r0 = wm * 32 + mt * 16 + (lane >> 2);
                a[mt][0] = *reinterpret_cast<const unsigned*>(As + r0 * TC_AP + k0);
                a[mt][1] = *reinterpret_cast<const unsigned*>(As + (r0 + 8) * TC_AP + k0);
                a[mt][2] = *reinterpret_cast<const unsigned*>(As + r0 * TC_AP + k0 + 16);
                a[mt][3] = *reinterpret_cast<const unsigned*>(As + (r0 + 8) * TC_AP + k0 + 16);
            }
            float d[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const unsigned r0 = wm * 32 + mt * 16 + (lane >> 2);
                d[mt][0] = Ds[blk][r0];
                d[mt][1] = Ds[blk][r0 + 8];
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const unsigned n0 = wn * 32 + nt * 8 + (lane >> 2);
                unsigned b[3][2];
#pragma unroll
                for (int p = 0; p < 3; ++p) {
                    b[p][0] = *reinterpret_cast<const unsigned*>(Bs[p] + n0 * TC_BP + k0);
                    b[p][1] = *reinterpret_cast<const unsigned*>(Bs[p] + n0 * TC_BP + k0 + 16);
                }
                const unsigned nc = wn * 32 + nt * 8 + (lane & 3) * 2;
                const float s0 = Sx[blk][nc];
                const float s1 = Sx[blk][nc + 1];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int hi[4] = {0, 0, 0, 0};
                    int lo[4] = {0, 0, 0, 0};
                    mma_s8_16832(hi, a[mt][0], a[mt][1], a[mt][2], a[mt][3], b[0][0], b[0][1]);
                    mma_s8_16832(lo, a[mt][0], a[mt][1], a[mt][2], a[mt][3], b[1][0], b[1][1]);
#pragma unroll
                    for (int c = 0; c < 4; ++c) lo[c] *= 256;
                    mma_s8_16832(lo, a[mt][0], a[mt][1], a[mt][2], a[mt][3], b[2][0], b[2][1]);
                    const float f0 = fmaf(static_cast<float>(hi[0]), 65536.0f, static_cast<float>(lo[0]));
                    const float f1 = fmaf(static_cast<float>(hi[1]), 65536.0f, static_cast<float>(lo[1]));
                    const float f2 = fmaf(static_cast<float>(hi[2]), 65536.0f, static_cast<float>(lo[2]));
                    const float f3 = fmaf(static_cast<float>(hi[3]), 65536.0f, static_cast<float>(lo[3]));
                    acc[mt][nt][0] = fmaf(d[mt][0] * s0, f0, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(d[mt][0] * s1, f1, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(d[mt][1] * s0, f2, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(d[mt][1] * s1, f3, acc[mt][nt][3]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const std::size_t r = row_base + wm * 32 + mt * 16 + (lane >> 2);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned n = wn * 32 + nt * 8 + (lane & 3) * 2 + j;
                if (n < count) {
                    float* o = out + std::size_t(group.first + t0 + n) * out_stride;
                    o[r] = acc[mt][nt][j];
                    o[r + 8] = acc[mt][nt][2 + j];
                }
            }
        }
    }
}

bool tc_experts_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("NOVA_TC_EXPERTS");
        return v == nullptr || v[0] != '0';  // on unless NOVA_TC_EXPERTS=0
    }();
    return on;
}

bool tc_gemm_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("NOVA_TC_GEMM");
        return v == nullptr || v[0] != '0';  // on unless NOVA_TC_GEMM=0
    }();
    return on;
}

std::int8_t* tc_digits = nullptr;
float* tc_scales = nullptr;
std::size_t tc_capacity = 0;

int launch_gemm_tc(cudaStream_t stream, const void* weights, std::size_t columns,
                   std::size_t rows, const float* input, std::size_t in_stride,
                   std::size_t tokens, float* output, std::size_t out_stride) {
    if (!tc_gemm_enabled() || tokens < 64 || rows % TC_BM != 0 || columns % 64 != 0) {
        return -1;
    }
    // Digit planes of the input, grown on demand (one stream uses it).
    std::int8_t*& digits = tc_digits;
    float*& scales = tc_scales;
    std::size_t& capacity = tc_capacity;
    const std::size_t need = tokens * columns;
    if (need > capacity) {
        cudaStreamSynchronize(stream);
        if (digits != nullptr) {
            cudaFree(digits);
            cudaFree(scales);
            digits = nullptr;
            scales = nullptr;
        }
        capacity = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&digits), 3 * need) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&scales), need / 32 * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            if (digits != nullptr) {
                cudaFree(digits);
                digits = nullptr;
            }
            return -1;
        }
        capacity = need;
    }
    split_rows<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(input, columns, in_stride, digits,
                                                                need, scales);
    const dim3 grid(static_cast<unsigned>(rows / TC_BM),
                    static_cast<unsigned>((tokens + TC_BN - 1) / TC_BN), 1);
    expert_tc<<<grid, 256, 0, stream>>>(static_cast<const std::uint8_t*>(weights), nullptr, nullptr,
                                        digits, need, scales, columns, 0, rows, output, out_stride,
                                        nullptr, static_cast<unsigned>(tokens));
    return static_cast<int>(cudaGetLastError());
}

// `in_d`: digit planes of the input rows (plane stride tokens * 2048) and
// `in_s` their scales; `act_d`/`act_s` the same for the SwiGLU rows (plane
// stride `act_plane`, indexed by use).
void launch_expert_tc(cudaStream_t stream, const std::uint8_t* ring, const TileGroup* groups,
                      unsigned count, unsigned most, const unsigned* lanes,
                      const std::int8_t* in_d, std::size_t in_plane, const float* in_s,
                      float* gate, float* up, float* act, std::int8_t* act_d,
                      std::size_t act_plane, float* act_s, std::size_t u0, std::size_t uses,
                      float* out) {
    const unsigned token_tiles = (most + TC_BN - 1) / TC_BN;
    const dim3 up_grid(2 * (EXPERT_MIDDLE / TC_BM), token_tiles, count);
    expert_tc<<<up_grid, 256, 0, stream>>>(ring, groups, lanes, in_d, in_plane, in_s,
                                           EXPERT_COLUMNS, 3, EXPERT_MIDDLE, gate, EXPERT_MIDDLE,
                                           up);
    const std::size_t cells = uses * EXPERT_MIDDLE;
    swiglu_uses<<<static_cast<unsigned>((cells + 255) / 256), 256, 0, stream>>>(
        gate + u0 * EXPERT_MIDDLE, up + u0 * EXPERT_MIDDLE, cells, act + u0 * EXPERT_MIDDLE);
    // Digits of rows u0.. land at their absolute use index.
    split_rows<<<static_cast<unsigned>(uses), 256, 0, stream>>>(
        act + u0 * EXPERT_MIDDLE, EXPERT_MIDDLE, EXPERT_MIDDLE, act_d + u0 * EXPERT_MIDDLE, act_plane,
        act_s + u0 * (EXPERT_MIDDLE / 32));
    const dim3 down_grid(EXPERT_COLUMNS / TC_BM, token_tiles, count);
    expert_tc<<<down_grid, 256, 0, stream>>>(ring, groups, nullptr, act_d, act_plane, act_s,
                                             EXPERT_MIDDLE, 2, EXPERT_COLUMNS, out,
                                             EXPERT_COLUMNS, nullptr);
}

cudaError_t ensure_moe(Workspace* work, std::size_t floats) {
    if (work->copy == nullptr) {
        auto status = cudaStreamCreateWithFlags(&work->copy, cudaStreamNonBlocking);
        for (std::size_t i = 0; i < RING_SLOTS && status == cudaSuccess; ++i) {
            status = cudaEventCreateWithFlags(&work->copied[i], cudaEventDisableTiming);
            if (status == cudaSuccess) {
                status = cudaEventCreateWithFlags(&work->consumed[i], cudaEventDisableTiming);
            }
        }
        if (status != cudaSuccess) {
            return status;
        }
    }
    if (work->ring == nullptr) {
        auto status = cudaMalloc(reinterpret_cast<void**>(&work->ring),
                                 RING_SLOTS * RING_GROUPS * 3 * EXPERT_MATRIX);
        if (status != cudaSuccess) {
            work->ring = nullptr;
            return status;
        }
    }
    if (floats <= work->moe_floats) {
        return cudaSuccess;
    }
    cudaStreamSynchronize(work->stream);
    if (work->moe != nullptr) {
        cudaFree(work->moe);
        work->moe = nullptr;
    }
    if (work->host_moe != nullptr) {
        cudaFreeHost(work->host_moe);
        work->host_moe = nullptr;
    }
    work->moe_floats = 0;
    const std::size_t grown = floats + floats / 4;
    auto status = cudaMalloc(reinterpret_cast<void**>(&work->moe), grown * sizeof(float));
    if (status == cudaSuccess) {
        status = cudaMallocHost(reinterpret_cast<void**>(&work->host_moe), grown * sizeof(float));
    }
    if (status == cudaSuccess) {
        work->moe_floats = grown;
    }
    return status;
}
}  // namespace

// Routed experts for a prompt tile. `input` is `tokens` x 2048; `groups`
// lists each expert's host weights and its run of uses; `lanes[u]` is the
// token of use `u`. Writes `uses` x 2048 expert outputs in use order.
extern "C" int nova_cuda_experts_tile(void* handle, std::size_t tokens, const float* input,
                                      const ExpertTileGroup* groups, std::size_t count,
                                      const unsigned* lanes, std::size_t uses,
                                      std::size_t matrix_bytes, float* output,
                                      const float* pick_weights, const unsigned* slot_use,
                                      std::size_t picks,
                                      const unsigned* staged) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || tokens == 0 || input == nullptr || groups == nullptr || count == 0 ||
        lanes == nullptr || uses == 0 || output == nullptr || matrix_bytes != EXPERT_MATRIX) {
        return cudaErrorInvalidValue;
    }
    std::size_t covered = 0;
    for (std::size_t g = 0; g < count; ++g) {
        if (groups[g].gate == nullptr || groups[g].up == nullptr || groups[g].down == nullptr ||
            groups[g].count == 0 || groups[g].first != covered) {
            return cudaErrorInvalidValue;
        }
        covered += groups[g].count;
    }
    for (std::size_t u = 0; u < uses; ++u) {
        if (lanes[u] >= tokens) {
            return cudaErrorInvalidValue;
        }
    }
    // Mixed mode: the weighted sum over each token's `picks` uses (in rank
    // order, like the CPU) is done on the GPU; `output` is tokens x 2048.
    const bool mix = pick_weights != nullptr;
    if (mix && (slot_use == nullptr || picks == 0 || tokens * picks != uses)) {
        return cudaErrorInvalidValue;
    }
    if (mix) {
        for (std::size_t s = 0; s < uses; ++s) {
            if (slot_use[s] >= uses) {
                return cudaErrorInvalidValue;
            }
        }
    }
    if (covered != uses) {
        return cudaErrorInvalidValue;
    }
    // `staged[g]`: index of group g in the stage area, or ~0u when not staged.
    if (staged != nullptr) {
        for (std::size_t g = 0; g < count; ++g) {
            if (staged[g] != ~0u && staged[g] >= 2 * RING_GROUPS) {
                return cudaErrorInvalidValue;
            }
        }
    }
    // Float cells: input, lanes, group table (2 cells each), activation, output.
    const std::size_t in = tokens * EXPERT_COLUMNS;
    const std::size_t table = uses + 2 * count;
    const std::size_t mixing = mix ? 2 * uses : 0;
    const std::size_t upload = in + table + mixing;
    const bool tc = tc_experts_enabled();
    // Tensor-core path: three int8 digit planes of the input and activation
    // rows (4 digits per float cell) plus one scale per 32 values.
    const std::size_t in_cells = 3 * tokens * EXPERT_COLUMNS / 4;
    const std::size_t act_cells = 3 * uses * EXPERT_MIDDLE / 4;
    const std::size_t tc_cells =
        tc ? in_cells + act_cells + tokens * (EXPERT_COLUMNS / 32) + uses * (EXPERT_MIDDLE / 32) + 4
           : 0;
    const std::size_t floats = upload + 3 * uses * EXPERT_MIDDLE + uses * EXPERT_COLUMNS +
                               (mix ? tokens * EXPERT_COLUMNS : 0) + tc_cells;
    auto status = cudaSetDevice(work->device);
    Marks marks(work->stream, "experts_call");
    if (status == cudaSuccess) {
        status = ensure_moe(work, floats > upload ? floats : upload);
    }
    if (status != cudaSuccess) {
        return allocation_result(status);
    }
    const auto prep_start = std::chrono::steady_clock::now();
    float* host = work->host_moe;
    std::memcpy(host, input, in * sizeof(float));
    std::memcpy(host + in, lanes, uses * sizeof(unsigned));
    auto* host_groups = reinterpret_cast<TileGroup*>(host + in + uses);
    for (std::size_t g = 0; g < count; ++g) {
        host_groups[g] = TileGroup{groups[g].first, groups[g].count};
    }
    if (mix) {
        std::memcpy(host + in + table, pick_weights, uses * sizeof(float));
        std::memcpy(host + in + table + uses, slot_use, uses * sizeof(unsigned));
    }
    float* d_input = work->moe;
    auto* d_lanes = reinterpret_cast<unsigned*>(d_input + in);
    auto* d_groups = reinterpret_cast<TileGroup*>(d_input + in + uses);
    float* d_act = d_input + upload;
    float* d_gate = d_act + uses * EXPERT_MIDDLE;
    float* d_up = d_gate + uses * EXPERT_MIDDLE;
    float* d_out = d_up + uses * EXPERT_MIDDLE;
    const float* d_pick = d_input + in + table;
    const auto* d_slot = reinterpret_cast<const unsigned*>(d_input + in + table + uses);
    float* d_mix = d_out + uses * EXPERT_COLUMNS;
    // Tensor-core scratch after the mix rows.
    float* tc_base = d_mix + (mix ? tokens * EXPERT_COLUMNS : 0);
    tc_base = reinterpret_cast<float*>((reinterpret_cast<std::uintptr_t>(tc_base) + 15) & ~std::uintptr_t(15));
    auto* in_d = reinterpret_cast<std::int8_t*>(tc_base);
    auto* act_d = reinterpret_cast<std::int8_t*>(tc_base + in_cells);
    float* in_s = tc_base + in_cells + act_cells;
    float* act_s = in_s + tokens * (EXPERT_COLUMNS / 32);
    const bool tiled = tiled_enabled();
    status = cudaMemcpyAsync(d_input, host, upload * sizeof(float), cudaMemcpyHostToDevice,
                             work->stream);
    if (status == cudaSuccess && tc) {
        split_rows<<<static_cast<unsigned>(tokens), 256, 0, work->stream>>>(
            d_input, EXPERT_COLUMNS, EXPERT_COLUMNS, in_d, tokens * EXPERT_COLUMNS, in_s);
        status = cudaGetLastError();
    }
    marks.mark("e_input");
    const auto issue_start = std::chrono::steady_clock::now();
    if (gpu_times()) {
        time_table().add("e_prep_host", std::chrono::duration<double, std::milli>(issue_start - prep_start).count());
    }
    const std::size_t chunks = (count + RING_GROUPS - 1) / RING_GROUPS;
    for (std::size_t c = 0; c < chunks && status == cudaSuccess; ++c) {
        const std::size_t slot = c % RING_SLOTS;
        const std::size_t first = c * RING_GROUPS;
        const std::size_t n = count - first < RING_GROUPS ? count - first : RING_GROUPS;
        std::uint8_t* ring = work->ring + slot * RING_GROUPS * 3 * EXPERT_MATRIX;
        if (c >= RING_SLOTS) {
            status = cudaStreamWaitEvent(work->copy, work->consumed[slot], 0);
        }
        // Diagnostic only (wrong results): NOVA_DIAG_NO_UPLOAD=1 skips weight copies.
        static const bool no_upload = std::getenv("NOVA_DIAG_NO_UPLOAD") != nullptr;
        for (std::size_t g = 0; g < n && status == cudaSuccess && !no_upload; ++g) {
            const ExpertTileGroup& group = groups[first + g];
            std::uint8_t* at = ring + g * 3 * EXPERT_MATRIX;
            // Already in place: staged at this very ring position.
            if (staged != nullptr && c < 2 && staged[first + g] == first + g &&
                first + g < work->ring_staged) {
                continue;
            }
            status = cudaMemcpyAsync(at, group.gate, EXPERT_MATRIX, cudaMemcpyHostToDevice,
                                     work->copy);
            if (status == cudaSuccess) {
                status = cudaMemcpyAsync(at + EXPERT_MATRIX, group.up, EXPERT_MATRIX,
                                         cudaMemcpyHostToDevice, work->copy);
            }
            if (status == cudaSuccess) {
                status = cudaMemcpyAsync(at + 2 * EXPERT_MATRIX, group.down, EXPERT_MATRIX,
                                         cudaMemcpyHostToDevice, work->copy);
            }
        }
        if (status == cudaSuccess) {
            status = cudaEventRecord(work->copied[slot], work->copy);
        }
        if (status == cudaSuccess) {
            status = cudaStreamWaitEvent(work->stream, work->copied[slot], 0);
        }
        if (status == cudaSuccess && tc) {
            unsigned most = 0;
            for (std::size_t g = 0; g < n; ++g) {
                most = groups[first + g].count > most ? groups[first + g].count : most;
            }
            const std::size_t u0 = groups[first].first;
            const std::size_t un = std::size_t(groups[first + n - 1].first) +
                                   groups[first + n - 1].count - u0;
            launch_expert_tc(work->stream, ring, d_groups + first, static_cast<unsigned>(n), most,
                             d_lanes, in_d, tokens * EXPERT_COLUMNS, in_s, d_gate, d_up, d_act,
                             act_d, uses * EXPERT_MIDDLE, act_s, u0, un, d_out);
            status = cudaGetLastError();
        } else         if (status == cudaSuccess && tiled) {
            const auto groups_here = static_cast<unsigned>(n);
            unsigned most = 0;
            for (std::size_t g = 0; g < n; ++g) {
                most = groups[first + g].count > most ? groups[first + g].count : most;
            }
            const std::size_t u0 = groups[first].first;
            const std::size_t un = std::size_t(groups[first + n - 1].first) +
                                   groups[first + n - 1].count - u0;
            // Wide tiles once experts average ~96+ uses (long prompts).
            if (big_enabled() && un >= 96 * n) {
                launch_expert_chunk<true>(work->stream, ring, d_groups + first, groups_here,
                                          most, d_lanes, d_input, d_gate, d_up, d_act, u0, un,
                                          d_out);
            } else {
                launch_expert_chunk<false>(work->stream, ring, d_groups + first, groups_here,
                                           most, d_lanes, d_input, d_gate, d_up, d_act, u0, un,
                                           d_out);
            }
            status = cudaGetLastError();
        } else if (status == cudaSuccess) {
            const auto groups_here = static_cast<unsigned>(n);
            expert_gate_up_tile<<<dim3(EXPERT_MIDDLE / WARPS_PER_BLOCK, groups_here),
                                  WARPS_PER_BLOCK * WARP, 0, work->stream>>>(
                ring, d_groups + first, d_lanes, d_input, d_act);
            expert_down_tile<<<dim3(EXPERT_COLUMNS / WARPS_PER_BLOCK, groups_here),
                               WARPS_PER_BLOCK * WARP, 0, work->stream>>>(
                ring, d_groups + first, d_act, d_out);
            status = cudaGetLastError();
        }
        if (status == cudaSuccess) {
            status = cudaEventRecord(work->consumed[slot], work->stream);
        }
    }
    if (gpu_times()) {
        time_table().add("e_issue_host", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - issue_start).count());
    }
    marks.mark("e_chunks");
    if (status == cudaSuccess) {
        if (mix) {
            expert_mix<<<dim3(EXPERT_COLUMNS / 256, static_cast<unsigned>(tokens)), 256, 0,
                         work->stream>>>(d_out, d_pick, d_slot, static_cast<unsigned>(picks),
                                         d_mix);
            status = cudaGetLastError();
        }
    }
    if (status == cudaSuccess) {
        status = cudaMemcpyAsync(host, mix ? d_mix : d_out,
                                 (mix ? tokens : uses) * EXPERT_COLUMNS * sizeof(float),
                                 cudaMemcpyDeviceToHost, work->stream);
    }
    if (status != cudaSuccess) {
        cudaStreamSynchronize(work->copy);
    }
    const int result = finish(work->stream, status);
    work->ring_staged = 0;
    if (result == cudaSuccess) {
        std::memcpy(output, host, (mix ? tokens : uses) * EXPERT_COLUMNS * sizeof(float));
    }
    return result;
}

// Upload `count` experts (host gate/up/down) into the first two ring slots
// (ring position g = expert g) on the copy stream and return without waiting,
// so the next expert tile can skip those copies. The ring is idle between
// tiles. The host memory must stay unchanged until `nova_cuda_stage_wait`.
extern "C" int nova_cuda_expert_stage(void* handle, const ExpertTileGroup* groups,
                                      std::size_t count, std::size_t capacity) {
    auto* work = static_cast<Workspace*>(handle);
    (void)capacity;
    if (work == nullptr || groups == nullptr || count == 0 || count > 2 * RING_GROUPS) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    if (status == cudaSuccess) {
        status = ensure_moe(work, 0);
    }
    work->ring_staged = 0;
    for (std::size_t g = 0; g < count && status == cudaSuccess; ++g) {
        std::uint8_t* at = work->ring + g * 3 * EXPERT_MATRIX;
        status = cudaMemcpyAsync(at, groups[g].gate, EXPERT_MATRIX, cudaMemcpyHostToDevice,
                                 work->copy);
        if (status == cudaSuccess) {
            status = cudaMemcpyAsync(at + EXPERT_MATRIX, groups[g].up, EXPERT_MATRIX,
                                     cudaMemcpyHostToDevice, work->copy);
        }
        if (status == cudaSuccess) {
            status = cudaMemcpyAsync(at + 2 * EXPERT_MATRIX, groups[g].down, EXPERT_MATRIX,
                                     cudaMemcpyHostToDevice, work->copy);
        }
    }
    if (status == cudaSuccess) {
        work->ring_staged = count;
    }
    return static_cast<int>(status);
}

// Wait for the uploads of `nova_cuda_expert_stage`; `release` frees the area.
extern "C" int nova_cuda_stage_wait(void* handle, int release) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (work->copy == nullptr) {
        return cudaSuccess;
    }
    auto status = cudaSetDevice(work->device);
    if (status == cudaSuccess) {
        status = cudaStreamSynchronize(work->copy);
    }
    if (status == cudaSuccess && release != 0 && work->stage != nullptr) {
        status = cudaFree(work->stage);
        work->stage = nullptr;
        work->stage_cap = 0;
    }
    // Also give back the expert ring and scratch (~0.8 GB at 4k tokens) so
    // decode weights such as the output head fit; they regrow on demand.
    if (status == cudaSuccess && release != 0) {
        cudaStreamSynchronize(work->stream);
        if (work->ring != nullptr) {
            cudaFree(work->ring);
            work->ring = nullptr;
        }
        work->ring_staged = 0;
        if (work->moe != nullptr) {
            cudaFree(work->moe);
            work->moe = nullptr;
        }
        if (work->host_moe != nullptr) {
            cudaFreeHost(work->host_moe);
            work->host_moe = nullptr;
        }
        work->moe_floats = 0;
    }
    return static_cast<int>(status);
}

// Page-lock (or, with `bytes` 0, unlock) an existing host allocation so the
// GPU can DMA from it directly.
extern "C" int nova_cuda_host_register(void* handle, void* host, std::size_t bytes) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || host == nullptr) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    if (status == cudaSuccess) {
        status = bytes == 0 ? cudaHostUnregister(host)
                            : cudaHostRegister(host, bytes, cudaHostRegisterDefault);
    }
    if (status != cudaSuccess) {
        cudaGetLastError();  // do not leave a sticky error for later launches
    }
    return static_cast<int>(status);
}

extern "C" const char* nova_cuda_error_string(int status) {
    return cudaGetErrorString(static_cast<cudaError_t>(status));
}

// ---- Resident prompt tiles --------------------------------------------------
// mode 0: off. mode 1: tile.streams becomes the authoritative copy for
// `tokens` tokens; the next call uploads the host streams once. mode 2: the
// host copy changed (e.g. PLE): upload it again on the next call.
extern "C" int nova_cuda_resident(void* handle, std::size_t tokens, int mode) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || mode < 0 || mode > 2 || (mode == 1 && tokens == 0)) {
        return cudaErrorInvalidValue;
    }
    if (mode == 0) {
        work->resident = false;
        work->resident_tokens = 0;
    } else if (mode == 1) {
        work->resident = true;
        work->resident_tokens = tokens;
    }
    work->streams_valid = false;
    return cudaSuccess;
}

// Copy the resident device streams (tokens x 8192) to `streams`.
extern "C" int nova_cuda_streams_download(void* handle, std::size_t tokens, float* streams) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || streams == nullptr || !streams_resident(work, tokens) ||
        !work->streams_valid) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    Tile tile{};
    if (status == cudaSuccess) {
        status = ensure_tile(work, tokens, &tile);
    }
    status = download(work, 0, tile.streams, tokens * MIXER_WIDE, status);
    const int result = finish(work->stream, status);
    if (result == cudaSuccess) {
        std::memcpy(streams, work->host_batch, tokens * MIXER_WIDE * sizeof(float));
    }
    return result;
}

// streams += branch * inject on the resident device streams (residual_batch:
// the same rounding as the CPU add_residual). branch: tokens x 2048, inject:
// tokens x 4, both on the host.
extern "C" int nova_cuda_residual_tile(void* handle, std::size_t tokens, const float* branch,
                                       const float* inject) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || branch == nullptr || inject == nullptr ||
        !streams_resident(work, tokens) || !work->streams_valid) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    Marks marks(work->stream, "residual_call");
    Tile tile{};
    if (status == cudaSuccess) {
        status = ensure_tile(work, tokens, &tile);
    }
    if (status == cudaSuccess) {
        std::memcpy(work->host_batch, branch, tokens * MIXER_WIDTH * sizeof(float));
        std::memcpy(work->host_batch + tokens * MIXER_WIDTH, inject,
                    tokens * MIXER_STREAMS * sizeof(float));
        status = cudaMemcpyAsync(tile.branch, work->host_batch,
                                 tokens * MIXER_WIDTH * sizeof(float), cudaMemcpyHostToDevice,
                                 work->stream);
    }
    if (status == cudaSuccess) {
        status = cudaMemcpyAsync(tile.ffn_inject, work->host_batch + tokens * MIXER_WIDTH,
                                 tokens * MIXER_STREAMS * sizeof(float), cudaMemcpyHostToDevice,
                                 work->stream);
    }
    if (status == cudaSuccess) {
        residual_batch<<<dim3(MIXER_WIDE / 256, static_cast<unsigned>(tokens)), 256, 0,
                         work->stream>>>(tile.streams, tile.branch, tile.ffn_inject);
        status = cudaGetLastError();
    }
    return finish(work->stream, status);
}

// While on, every GEMM uses the warp kernels, whose per-token sums equal
// q8_gemv: a tile then matches the per-token path bit for bit.
extern "C" int nova_cuda_exact_gemm(void* handle, int on) {
    if (handle == nullptr) {
        return cudaErrorInvalidValue;
    }
    g_exact_gemm = on != 0;
    return cudaSuccess;
}

// Free VRAM and total VRAM of the workspace's device.
extern "C" int nova_cuda_mem_info(void* handle, std::size_t* free, std::size_t* total) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || free == nullptr || total == nullptr) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    if (status == cudaSuccess) {
        status = cudaMemGetInfo(free, total);
    }
    return static_cast<int>(status);
}

// Give back all prompt-tile scratch (tiles, attention tiles, expert ring,
// GEMM digit planes) after a prompt, so decode can keep more experts in VRAM.
// Everything regrows on demand at the next prompt. Skipped while a resident
// prompt tile still owns the device streams.
extern "C" int nova_cuda_release_prefill(void* handle) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (work->resident) {
        return cudaSuccess;
    }
    auto status = cudaSetDevice(work->device);
    if (status != cudaSuccess) {
        return status;
    }
    cudaStreamSynchronize(work->stream);
    if (work->copy != nullptr) {
        cudaStreamSynchronize(work->copy);
    }
    if (work->batch != nullptr) { cudaFree(work->batch); work->batch = nullptr; }
    if (work->host_batch != nullptr) { cudaFreeHost(work->host_batch); work->host_batch = nullptr; }
    work->batch_tokens = 0;
    work->streams_valid = false;
    if (work->attn != nullptr) { cudaFree(work->attn); work->attn = nullptr; }
    if (work->host_attn != nullptr) { cudaFreeHost(work->host_attn); work->host_attn = nullptr; }
    work->attn_floats = 0;
    work->host_attn_floats = 0;
    if (work->ring != nullptr) { cudaFree(work->ring); work->ring = nullptr; }
    work->ring_staged = 0;
    if (work->stage != nullptr) { cudaFree(work->stage); work->stage = nullptr; }
    work->stage_cap = 0;
    if (work->moe != nullptr) { cudaFree(work->moe); work->moe = nullptr; }
    if (work->host_moe != nullptr) { cudaFreeHost(work->host_moe); work->host_moe = nullptr; }
    work->moe_floats = 0;
    if (tc_digits != nullptr) { cudaFree(tc_digits); tc_digits = nullptr; }
    if (tc_scales != nullptr) { cudaFree(tc_scales); tc_scales = nullptr; }
    tc_capacity = 0;
    return static_cast<int>(cudaGetLastError());
}

// Round 9: one resident matrix applied to up to MAX_LANES input vectors with
// the warp GEMM kernels, whose per-token sums follow q8_gemv / float_gemv
// exactly (same FMA order). The weights are streamed once for all lanes,
// which is what makes a speculative verify pass cheaper than single steps
// for the output head. `inputs` is lanes x columns, `outputs` lanes x rows.
extern "C" int nova_cuda_matvec_lanes(void* handle, const void* weights, std::size_t capacity,
                                      unsigned kind, std::size_t columns, std::size_t rows,
                                      std::size_t lanes, const float* inputs, float* outputs) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || weights == nullptr || inputs == nullptr || outputs == nullptr ||
        columns == 0 || rows == 0 || lanes == 0 || lanes > MAX_LANES) {
        return cudaErrorInvalidValue;
    }
    std::size_t stride = 0;
    switch (kind) {
    case Q8_0:
        if (columns % WARP != 0) {
            return cudaErrorInvalidValue;
        }
        stride = (columns / WARP) * Q8_BYTES;
        break;
    case BF16:
        stride = columns * sizeof(std::uint16_t);
        break;
    case F32:
        stride = columns * sizeof(float);
        break;
    default:
        return cudaErrorInvalidValue;
    }
    if (rows > capacity / stride || capacity != rows * stride) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    if (status != cudaSuccess) {
        return status;
    }
    const std::size_t in_floats = lanes * columns;
    const std::size_t out_floats = lanes * rows;
    status = ensure_lanes(work, in_floats + out_floats);
    if (status != cudaSuccess) {
        return status;
    }
    float* d_in = work->lanes;
    float* d_out = d_in + in_floats;
    std::memcpy(work->host_lanes, inputs, in_floats * sizeof(float));
    status = cudaMemcpyAsync(d_in, work->host_lanes, in_floats * sizeof(float),
                             cudaMemcpyHostToDevice, work->stream);
    const auto grid = static_cast<unsigned>((rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    constexpr unsigned threads = WARPS_PER_BLOCK * WARP;
    // Round 10: the unrolled lane kernel (same per-lane sums) when enabled.
    const int lanes_launched = status == cudaSuccess
        ? launch_exact_lanes(work->stream, weights, kind, columns, rows, d_in, columns, lanes,
                             d_out, rows)
        : -1;
    if (lanes_launched >= 0) {
        status = static_cast<cudaError_t>(lanes_launched);
    } else if (status == cudaSuccess) {
        switch (kind) {
        case Q8_0:
            q8_gemm<<<grid, threads, 0, work->stream>>>(static_cast<const std::uint8_t*>(weights),
                                                        columns, rows, d_in, columns, lanes,
                                                        d_out, rows);
            break;
        case BF16:
            float_gemm<<<grid, threads, 0, work->stream>>>(static_cast<const std::uint16_t*>(weights),
                                                           columns, rows, d_in, columns, lanes,
                                                           d_out, rows);
            break;
        case F32:
            float_gemm<<<grid, threads, 0, work->stream>>>(static_cast<const float*>(weights),
                                                           columns, rows, d_in, columns, lanes,
                                                           d_out, rows);
            break;
        }
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) {
        status = cudaMemcpyAsync(work->host_lanes + in_floats, d_out, out_floats * sizeof(float),
                                 cudaMemcpyDeviceToHost, work->stream);
    }
    const int result = finish(work->stream, status);
    if (result == cudaSuccess) {
        std::memcpy(outputs, work->host_lanes + in_floats, out_floats * sizeof(float));
    }
    return result;
}

// Round 10: the next nova_cuda_delta_tile copies its recurrence inputs
// (qkvg and beta/alpha rows) into `journal` (JOURNAL_FLOATS device floats).
extern "C" int nova_cuda_delta_journal(void* handle, float* journal) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr) {
        return cudaErrorInvalidValue;
    }
    work->journal = journal;
    return cudaSuccess;
}

// Round 10 rollback: with the pre-pass state restored, run the convolution
// and recurrence of the first `tokens` journaled lanes again. Same kernels
// on the same inputs as the tile, so the state ends bit-identical to the
// state after those lanes.
extern "C" int nova_cuda_delta_replay(void* handle, std::size_t tokens, float* state,
                                      unsigned cursor, const float* journal,
                                      const float* conv_kernel, const float* ssm_a,
                                      const float* dt_bias, const float* norm, float eps) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || tokens == 0 || tokens > JOURNAL_LANES || state == nullptr ||
        journal == nullptr || conv_kernel == nullptr || ssm_a == nullptr || dt_bias == nullptr ||
        norm == nullptr || cursor >= DELTA_TAPS - 1) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    Tile tile{};
    if (status == cudaSuccess) {
        status = ensure_tile(work, tokens, &tile);
    }
    const float* ba = journal + JOURNAL_LANES * DELTA_QKVG;
    if (status == cudaSuccess) {
        const auto n = static_cast<unsigned>(tokens);
        delta_conv_batch<<<DELTA_QKV / 256, 256, 0, work->stream>>>(journal, conv_kernel, state,
                                                                    cursor, tokens, tile.conv);
        delta_l2_batch<<<dim3(2 * DELTA_KEY_HEADS, n), DELTA_HEAD, 0, work->stream>>>(tile.conv,
                                                                                      eps);
        if (delta_per_token()) {
            for (std::size_t t = 0; t < tokens; ++t) {
                delta_recur<<<DELTA_VALUE_HEADS, 256, 0, work->stream>>>(
                    state + DELTA_HISTORY, tile.conv + t * DELTA_QKV, journal + t * DELTA_QKVG,
                    ba + t * 64, ssm_a, dt_bias, norm, eps, tile.heads + t * DELTA_INNER);
            }
        } else {
            delta_recur_seq<<<DELTA_VALUE_HEADS, 256, 0, work->stream>>>(
                state + DELTA_HISTORY, tile.conv, DELTA_QKV, journal, DELTA_QKVG, ba, 64, ssm_a,
                dt_bias, norm, eps, tokens, tile.heads, DELTA_INNER);
        }
        status = cudaGetLastError();
    }
    return finish(work->stream, status);
}

extern "C" std::size_t nova_cuda_delta_journal_bytes() {
    return JOURNAL_FLOATS * sizeof(float);
}

// Round 10: rows [first, first + count) of the attention-side mixer output
// of the last tile call with `tokens` tokens (DFlash 2 target taps).
extern "C" int nova_cuda_tile_hidden(void* handle, std::size_t tokens, std::size_t first,
                                     std::size_t count, float* out) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || out == nullptr || tokens == 0 || count == 0 || first + count > tokens ||
        tokens > work->batch_tokens || work->batch == nullptr) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    Tile tile{};
    if (status == cudaSuccess) {
        status = ensure_tile(work, tokens, &tile);
    }
    if (status == cudaSuccess) {
        status = cudaMemcpyAsync(out, tile.hidden + first * MIXER_WIDTH,
                                 count * MIXER_WIDTH * sizeof(float), cudaMemcpyDeviceToHost,
                                 work->stream);
    }
    return finish(work->stream, status);
}

// Round 10: the attention-side mixer output (2048 floats) of the last
// single-token fused mixer + DeltaNet call (DFlash 2 target taps).
extern "C" int nova_cuda_mixer_hidden(void* handle, float* out) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || out == nullptr || work->mixer == nullptr) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    // Same offsets as enqueue_mixer: normed, raw (512), gates, outputs.
    const float* outputs = work->mixer + MIXER_WIDE + 512 + MIXER_WIDE;
    if (status == cudaSuccess) {
        status = cudaMemcpyAsync(out, outputs, MIXER_WIDTH * sizeof(float),
                                 cudaMemcpyDeviceToHost, work->stream);
    }
    return finish(work->stream, status);
}

// ---- Round 10: DFlash 2 block drafter ---------------------------------------
// A 5-layer drafter conditioned on target hidden states ("taps" of target
// layers). Commit: the taps of each committed token pass through fc and
// hidden_norm; every drafter layer projects them to K/V (k_norm, NeoX RoPE)
// into a ring of `cap` cells. Draft: a block of `rows` tokens (the anchor and
// mask tokens) runs through the layers (dynamic depthwise convolutions around
// sliding-window GQA attention and a SwiGLU MLP); rows 1.. come back
// normalized for the target output head, plus their selector projections.
namespace {
constexpr std::size_t DF_WIDTH = 2048;
constexpr std::size_t DF_MAX_LAYERS = 5;
constexpr std::size_t DF_HEADS = 16;
constexpr std::size_t DF_KV_HEADS = 2;
constexpr std::size_t DF_HEAD = 128;
constexpr std::size_t DF_KV = DF_KV_HEADS * DF_HEAD;
constexpr std::size_t DF_FF = 6144;
constexpr std::size_t DF_DYN = 512;
constexpr std::size_t DF_GROUP = 16;
constexpr std::size_t DF_GROUPS = DF_WIDTH / DF_GROUP;
constexpr std::size_t DF_TAPS = 5;
constexpr std::size_t DF_ROWS = 8;
constexpr std::size_t DF_SEL = 256;
constexpr std::size_t DF_COMMIT = 64;
}  // namespace

struct DFlashLayer {
    const void* attn_kproj;
    const float* attn_base;
    const void* q;
    const void* k;
    const void* v;
    const void* o;
    const float* q_norm;
    const float* k_norm;
    const float* in_norm;
    const float* post_norm;
    const void* mlp_kproj;
    const float* mlp_base;
    const void* gate;
    const void* up;
    const void* down;
    float* ring_k;
    float* ring_v;
};

struct DFlashModel {
    unsigned kind;
    unsigned layers;
    std::size_t cap;
    std::size_t window;
    float eps;
    float theta;
    const void* fc;
    const float* hidden_norm;
    const float* norm;
    const void* sel_h;
    DFlashLayer layer[DF_MAX_LAYERS];
};

namespace {
// RMSNorm of `blockIdx.x`-th row of `width` floats (may be in place).
__global__ void df_rmsnorm(const float* x, std::size_t width, const float* gamma, float eps,
                           float* out) {
    const float* in = x + std::size_t(blockIdx.x) * width;
    float* o = out + std::size_t(blockIdx.x) * width;
    __shared__ float part[32];
    float sum = 0.0f;
    for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
        sum += in[i] * in[i];
    }
    sum = warp_sum(sum);
    if (threadIdx.x % WARP == 0) {
        part[threadIdx.x / WARP] = sum;
    }
    __syncthreads();
    if (threadIdx.x < WARP) {
        float v = threadIdx.x < blockDim.x / WARP ? part[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) {
            part[0] = v;
        }
    }
    __syncthreads();
    const float scale = rsqrtf(part[0] / float(width) + eps);
    for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
        o[i] = in[i] * scale * gamma[i];
    }
}

// NeoX RoPE over full 128-wide heads: grid (rows, heads), 64 threads.
__global__ void df_rope(float* x, std::size_t heads, std::size_t pos0, float theta) {
    float* h = x + (std::size_t(blockIdx.x) * heads + blockIdx.y) * DF_HEAD;
    const unsigned i = threadIdx.x;
    const double freq = pow(double(theta), -2.0 * double(i) / double(DF_HEAD));
    const double angle = double(pos0 + blockIdx.x) * freq;
    const float c = float(cos(angle));
    const float s = float(sin(angle));
    const float a = h[i];
    const float b = h[i + DF_HEAD / 2];
    h[i] = a * c - b * s;
    h[i + DF_HEAD / 2] = b * c + a * s;
}

// out[t][c] (+)= sum_o (base[o][c] + dyn[t][at + o * GROUPS + c / GROUP]) * x[t - o][c],
// with x[-1] = 0. grid (WIDTH / 256, rows).
__global__ void df_dyn_conv(const float* x, const float* dyn, std::size_t at, const float* base,
                            float* out, int add) {
    const std::size_t c = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t t = blockIdx.y;
    if (c >= DF_WIDTH) {
        return;
    }
    const float* d = dyn + t * DF_DYN + at;
    float v = (base[c] + d[c / DF_GROUP]) * x[t * DF_WIDTH + c];
    if (t > 0) {
        v += (base[DF_WIDTH + c] + d[DF_GROUPS + c / DF_GROUP]) * x[(t - 1) * DF_WIDTH + c];
    }
    out[t * DF_WIDTH + c] = add ? out[t * DF_WIDTH + c] + v : v;
}

// K/V rows into the ring at (pos0 + t) % cap. grid rows, 256 threads.
__global__ void df_ring_write(const float* k, const float* v, float* ring_k, float* ring_v,
                              std::size_t pos0, std::size_t cap) {
    const std::size_t t = blockIdx.x;
    const std::size_t slot = (pos0 + t) % cap;
    ring_k[slot * DF_KV + threadIdx.x] = k[t * DF_KV + threadIdx.x];
    ring_v[slot * DF_KV + threadIdx.x] = v[t * DF_KV + threadIdx.x];
}

// Causal sliding-window GQA attention of block row t (position pos0 + t)
// over ring cells [max(lo_min, pos - window + 1), pos]. grid (rows, heads),
// 128 threads; `scores` holds cap floats per (row, head).
__global__ void df_attention(const float* q, const float* ring_k, const float* ring_v,
                             std::size_t cap, std::size_t pos0, std::size_t lo_min,
                             std::size_t window, float* scores, float* out) {
    const std::size_t t = blockIdx.x;
    const std::size_t h = blockIdx.y;
    const std::size_t kv = h / (DF_HEADS / DF_KV_HEADS);
    const std::size_t pos = pos0 + t;
    std::size_t lo = pos + 1 >= window ? pos + 1 - window : 0;
    lo = lo < lo_min ? lo_min : lo;
    const std::size_t n = pos >= lo ? pos - lo + 1 : 0;
    const float* qh = q + t * DF_WIDTH + h * DF_HEAD;
    float* sc = scores + (t * DF_HEADS + h) * cap;
    const unsigned lane = threadIdx.x % WARP;
    const unsigned warp = threadIdx.x / WARP;
    constexpr unsigned WARPS = DF_HEAD / WARP;
    const float scale = rsqrtf(float(DF_HEAD));
    for (std::size_t j = warp; j < n; j += WARPS) {
        const float* key = ring_k + ((lo + j) % cap) * DF_KV + kv * DF_HEAD;
        float dot = 0.0f;
        for (std::size_t d = lane; d < DF_HEAD; d += WARP) {
            dot += qh[d] * key[d];
        }
        dot = warp_sum(dot);
        if (lane == 0) {
            sc[j] = dot * scale;
        }
    }
    __syncthreads();
    __shared__ float red[WARPS];
    float m = -INFINITY;
    for (std::size_t j = threadIdx.x; j < n; j += blockDim.x) {
        m = fmaxf(m, sc[j]);
    }
    for (unsigned d = WARP / 2; d > 0; d >>= 1) {
        m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, d));
    }
    if (lane == 0) {
        red[warp] = m;
    }
    __syncthreads();
    m = red[0];
    for (unsigned w = 1; w < WARPS; ++w) {
        m = fmaxf(m, red[w]);
    }
    __syncthreads();
    float total = 0.0f;
    for (std::size_t j = threadIdx.x; j < n; j += blockDim.x) {
        const float e = expf(sc[j] - m);
        sc[j] = e;
        total += e;
    }
    total = warp_sum(total);
    if (lane == 0) {
        red[warp] = total;
    }
    __syncthreads();
    total = 0.0f;
    for (unsigned w = 0; w < WARPS; ++w) {
        total += red[w];
    }
    const std::size_t d = threadIdx.x;
    float acc = 0.0f;
    for (std::size_t j = 0; j < n; ++j) {
        acc += sc[j] * ring_v[((lo + j) % cap) * DF_KV + kv * DF_HEAD + d];
    }
    out[t * DF_WIDTH + h * DF_HEAD + d] = n > 0 ? acc / total : 0.0f;
}

__global__ void df_swiglu(float* gate, const float* up, std::size_t count) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const float g = gate[i];
        gate[i] = g / (1.0f + expf(-g)) * up[i];
    }
}

cudaError_t ensure_dflash(Workspace* work, std::size_t floats) {
    if (floats <= work->dflash_floats) {
        return cudaSuccess;
    }
    cudaStreamSynchronize(work->stream);
    if (work->dflash != nullptr) {
        cudaFree(work->dflash);
        work->dflash = nullptr;
    }
    work->dflash_floats = 0;
    const auto status = cudaMalloc(reinterpret_cast<void**>(&work->dflash), floats * sizeof(float));
    if (status == cudaSuccess) {
        work->dflash_floats = floats;
    }
    return status;
}

bool valid_dflash(const DFlashModel* m) {
    return m != nullptr && (m->kind == Q8_0 || m->kind == BF16 || m->kind == F32) &&
           m->layers >= 1 && m->layers <= DF_MAX_LAYERS && m->cap >= m->window + DF_ROWS &&
           m->window > 0 && m->fc != nullptr && m->hidden_norm != nullptr && m->norm != nullptr &&
           m->sel_h != nullptr;
}

cudaError_t df_gemm(Workspace* work, const DFlashModel* m, const void* weights,
                    std::size_t columns, std::size_t rows, const float* input, std::size_t tokens,
                    float* output) {
    return static_cast<cudaError_t>(launch_gemm(work->stream, weights, m->kind, columns, rows,
                                                input, columns, tokens, output, rows));
}
}  // namespace

extern "C" std::size_t nova_cuda_dflash_model_bytes() {
    return sizeof(DFlashModel);
}

// Commit `count` tokens at cache positions pos0.. : `taps` is count x
// (5 x 2048) host floats, tap-major per token.
extern "C" int nova_cuda_dflash_commit(void* handle, const DFlashModel* model, const float* taps,
                                       std::size_t count, std::size_t pos0) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || !valid_dflash(model) || taps == nullptr || count == 0) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    const std::size_t in = DF_COMMIT * DF_TAPS * DF_WIDTH;
    if (status == cudaSuccess) {
        status = ensure_dflash(work, in + 2 * DF_COMMIT * DF_WIDTH + 2 * DF_COMMIT * DF_KV +
                                         DF_ROWS * 0);
    }
    if (status != cudaSuccess) {
        return allocation_result(status);
    }
    float* d_taps = work->dflash;
    float* ctx = d_taps + in;
    float* ctxn = ctx + DF_COMMIT * DF_WIDTH;
    float* k = ctxn + DF_COMMIT * DF_WIDTH;
    float* v = k + DF_COMMIT * DF_KV;
    for (std::size_t first = 0; first < count && status == cudaSuccess; first += DF_COMMIT) {
        const std::size_t n = count - first < DF_COMMIT ? count - first : DF_COMMIT;
        const auto rows = static_cast<unsigned>(n);
        status = cudaMemcpyAsync(d_taps, taps + first * DF_TAPS * DF_WIDTH,
                                 n * DF_TAPS * DF_WIDTH * sizeof(float), cudaMemcpyHostToDevice,
                                 work->stream);
        if (status == cudaSuccess) {
            status = df_gemm(work, model, model->fc, DF_TAPS * DF_WIDTH, DF_WIDTH, d_taps, n, ctx);
        }
        if (status == cudaSuccess) {
            df_rmsnorm<<<rows, 256, 0, work->stream>>>(ctx, DF_WIDTH, model->hidden_norm,
                                                       model->eps, ctxn);
            status = cudaGetLastError();
        }
        for (unsigned l = 0; l < model->layers && status == cudaSuccess; ++l) {
            const DFlashLayer& layer = model->layer[l];
            status = df_gemm(work, model, layer.k, DF_WIDTH, DF_KV, ctxn, n, k);
            if (status == cudaSuccess) {
                status = df_gemm(work, model, layer.v, DF_WIDTH, DF_KV, ctxn, n, v);
            }
            if (status == cudaSuccess) {
                df_rmsnorm<<<rows * DF_KV_HEADS, DF_HEAD, 0, work->stream>>>(
                    k, DF_HEAD, layer.k_norm, model->eps, k);
                df_rope<<<dim3(rows, DF_KV_HEADS), DF_HEAD / 2, 0, work->stream>>>(
                    k, DF_KV_HEADS, pos0 + first, model->theta);
                df_ring_write<<<rows, DF_KV, 0, work->stream>>>(k, v, layer.ring_k, layer.ring_v,
                                                               pos0 + first, model->cap);
                status = cudaGetLastError();
            }
        }
    }
    return finish(work->stream, status);
}

// Draft a block of `rows` (2..8) tokens at positions pos0.. from their
// embeddings (`embeds`, rows x 2048 host floats). Ring cells below `lo_min`
// are never read. Writes rows-1 normalized rows (`normed`, for the target
// head) and their selector projections (`selector`, rows-1 x 256).
extern "C" int nova_cuda_dflash_draft(void* handle, const DFlashModel* model, const float* embeds,
                                      std::size_t rows, std::size_t pos0, std::size_t lo_min,
                                      float* normed, float* selector) {
    auto* work = static_cast<Workspace*>(handle);
    if (work == nullptr || !valid_dflash(model) || embeds == nullptr || normed == nullptr ||
        selector == nullptr || rows < 2 || rows > DF_ROWS) {
        return cudaErrorInvalidValue;
    }
    auto status = cudaSetDevice(work->device);
    const std::size_t R = DF_ROWS;
    const std::size_t need = 6 * R * DF_WIDTH + R * DF_DYN + 2 * R * DF_KV + 2 * R * DF_FF +
                             R * DF_HEADS * model->cap + R * DF_SEL;
    const std::size_t commit = DF_COMMIT * DF_TAPS * DF_WIDTH + 2 * DF_COMMIT * DF_WIDTH +
                               2 * DF_COMMIT * DF_KV;
    if (status == cudaSuccess) {
        status = ensure_dflash(work, need > commit ? need : commit);
    }
    if (status != cudaSuccess) {
        return allocation_result(status);
    }
    float* x = work->dflash;
    float* xn = x + R * DF_WIDTH;
    float* a = xn + R * DF_WIDTH;
    float* q = a + R * DF_WIDTH;
    float* att = q + R * DF_WIDTH;
    float* o = att + R * DF_WIDTH;
    float* dyn = o + R * DF_WIDTH;
    float* k = dyn + R * DF_DYN;
    float* v = k + R * DF_KV;
    float* g = v + R * DF_KV;
    float* u = g + R * DF_FF;
    float* scores = u + R * DF_FF;
    float* h = scores + R * DF_HEADS * model->cap;
    const auto n = static_cast<unsigned>(rows);
    const dim3 conv_grid(DF_WIDTH / 256, n);
    status = cudaMemcpyAsync(x, embeds, rows * DF_WIDTH * sizeof(float), cudaMemcpyHostToDevice,
                             work->stream);
    for (unsigned l = 0; l < model->layers && status == cudaSuccess; ++l) {
        const DFlashLayer& layer = model->layer[l];
        df_rmsnorm<<<n, 256, 0, work->stream>>>(x, DF_WIDTH, layer.in_norm, model->eps, xn);
        status = df_gemm(work, model, layer.attn_kproj, DF_WIDTH, DF_DYN, xn, rows, dyn);
        if (status == cudaSuccess) {
            df_dyn_conv<<<conv_grid, 256, 0, work->stream>>>(xn, dyn, 0, layer.attn_base, a, 0);
            status = df_gemm(work, model, layer.q, DF_WIDTH, DF_WIDTH, a, rows, q);
        }
        if (status == cudaSuccess) {
            status = df_gemm(work, model, layer.k, DF_WIDTH, DF_KV, a, rows, k);
        }
        if (status == cudaSuccess) {
            status = df_gemm(work, model, layer.v, DF_WIDTH, DF_KV, a, rows, v);
        }
        if (status == cudaSuccess) {
            df_rmsnorm<<<n * DF_HEADS, DF_HEAD, 0, work->stream>>>(q, DF_HEAD, layer.q_norm,
                                                                  model->eps, q);
            df_rmsnorm<<<n * DF_KV_HEADS, DF_HEAD, 0, work->stream>>>(k, DF_HEAD, layer.k_norm,
                                                                     model->eps, k);
            df_rope<<<dim3(n, DF_HEADS), DF_HEAD / 2, 0, work->stream>>>(q, DF_HEADS, pos0,
                                                                        model->theta);
            df_rope<<<dim3(n, DF_KV_HEADS), DF_HEAD / 2, 0, work->stream>>>(k, DF_KV_HEADS, pos0,
                                                                           model->theta);
            df_ring_write<<<n, DF_KV, 0, work->stream>>>(k, v, layer.ring_k, layer.ring_v, pos0,
                                                        model->cap);
            df_attention<<<dim3(n, DF_HEADS), DF_HEAD, 0, work->stream>>>(
                q, layer.ring_k, layer.ring_v, model->cap, pos0, lo_min, model->window, scores,
                att);
            status = cudaGetLastError();
        }
        if (status == cudaSuccess) {
            status = df_gemm(work, model, layer.o, DF_WIDTH, DF_WIDTH, att, rows, o);
        }
        if (status == cudaSuccess) {
            df_dyn_conv<<<conv_grid, 256, 0, work->stream>>>(o, dyn, DF_DYN / 2,
                                                             layer.attn_base + 2 * DF_WIDTH, x, 1);
            df_rmsnorm<<<n, 256, 0, work->stream>>>(x, DF_WIDTH, layer.post_norm, model->eps, xn);
            status = df_gemm(work, model, layer.mlp_kproj, DF_WIDTH, DF_DYN, xn, rows, dyn);
        }
        if (status == cudaSuccess) {
            df_dyn_conv<<<conv_grid, 256, 0, work->stream>>>(xn, dyn, 0, layer.mlp_base, a, 0);
            status = df_gemm(work, model, layer.gate, DF_WIDTH, DF_FF, a, rows, g);
        }
        if (status == cudaSuccess) {
            status = df_gemm(work, model, layer.up, DF_WIDTH, DF_FF, a, rows, u);
        }
        if (status == cudaSuccess) {
            df_swiglu<<<static_cast<unsigned>((rows * DF_FF + 255) / 256), 256, 0, work->stream>>>(
                g, u, rows * DF_FF);
            status = df_gemm(work, model, layer.down, DF_FF, DF_WIDTH, g, rows, o);
        }
        if (status == cudaSuccess) {
            df_dyn_conv<<<conv_grid, 256, 0, work->stream>>>(o, dyn, DF_DYN / 2,
                                                             layer.mlp_base + 2 * DF_WIDTH, x, 1);
            status = cudaGetLastError();
        }
    }
    if (status == cudaSuccess) {
        df_rmsnorm<<<n - 1, 256, 0, work->stream>>>(x + DF_WIDTH, DF_WIDTH, model->norm,
                                                    model->eps, xn);
        status = df_gemm(work, model, model->sel_h, DF_WIDTH, DF_SEL, xn, rows - 1, h);
    }
    if (status == cudaSuccess) {
        status = cudaMemcpyAsync(normed, xn, (rows - 1) * DF_WIDTH * sizeof(float),
                                 cudaMemcpyDeviceToHost, work->stream);
    }
    if (status == cudaSuccess) {
        status = cudaMemcpyAsync(selector, h, (rows - 1) * DF_SEL * sizeof(float),
                                 cudaMemcpyDeviceToHost, work->stream);
    }
    return finish(work->stream, status);
}
