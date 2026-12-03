// Packed projection folds are shared with ggml_projection.metal (MIT), and pair
// indices retain the router's top-k order independently of physical loads.

// A layer stores either IQ2_XXS gate/up with Q2_K down padded to 768 inputs or
// Q4_K gate/up with unpadded MXFP4 down, and the host compiles one variant per
// layer.
#ifndef GGUF_EXPERT_Q4
#define GGUF_EXPERT_Q4 0
#endif
#if GGUF_EXPERT_Q4
#define GGUF_GATE_CODEC GGML_Q4_K
#define GGUF_DOWN_CODEC GGML_MXFP4
#else
#define GGUF_GATE_CODEC GGML_IQ2_XXS
#define GGUF_DOWN_CODEC GGML_Q2_K
#endif

// Bytes of one stored projection row: 2560 gate/up or 640 down inputs.
inline ulong gguf_row_bytes(uint codec) {
    switch (codec) {
        case GGML_IQ2_XXS: return 660ul;
        case GGML_Q4_K: return 1440ul;
        case GGML_Q2_K: return 252ul;
        default: return 340ul;
    }
}

template<uint CODEC, uint KIND>
inline void mlp_gguf_projection(
    device const uchar* input, device const ulong* addresses,
    device const uint* ids, device const uint* order, device const uint* slots,
    device float* output, device const uchar* tables,
    device const uint* publication, device atomic_uint* status,
    uint capacity, uint pair_count, uint group, uint sg, uint lane) {
    const bool gate_up = KIND < 2;
    const uint width = gate_up ? 640u : 2560u;
    const uint ordered = group / (width / 8);
    const uint pair = order[ordered];
    const uint row0 = (group % (width / 8)) * 8 + sg * 4;
    if (pair >= pair_count) {
        if (lane == 0) atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return;
    }
    const uint source = ids[pair];
    const uint slot = source < 512u ? slots[source] : capacity;
    if (slot >= capacity || publication[0] != 1u || addresses[slot * 3 + KIND] == 0ul) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
            for (uint r = 0; r < 4; ++r) output[pair * width + row0 + r] = 0.0f;
        }
        return;
    }
    ggml_projection_dims d;
    d.input = gate_up ? 2560u : 640u;
    d.output = width;
    d.slots = 512u;
    d.groups_per_route = width / 8;
    d.row_bytes = gguf_row_bytes(CODEC);
    d.slot_stride = 0ul;
    d.input_stride = 0ul;
    d.output_stride = 0ul;
    device const uchar* x = input + (gate_up ? ulong(pair / 10) * 5120ul : ulong(pair) * 2560ul);
    device const uchar* weights = reinterpret_cast<device const uchar*>(addresses[slot * 3 + KIND]);
    ggml_project<CODEC>(weights, ids + pair, x,
        reinterpret_cast<device uchar*>(output + pair * width), status, tables, d,
        group % (width / 8), sg, lane);
}

#define MLP_GGUF_PROJECT(NAME, CODEC, KIND) \
kernel void NAME(device const uchar* input [[buffer(0)]], device const ulong* addresses [[buffer(1)]], \
    device const uint* ids [[buffer(2)]], device const uint* order [[buffer(3)]], \
    device const uint* slots [[buffer(4)]], device float* output [[buffer(5)]], \
    device const uchar* tables [[buffer(6)]], device const uint* publication [[buffer(7)]], \
    device atomic_uint* status [[buffer(8)]], constant uint2& dims [[buffer(9)]], \
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    mlp_gguf_projection<CODEC, KIND>(input, addresses, ids, order, slots, output, tables, \
        publication, status, dims.x, dims.y, group, sg, lane); \
}
MLP_GGUF_PROJECT(mlp_gguf_gate, GGUF_GATE_CODEC, 0u)
MLP_GGUF_PROJECT(mlp_gguf_up, GGUF_GATE_CODEC, 1u)
MLP_GGUF_PROJECT(mlp_gguf_down, GGUF_DOWN_CODEC, 2u)

// Verification folds gate, up and activation into one pass over each route.
// Each projection keeps the packed fold of mlp_gguf_gate and mlp_gguf_up, and
// the Q4_K fold matches gguf_expert_gate_up_silu_q4k of one-token decode.
kernel void mlp_gguf_gate_up_silu(
    device const uchar* input [[buffer(0)]], device const ulong* addresses [[buffer(1)]],
    device const uint* ids [[buffer(2)]], device const uint* order [[buffer(3)]],
    device const uint* slots [[buffer(4)]], device float* output [[buffer(5)]],
    device const uchar* tables [[buffer(6)]], device const uint* publication [[buffer(7)]],
    device atomic_uint* status [[buffer(8)]], constant uint2& dims [[buffer(9)]],
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint pair = order[group / 80];
    const uint row0 = (group % 80) * 8 + sg * 4;
    if (pair >= dims.y) {
        if (lane == 0) atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return;
    }
    const uint source = ids[pair];
    const uint slot = source < 512u ? slots[source] : dims.x;
    if (slot >= dims.x || publication[0] != 1u || addresses[slot * 3] == 0ul
        || addresses[slot * 3 + 1] == 0ul) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
            for (uint r = 0; r < 4; ++r) output[pair * 640 + row0 + r] = 0.0f;
        }
        return;
    }
    device const ushort* x = reinterpret_cast<device const ushort*>(input + ulong(pair / 10) * 5120ul);
    device const uchar* wg = reinterpret_cast<device const uchar*>(addresses[slot * 3]);
    device const uchar* wu = reinterpret_cast<device const uchar*>(addresses[slot * 3 + 1]);
    float sums_gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sums_up[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if GGUF_EXPERT_Q4
    gguf_gate_up_q4k_fold(x, wg, wu, row0, lane, sums_gate, sums_up);
#else
    gguf_gate_up_iq2_fold(x, wg, wu, tables, row0, lane, sums_gate, sums_up);
#endif
    for (uint r = 0; r < 4; ++r) {
        const float g = simd_sum(sums_gate[r]);
        const float u = simd_sum(sums_up[r]);
        if (lane == 0) {
            const float value = (g / (1.0f + exp(-g))) * u;
            if ((as_type<uint>(value) & 0x7f800000u) == 0x7f800000u)
                atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            output[pair * 640 + row0 + r] = value;
        }
    }
}

kernel void mlp_gguf_silu(device float* gate [[buffer(0)]], device const float* up [[buffer(1)]],
    device const uint* order [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
    constant uint& pair_count [[buffer(4)]],
    uint index [[thread_position_in_grid]]) {
    const uint pair = order[index / 640];
    if (pair >= pair_count) {
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return;
    }
    const uint i = pair * 640 + index % 640;
    const float g = gate[i];
    const float value = (g / (1.0f + exp(-g))) * up[i];
    if ((as_type<uint>(value) & 0x7f800000u) == 0x7f800000u)
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    gate[i] = value;
}

kernel void mlp_gguf_reduce(device const float* down [[buffer(0)]], device const ushort* scores [[buffer(1)]],
    device ushort* output [[buffer(2)]], device atomic_uint* status [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
    const uint row = index / 2560, col = index % 2560;
    float sum = 0.0f;
    // One FP32 FMA per original route precedes the single BF16 output round.
    for (uint route = 0; route < 10; ++route) {
        const uint pair = row * 10 + route;
        sum = fma(as_type<float>(uint(scores[pair]) << 16), down[pair * 2560 + col], sum);
    }
    if ((as_type<uint>(sum) & 0x7f800000u) == 0x7f800000u)
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    if (atomic_load_explicit(status, memory_order_relaxed) != 0u) sum = as_type<float>(0x7fc00000u);
    const uint bits = as_type<uint>(sum);
    output[index] = ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

// Verification folds route reduction and the shared expert into one output,
// with BF16 boundaries that match mlp_gguf_reduce followed by mlp_batch_finish.
inline float mlp_verify_float(ushort bits) { return as_type<float>(uint(bits) << 16); }
inline ushort mlp_verify_word(float value) {
    const uint bits = as_type<uint>(value);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

kernel void mlp_gguf_verify_finish(device const float* down [[buffer(0)]],
    device const ushort* scores [[buffer(1)]], device const ushort* shared_down [[buffer(2)]],
    device const ushort* logit [[buffer(3)]], device ushort* output [[buffer(4)]],
    uint index [[thread_position_in_grid]]) {
    const uint row = index / 2560, col = index % 2560;
    float sum = 0.0f;
    for (uint route = 0; route < 10; ++route) {
        const uint pair = row * 10 + route;
        sum = fma(mlp_verify_float(scores[pair]), down[pair * 2560 + col], sum);
    }
    const float x = mlp_verify_float(logit[row]);
    const float e = exp(-abs(x));
    const float scalar = x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
    const ushort product = mlp_verify_word(scalar * mlp_verify_float(shared_down[index]));
    output[index] = mlp_verify_word(mlp_verify_float(mlp_verify_word(sum))
        + mlp_verify_float(product));
}
