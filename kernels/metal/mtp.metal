// Qwen multi-token prediction input stages adapt ds4.c metal/qwen4.metal (MIT).
// See THIRD-PARTY-NOTICES.
#include <metal_stdlib>
using namespace metal;

inline float mtp_float(ushort bits) { return as_type<float>(uint(bits) << 16u); }
inline ushort mtp_word(float value) {
    uint bits = as_type<uint>(value);
    return ushort((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

// Row 0 of the fused projection input is [normalized embedding | 0] and row
// 1 + s is [0 | stream s], with one RMS over all four streams.
kernel void mtp_stage(
    device const ushort* embedding [[buffer(0)]],
    device const ushort* streams [[buffer(1)]],
    device const float* embedding_norm [[buffer(2)]],
    device const float* stream_norm [[buffer(3)]],
    device ushort* fused [[buffer(4)]],
    const constant float* eps [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partials[8];
    const bool first = row == 0u;
    device const ushort* values = first ? embedding : streams;
    device const ushort* source = first ? embedding : streams + (row - 1u) * 2560u;
    device const float* norm = first ? embedding_norm : stream_norm + (row - 1u) * 2560u;
    const uint count = first ? 2560u : 10240u;
    float sum = 0.0f;
    for (uint i = tid; i < count; i += 256u) {
        const float x = mtp_float(values[i]);
        sum += x * x;
    }
    sum = simd_sum(sum);
    if (lane == 0u) partials[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inverse = rsqrt(simd_sum(lane < 8u ? partials[lane] : 0.0f) / float(count) + eps[0]);
    device ushort* output = fused + row * 5120u;
    const uint kept = first ? 0u : 2560u, cleared = first ? 2560u : 0u;
    for (uint i = tid; i < 2560u; i += 256u) {
        output[kept + i] = mtp_word(mtp_float(source[i]) * inverse * norm[i]);
        output[cleared + i] = 0u;
    }
}

kernel void mtp_combine(
    device const ushort* projected [[buffer(0)]],
    device ushort* streams [[buffer(1)]],
    uint index [[thread_position_in_grid]]) {
    const uint stream = index / 2560u, channel = index % 2560u;
    streams[index] = mtp_word(mtp_float(projected[channel])
        + mtp_float(projected[(stream + 1u) * 2560u + channel]));
}

// Each SIMD group reduces one block of 4096 logits. Ties take the lowest ID.
kernel void mtp_argmax_blocks(
    device const ushort* logits [[buffer(0)]],
    device float2* best [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint block = group;
    const uint end = min(count, (block + 1u) * 4096u);
    float value = -INFINITY;
    uint id = 0xffffffffu;
    for (uint i = block * 4096u + lane; i < end; i += 32u) {
        const float candidate = mtp_float(logits[i]);
        if (candidate > value) {
            value = candidate;
            id = i;
        }
    }
    const float top = simd_max(value);
    const uint chosen = simd_min(value == top ? id : 0xffffffffu);
    if (lane == 0u) best[block] = float2(top, as_type<float>(chosen));
}
