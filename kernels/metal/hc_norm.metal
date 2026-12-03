// Qwen HC RMS norms for one row and for prefill batches, shared by HC and PLE.
// Native packages store BF16 deltas applied as 1 + delta; GGUF files store F32
// gammas. Both conventions keep the BF16 residual and output boundaries.
// Copyright (c) 2026 The MoEspresso authors. See LICENSE-MIT and THIRD-PARTY-NOTICES.
#include <metal_stdlib>
using namespace metal;

inline float hcn_float(ushort bits) { return as_type<float>(uint(bits) << 16u); }
inline ushort hcn_word(float value) {
    uint bits = as_type<uint>(value);
    return ushort((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}
inline float hcn_scale(ushort delta) { return 1.0f + hcn_float(delta); }
inline float hcn_scale(float gamma) { return gamma; }

template<typename Weight>
kernel void hc_norm_row(
    const device ushort* residual [[buffer(0)]],
    const device Weight* norm_weight [[buffer(1)]],
    const device ushort* pending_output [[buffer(2)]],
    const device ushort* pending_injection [[buffer(3)]],
    device ushort* normalized [[buffer(4)]],
    device ushort* updated_residual [[buffer(5)]],
    const constant float* eps [[buffer(6)]],
    const constant int* has_pending [[buffer(7)]],
    uint branch [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint width = 2560u;
    constexpr uint simdgroups = 20u;
    threadgroup float partials[simdgroups];
    threadgroup float inv_rms;
    float sum_squares = 0.0f;
    ushort kept[4];
    const uint base = branch * width;
    const uint first = tid * 4u;
#pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint d = first + i;
        ushort value = residual[base + d];
        if (*has_pending != 0) {
            const ushort update = hcn_word(
                hcn_float(pending_output[d]) * hcn_float(pending_injection[branch]));
            value = hcn_word(hcn_float(value) + hcn_float(update));
        }
        updated_residual[base + d] = value;
        kept[i] = value;
        const float source = hcn_float(value);
        volatile float square = source * source;
        sum_squares += square;
    }
    sum_squares = simd_sum(sum_squares);
    if (lane == 0u) partials[sg] = sum_squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float cross_simd = simd_sum(lane < simdgroups ? partials[lane] : 0.0f);
        if (lane == 0u) {
            volatile float mean_square = cross_simd * (1.0f / float(width));
            volatile float stabilized_mean = mean_square + *eps;
            inv_rms = metal::precise::rsqrt(stabilized_mean);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint index = base + first + i;
        const float unit = hcn_float(kept[i]) * inv_rms;
        const float scale = hcn_scale(norm_weight[index]);
        normalized[index] = hcn_word(unit * scale);
    }
}

template<typename Weight>
kernel void hc_norm_batch(
    const device ushort* residual [[buffer(0)]],
    const device Weight* weight [[buffer(1)]],
    const device ushort* pending [[buffer(2)]],
    const device ushort* injection [[buffer(3)]],
    device ushort* normalized [[buffer(4)]],
    device ushort* updated [[buffer(5)]],
    const constant float* eps [[buffer(6)]],
    const constant uint* flags [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partials[80];
    threadgroup float inverse[4];
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint branch = 0; branch < 4; ++branch) {
        for (uint j = 0; j < 4; ++j) {
            uint d = tid * 4 + j;
            uint index = row * 10240 + branch * 2560 + d;
            ushort value = residual[index];
            if (flags[0]) {
                ushort delta = hcn_word(hcn_float(pending[row * 2560 + d])
                    * hcn_float(injection[row * 4 + branch]));
                value = hcn_word(hcn_float(value) + hcn_float(delta));
            }
            updated[index] = value;
            float x = hcn_float(value);
            volatile float square = x * x;
            sums[branch] += square;
        }
        sums[branch] = simd_sum(sums[branch]);
        if (lane == 0) partials[sg * 4 + branch] = sums[branch];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (uint branch = 0; branch < 4; ++branch) {
            float sum = simd_sum(lane < 20 ? partials[lane * 4 + branch] : 0.0f);
            if (lane == 0) {
                volatile float mean = sum * (1.0f / 2560.0f);
                volatile float stabilized = mean + eps[0];
                inverse[branch] = metal::precise::rsqrt(stabilized);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint branch = 0; branch < 4; ++branch) {
        for (uint d = tid; d < 2560; d += 640) {
            uint local = branch * 2560 + d;
            uint index = row * 10240 + local;
            float unit = hcn_float(updated[index]) * inverse[branch];
            normalized[index] = hcn_word(unit * hcn_scale(weight[local]));
        }
    }
}

template [[host_name("hc_norm")]] [[kernel]] decltype(hc_norm_row<ushort>) hc_norm_row<ushort>;
template [[host_name("hc_norm_gamma")]] [[kernel]] decltype(hc_norm_row<float>) hc_norm_row<float>;
template [[host_name("hc_batch_norm")]] [[kernel]] decltype(hc_norm_batch<ushort>) hc_norm_batch<ushort>;
template [[host_name("hc_batch_norm_gamma")]] [[kernel]] decltype(hc_norm_batch<float>) hc_norm_batch<float>;
