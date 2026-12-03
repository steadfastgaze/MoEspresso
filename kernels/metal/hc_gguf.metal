// Qwen HC normalization and raw F16 up/mix with original GGUF parameters.
// BF16 residual and output boundaries match the containing native operators.
// Copyright (c) 2026 The MoEspresso authors. See LICENSE-MIT and THIRD-PARTY-NOTICES.
#include <metal_stdlib>
using namespace metal;

inline float hc_gamma_float(ushort bits) { return as_type<float>(uint(bits) << 16u); }
inline ushort hc_gamma_bf16(float value) {
    uint bits = as_type<uint>(value);
    return ushort((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

// Each SIMD group keeps the scalar F16 matvec fold for four branch rows, with
// BF16 projection and mix boundaries that match hc_batch_mix.
kernel void hc_f16_up_mix(
    device const ushort* lowrank [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device const ushort* normalized [[buffer(2)]],
    device ushort* mixed [[buffer(3)]],
    device ushort* projected_up [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint channel = group * 2 + sg;
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = lane; k < 320; k += 32) {
        const float value = hcb_float(lowrank[k]);
        for (uint branch = 0; branch < 4; ++branch) {
            const uint row = branch * 2560 + channel;
            sums[branch] += value * float(weight[row * 320 + k]);
        }
    }
    float reduced[4];
    for (uint branch = 0; branch < 4; ++branch) reduced[branch] = simd_sum(sums[branch]);
    uint product = 0u;
    if (lane < 4) {
        const uint index = lane * 2560 + channel;
        const ushort projected = hcb_word(reduced[lane]);
        projected_up[index] = projected;
        product = uint(hcb_word(hcb_float(hcb_sigmoid(projected)) * hcb_float(normalized[index])));
    }
    // All lanes participate in each shuffle, and the four product words then
    // follow the original sequential BF16 addition and final scaling.
    ushort total = 0u;
    for (uint branch = 0; branch < 4; ++branch) {
        const ushort term = ushort(simd_shuffle(product, branch));
        total = hcb_word(hcb_float(total) + hcb_float(term));
    }
    if (lane == 0) mixed[channel] = hcb_word(hcb_float(total) * 0.25f);
}

// Verifier rows share each weight load, while each row keeps the F16 fold and
// the BF16 mix boundaries of hc_f16_up_mix.
template<uint M>
inline void hc_verify_rows(
    device const ushort* lowrank, device const half* weight,
    device const ushort* normalized, device ushort* mixed,
    uint group, uint sg, uint lane) {
    const uint channel = group * 2 + sg;
    float sums[M][4];
    #pragma clang loop unroll(full)
    for (uint row = 0; row < M; ++row)
        #pragma clang loop unroll(full)
        for (uint branch = 0; branch < 4; ++branch) sums[row][branch] = 0.0f;
    for (uint k = lane; k < 320; k += 32) {
        #pragma clang loop unroll(full)
        for (uint branch = 0; branch < 4; ++branch) {
            const float w = float(weight[(branch * 2560 + channel) * 320 + k]);
            #pragma clang loop unroll(full)
            for (uint row = 0; row < M; ++row) {
                sums[row][branch] += hcb_float(lowrank[row * 320 + k]) * w;
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint row = 0; row < M; ++row) {
        float reduced[4];
        #pragma clang loop unroll(full)
        for (uint branch = 0; branch < 4; ++branch) reduced[branch] = simd_sum(sums[row][branch]);
        uint product = 0u;
        if (lane < 4) {
            const ushort value = normalized[row * 10240 + lane * 2560 + channel];
            product = uint(hcb_word(hcb_float(hcb_sigmoid(hcb_word(reduced[lane]))) * hcb_float(value)));
        }
        ushort total = 0u;
        for (uint branch = 0; branch < 4; ++branch) {
            const ushort term = ushort(simd_shuffle(product, branch));
            total = hcb_word(hcb_float(total) + hcb_float(term));
        }
        if (lane == 0) mixed[row * 2560 + channel] = hcb_word(hcb_float(total) * 0.25f);
    }
}

// Verifier down rows fold the low-rank activation of hc_batch_front into the
// projection pass, keeping its BF16 boundaries.
template<uint M>
inline void hc_verify_down_rows(
    device const half4* w, device const ushort4* x, device ushort* lowrank,
    uint group, uint simd, uint lane) {
    const uint tx = lane % 16, row = (group * 2 + simd) * 2 + lane / 16;
    device const half4* weights = w + ulong(row) * 2560;
    float sums[M];
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) sums[m] = 0.0f;
    for (uint vector = tx; vector < 2560; vector += 64) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            const uint at = vector + i * 16;
            const float4 weight = float4(weights[at]);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                sums[m] += dot(weight, as_type<float4>(uint4(x[m * 2560 + at]) << 16));
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        #pragma clang loop unroll(full)
        for (uint shift = 8; shift > 0; shift /= 2) sums[m] += simd_shuffle_down(sums[m], shift);
        if (tx == 0) {
            const ushort scaled = hcb_word(hcb_float(hcb_word(sums[m])) * 0.25f);
            lowrank[m * 320 + row] = hcb_word(hcb_float(scaled) * hcb_float(hcb_sigmoid(scaled)));
        }
    }
}

#define HC_VERIFY_DOWN(NAME, M) \
kernel void NAME(device const half4* w [[buffer(0)]], device const ushort4* x [[buffer(1)]], \
    device ushort* lowrank [[buffer(2)]], uint group [[threadgroup_position_in_grid]], \
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    hc_verify_down_rows<M>(w, x, lowrank, group, simd, lane); \
}
HC_VERIFY_DOWN(hc_verify_down, 2)
HC_VERIFY_DOWN(hc_verify_down3, 3)

#define HC_VERIFY_ROWS(NAME, M) \
kernel void NAME(device const ushort* lowrank [[buffer(0)]], \
    device const half* weight [[buffer(1)]], device const ushort* normalized [[buffer(2)]], \
    device ushort* mixed [[buffer(3)]], uint group [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    hc_verify_rows<M>(lowrank, weight, normalized, mixed, group, sg, lane); \
}
HC_VERIFY_ROWS(hc_verify_up_mix, 2)
HC_VERIFY_ROWS(hc_verify_up_mix3, 3)

// Verification folds the four F16 injection rows and their activation into
// normalization, so they share its threadgroup per row. Sums stay in FP32 until
// the same BF16 outputs as hc_batch_norm_gamma and hc_batch_front.
kernel void hc_verify_norm_inject(
    const device ushort* residual [[buffer(0)]],
    const device float* weight [[buffer(1)]],
    const device ushort* pending [[buffer(2)]],
    const device ushort* injection [[buffer(3)]],
    device ushort* normalized [[buffer(4)]],
    device ushort* updated [[buffer(5)]],
    const constant float* eps [[buffer(6)]],
    const device half* inject_weight [[buffer(7)]],
    device ushort* next_injection [[buffer(8)]],
    const constant uint* flags [[buffer(9)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partials[80];
    threadgroup float inverse[4];
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint branch = 0; branch < 4; ++branch) {
        const float scale = flags[0] ? hc_gamma_float(injection[row * 4 + branch]) : 0.0f;
        for (uint j = 0; j < 4; ++j) {
            uint d = tid * 4 + j;
            uint index = row * 10240 + branch * 2560 + d;
            float x = hc_gamma_float(residual[index]);
            if (flags[0]) {
                x += hc_gamma_float(hc_gamma_bf16(hc_gamma_float(pending[row * 2560 + d]) * scale));
            }
            const ushort value = hc_gamma_bf16(x);
            updated[index] = value;
            x = hc_gamma_float(value);
            sums[branch] += x * x;
        }
        sums[branch] = simd_sum(sums[branch]);
        if (lane == 0) partials[sg * 4 + branch] = sums[branch];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (uint branch = 0; branch < 4; ++branch) {
            float sum = simd_sum(lane < 20 ? partials[lane * 4 + branch] : 0.0f);
            if (lane == 0) inverse[branch] = rsqrt(sum * (1.0f / 2560.0f) + eps[0]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    float injected[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint branch = 0; branch < 4; ++branch) {
        for (uint d = tid; d < 2560; d += 640) {
            uint local = branch * 2560 + d;
            uint index = row * 10240 + local;
            float unit = hc_gamma_float(updated[index]) * inverse[branch];
            ushort word = hc_gamma_bf16(unit * weight[local]);
            normalized[index] = word;
            float value = hc_gamma_float(word);
            for (uint output = 0; output < 4; ++output)
                injected[output] += value * float(inject_weight[output * 10240 + local]);
        }
    }
    for (uint output = 0; output < 4; ++output) {
        float total = simd_sum(injected[output]);
        if (lane == 0) partials[sg * 4 + output] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (uint output = 0; output < 4; ++output) {
            float total = simd_sum(lane < 20 ? partials[lane * 4 + output] : 0.0f);
            if (lane == 0) {
                const ushort scaled = hcb_word(hcb_float(hcb_word(total)) * 0.25f);
                next_injection[row * 4 + output] = hcb_word(2.0f * hcb_float(hcb_sigmoid(scaled)));
            }
        }
    }
}
