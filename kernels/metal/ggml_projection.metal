// GGML IQ2_XXS, Q2_K, Q4_K and MXFP4 decoding and SIMD projection folds
// adapt ds4.c (MIT). See THIRD-PARTY-NOTICES.
#include <metal_stdlib>
using namespace metal;

struct ggml_projection_dims {
    uint input;
    uint output;
    uint slots;
    uint groups_per_route;
    ulong row_bytes;
    ulong slot_stride;
    ulong input_stride;
    ulong output_stride;
};

inline float ggml_half(device const uchar* b) {
    const ushort bits = ushort(b[0]) | (ushort(b[1]) << 8);
    return float(as_type<half>(bits));
}
inline uint ggml_u32(device const uchar* b) {
    return uint(b[0]) | (uint(b[1]) << 8) | (uint(b[2]) << 16) | (uint(b[3]) << 24);
}

// GGML type IDs of the packed expert encodings.
enum ggml_codec : uint { GGML_Q2_K = 10, GGML_Q4_K = 12, GGML_IQ2_XXS = 16, GGML_MXFP4 = 39 };

// Q4_K scales pack as in ggml's get_scale_min_k4.
inline uint2 gguf_q4k_scale_min(device const uchar* q, uint j) {
    if (j < 4) return uint2(q[j] & 63u, q[j + 4] & 63u);
    return uint2((q[j + 4] & 15u) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4));
}

// MXFP4 values, scaled per 32 by an E8M0 exponent.
constant float gguf_mxfp4_values[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};
inline float gguf_e8m0(uint exponent) {
    return as_type<float>(exponent == 0u ? 0x00400000u : exponent << 23);
}

// One lane's share of an MXFP4 block: eight lanes split its sixteen code
// bytes in pairs, as ds4.c kernel_qwen4_moe_down_mxfp4_pf does.
// Decode and batched rows share this fold, so they stay bit for bit equal.
inline float gguf_mxfp4_pair_dot(device const uchar* block, uint pair,
    float y0, float y1, float y16, float y17) {
    const uint low = block[1 + pair * 2], high = block[2 + pair * 2];
    const float sum = gguf_mxfp4_values[low & 15u] * y0
        + gguf_mxfp4_values[high & 15u] * y1
        + gguf_mxfp4_values[low >> 4] * y16
        + gguf_mxfp4_values[high >> 4] * y17;
    return gguf_e8m0(block[0]) * sum;
}

template<uint CODEC>
inline void ggml_project(
    device const uchar* weights, device const uint* ids,
    device const uchar* input, device uchar* output, device atomic_uint* status,
    device const uchar* tables, ggml_projection_dims d,
    uint group, uint sg, uint lane) {
    const uint route = group / d.groups_per_route;
    const uint row0 = (group % d.groups_per_route) * 8 + sg * 4;
    const uint slot = ids[route];
    device float* y = reinterpret_cast<device float*>(output + ulong(route) * d.output_stride);
    if (slot >= d.slots) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
            for (uint r = 0; r < 4 && row0 + r < d.output; ++r) y[row0 + r] = 0.0f;
        }
        return;
    }
    device const uchar* w = weights + ulong(slot) * d.slot_stride;
    device const uchar* x = input + ulong(route) * d.input_stride;
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (CODEC == GGML_IQ2_XXS) {
        device const ushort* xv = reinterpret_cast<device const ushort*>(x);
        device const ulong* grids = reinterpret_cast<device const ulong*>(tables);
        device const uchar* signs_table = tables + 256 * 8;
        for (uint g = lane; g < 1 + (d.input - 1) / 32; g += 32) {
            float values[32];
            for (uint i = 0; i < 32; ++i) {
                const uint col = g * 32 + i;
                values[i] = col < d.input ? as_type<float>(uint(xv[col]) << 16) : 0.0f;
            }
            for (uint r = 0; r < 4 && row0 + r < d.output; ++r) {
                device const uchar* b = w + ulong(row0 + r) * d.row_bytes + ulong(g / 8) * 66;
                device const uchar* q = b + 2 + (g % 8) * 8;
                const uint aux = ggml_u32(q + 4);
                float sum = 0.0f;
                for (uint l = 0; l < 4; ++l) {
                    const ulong grid = grids[q[l]];
                    const uint signs = signs_table[(aux >> (7 * l)) & 127];
                    for (uint i = 0; i < 8; ++i) {
                        const float value = float((grid >> (8 * i)) & 255);
                        sum += values[l * 8 + i] * value * ((signs & (1u << i)) ? -1.0f : 1.0f);
                    }
                }
                sums[r] += ((ggml_half(b) * (float(aux >> 28) + 0.5f)) * 0.25f) * sum;
            }
        }
    } else if (CODEC == GGML_Q4_K) {
        device const ushort* xv = reinterpret_cast<device const ushort*>(x);
        for (uint g = lane; g < d.input / 32; g += 32) {
            float values[32];
            float sumx = 0.0f;
            for (uint i = 0; i < 32; ++i) {
                values[i] = as_type<float>(uint(xv[g * 32 + i]) << 16);
                sumx += values[i];
            }
            const uint sub = g % 8, shift = (sub % 2) * 4;
            for (uint r = 0; r < 4 && row0 + r < d.output; ++r) {
                device const uchar* b = w + ulong(row0 + r) * d.row_bytes + ulong(g / 8) * 144;
                device const uchar* q = b + 16 + (sub / 2) * 32;
                float dot = 0.0f;
                for (uint i = 0; i < 32; ++i) dot += values[i] * float((q[i] >> shift) & 15);
                const uint2 scale = gguf_q4k_scale_min(b + 4, sub);
                sums[r] += ggml_half(b) * float(scale.x) * dot
                    - ggml_half(b + 2) * float(scale.y) * sumx;
            }
        }
    } else if (CODEC == GGML_MXFP4) {
        // Four blocks run side by side, eight lanes each.
        device const float* xv = reinterpret_cast<device const float*>(x);
        const uint stream = lane / 8, pair = lane % 8;
        for (uint g = stream; g < d.input / 32; g += 4) {
            device const float* y = xv + g * 32 + pair * 2;
            const float y0 = y[0], y1 = y[1], y16 = y[16], y17 = y[17];
            for (uint r = 0; r < 4 && row0 + r < d.output; ++r) {
                device const uchar* b = w + ulong(row0 + r) * d.row_bytes + ulong(g) * 17;
                sums[r] += gguf_mxfp4_pair_dot(b, pair, y0, y1, y16, y17);
            }
        }
    } else {
        device const float* xv = reinterpret_cast<device const float*>(x);
        for (uint g = lane; g < 1 + (d.input - 1) / 16; g += 32) {
            float values[16];
            float sumx = 0.0f;
            for (uint i = 0; i < 16; ++i) {
                const uint col = g * 16 + i;
                values[i] = col < d.input ? xv[col] : 0.0f;
                sumx += values[i];
            }
            const uint sub = g % 16;
            const uint qbase = 32 * (sub / 8) + 16 * (sub % 2);
            const uint shift = 2 * ((sub / 2) % 4);
            for (uint r = 0; r < 4 && row0 + r < d.output; ++r) {
                device const uchar* b = w + ulong(row0 + r) * d.row_bytes + ulong(g / 16) * 84;
                float sumq = 0.0f;
                for (uint i = 0; i < 16; ++i) sumq += values[i] * float((b[16 + qbase + i] >> shift) & 3);
                const uint scale = b[sub];
                sums[r] += (ggml_half(b + 80) * float(scale & 15)) * sumq
                    - (ggml_half(b + 82) * float(scale >> 4)) * sumx;
            }
        }
    }
    for (uint r = 0; r < 4; ++r) {
        const float total = simd_sum(sums[r]);
        if (lane == 0 && row0 + r < d.output) {
            if ((as_type<uint>(total) & 0x7f800000u) == 0x7f800000u)
                atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            y[row0 + r] = total;
        }
    }
}

// One lane's share of four gate and up rows over one 2560-wide BF16 input
// row. Decode and batched rows share these folds: each keeps the packed
// subgroup walk, scale placement and accumulation order of both projections,
// so both paths stay bit for bit equal.
inline void gguf_gate_up_iq2_fold(device const ushort* x, device const uchar* wg,
    device const uchar* wu, device const uchar* tables, uint row0, uint lane,
    thread float* sums_gate, thread float* sums_up) {
    device const ulong* grids = reinterpret_cast<device const ulong*>(tables);
    device const uchar* signs_table = tables + 2048;
    for (uint g = lane; g < 80; g += 32) {
        float values[32];
        for (uint i = 0; i < 32; ++i) values[i] = as_type<float>(uint(x[g * 32 + i]) << 16);
        for (uint r = 0; r < 4; ++r) {
            const ulong offset = ulong(row0 + r) * 660 + ulong(g / 8) * 66;
            device const uchar* bg = wg + offset;
            device const uchar* bu = wu + offset;
            device const uchar* qg = bg + 2 + (g % 8) * 8;
            device const uchar* qu = bu + 2 + (g % 8) * 8;
            const uint aux_gate = ggml_u32(qg + 4);
            const uint aux_up = ggml_u32(qu + 4);
            float sum_gate = 0.0f;
            float sum_up = 0.0f;
            for (uint l = 0; l < 4; ++l) {
                const ulong grid_gate = grids[qg[l]];
                const ulong grid_up = grids[qu[l]];
                const uint signs_gate = signs_table[(aux_gate >> (7 * l)) & 127];
                const uint signs_up = signs_table[(aux_up >> (7 * l)) & 127];
                for (uint i = 0; i < 8; ++i) {
                    sum_gate += values[l * 8 + i] * float((grid_gate >> (8 * i)) & 255)
                        * ((signs_gate & (1u << i)) ? -1.0f : 1.0f);
                    sum_up += values[l * 8 + i] * float((grid_up >> (8 * i)) & 255)
                        * ((signs_up & (1u << i)) ? -1.0f : 1.0f);
                }
            }
            sums_gate[r] += ((ggml_half(bg) * (float(aux_gate >> 28) + 0.5f)) * 0.25f) * sum_gate;
            sums_up[r] += ((ggml_half(bu) * (float(aux_up >> 28) + 0.5f)) * 0.25f) * sum_up;
        }
    }
}

inline void gguf_gate_up_q4k_fold(device const ushort* x, device const uchar* wg,
    device const uchar* wu, uint row0, uint lane, thread float* sums_gate,
    thread float* sums_up) {
    for (uint g = lane; g < 80; g += 32) {
        float values[32];
        float sumx = 0.0f;
        for (uint i = 0; i < 32; ++i) {
            values[i] = as_type<float>(uint(x[g * 32 + i]) << 16);
            sumx += values[i];
        }
        const uint sub = g % 8, shift = sub % 2 == 0 ? 0u : 4u;
        for (uint r = 0; r < 4; ++r) {
            const ulong offset = ulong(row0 + r) * 1440 + ulong(g / 8) * 144;
            device const uchar* bg = wg + offset;
            device const uchar* bu = wu + offset;
            device const uchar* qg = bg + 16 + (sub / 2) * 32;
            device const uchar* qu = bu + 16 + (sub / 2) * 32;
            float dot_gate = 0.0f;
            float dot_up = 0.0f;
            for (uint i = 0; i < 32; ++i) {
                dot_gate += values[i] * float((qg[i] >> shift) & 15);
                dot_up += values[i] * float((qu[i] >> shift) & 15);
            }
            const uint2 sc_gate = gguf_q4k_scale_min(bg + 4, sub);
            const uint2 sc_up = gguf_q4k_scale_min(bu + 4, sub);
            sums_gate[r] += ggml_half(bg) * float(sc_gate.x) * dot_gate
                - ggml_half(bg + 2) * float(sc_gate.y) * sumx;
            sums_up[r] += ggml_half(bu) * float(sc_up.x) * dot_up
                - ggml_half(bu + 2) * float(sc_up.y) * sumx;
        }
    }
}
