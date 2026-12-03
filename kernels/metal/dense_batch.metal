// Q6_K/Q8_0 loaders follow mlx-kquant (MIT), with ggml block layouts.
// Matrix fragments and traversal adapt MLX Steel gemm/mma.h (MIT).
// The fused multi-row projection shape adapts ds4.c metal/dense.metal (MIT).
// Copyright (c) 2026 Asher Feldman. Copyright (c) 2024 Apple Inc.
// See THIRD-PARTY-NOTICES.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float db_float(ushort bits) { return as_type<float>(uint(bits) << 16); }
inline ushort db_round(float value) {
    uint bits = as_type<uint>(value);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
inline float db_half(device const uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
    return float(as_type<half>(bits));
}

// All loader products round to BF16 before entering the FP32 matrix fragment.
// This boundary is deliberately different from scale-factored decode QMV.
template<uint Codec>
inline ushort db_weight(device const uchar* weights, uint row, uint k, uint K) {
    if (Codec == 0) return reinterpret_cast<device const ushort*>(weights)[ulong(row) * K + k];
    if (Codec == 1) {
        device const uchar* block = weights + ulong(row) * (K / 256) * 210 + (k / 256) * 210;
        uint sub = k % 256;
        uint half_index = sub / 128;
        uint quarter = (sub % 128) / 32;
        uint lane = sub % 32;
        uchar low = block[half_index * 64 + (quarter % 2) * 32 + lane];
        uchar high = block[128 + half_index * 32 + lane];
        int code = int(((low >> (quarter >= 2 ? 4 : 0)) & 15)
            | (((high >> (quarter * 2)) & 3) << 4)) - 32;
        int scale = int(reinterpret_cast<device const char*>(block + 192)[sub / 16]);
        float scaled = db_half(block + 208) * float(scale);
        return db_round(scaled * float(code));
    }
    device const uchar* block = weights + ulong(row) * (K / 32) * 34 + (k / 32) * 34;
    int code = int(reinterpret_cast<device const char*>(block + 2)[k % 32]);
    return db_round(db_half(block) * float(code));
}

template<uint Codec, typename TileWeight>
inline TileWeight db_tile_weight(device const uchar* weights, uint row, uint k, uint K) {
    if (Codec == 3) return TileWeight(db_half(weights + (ulong(row) * K + k) * 2));
    if (Codec == 4) return TileWeight(reinterpret_cast<device const float*>(weights)[ulong(row) * K + k]);
    return TileWeight(db_weight<Codec>(weights, row, k, K));
}
inline float db_tile_float(ushort value) { return db_float(value); }
inline float db_tile_float(float value) { return value; }
inline float db_tile_float(half value) { return float(value); }

// BM=BN=64, BK=32, WM=WN=2. Each SIMD group owns 4x4 8x8 fragments.
// The fragment coordinates, K traversal and serpentine MMA order match Steel.
template<uint Codec, typename TileWeight>
inline void db_gemm(
    device const uchar* weights, device const ushort* input,
    device ushort* output, device float* partials, constant uint* dims,
    uint group, uint tid, uint simd, uint lane,
    threadgroup ushort* xs, threadgroup TileWeight* ws) {
    uint M = dims[0], N = dims[1], K = dims[2];
    uint partitions = dims[3], partition_k = dims[4];
    uint tiles_n = (N + 63) / 64, tiles_m = (M + 63) / 64;
    uint partition = group / (tiles_n * tiles_m);
    uint tile = group % (tiles_n * tiles_m);
    uint row_base = (tile / tiles_n) * 64;
    uint col_base = (tile % tiles_n) * 64;
    uint k_begin = partition * partition_k;
    uint k_end = partition + 1 == partitions ? K : k_begin + partition_k;
    uint qid = lane / 4;
    uint fm = (qid & 4) + ((lane / 2) % 4);
    uint fn = (qid & 2) * 2 + (lane % 2) * 2;
    uint sm = (simd / 2) * 8 + fm;
    uint sn = (simd % 2) * 8 + fn;
    // Unroll fixed fragment loops to keep matrix indices compile-time constants.
    simdgroup_float8x8 accum[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) accum[i][j] = simdgroup_float8x8(0.0f);

    for (uint kb = k_begin; kb < k_end; kb += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint p = tid; p < 64 * 32; p += 128) {
            uint r = p / 32, k = p % 32;
            xs[r * 40 + k] = row_base + r < M && kb + k < k_end
                ? input[ulong(row_base + r) * K + kb + k] : ushort(0);
            ws[r * 40 + k] = col_base + r < N && kb + k < k_end
                ? db_tile_weight<Codec, TileWeight>(weights, col_base + r, kb + k, K) : TileWeight(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll_count(4)
        for (uint kk = 0; kk < 32 && kb + kk < k_end; kk += 8) {
            simdgroup_float8x8 a[4], b[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                a[i].thread_elements()[0] = db_float(xs[(sm + i * 16) * 40 + kk + fn]);
                a[i].thread_elements()[1] = db_float(xs[(sm + i * 16) * 40 + kk + fn + 1]);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                b[j].thread_elements()[0] = db_tile_float(ws[(sn + j * 16) * 40 + kk + fm]);
                b[j].thread_elements()[1] = db_tile_float(ws[(sn + j * 16 + 1) * 40 + kk + fm]);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                #pragma clang loop unroll(full)
                for (uint n = 0; n < 4; ++n) {
                    uint j = (i % 2) ? 3 - n : n;
                    simdgroup_multiply_accumulate(accum[i][j], a[i], b[j], accum[i][j]);
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        uint row = row_base + sm + i * 16;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 2; ++e) {
                uint col = col_base + sn + j * 16 + e;
                if (row < M && col < N) {
                    float value = accum[i][j].thread_elements()[e];
                    ulong index = ulong(row) * N + col;
                    if (partitions == 1) output[index] = db_round(value);
                    else partials[ulong(partition) * M * N + index] = value;
                }
            }
        }
    }
}

#define DB_KERNEL(NAME, CODEC) \
kernel void NAME(device const uchar* w [[buffer(0)]], \
    device const ushort* x [[buffer(1)]], device ushort* y [[buffer(2)]], \
    device float* partials [[buffer(3)]], constant uint* dims [[buffer(4)]], \
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup ushort xs[64 * 40], ws[64 * 40]; \
    db_gemm<CODEC, ushort>(w, x, y, partials, dims, group, tid, simd, lane, xs, ws); \
}
DB_KERNEL(dense_batch_bf16, 0)
DB_KERNEL(dense_batch_q6_k, 1)
DB_KERNEL(dense_batch_q8_0, 2)

// Raw weights keep their complete F16/F32 values in FP32 shared tiles, while
// the activation tile and final output retain the BF16 operator boundary.
#define DB_RAW_KERNEL(NAME, CODEC) \
kernel void NAME(device const uchar* w [[buffer(0)]], \
    device const ushort* x [[buffer(1)]], device ushort* y [[buffer(2)]], \
    device float* partials [[buffer(3)]], constant uint* dims [[buffer(4)]], \
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup ushort xs[64 * 40]; \
    threadgroup float ws[64 * 40]; \
    db_gemm<CODEC, float>(w, x, y, partials, dims, group, tid, simd, lane, xs, ws); \
}
DB_RAW_KERNEL(dense_batch_f16, 3)
DB_RAW_KERNEL(dense_batch_f32, 4)

// HC injection has four output columns, so only j=0 in SIMD groups 0 and 2 can
// store a live cell, and their FP32 fragments follow the db_gemm K fold. Every
// thread still stages the same tiles and reaches both group barriers.
template<uint Codec, typename TileWeight>
inline void db_hc_inject(
    device const uchar* weights, device const ushort* input,
    device ushort* output, device float* partials, constant uint* dims,
    uint group, uint tid, uint simd, uint lane,
    threadgroup ushort* xs, threadgroup TileWeight* ws) {
    const uint M = dims[0], N = dims[1], K = dims[2];
    const uint partitions = dims[3], partition_k = dims[4];
    const uint tiles_n = (N + 63) / 64, tiles_m = (M + 63) / 64;
    const uint partition = group / (tiles_n * tiles_m);
    const uint tile = group % (tiles_n * tiles_m);
    const uint row_base = (tile / tiles_n) * 64;
    const uint col_base = (tile % tiles_n) * 64;
    const uint k_begin = partition * partition_k;
    const uint k_end = partition + 1 == partitions ? K : k_begin + partition_k;
    const uint qid = lane / 4;
    const uint fm = (qid & 4) + ((lane / 2) % 4);
    const uint fn = (qid & 2) * 2 + (lane % 2) * 2;
    const uint sm = (simd / 2) * 8 + fm;
    const uint sn = (simd % 2) * 8 + fn;
    simdgroup_float8x8 accum[4];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) accum[i] = simdgroup_float8x8(0.0f);
    for (uint kb = k_begin; kb < k_end; kb += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint p = tid; p < 64 * 32; p += 128) {
            const uint r = p / 32, k = p % 32;
            xs[r * 40 + k] = row_base + r < M && kb + k < k_end
                ? input[ulong(row_base + r) * K + kb + k] : ushort(0);
            ws[r * 40 + k] = col_base + r < N && kb + k < k_end
                ? db_tile_weight<Codec, TileWeight>(weights, col_base + r, kb + k, K) : TileWeight(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((simd & 1) == 0) {
            #pragma clang loop unroll_count(4)
            for (uint kk = 0; kk < 32 && kb + kk < k_end; kk += 8) {
                simdgroup_float8x8 a[4], b;
                simdgroup_barrier(mem_flags::mem_none);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) {
                    a[i].thread_elements()[0] = db_float(xs[(sm + i * 16) * 40 + kk + fn]);
                    a[i].thread_elements()[1] = db_float(xs[(sm + i * 16) * 40 + kk + fn + 1]);
                }
                simdgroup_barrier(mem_flags::mem_none);
                b.thread_elements()[0] = db_tile_float(ws[sn * 40 + kk + fm]);
                b.thread_elements()[1] = db_tile_float(ws[(sn + 1) * 40 + kk + fm]);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i)
                    simdgroup_multiply_accumulate(accum[i], a[i], b, accum[i]);
            }
        }
    }
    if ((simd & 1) == 0) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            const uint row = row_base + sm + i * 16;
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 2; ++e) {
                const uint col = col_base + sn + e;
                if (row < M && col < N) {
                    const float value = accum[i].thread_elements()[e];
                    const ulong index = ulong(row) * N + col;
                    if (partitions == 1) output[index] = db_round(value);
                    else partials[ulong(partition) * M * N + index] = value;
                }
            }
        }
    }
}

#define DB_HC_KERNEL(NAME, CODEC, TILE_WEIGHT) \
kernel void NAME(device const uchar* weights [[buffer(0)]], \
    device const ushort* input [[buffer(1)]], device ushort* output [[buffer(2)]], \
    device float* partials [[buffer(3)]], constant uint* dims [[buffer(4)]], \
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup ushort xs[64 * 40]; \
    threadgroup TILE_WEIGHT ws[64 * 40]; \
    db_hc_inject<CODEC, TILE_WEIGHT>(weights, input, output, partials, dims, \
        group, tid, simd, lane, xs, ws); \
}
DB_HC_KERNEL(dense_batch_gguf_hc_inject, 3, float)
DB_HC_KERNEL(dense_batch_native_hc_inject, 1, ushort)

// The GGUF half-operand path keeps raw F16 values and the BF16 Q8
// coefficient round because only operands that round-trip through half use
// half matrix fragments.
inline half db_control_half(ushort value) { return as_type<half>(value); }
inline half db_control_half(half value) { return value; }
inline half db_control_half(float value) { return half(value); }

template<typename Operand, typename TileWeight, bool HalfStorage = false>
inline void db_control_mma(
    thread simdgroup_float8x8 (&accum)[4][4],
    threadgroup const ushort* xs, threadgroup const TileWeight* ws,
    uint sm, uint sn, uint fm, uint fn, uint kk) {
    Operand a[4], b[4];
    simdgroup_barrier(mem_flags::mem_none);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        if (HalfStorage) {
            a[i].thread_elements()[0] = as_type<half>(xs[(sm + i * 16) * 40 + kk + fn]);
            a[i].thread_elements()[1] = as_type<half>(xs[(sm + i * 16) * 40 + kk + fn + 1]);
        } else {
            a[i].thread_elements()[0] = db_float(xs[(sm + i * 16) * 40 + kk + fn]);
            a[i].thread_elements()[1] = db_float(xs[(sm + i * 16) * 40 + kk + fn + 1]);
        }
    }
    simdgroup_barrier(mem_flags::mem_none);
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        if (HalfStorage) {
            b[j].thread_elements()[0] = db_control_half(ws[(sn + j * 16) * 40 + kk + fm]);
            b[j].thread_elements()[1] = db_control_half(ws[(sn + j * 16 + 1) * 40 + kk + fm]);
        } else {
            b[j].thread_elements()[0] = db_tile_float(ws[(sn + j * 16) * 40 + kk + fm]);
            b[j].thread_elements()[1] = db_tile_float(ws[(sn + j * 16 + 1) * 40 + kk + fm]);
        }
    }
    simdgroup_barrier(mem_flags::mem_none);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        #pragma clang loop unroll(full)
        for (uint n = 0; n < 4; ++n) {
            const uint j = (i % 2) ? 3 - n : n;
            simdgroup_multiply_accumulate(accum[i][j], a[i], b[j], accum[i][j]);
        }
    }
}

// The host checks actual binding addresses before selecting this loader, whose
// device reads use vector alignment while shared stores remain scalar.
template<uint Codec, typename TileWeight, bool HalfStorage = false>
inline bool db_control_vector_stage(
    device const uchar* weights, device const ushort* input,
    threadgroup ushort* xs, threadgroup TileWeight* ws,
    uint M, uint N, uint K, uint row_base, uint col_base,
    uint kb, uint k_end, uint tid) {
    bool needs_float = false;
    for (uint p = tid * 4; p < 64 * 32; p += 128 * 4) {
        const uint r = p / 32, k = p % 32;
        const bool complete_k = kb + k + 3 < k_end;
        const ushort4 bits = row_base + r < M && complete_k
            ? *reinterpret_cast<device const ushort4*>(input + ulong(row_base + r) * K + kb + k)
            : ushort4(0);
        const float4 values = as_type<float4>(uint4(bits) << 16);
        half4 raw_weights = half4(0);
        float4 weights_float = float4(0);
        ushort4 weights_bits = ushort4(0);
        if (col_base + r < N && complete_k) {
            if (Codec == 3) {
                const ushort4 raw = *reinterpret_cast<device const ushort4*>(
                    weights + (ulong(col_base + r) * K + kb + k) * 2);
                raw_weights = as_type<half4>(raw);
                weights_float = float4(raw_weights);
            } else {
                device const uchar* block = weights + ulong(col_base + r) * (K / 32) * 34 + ((kb + k) / 32) * 34;
                const ushort scale_bits = *reinterpret_cast<device const ushort*>(block);
                const float scale = float(as_type<half>(scale_bits));
                device const char2* codes = reinterpret_cast<device const char2*>(block + 2 + (kb + k) % 32);
                const char2 low = codes[0], high = codes[1];
                const float4 decoded = float4(low.x, low.y, high.x, high.y);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) {
                    weights_bits[j] = db_round(scale * decoded[j]);
                    weights_float[j] = db_float(weights_bits[j]);
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            xs[r * 40 + k + j] = HalfStorage ? as_type<ushort>(half(values[j])) : bits[j];
            ws[r * 40 + k + j] = Codec == 3 ? TileWeight(raw_weights[j])
                : TileWeight(HalfStorage ? as_type<ushort>(half(weights_float[j])) : weights_bits[j]);
            needs_float |= float(half(values[j])) != values[j]
                || float(half(weights_float[j])) != weights_float[j];
        }
    }
    return needs_float;
}

template<uint Codec, typename TileWeight, bool VectorStaging = false>
inline void db_gguf_half_control(
    device const uchar* weights, device const ushort* input,
    device ushort* output, device float* partials, constant uint* dims,
    uint group, uint tid, uint simd, uint lane,
    threadgroup ushort* xs, threadgroup TileWeight* ws, threadgroup uint* votes) {
    const uint M = dims[0], N = dims[1], K = dims[2];
    const uint partitions = dims[3], partition_k = dims[4];
    const uint tiles_n = (N + 63) / 64, tiles_m = (M + 63) / 64;
    const uint partition = group / (tiles_n * tiles_m);
    const uint tile = group % (tiles_n * tiles_m);
    const uint row_base = (tile / tiles_n) * 64;
    const uint col_base = (tile % tiles_n) * 64;
    const uint k_begin = partition * partition_k;
    const uint k_end = partition + 1 == partitions ? K : k_begin + partition_k;
    const uint qid = lane / 4;
    const uint fm = (qid & 4) + ((lane / 2) % 4);
    const uint fn = (qid & 2) * 2 + (lane % 2) * 2;
    const uint sm = (simd / 2) * 8 + fm;
    const uint sn = (simd % 2) * 8 + fn;
    simdgroup_float8x8 accum[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) accum[i][j] = simdgroup_float8x8(0.0f);
    for (uint kb = k_begin; kb < k_end; kb += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool needs_float = false;
        if (VectorStaging) {
            needs_float = db_control_vector_stage<Codec, TileWeight, true>(
                weights, input, xs, ws, M, N, K, row_base, col_base, kb, k_end, tid);
        } else {
            for (uint p = tid; p < 64 * 32; p += 128) {
                const uint r = p / 32, k = p % 32;
                const ushort bits = row_base + r < M && kb + k < k_end
                    ? input[ulong(row_base + r) * K + kb + k] : ushort(0);
                const float value = db_float(bits);
                TileWeight stored = TileWeight(0);
                if (col_base + r < N && kb + k < k_end) {
                    stored = db_tile_weight<Codec, TileWeight>(weights, col_base + r, kb + k, K);
                }
                const float weight = db_tile_float(stored);
                xs[r * 40 + k] = bits;
                ws[r * 40 + k] = stored;
                needs_float |= float(half(value)) != value || float(half(weight)) != weight;
            }
        }
        const uint vote = uint(simd_any(needs_float));
        if (lane == 0) votes[simd] = vote;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool use_float = (votes[0] | votes[1] | votes[2] | votes[3]) != 0;
        if (VectorStaging && use_float) {
            // The collective vote rejects the whole rounded half tile, so
            // reload the original operands before any F32 fallback arithmetic.
            db_control_vector_stage<Codec, TileWeight>(
                weights, input, xs, ws, M, N, K, row_base, col_base, kb, k_end, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll_count(4)
        for (uint kk = 0; kk < 32 && kb + kk < k_end; kk += 8) {
            if (use_float) db_control_mma<simdgroup_float8x8, TileWeight>(accum, xs, ws, sm, sn, fm, fn, kk);
            else db_control_mma<simdgroup_half8x8, TileWeight, VectorStaging>(accum, xs, ws, sm, sn, fm, fn, kk);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        const uint row = row_base + sm + i * 16;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 2; ++e) {
                const uint col = col_base + sn + j * 16 + e;
                if (row < M && col < N) {
                    const float value = accum[i][j].thread_elements()[e];
                    const ulong index = ulong(row) * N + col;
                    if (partitions == 1) output[index] = db_round(value);
                    else partials[ulong(partition) * M * N + index] = value;
                }
            }
        }
    }
}

#define DB_GGUF_HALF_CONTROL(NAME, CODEC, TILE_WEIGHT) \
kernel void NAME(device const uchar* w [[buffer(0)]], \
    device const ushort* x [[buffer(1)]], device ushort* y [[buffer(2)]], \
    device float* partials [[buffer(3)]], constant uint* dims [[buffer(4)]], \
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup ushort xs[64 * 40]; \
    threadgroup TILE_WEIGHT ws[64 * 40]; \
    threadgroup uint votes[4]; \
    db_gguf_half_control<CODEC, TILE_WEIGHT>(w, x, y, partials, dims, group, tid, simd, lane, xs, ws, votes); \
}
DB_GGUF_HALF_CONTROL(dense_batch_gguf_f16_half_control, 3, float)
DB_GGUF_HALF_CONTROL(dense_batch_gguf_q8_half_control, 2, ushort)

#define DB_GGUF_HALF_VECTOR(NAME, CODEC, TILE_WEIGHT) \
kernel void NAME(device const uchar* w [[buffer(0)]], \
    device const ushort* x [[buffer(1)]], device ushort* y [[buffer(2)]], \
    device float* partials [[buffer(3)]], constant uint* dims [[buffer(4)]], \
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup ushort xs[64 * 40]; \
    threadgroup TILE_WEIGHT ws[64 * 40]; \
    threadgroup uint votes[4]; \
    db_gguf_half_control<CODEC, TILE_WEIGHT, true>(w, x, y, partials, dims, group, tid, simd, lane, xs, ws, votes); \
}
// Original F16 bits occupy 16-bit shared storage, and the F32 fragment fallback
// promotes those coefficients without adding a quantization boundary.
DB_GGUF_HALF_VECTOR(dense_batch_gguf_f16_half_control_vector, 3, half)
DB_GGUF_HALF_VECTOR(dense_batch_gguf_q8_half_control_vector, 2, ushort)

kernel void dense_batch_split_sum(
    device const float* partials [[buffer(0)]], device ushort* output [[buffer(1)]],
    constant uint* dims [[buffer(2)]], uint index [[thread_position_in_grid]]) {
    uint count = dims[0] * dims[1];
    if (index >= count) return;
    float sum = 0.0f;
    for (uint part = 0; part < dims[3]; ++part) sum += partials[ulong(part) * count + index];
    output[index] = db_round(sum);
}

// These wrappers share decode helpers from kquant.metal. Rust concatenates
// both sources before compilation.
template<uint Codec>
inline void db_qmv(device const uchar* w, device const ushort* x,
    device ushort* y, constant uint* dims, uint group, uint simd, uint lane) {
    uint N = dims[1], K = dims[2];
    uint groups_per_row = (N + 7) / 8;
    uint row = group / groups_per_row;
    x += ulong(row) * K;
    device uchar* destination = reinterpret_cast<device uchar*>(y + ulong(row) * N);
    if (Codec == 0) kq_raw_bf16_matvec<false>(w, x, destination, K, N, group % groups_per_row, simd, lane);
    else if (Codec == 1) kq_q6_matvec<false>(w, x, destination, K, N, group % groups_per_row, simd, lane);
    else if (Codec == 2) kq_q8_matvec<false>(w, x, destination, K, N, group % groups_per_row, simd, lane);
    else if (Codec == 3) kq_raw_f16_matvec<false>(w, x, destination, K, N, group % groups_per_row, simd, lane);
    else kq_raw_f32_matvec<false>(w, x, destination, K, N, group % groups_per_row, simd, lane);
}

#define DB_QMV_KERNEL(NAME, CODEC) \
kernel void NAME(device const uchar* w [[buffer(0)]], device const ushort* x [[buffer(1)]], \
    device ushort* y [[buffer(2)]], device float* unused [[buffer(3)]], \
    constant uint* dims [[buffer(4)]], uint group [[threadgroup_position_in_grid]], \
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    db_qmv<CODEC>(w, x, y, dims, group, simd, lane); \
}
DB_QMV_KERNEL(dense_batch_qmv_bf16, 0)
DB_QMV_KERNEL(dense_batch_qmv_q6_k, 1)
DB_QMV_KERNEL(dense_batch_qmv_q8_0, 2)
DB_QMV_KERNEL(dense_batch_qmv_f16, 3)
DB_QMV_KERNEL(dense_batch_qmv_f32, 4)

// ggml/MLX-kquant's MV-ext reconstructs FP32 chunks without a BF16 weight
// round. Keep its scale-product then offset subtraction, including byte shifts.
template<uint Codec>
inline float4x4 db_ext_chunk(device const uchar* block, uint chunk) {
    float4x4 values;
    if (Codec == 2) {
        float d = db_half(block);
        device const char* q = reinterpret_cast<device const char*>(block + 2) + chunk * 16;
        for (uint i = 0; i < 16; ++i) values[i / 4][i % 4] = float(q[i]) * d;
    } else {
        device const ushort* ql = reinterpret_cast<device const ushort*>(block);
        device const ushort* qh = reinterpret_cast<device const ushort*>(block + 128);
        ql += 32 * (chunk / 8) + 16 * ((chunk / 2) & 1) + 8 * (chunk & 1);
        qh += 16 * (chunk / 8) + 8 * (chunk & 1);
        float d = db_half(block + 208);
        float scale = float(reinterpret_cast<device const char*>(block + 192)[chunk]);
        uint quarter = (chunk / 2) & 3;
        uint high_mask = quarter > 1 ? (quarter > 2 ? 0xC0C0C0C0u : 0x30303030u)
            : (quarter > 0 ? 0x0C0C0C0Cu : 0x03030303u);
        uint low_mask = quarter > 1 ? 0xF0F0F0F0u : 0x0F0F0F0Fu;
        float offset = d * scale * 32.0f;
        float d0 = d * scale;
        float4 ds(d0, d0 / 256.0f, d0 / (256.0f * 256.0f), d0 / (256.0f * 256.0f * 256.0f));
        uint shift_high_right = quarter > 2 ? 2 : 0;
        uint shift_high_left = quarter > 1 ? 0 : (quarter > 0 ? 2 : 4);
        uint shift_low = quarter > 1 ? 4 : 0;
        for (uint i = 0; i < 4; ++i) {
            uint low = (uint(ql[2 * i]) | (uint(ql[2 * i + 1]) << 16)) & low_mask;
            uint high = (uint(qh[2 * i]) | (uint(qh[2 * i + 1]) << 16)) & high_mask;
            uint q = ((high << shift_high_left) >> shift_high_right) | (low >> shift_low);
            for (uint j = 0; j < 4; ++j) values[i][j] = ds[j] * float(q & (0xFFu << (j * 8))) - offset;
        }
    }
    return values;
}

template<uint Codec>
inline void db_mv_ext(device const uchar* w, device const ushort* x, device ushort* y,
    constant uint* dims, uint group, uint simd, uint lane) {
    uint M = dims[0], N = dims[1], K = dims[2];
    uint tx = lane % 8, row = group * 8 + simd * 4 + lane / 8;
    uint block_width = Codec == 1 ? 256 : 32;
    uint block_bytes = Codec == 1 ? 210 : 34;
    device const uchar* wr = w + ulong(row < N ? row : 0) * (K / block_width) * block_bytes;
    float sums[12] = {0.0f};
    for (uint chunk = tx; chunk * 16 < K; chunk += 8) {
        float4x4 weights = db_ext_chunk<Codec>(wr + (chunk * 16 / block_width) * block_bytes,
            chunk % (block_width / 16));
        for (uint m = 0; m < M; ++m) {
            device const ushort* activation = x + ulong(m) * K + chunk * 16;
            float4 a[4];
            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j) a[i][j] = db_float(activation[i * 4 + j]);
            sums[m] += dot(weights[0], a[0]) + dot(weights[1], a[1])
                + dot(weights[2], a[2]) + dot(weights[3], a[3]);
        }
    }
    for (uint m = 0; m < M; ++m) {
        sums[m] += simd_shuffle_down(sums[m], 4);
        sums[m] += simd_shuffle_down(sums[m], 2);
        sums[m] += simd_shuffle_down(sums[m], 1);
        if (tx == 0 && row < N) y[ulong(m) * N + row] = db_round(sums[m]);
    }
}
#define DB_EXT_KERNEL(NAME, CODEC) \
kernel void NAME(device const uchar* w [[buffer(0)]], device const ushort* x [[buffer(1)]], \
    device ushort* y [[buffer(2)]], device float* unused [[buffer(3)]], \
    constant uint* dims [[buffer(4)]], uint group [[threadgroup_position_in_grid]], \
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    db_mv_ext<CODEC>(w, x, y, dims, group, simd, lane); \
}
DB_EXT_KERNEL(dense_batch_ext_q6_k, 1)
DB_EXT_KERNEL(dense_batch_ext_q8_0, 2)

// Verifier rows of a plain GGUF matrix share each weight load. A compile-time
// row count keeps sums in registers, since indexing a row array at run time
// costs about 60% more on this shape. Each thread reads four strided vectors so
// that neighboring lanes stay on one cache line, and a SIMD group holds NX
// input lanes and 32 / NX outputs.
template<uint Codec>
inline float4 db_pair_weight(device const uchar* row, uint vector) {
    if (Codec == 2) {
        device const uchar* block = row + ulong(vector / 8) * 34;
        const float scale = float(*reinterpret_cast<device const half*>(block));
        const packed_char4 codes =
            *reinterpret_cast<device const packed_char4*>(block + 2 + (vector % 8) * 4);
        return float4(char4(codes)) * scale;
    }
    if (Codec == 3) return float4(reinterpret_cast<device const half4*>(row)[vector]);
    return reinterpret_cast<device const float4*>(row)[vector];
}

template<uint Codec, uint NX, uint M>
inline void db_rows(device const uchar* w, device const ushort4* x, device ushort* y,
    constant uint* dims, uint group, uint simd, uint lane) {
    const uint N = dims[1], K = dims[2], vectors = K / 4;
    const uint row_bytes = Codec == 2 ? K / 32 * 34 : Codec == 3 ? K * 2 : K * 4;
    const uint tx = lane % NX, row = (group * 2 + simd) * (32 / NX) + lane / NX;
    device const uchar* weights = w + ulong(row < N ? row : 0) * row_bytes;
    float sums[M];
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) sums[m] = 0.0f;
    for (uint vector = tx; vector < vectors; vector += 4 * NX) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            const uint at = vector + i * NX;
            const float4 weight = db_pair_weight<Codec>(weights, at);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                sums[m] += dot(weight, as_type<float4>(uint4(x[m * vectors + at]) << 16));
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        #pragma clang loop unroll(full)
        for (uint shift = NX / 2; shift > 0; shift /= 2) {
            sums[m] += simd_shuffle_down(sums[m], shift);
        }
        if (tx == 0 && row < N) y[m * N + row] = db_round(sums[m]);
    }
}

#define DB_ROWS_KERNEL(NAME, CODEC, NX, M) \
kernel void NAME(device const uchar* w [[buffer(0)]], device const ushort4* x [[buffer(1)]], \
    device ushort* y [[buffer(2)]], device float* unused [[buffer(3)]], \
    constant uint* dims [[buffer(4)]], uint group [[threadgroup_position_in_grid]], \
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    db_rows<CODEC, NX, M>(w, x, y, dims, group, simd, lane); \
}
DB_ROWS_KERNEL(dense_pair_q8_0_x16, 2, 16, 2)
DB_ROWS_KERNEL(dense_pair_q8_0_x8, 2, 8, 2)
DB_ROWS_KERNEL(dense_pair_f16_x16, 3, 16, 2)
DB_ROWS_KERNEL(dense_pair_f32_x16, 4, 16, 2)
DB_ROWS_KERNEL(dense_triple_q8_0_x16, 2, 16, 3)
DB_ROWS_KERNEL(dense_triple_q8_0_x8, 2, 8, 3)
DB_ROWS_KERNEL(dense_triple_f16_x16, 3, 16, 3)
DB_ROWS_KERNEL(dense_triple_f32_x16, 4, 16, 3)

// Two matrices over one input share each input load. Activate folds the shared
// expert SiLU into the same pass, keeping its BF16 boundaries, and writes y0.
inline float db_sigmoid(float value) {
    const float e = exp(-abs(value));
    return value >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
}

template<uint Codec, uint NX, uint M, bool Activate>
inline void db_dual(device const uchar* w0, device const uchar* w1, device const ushort4* x,
    device ushort* y0, device ushort* y1, constant uint* dims, uint group, uint simd, uint lane) {
    const uint N = dims[1], K = dims[2], vectors = K / 4;
    const uint row_bytes = Codec == 2 ? K / 32 * 34 : Codec == 3 ? K * 2 : K * 4;
    const uint tx = lane % NX, row = (group * 2 + simd) * (32 / NX) + lane / NX;
    device const uchar* first = w0 + ulong(row < N ? row : 0) * row_bytes;
    device const uchar* second = w1 + ulong(row < N ? row : 0) * row_bytes;
    float sums[M][2];
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        sums[m][0] = 0.0f;
        sums[m][1] = 0.0f;
    }
    for (uint vector = tx; vector < vectors; vector += 4 * NX) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            const uint at = vector + i * NX;
            const float4 a = db_pair_weight<Codec>(first, at);
            const float4 b = db_pair_weight<Codec>(second, at);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                const float4 input = as_type<float4>(uint4(x[m * vectors + at]) << 16);
                sums[m][0] += dot(a, input);
                sums[m][1] += dot(b, input);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        #pragma clang loop unroll(full)
        for (uint shift = NX / 2; shift > 0; shift /= 2) {
            sums[m][0] += simd_shuffle_down(sums[m][0], shift);
            sums[m][1] += simd_shuffle_down(sums[m][1], shift);
        }
        if (tx == 0 && row < N) {
            const ushort first_word = db_round(sums[m][0]);
            const ushort second_word = db_round(sums[m][1]);
            if (Activate) {
                const float g = db_float(first_word);
                const float silu = db_float(db_round(g * db_sigmoid(g)));
                y0[m * N + row] = db_round(silu * db_float(second_word));
            } else {
                y0[m * N + row] = first_word;
                y1[m * N + row] = second_word;
            }
        }
    }
}

#define DB_DUAL_KERNEL(NAME, CODEC, M, ACTIVATE) \
kernel void NAME(device const uchar* w0 [[buffer(0)]], device const ushort4* x [[buffer(1)]], \
    device ushort* y0 [[buffer(2)]], device const uchar* w1 [[buffer(3)]], \
    device ushort* y1 [[buffer(4)]], constant uint* dims [[buffer(5)]], \
    uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    db_dual<CODEC, 16, M, ACTIVATE>(w0, w1, x, y0, y1, dims, group, simd, lane); \
}
DB_DUAL_KERNEL(dense_dual2_q8_0, 2, 2, true)
DB_DUAL_KERNEL(dense_dual3_q8_0, 2, 3, true)
DB_DUAL_KERNEL(dense_dual2_f32, 4, 2, false)
DB_DUAL_KERNEL(dense_dual3_f32, 4, 3, false)

// Raw F32 router rows, with the scalar shared gate as one more row of the pass.
template<uint M>
inline void db_router(device const uchar* w, device const uchar* scalar_weight,
    device const ushort4* x, device ushort* y, device ushort* scalar, constant uint* dims,
    uint group, uint simd, uint lane) {
    const uint N = dims[1], K = dims[2], vectors = K / 4;
    const uint tx = lane % 16, row = (group * 2 + simd) * 2 + lane / 16;
    device const float4* weights = reinterpret_cast<device const float4*>(
        row == N ? scalar_weight : w + ulong(row < N ? row : 0) * K * 4);
    float sums[M];
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) sums[m] = 0.0f;
    for (uint vector = tx; vector < vectors; vector += 64) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            const uint at = vector + i * 16;
            const float4 weight = weights[at];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) {
                sums[m] += dot(weight, as_type<float4>(uint4(x[m * vectors + at]) << 16));
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        #pragma clang loop unroll(full)
        for (uint shift = 8; shift > 0; shift /= 2) sums[m] += simd_shuffle_down(sums[m], shift);
        if (tx == 0 && row < N) y[m * N + row] = db_round(sums[m]);
        if (tx == 0 && row == N) scalar[m] = db_round(sums[m]);
    }
}

#define DB_ROUTER_KERNEL(NAME, M) \
kernel void NAME(device const uchar* w [[buffer(0)]], device const ushort4* x [[buffer(1)]], \
    device ushort* y [[buffer(2)]], device const uchar* scalar_weight [[buffer(3)]], \
    device ushort* scalar [[buffer(4)]], constant uint* dims [[buffer(5)]], \
    uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    db_router<M>(w, scalar_weight, x, y, scalar, dims, group, simd, lane); \
}
DB_ROUTER_KERNEL(dense_router2_f32, 2)
DB_ROUTER_KERNEL(dense_router3_f32, 3)

// Very short outputs have too few rows to spread over threadgroups, so each
// group owns one K partition and dense_batch_split_sum folds the partials.
template<typename Weight>
inline void db_split_raw(device const Weight* w, device const ushort* x, device float* partials,
    constant uint* dims, uint partition, uint lane) {
    const uint M = dims[0], N = dims[1], K = dims[2], width = dims[4];
    const uint begin = partition * width;
    float sums[8][4];
    for (uint m = 0; m < M; ++m)
        for (uint n = 0; n < N; ++n) sums[m][n] = 0.0f;
    for (uint k = begin + lane; k < begin + width; k += 32) {
        for (uint n = 0; n < N; ++n) {
            const float weight = float(w[ulong(n) * K + k]);
            for (uint m = 0; m < M; ++m) sums[m][n] += weight * db_float(x[ulong(m) * K + k]);
        }
    }
    for (uint m = 0; m < M; ++m)
        for (uint n = 0; n < N; ++n) {
            const float total = simd_sum(sums[m][n]);
            if (lane == 0) partials[ulong(partition) * M * N + m * N + n] = total;
        }
}
#define DB_SPLIT_RAW_KERNEL(NAME, WEIGHT) \
kernel void NAME(device const WEIGHT* w [[buffer(0)]], device const ushort* x [[buffer(1)]], \
    device ushort* y [[buffer(2)]], device float* partials [[buffer(3)]], \
    constant uint* dims [[buffer(4)]], uint group [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    db_split_raw<WEIGHT>(w, x, partials, dims, group, lane); \
}
DB_SPLIT_RAW_KERNEL(dense_batch_split_f16, half)
DB_SPLIT_RAW_KERNEL(dense_batch_split_f32, float)
