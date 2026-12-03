// Grouped tiles and block staging adapt ds4.c metal/qwen4.metal (MIT).
// See THIRD-PARTY-NOTICES.
#include <metal_simdgroup_matrix>

typedef half gguf_tile_scalar;
typedef simdgroup_half8x8 gguf_tile_matrix;

// Source-sorted bounded groups already carry original pair indices, and the
// resulting source/start/count tiles have the same layout as FullSchedule.
kernel void mlp_gguf_sorted_tiles(
    device const uint* ids [[buffer(0)]], device const uint* order [[buffer(1)]],
    device uint* schedule [[buffer(2)]], device uint* total [[buffer(3)]],
    device atomic_uint* status [[buffer(4)]], constant uint* dims [[buffer(5)]],
    uint source [[thread_index_in_threadgroup]]) {
    threadgroup uint counts[512], offsets[512];
    const uint n = dims[2];
    uint lo = 0, hi = n;
    while (lo < hi) {
        const uint mid = lo + (hi - lo) / 2;
        const uint pair = order[mid];
        const uint id = pair < dims[1] ? ids[pair] : 512u;
        if (id < source) lo = mid + 1; else hi = mid;
    }
    const uint first = lo;
    hi = n;
    while (lo < hi) {
        const uint mid = lo + (hi - lo) / 2;
        const uint pair = order[mid];
        const uint id = pair < dims[1] ? ids[pair] : 512u;
        if (id <= source) lo = mid + 1; else hi = mid;
    }
    const uint count = lo - first;
    counts[source] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (source == 0) {
        uint tiles = 0, pairs = 0;
        for (uint s = 0; s < 512; ++s) {
            offsets[s] = tiles;
            tiles += (counts[s] + 31) / 32;
            pairs += counts[s];
        }
        total[0] = tiles;
        if (pairs != n) atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < (count + 31) / 32; ++i) {
        const uint tile = offsets[source] + i;
        schedule[tile * 3] = source;
        schedule[tile * 3 + 1] = first + i * 32;
        schedule[tile * 3 + 2] = min(32u, count - i * 32);
    }
}

struct gguf_tile_plan { uint source, first, count, slot; };
inline bool gguf_tile_load(
    device const ulong* addresses, device const uint* slots,
    device const uint* publication, device const uint* schedule, device const uint* total,
    device atomic_uint* status, constant uint* dims, uint tile, uint kind, uint tid,
    thread gguf_tile_plan& plan) {
    if (tile >= total[0]) return false;
    plan.source = schedule[tile * 3];
    plan.first = schedule[tile * 3 + 1];
    plan.count = schedule[tile * 3 + 2];
    if (plan.source >= 512 || plan.count == 0 || plan.count > 32 ||
        plan.first > dims[2] || plan.count > dims[2] - plan.first) {
        if (tid == 0) atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return false;
    }
    plan.slot = slots[plan.source];
    if (plan.slot >= dims[0] || publication[0] != 1 ||
        addresses[plan.slot * 3 + kind] == 0ul ||
        (kind == 0 && addresses[plan.slot * 3 + 1] == 0ul)) {
        if (tid == 0) atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return false;
    }
    return true;
}

inline void gguf_tile_pairs(
    device const uint* ids, device const uint* order, device atomic_uint* status,
    gguf_tile_plan plan, uint pair_count, uint tid, threadgroup uint* pairs) {
    if (tid < 32) {
        uint pair = tid < plan.count ? order[plan.first + tid] : 0xffffffffu;
        if (tid < plan.count && (pair >= pair_count || ids[pair] != plan.source)) {
            atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
            pair = 0xffffffffu;
        }
        pairs[tid] = pair;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void gguf_tile_iq2_16(device const uchar* row, uint b, uint q0,
    device const uchar* tables, threadgroup gguf_tile_scalar* dst) {
    device const uchar* block = row + (b / 8) * 66;
    device const uchar* q = block + 2 + (b % 8) * 8;
    const uint aux = ggml_u32(q + 4);
    const float d = ggml_half(block) * (0.5f + float(aux >> 28)) * 0.25f;
    device const ulong* grids = reinterpret_cast<device const ulong*>(tables);
    for (uint h = 0; h < 2; ++h) {
        const uint quarter = q0 + h;
        const ulong grid = grids[q[quarter]];
        const uint signs = tables[2048 + ((aux >> (7 * quarter)) & 127)];
        for (uint i = 0; i < 8; ++i)
            dst[h * 8 + i] = gguf_tile_scalar(d * float((grid >> (8 * i)) & 255) *
                ((signs >> i) & 1 ? -1.0f : 1.0f));
    }
}

inline void gguf_tile_q2_16(device const uchar* row, uint b, uint q0,
    threadgroup gguf_tile_scalar* dst) {
    const uint sub = (b % 8) * 2 + q0 / 2;
    device const uchar* block = row + (b / 8) * 84;
    const uint scale = block[sub];
    const float d = ggml_half(block + 80) * float(scale & 15);
    const float m = ggml_half(block + 82) * float(scale >> 4);
    device const uchar* q = block + 16 + 32 * (sub / 8) + 16 * (sub & 1);
    const uint shift = ((sub / 2) & 3) * 2;
    // Q2_K rows and blocks are four-byte aligned, without requiring uint4 alignment.
    device const uint* words = reinterpret_cast<device const uint*>(q);
    const uint4 packed = uint4(words[0], words[1], words[2], words[3]);
    for (uint i = 0; i < 16; ++i)
        dst[i] = gguf_tile_scalar(d * float((packed[i >> 2] >> (8 * (i & 3) + shift)) & 3) - m);
}

inline void gguf_tile_q4k_16(device const uchar* row, uint b, uint q0,
    threadgroup gguf_tile_scalar* dst) {
    const uint group = b % 8;
    device const uchar* block = row + (b / 8) * 144;
    const uint2 scale = gguf_q4k_scale_min(block + 4, group);
    const float d = ggml_half(block) * float(scale.x);
    const float m = ggml_half(block + 2) * float(scale.y);
    // Q4_K rows, blocks and quant runs are sixteen-byte aligned.
    const uint4 packed = *reinterpret_cast<device const uint4*>(block + 16 + (group / 2) * 32 + q0 * 8);
    const uint shift = (group % 2) * 4;
    for (uint i = 0; i < 16; ++i)
        dst[i] = gguf_tile_scalar(d * float((packed[i >> 2] >> (8 * (i & 3) + shift)) & 15) - m);
}

inline void gguf_tile_mxfp4_16(device const uchar* row, uint b, uint q0,
    threadgroup gguf_tile_scalar* dst) {
    device const uchar* block = row + b * 17;
    const float d = gguf_e8m0(block[0]);
    // Quarters 0 and 1 hold the low nibbles, 2 and 3 the high nibbles.
    const uint shift = q0 >= 2 ? 4u : 0u;
    for (uint i = 0; i < 16; ++i)
        dst[i] = gguf_tile_scalar(d * gguf_mxfp4_values[(block[1 + i] >> shift) & 15u]);
}

// One layer's packed codecs, chosen by the host as in mlp_gguf.metal.
#ifndef GGUF_EXPERT_Q4
#define GGUF_EXPERT_Q4 0
#endif

inline void gguf_tile_gate_16(device const uchar* weights, uint row, uint b, uint q0,
    device const uchar* tables, threadgroup gguf_tile_scalar* dst) {
#if GGUF_EXPERT_Q4
    gguf_tile_q4k_16(weights + row * 1440, b, q0, dst);
#else
    gguf_tile_iq2_16(weights + row * 660, b, q0, tables, dst);
#endif
}

// Ten steps cover 640 logical inputs. Q2_K rows keep three 256-value blocks,
// including the unused physical tail, while MXFP4 rows hold exactly 640.
inline void gguf_tile_down_16(device const uchar* weights, uint row, uint b, uint q0,
    threadgroup gguf_tile_scalar* dst) {
#if GGUF_EXPERT_Q4
    gguf_tile_mxfp4_16(weights + row * 340, b, q0, dst);
#else
    gguf_tile_q2_16(weights + row * 252, b, q0, dst);
#endif
}

#define GGUF_TILE_BINDINGS \
    device const ushort* input [[buffer(0)]], device const ulong* addresses [[buffer(1)]], \
    device const uint* ids [[buffer(2)]], device const uint* order [[buffer(3)]], \
    device const uint* slots [[buffer(4)]], device float* mid [[buffer(5)]], \
    device float* up [[buffer(6)]], device float* down [[buffer(7)]], \
    device const uchar* tables [[buffer(8)]], device const uint* publication [[buffer(9)]], \
    device atomic_uint* status [[buffer(10)]], device const uint* schedule [[buffer(11)]], \
    device const uint* total [[buffer(12)]], constant uint* dims [[buffer(13)]], \
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]]

template<uint FRAGMENTS>
inline void gguf_tile_mid(
    device const ushort* input, device const uchar* gate, device const uchar* upper,
    device const uchar* tables, device float* mid, device float* up,
    device atomic_uint* status, threadgroup const uint* pairs,
    threadgroup gguf_tile_scalar* Ag, threadgroup gguf_tile_scalar* Au,
    threadgroup gguf_tile_scalar* Bs, threadgroup float Cs[4][2][64],
    uint row0, uint tid, uint sg) {
    simdgroup_float8x8 Cg[4], Cu[4];
    for (uint nt = 0; nt < 4; ++nt) {
        Cg[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cu[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    const uint r = tid / 4, q = tid % 4, tok = tid % 32, kq = tid / 32;
    const uint pair = pairs[tok];
    for (uint kb = 0; kb < 40; ++kb) {
        const uint b = kb * 2 + (q >> 1), quarter = (q & 1) * 2;
        gguf_tile_gate_16(gate, row0 + r, b, quarter, tables, Ag + r * 64 + q * 16);
        gguf_tile_gate_16(upper, row0 + r, b, quarter, tables, Au + r * 64 + q * 16);
        for (uint j = 0; j < 16; j += 4) {
            const uint k = kb * 64 + kq * 16 + j;
            const ushort4 bits = pair != 0xffffffffu
                ? *reinterpret_cast<device const ushort4*>(input + (pair / 10) * 2560 + k)
                : ushort4(0);
            const float4 value = as_type<float4>(uint4(bits) << 16);
            Bs[(kq * 16 + j + 0) * 32 + tok] = gguf_tile_scalar(value.x);
            Bs[(kq * 16 + j + 1) * 32 + tok] = gguf_tile_scalar(value.y);
            Bs[(kq * 16 + j + 2) * 32 + tok] = gguf_tile_scalar(value.z);
            Bs[(kq * 16 + j + 3) * 32 + tok] = gguf_tile_scalar(value.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint sub = 0; sub < 8; ++sub) {
            gguf_tile_matrix ag, au, b;
            simdgroup_load(ag, Ag + sg * 8 * 64 + sub * 8, 64, 0, false);
            simdgroup_load(au, Au + sg * 8 * 64 + sub * 8, 64, 0, false);
#pragma unroll
            for (uint nt = 0; nt < FRAGMENTS; ++nt) {
                simdgroup_load(b, Bs + sub * 8 * 32 + nt * 8, 32, 0, false);
                simdgroup_multiply_accumulate(Cg[nt], ag, b, Cg[nt]);
                simdgroup_multiply_accumulate(Cu[nt], au, b, Cu[nt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint nt = 0; nt < 4; ++nt) {
        simdgroup_store(Cg[nt], Cs[sg][0], 8, 0, false);
        simdgroup_store(Cu[nt], Cs[sg][1], 8, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 256; idx += 128) {
            const uint s = idx / 64, el = idx % 64, t = nt * 8 + el % 8;
            const uint p = pairs[t], row = row0 + s * 8 + el / 8;
            if (p == 0xffffffffu) continue;
            const float g = Cs[s][0][el], u = Cs[s][1][el];
            const float value = (g / (1.0f + exp(-g))) * u;
            if (!isfinite(g) || !isfinite(u) || !isfinite(value))
                atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            mid[p * 640 + row] = value;
            up[p * 640 + row] = u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Each 32-row by 32-pair tile shares decoded weights and gathered activations
// as transient half operands, while mid/up/down storage stays F32.
kernel void mlp_gguf_tile_mid(GGUF_TILE_BINDINGS) {
    gguf_tile_plan plan;
    if (!gguf_tile_load(addresses, slots, publication, schedule, total, status,
        dims, group / 20, 0, tid, plan)) return;
    threadgroup uint pairs[32];
    gguf_tile_pairs(ids, order, status, plan, dims[1], tid, pairs);
    threadgroup gguf_tile_scalar Ag[32 * 64], Au[32 * 64], Bs[64 * 32];
    threadgroup float Cs[4][2][64];
    const uint row0 = (group % 20) * 32;
    device const uchar* gate = reinterpret_cast<device const uchar*>(addresses[plan.slot * 3]);
    device const uchar* upper = reinterpret_cast<device const uchar*>(addresses[plan.slot * 3 + 1]);
    // One uniform choice precedes all K steps; every variant retains all barriers.
    if (plan.count <= 8)
        gguf_tile_mid<1>(input, gate, upper, tables, mid, up, status, pairs, Ag, Au, Bs, Cs, row0, tid, sg);
    else if (plan.count <= 16)
        gguf_tile_mid<2>(input, gate, upper, tables, mid, up, status, pairs, Ag, Au, Bs, Cs, row0, tid, sg);
    else if (plan.count <= 24)
        gguf_tile_mid<3>(input, gate, upper, tables, mid, up, status, pairs, Ag, Au, Bs, Cs, row0, tid, sg);
    else
        gguf_tile_mid<4>(input, gate, upper, tables, mid, up, status, pairs, Ag, Au, Bs, Cs, row0, tid, sg);
}

template<uint FRAGMENTS>
inline void gguf_tile_down(
    device const uchar* weights, device const float* mid, device float* down,
    device atomic_uint* status, threadgroup const uint* pairs,
    threadgroup gguf_tile_scalar* As, threadgroup gguf_tile_scalar* Bs,
    threadgroup float Cs[4][64], uint row0, uint tid, uint sg) {
    simdgroup_float8x8 C[4];
    for (uint nt = 0; nt < 4; ++nt) C[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint r = tid / 4, q = tid % 4, tok = tid % 32, kq = tid / 32;
    const uint pair = pairs[tok];
    for (uint kb = 0; kb < 10; ++kb) {
        gguf_tile_down_16(weights, row0 + r, kb * 2 + (q >> 1), (q & 1) * 2,
            As + r * 64 + q * 16);
        for (uint j = 0; j < 16; j += 4) {
            const uint k = kb * 64 + kq * 16 + j;
            const float4 value = pair != 0xffffffffu
                ? *reinterpret_cast<device const float4*>(mid + pair * 640 + k)
                : float4(0);
            Bs[(kq * 16 + j + 0) * 32 + tok] = gguf_tile_scalar(value.x);
            Bs[(kq * 16 + j + 1) * 32 + tok] = gguf_tile_scalar(value.y);
            Bs[(kq * 16 + j + 2) * 32 + tok] = gguf_tile_scalar(value.z);
            Bs[(kq * 16 + j + 3) * 32 + tok] = gguf_tile_scalar(value.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint sub = 0; sub < 8; ++sub) {
            gguf_tile_matrix a, b;
            simdgroup_load(a, As + sg * 8 * 64 + sub * 8, 64, 0, false);
#pragma unroll
            for (uint nt = 0; nt < FRAGMENTS; ++nt) {
                simdgroup_load(b, Bs + sub * 8 * 32 + nt * 8, 32, 0, false);
                simdgroup_multiply_accumulate(C[nt], a, b, C[nt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint nt = 0; nt < 4; ++nt) {
        simdgroup_store(C[nt], Cs[sg], 8, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 256; idx += 128) {
            const uint s = idx / 64, el = idx % 64, t = nt * 8 + el % 8;
            const uint p = pairs[t], row = row0 + s * 8 + el / 8;
            if (p == 0xffffffffu) continue;
            const float value = Cs[s][el];
            if (!isfinite(value)) atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            down[p * 2560 + row] = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void mlp_gguf_tile_down(GGUF_TILE_BINDINGS) {
    gguf_tile_plan plan;
    if (!gguf_tile_load(addresses, slots, publication, schedule, total, status,
        dims, group / 80, 2, tid, plan)) return;
    threadgroup uint pairs[32];
    gguf_tile_pairs(ids, order, status, plan, dims[1], tid, pairs);
    threadgroup gguf_tile_scalar As[32 * 64], Bs[64 * 32];
    threadgroup float Cs[4][64];
    const uint row0 = (group % 80) * 32;
    device const uchar* weights = reinterpret_cast<device const uchar*>(addresses[plan.slot * 3 + 2]);
    if (plan.count <= 8)
        gguf_tile_down<1>(weights, mid, down, status, pairs, As, Bs, Cs, row0, tid, sg);
    else if (plan.count <= 16)
        gguf_tile_down<2>(weights, mid, down, status, pairs, As, Bs, Cs, row0, tid, sg);
    else if (plan.count <= 24)
        gguf_tile_down<3>(weights, mid, down, status, pairs, As, Bs, Cs, row0, tid, sg);
    else
        gguf_tile_down<4>(weights, mid, down, status, pairs, As, Bs, Cs, row0, tid, sg);
}
