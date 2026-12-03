// Qwen route accumulation and the shared expert slot of the routed dispatches
// adapt ds4.c metal/qwen4.metal (MIT). See THIRD-PARTY-NOTICES.
// This source is compiled after ggml_projection.metal, kquant.metal and mlp.metal.

// One Q2_K down row group: ten routes of 2560 rows over 640 FP32 inputs.
inline void gguf_expert_dot(
    device const uchar* x, device const ulong* addresses, device const uint* slots,
    device float* y, device const uint* publication,
    device atomic_uint* status, uint capacity, uint kind, uint group, uint sg, uint lane) {
    const uint width = 2560u;
    const uint position = group / (width / 8);
    const uint row0 = (group % (width / 8)) * 8 + sg * 4;
    const uint slot = publication[0] == 1u ? slots[position] : capacity;
    if (slot >= capacity) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
            for (uint r = 0; r < 4; ++r) y[position * width + row0 + r] = 0.0f;
        }
        return;
    }
    const ulong address = addresses[slot * 3 + kind];
    if (address == 0ul) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
            for (uint r = 0; r < 4; ++r) y[position * width + row0 + r] = 0.0f;
        }
        return;
    }
    device const uchar* w = reinterpret_cast<device const uchar*>(address);
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    device const float* xv = reinterpret_cast<device const float*>(x) + position * 640;
    for (uint g = lane; g < 40; g += 32) {
        float values[16];
        float sumx = 0.0f;
        for (uint i = 0; i < 16; ++i) { values[i] = xv[g * 16 + i]; sumx += values[i]; }
        const uint sub = g % 16;
        const uint qbase = 32 * (sub / 8) + 16 * (sub % 2);
        const uint shift = 2 * ((sub / 2) % 4);
        for (uint r = 0; r < 4; ++r) {
            device const uchar* b = w + ulong(row0 + r) * 252 + ulong(g / 16) * 84;
            float sumq = 0.0f;
            for (uint i = 0; i < 16; ++i) sumq += values[i] * float((b[16 + qbase + i] >> shift) & 3);
            const uint scale = b[sub];
            sums[r] += (ggml_half(b + 80) * float(scale & 15)) * sumq
                - (ggml_half(b + 82) * float(scale >> 4)) * sumx;
        }
    }
    for (uint r = 0; r < 4; ++r) {
        const float total = simd_sum(sums[r]);
        if (lane == 0) {
            if ((as_type<uint>(total) & 0x7f800000u) == 0x7f800000u)
                atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            y[position * width + row0 + r] = total;
        }
    }
}

kernel void gguf_expert_down(device const uchar* x [[buffer(0)]], device const ulong* addresses [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device float* y [[buffer(3)]],
    device const uchar* tables [[buffer(4)]], device const uint* publication [[buffer(5)]],
    device atomic_uint* status [[buffer(6)]], constant uint& capacity [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    gguf_expert_dot(x, addresses, slots, y, publication, status, capacity, 2u, group, sg, lane);
}

#define GGUF_GATE_UP_PARAMS \
    device const ushort* x, device const ulong* addresses, device const uint* slots, \
    device float* gate, device float* up, device float* activation, device const uchar* tables, \
    device const uint* publication, device atomic_uint* status, uint capacity, \
    uint group, uint sg, uint lane
#define GGUF_DOWN_PARAMS \
    device const uchar* x, device const ulong* addresses, device const uint* slots, \
    device float* y, device const uchar* tables, device const uint* publication, \
    device atomic_uint* status, uint capacity, uint group, uint sg, uint lane

inline void gguf_gate_up_iq2(GGUF_GATE_UP_PARAMS) {
    const uint position = group / 80;
    const uint row0 = (group % 80) * 8 + sg * 4;
    const uint slot = publication[0] == 1u ? slots[position] : capacity;
    ulong gate_address = 0ul;
    ulong up_address = 0ul;
    if (slot < capacity) {
        gate_address = addresses[slot * 3];
        up_address = addresses[slot * 3 + 1];
    }
    if (gate_address == 0ul || up_address == 0ul) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
            for (uint r = 0; r < 4; ++r) {
                const uint index = position * 640 + row0 + r;
                gate[index] = 0.0f;
                up[index] = 0.0f;
                activation[index] = 0.0f;
            }
        }
        return;
    }
    device const uchar* wg = reinterpret_cast<device const uchar*>(gate_address);
    device const uchar* wu = reinterpret_cast<device const uchar*>(up_address);
    float sums_gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sums_up[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    gguf_gate_up_iq2_fold(x, wg, wu, tables, row0, lane, sums_gate, sums_up);
    for (uint r = 0; r < 4; ++r) {
        const float g = simd_sum(sums_gate[r]);
        const float u = simd_sum(sums_up[r]);
        if (lane == 0) {
            const float value = (g / (1.0f + exp(-g))) * u;
            if ((as_type<uint>(g) & 0x7f800000u) == 0x7f800000u
                || (as_type<uint>(u) & 0x7f800000u) == 0x7f800000u
                || (as_type<uint>(value) & 0x7f800000u) == 0x7f800000u)
                atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            const uint index = position * 640 + row0 + r;
            gate[index] = g;
            up[index] = u;
            activation[index] = value;
        }
    }
}

// Q4_K gate/up experts.

inline void gguf_gate_up_q4k(GGUF_GATE_UP_PARAMS) {
    const uint position = group / 80;
    const uint row0 = (group % 80) * 8 + sg * 4;
    const uint slot = publication[0] == 1u ? slots[position] : capacity;
    ulong gate_address = 0ul;
    ulong up_address = 0ul;
    if (slot < capacity) {
        gate_address = addresses[slot * 3];
        up_address = addresses[slot * 3 + 1];
    }
    if (gate_address == 0ul || up_address == 0ul) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
            for (uint r = 0; r < 4; ++r) {
                const uint index = position * 640 + row0 + r;
                gate[index] = 0.0f;
                up[index] = 0.0f;
                activation[index] = 0.0f;
            }
        }
        return;
    }
    device const uchar* wg = reinterpret_cast<device const uchar*>(gate_address);
    device const uchar* wu = reinterpret_cast<device const uchar*>(up_address);
    float sums_gate[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sums_up[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    gguf_gate_up_q4k_fold(x, wg, wu, row0, lane, sums_gate, sums_up);
    for (uint r = 0; r < 4; ++r) {
        const float g = simd_sum(sums_gate[r]);
        const float u = simd_sum(sums_up[r]);
        if (lane == 0) {
            const float value = (g / (1.0f + exp(-g))) * u;
            if ((as_type<uint>(value) & 0x7f800000u) == 0x7f800000u)
                atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            const uint index = position * 640 + row0 + r;
            gate[index] = g;
            up[index] = u;
            activation[index] = value;
        }
    }
}

// MXFP4 down rows of 340 bytes, one E8M0 scale per 32 values.

inline void gguf_down_mxfp4(GGUF_DOWN_PARAMS) {
    const uint position = group / 320;
    const uint row0 = (group % 320) * 8 + sg * 4;
    const uint slot = publication[0] == 1u ? slots[position] : capacity;
    const ulong address = slot < capacity ? addresses[slot * 3 + 2] : 0ul;
    if (address == 0ul) {
        if (lane == 0) {
            atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
            for (uint r = 0; r < 4; ++r) y[position * 2560 + row0 + r] = 0.0f;
        }
        return;
    }
    device const uchar* w = reinterpret_cast<device const uchar*>(address);
    device const float* xv = reinterpret_cast<device const float*>(x) + position * 640;
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // Four blocks run side by side, eight lanes each, so every lane works and
    // the activation reads coalesce.
    const uint stream = lane / 8, pair = lane % 8;
    for (uint block = stream; block < 20; block += 4) {
        device const float* y = xv + block * 32 + pair * 2;
        const float y0 = y[0], y1 = y[1], y16 = y[16], y17 = y[17];
        for (uint r = 0; r < 4; ++r) {
            device const uchar* b = w + ulong(row0 + r) * 340 + ulong(block) * 17;
            sums[r] += gguf_mxfp4_pair_dot(b, pair, y0, y1, y16, y17);
        }
    }
    for (uint r = 0; r < 4; ++r) {
        const float total = simd_sum(sums[r]);
        if (lane == 0) {
            if ((as_type<uint>(total) & 0x7f800000u) == 0x7f800000u)
                atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            y[position * 2560 + row0 + r] = total;
        }
    }
}

inline void gguf_down_q2k(GGUF_DOWN_PARAMS) {
    gguf_expert_dot(x, addresses, slots, y, publication, status, capacity, 2u, group, sg, lane);
}

// The shared expert joins the routed dispatches as their first threadgroups,
// which carry the most bytes. Its Q8_0 rows keep the arithmetic of the dense
// projections in kquant.metal and the BF16 boundaries of mlp.metal, so the
// layer output equals the separate shared branch bit for bit.
#define GGUF_SHARED_GATE_UP_GROUPS 80u
#define GGUF_SHARED_DOWN_GROUPS 320u

inline void gguf_shared_gate_up(device const ushort* x, device const uchar* gate,
    device const uchar* up, device ushort* activation, uint group, uint sg, uint lane) {
    const uint row0 = group * 8 + sg * 4;
    for (uint r = 0; r < 4; ++r) {
        const ulong offset = ulong(row0 + r) * (2560 / 32 * 34);
        const float g = kq_q8_row_dot(gate + offset, x, 2560, lane);
        const float u = kq_q8_row_dot(up + offset, x, 2560, lane);
        if (lane == 0) activation[row0 + r] = mlp_shared_activation(kq_to_bf16(g), kq_to_bf16(u));
    }
}

#define GGUF_GATE_UP_KERNELS(NAME, BODY) \
kernel void NAME(device const ushort* x [[buffer(0)]], device const ulong* addresses [[buffer(1)]], \
    device const uint* slots [[buffer(2)]], device float* gate [[buffer(3)]], \
    device float* up [[buffer(4)]], device float* activation [[buffer(5)]], \
    device const uchar* tables [[buffer(6)]], device const uint* publication [[buffer(7)]], \
    device atomic_uint* status [[buffer(8)]], constant uint& capacity [[buffer(9)]], \
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    BODY(x, addresses, slots, gate, up, activation, tables, publication, status, capacity, group, sg, lane); \
} \
kernel void NAME##_shared(device const ushort* x [[buffer(0)]], device const ulong* addresses [[buffer(1)]], \
    device const uint* slots [[buffer(2)]], device float* gate [[buffer(3)]], \
    device float* up [[buffer(4)]], device float* activation [[buffer(5)]], \
    device const uchar* tables [[buffer(6)]], device const uint* publication [[buffer(7)]], \
    device atomic_uint* status [[buffer(8)]], device const uchar* shared_gate [[buffer(9)]], \
    device const uchar* shared_up [[buffer(10)]], device ushort* shared_activation [[buffer(11)]], \
    constant uint& capacity [[buffer(12)]], \
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    if (group < GGUF_SHARED_GATE_UP_GROUPS) \
        gguf_shared_gate_up(x, shared_gate, shared_up, shared_activation, group, sg, lane); \
    else BODY(x, addresses, slots, gate, up, activation, tables, publication, status, capacity, \
        group - GGUF_SHARED_GATE_UP_GROUPS, sg, lane); \
}
GGUF_GATE_UP_KERNELS(gguf_expert_gate_up_silu, gguf_gate_up_iq2)
GGUF_GATE_UP_KERNELS(gguf_expert_gate_up_silu_q4k, gguf_gate_up_q4k)

kernel void gguf_expert_down_mxfp4(
    device const uchar* x [[buffer(0)]], device const ulong* addresses [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device float* y [[buffer(3)]],
    device const uchar* tables [[buffer(4)]], device const uint* publication [[buffer(5)]],
    device atomic_uint* status [[buffer(6)]], constant uint& capacity [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    gguf_down_mxfp4(x, addresses, slots, y, tables, publication, status, capacity, group, sg, lane);
}

#define GGUF_SHARED_DOWN_KERNEL(NAME, BODY) \
kernel void NAME(device const uchar* x [[buffer(0)]], device const ulong* addresses [[buffer(1)]], \
    device const uint* slots [[buffer(2)]], device float* y [[buffer(3)]], \
    device const uchar* tables [[buffer(4)]], device const uint* publication [[buffer(5)]], \
    device atomic_uint* status [[buffer(6)]], device const uchar* shared_down [[buffer(7)]], \
    device const ushort* shared_activation [[buffer(8)]], device uchar* shared_output [[buffer(9)]], \
    constant uint& capacity [[buffer(10)]], \
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    if (group < GGUF_SHARED_DOWN_GROUPS) \
        kq_q8_matvec<false>(shared_down, shared_activation, shared_output, 640, 2560, group, sg, lane); \
    else BODY(x, addresses, slots, y, tables, publication, status, capacity, \
        group - GGUF_SHARED_DOWN_GROUPS, sg, lane); \
}
GGUF_SHARED_DOWN_KERNEL(gguf_expert_down_shared, gguf_down_q2k)
GGUF_SHARED_DOWN_KERNEL(gguf_expert_down_mxfp4_shared, gguf_down_mxfp4)

inline ushort gguf_routed_sum(device const float* down, device const ushort* scores,
    device const uint* order, device atomic_uint* status, uint col) {
    uint positions[10];
    uint seen = 0u;
    bool valid = true;
    for (uint position = 0; position < 10; ++position) {
        const uint route = order[position];
        if (route >= 10u || (seen & (1u << route))) valid = false;
        else { seen |= 1u << route; positions[route] = position; }
    }
    float total = 0.0f;
    // Selectors are sorted by source for physical loading, so their permutation
    // is inverted to keep accumulation in the router's original top-k order.
    if (valid) {
        for (uint route = 0; route < 10; ++route) {
            const uint position = positions[route];
            total += as_type<float>(uint(scores[position]) << 16) * down[position * 2560 + col];
        }
    } else atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
    if ((as_type<uint>(total) & 0x7f800000u) == 0x7f800000u)
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    if (atomic_load_explicit(status, memory_order_relaxed) != 0u) total = as_type<float>(0x7fc00000u);
    const uint bits = as_type<uint>(total);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

kernel void gguf_expert_reduce(device const float* down [[buffer(0)]], device const ushort* scores [[buffer(1)]],
    device const uint* order [[buffer(2)]], device ushort* output [[buffer(3)]], device atomic_uint* status [[buffer(4)]],
    uint col [[thread_position_in_grid]]) {
    output[col] = gguf_routed_sum(down, scores, order, status, col);
}

// The layer output: the routed BF16 sum plus the gated shared product, as
// qwen4_shared_finish adds them.
kernel void gguf_expert_reduce_shared(device const float* down [[buffer(0)]], device const ushort* scores [[buffer(1)]],
    device const uint* order [[buffer(2)]], device ushort* output [[buffer(3)]], device atomic_uint* status [[buffer(4)]],
    device const ushort* shared_down [[buffer(5)]], device const ushort* gate_logit [[buffer(6)]],
    uint col [[thread_position_in_grid]]) {
    const ushort routed = gguf_routed_sum(down, scores, order, status, col);
    output[col] = mlp_bf16_add(routed, mlp_shared_product(shared_down[col], gate_logit[0]));
}
