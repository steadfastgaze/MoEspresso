// Batched Qwen residual reads, adapted from MoEspresso and MLX reductions.
// See THIRD-PARTY-NOTICES for retained source licenses.
#include <metal_stdlib>
using namespace metal;

inline float hcb_float(ushort value) { return as_type<float>(uint(value) << 16u); }
inline ushort hcb_word(float value) {
    uint bits = as_type<uint>(value);
    return ushort((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}
inline ushort hcb_sigmoid(ushort value) {
    float x = hcb_float(value);
    ushort e = hcb_word(metal::precise::exp(metal::abs(x)));
    ushort denominator = hcb_word(1.0f + hcb_float(e));
    ushort y = hcb_word(1.0f / hcb_float(denominator));
    return x < 0.0f ? y : hcb_word(1.0f - hcb_float(y));
}

kernel void hc_batch_front(
    const device ushort* down [[buffer(0)]],
    const device ushort* projected_injection [[buffer(1)]],
    device ushort* lowrank [[buffer(2)]],
    device ushort* injection [[buffer(3)]],
    const constant uint* flags [[buffer(4)]],
    uint id [[thread_position_in_grid]]
) {
    ushort scaled = hcb_word(hcb_float(down[id]) * 0.25f);
    lowrank[id] = hcb_word(hcb_float(scaled) * hcb_float(hcb_sigmoid(scaled)));
    uint row = id / 320;
    uint column = id % 320;
    if (flags[1] && column < 4) {
        uint index = row * 4 + column;
        ushort scaled_injection = hcb_word(hcb_float(projected_injection[index]) * 0.25f);
        injection[index] = hcb_word(2.0f * hcb_float(hcb_sigmoid(scaled_injection)));
    }
}

kernel void hc_batch_mix(
    const device ushort* projected [[buffer(0)]],
    const device ushort* normalized [[buffer(1)]],
    device ushort* mixed [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    uint row = id / 2560;
    uint column = id % 2560;
    ushort sum = 0;
    for (uint branch = 0; branch < 4; ++branch) {
        uint index = row * 10240 + branch * 2560 + column;
        ushort product = hcb_word(hcb_float(hcb_sigmoid(projected[index]))
            * hcb_float(normalized[index]));
        sum = hcb_word(hcb_float(sum) + hcb_float(product));
    }
    mixed[id] = hcb_word(hcb_float(sum) * 0.25f);
}
