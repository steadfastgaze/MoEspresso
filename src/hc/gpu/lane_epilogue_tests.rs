use super::*;
use crate::metal::testing::Guarded;
use half::f16;

const SIGMOID_REFERENCE: &str = r#"
kernel void serial_sigmoid_words(device ushort* output [[buffer(0)]],
    constant uint& rotation [[buffer(1)]], uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (lane == 0) {
        for (uint branch = 0; branch < 4; ++branch) {
            const uint word = (group * 4 + branch + rotation) & 65535;
            output[word] = hc_sigmoid(ushort(word));
        }
    }
}
kernel void parallel_sigmoid_words(device ushort* output [[buffer(0)]],
    constant uint& rotation [[buffer(1)]], uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (lane < 4) {
        const uint word = (group * 4 + lane + rotation) & 65535;
        output[word] = hc_sigmoid(ushort(word));
    }
}
"#;

fn values(count: usize, seed: usize) -> Vec<u8> {
    (0..count)
        .flat_map(|i| {
            bf16::from_f32(((i * 37 + seed) % 127) as f32 / 128.0 - 0.5)
                .to_bits()
                .to_le_bytes()
        })
        .collect()
}

#[test]
fn all_bf16_sigmoids_match_serial_lane_reference() -> Result<()> {
    let metal = Metal::new()?;
    let source = format!("{SOURCE}\n{SIGMOID_REFERENCE}");
    let serial = metal.compile_msl_strict(&source, "serial_sigmoid_words")?;
    let parallel = metal.compile_msl_strict(&source, "parallel_sigmoid_words")?;
    let reference = Guarded::with(&metal, &vec![0; 65536 * 2], 0)?;
    let actual = Guarded::with(&metal, &vec![0; 65536 * 2], 0)?;
    // Each BF16 bit pattern is evaluated in every active lane, including all
    // signed zeros, subnormals, infinities and NaN payloads.
    for rotation in 0u32..4 {
        let mut batch = metal.batch()?;
        for (pipeline, output) in [(&serial, &reference), (&parallel, &actual)] {
            // SAFETY: The exact grid covers all words once; guards surround each output.
            unsafe {
                batch.dispatch_1d_with_inline(
                    pipeline,
                    &[output.binding()],
                    &[&rotation.to_le_bytes()],
                    (65536 / 4) * 32,
                    32,
                )?;
            }
        }
        batch.submit().wait()?;
        assert_eq!(actual.read()?, reference.read()?, "rotation {rotation}");
    }
    Ok(())
}

fn synthetic_up() -> DirectWeight {
    let scales = [0u16, 0x8000, 1, 0x0400, 0x1801, 0xa001, 0x2800];
    let mut bytes = Vec::with_capacity(EXPANDED * LOWRANK / 32 * 34);
    for block in 0..EXPANDED * LOWRANK / 32 {
        bytes.extend_from_slice(&scales[block % scales.len()].to_le_bytes());
        bytes.extend((0..32).map(|i| ((block * 53 + i * 97) % 256) as u8));
    }
    DirectWeight {
        role: "synthetic native HC up".into(),
        format: WeightFormat::Q8_0,
        shape: vec![EXPANDED, LOWRANK],
        bytes,
    }
}

fn check_epilogue(metal: &Metal, weight: &DirectWeight) -> Result<()> {
    ensure!(weight.format == WeightFormat::Q8_0 && weight.shape == [EXPANDED, LOWRANK]);
    let epilogue = metal.compile_msl_strict(SOURCE, "hc_epilogue")?;
    let x_bytes = values(LOWRANK, 11);
    let x_words: Vec<_> = x_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    let projection = DenseMatvec::new(metal, weight)?.run_f32(metal, &x_words)?;
    // Independent scalar block addressing and F64 dot products check every row,
    // including Q8's final 64-value tail and each branch's last channel.
    for (row, &actual) in projection.iter().enumerate() {
        let (mut sum, mut magnitude) = (0.0f64, 0.0f64);
        for (column, &word) in x_words.iter().enumerate() {
            let start = (row * (LOWRANK / 32) + column / 32) * 34;
            let scale = f16::from_le_bytes(weight.bytes[start..start + 2].try_into()?).to_f64();
            let quant = weight.bytes[start + 2 + column % 32] as i8;
            let term = scale * f64::from(quant) * bf16::from_bits(word).to_f64();
            sum += term;
            magnitude += term.abs();
        }
        assert!((f64::from(actual) - sum).abs() <= 5e-6 * magnitude + 1e-6);
    }
    let expected_up: Vec<_> = projection
        .iter()
        .flat_map(|&x| bf16::from_f32(x).to_bits().to_le_bytes())
        .collect();
    let x = Guarded::with(metal, &x_bytes, 0)?;
    let weights = Guarded::with(metal, &weight.bytes, 0)?;
    let up = Guarded::with(metal, &vec![0; EXPANDED * 2], 0)?;
    let mixed = Guarded::with(metal, &vec![0; WIDTH * 2], 0)?;
    for pattern in 0..3 {
        let mut before = values(EXPANDED, 23);
        if pattern != 0 {
            let words: &[u16] = if pattern == 1 {
                &[
                    0x7f7f, 0xff7f, 0x0001, 0x8001, 0x0000, 0x8000, 0x3f80, 0xbf80,
                ]
            } else {
                &[
                    0x7f80, 0xff80, 0x7fc1, 0x7f81, 0xffc1, 0xff81, 0x3f80, 0xbf80,
                ]
            };
            before = (0..EXPANDED)
                .flat_map(|i| words[(i / WIDTH + i) % words.len()].to_le_bytes())
                .collect();
        }
        let normalized = Guarded::with(metal, &before, 0)?;
        let mut batch = metal.batch()?;
        // SAFETY: All fixed native HC spans include guards and are disjoint.
        unsafe {
            batch.dispatch_1d(
                &epilogue,
                &[
                    x.binding(),
                    weights.binding(),
                    normalized.binding(),
                    mixed.binding(),
                    up.binding(),
                ],
                (WIDTH / 2) * 64,
                64,
            )?;
        }
        assert!(normalized.binding().buffer.write_bytes(0, &[0; 2]).is_err());
        batch.submit().wait()?;
        assert_eq!(up.read()?, expected_up);
        mixed.read()?;
        assert_eq!(normalized.read()?, before);
        assert_eq!(x.read()?, x_bytes);
        assert_eq!(weights.read()?, weight.bytes);
    }
    Ok(())
}

#[test]
fn native_epilogue_matches_independent_q8_reference() -> Result<()> {
    check_epilogue(&Metal::new()?, &synthetic_up())
}
