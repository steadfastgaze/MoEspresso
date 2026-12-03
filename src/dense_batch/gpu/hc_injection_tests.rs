use super::*;
use crate::dense_batch::half_control_tests::{dot, matrix};
use crate::ggml::Codec;
use crate::metal::testing::Guarded;
use half::f16;

fn inputs(rows: usize) -> Vec<u16> {
    (0..rows * 10240)
        .map(|i| bf16::from_f32(((i * 43 % 257) as f32 - 128.0) / 137.0).to_bits())
        .collect()
}

fn compare(
    metal: &Metal,
    weight: &DirectWeight,
    rows: usize,
    input: &[u16],
    offset: usize,
    tail: bool,
) -> Result<Vec<u16>> {
    assert!(input.iter().all(|&v| bf16::from_bits(v).is_finite()));
    let op = DenseBatch::new(metal, weight)?;
    let native = native_hc_injection(op.geometry);
    assert!(native || gguf_hc_injection(op.geometry));
    let source = format!("{}\n{}", crate::kquant::METAL_SOURCE, METAL_SOURCE);
    // Compile the full-column db_gemm for each coefficient wire.
    let dense = metal.compile_msl_strict(
        &source,
        if native {
            "dense_batch_q6_k"
        } else {
            "dense_batch_f16"
        },
    )?;
    let mut plan = DenseBatchPlan::new(op.geometry, rows)?;
    assert_eq!(plan.method, DenseBatchMethod::Matmul);
    if tail {
        if native {
            // Native plans stay unsplit, so splitting the local plan
            // characterizes the shared kernel's split stores and masked K tail
            // without changing production plans.
            plan.partitions = 32;
            plan.partition_width = 320;
        }
        // Exercise the masked 16-column K tail without changing product plans.
        assert!(plan.partitions > 1);
        plan.partition_width -= 16;
    }
    let w = Guarded::with(metal, &weight.bytes, offset)?;
    let packed: Vec<_> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let x = Guarded::with(metal, &packed, offset)?;
    let dims = plan.dimensions()?;
    let mut outputs = Vec::new();
    let mut partials = Vec::new();
    for pipeline in [&dense, &op.project] {
        let y = Guarded::new(metal, plan.output_bytes(), 0)?;
        let scratch = Guarded::new(metal, plan.scratch_bytes(), 0)?;
        let mut batch = metal.batch()?;
        // SAFETY: All declared matrix spans and active split partials are
        // separately guarded, and even offsets preserve scalar ushort alignment.
        unsafe {
            batch.dispatch_1d_with_inline(
                pipeline,
                &[w.binding(), x.binding(), y.binding(), scratch.binding()],
                &[&dims],
                plan.grid_threads()?,
                128,
            )?;
            if plan.partitions > 1 {
                batch.dispatch_1d_with_inline(
                    &op.sum,
                    &[scratch.binding(), y.binding()],
                    &[&dims],
                    rows * 4,
                    128,
                )?;
            }
        }
        assert!(w.binding().buffer.read_bytes(0, &mut []).is_err());
        batch.submit().wait()?;
        outputs.push(y.read()?);
        partials.push(scratch.read()?);
    }
    assert_eq!(
        outputs[0], outputs[1],
        "HC injection BF16 output changed, rows{rows}"
    );
    assert_eq!(
        partials[0], partials[1],
        "HC injection active F32 partial bits changed, rows{rows}"
    );
    let actual: Vec<_> = outputs[1]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect();
    for row in [0, rows / 2, rows - 1] {
        for col in 0..4 {
            let input = &input[row * 10240..(row + 1) * 10240];
            let (expected, magnitude) = if native {
                native_dot(weight, col, input)?
            } else {
                dot(weight, col, input)
            };
            let epsilon = (10240 + plan.partitions + 8) as f64 * f64::from(f32::EPSILON);
            let accumulated = epsilon / (1.0 - epsilon) * magnitude;
            let bound = accumulated + (expected.abs() + accumulated) / 256.0 + 1e-7;
            let value = bf16::from_bits(actual[row * 4 + col]).to_f64();
            ensure!(
                value.is_finite() && (value - expected).abs() <= bound,
                "HC injection FP64 mismatch {value}/{expected} bound{bound}"
            );
        }
    }
    assert_eq!(w.read()?, weight.bytes);
    assert_eq!(x.read()?, packed);
    Ok(actual)
}

/// Scalar Q6_K decoding, independent of the Metal coefficient loader.
fn decode_q6_k(row: &[u8]) -> Vec<f32> {
    let mut decoded = Vec::with_capacity(row.len() / 210 * 256);
    for b in row.as_chunks::<210>().0 {
        let d = f16::from_bits(u16::from_le_bytes([b[208], b[209]])).to_f32();
        decoded.extend((0..256).map(|j| {
            let c = j / 128;
            let g = (j % 128) / 32;
            let lane = j % 32;
            let low = (b[c * 64 + (g % 2) * 32 + lane] >> (4 * (g / 2))) & 15;
            let high = (b[128 + c * 32 + lane] >> (2 * g)) & 3;
            let q = i32::from(low | (high * 16)) - 32;
            let scale = b[192 + c * 8 + 2 * g + lane / 16] as i8;
            (d * f32::from(scale)) * q as f32
        }));
    }
    decoded
}

fn native_dot(weight: &DirectWeight, row: usize, input: &[u16]) -> Result<(f64, f64)> {
    let row_bytes = 10240 / 256 * 210;
    // Native matrix tiles round coefficients to BF16 before the F32 fold.
    let decoded = decode_q6_k(&weight.bytes[row * row_bytes..(row + 1) * row_bytes]);
    Ok(decoded
        .iter()
        .zip(input)
        .fold((0.0, 0.0), |(sum, magnitude), (&weight, &bits)| {
            let product = bf16::from_f32(weight).to_f64() * bf16::from_bits(bits).to_f64();
            (sum + product, magnitude + product.abs())
        }))
}

fn native_weight() -> DirectWeight {
    let mut bytes = Vec::with_capacity(4 * 40 * 210);
    for row in 0..4 {
        for block in 0..40 {
            let mut packed = [0u8; 210];
            for (index, byte) in packed[..192].iter_mut().enumerate() {
                *byte = ((row * 71 + block * 37 + index * 19) % 256) as u8;
            }
            for (index, byte) in packed[192..208].iter_mut().enumerate() {
                *byte = (((row * 43 + block * 17 + index * 29) % 256) as i16 - 128) as i8 as u8;
            }
            let scale = [0.0, 1.0 / 8192.0, -1.0 / 1024.0, 1.003_906_3 / 512.0][(row + block) % 4];
            packed[208..].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
            bytes.extend_from_slice(&packed);
        }
    }
    DirectWeight {
        role: "synthetic native HC injection".into(),
        format: WeightFormat::Q6K,
        shape: vec![4, 10240],
        bytes,
    }
}

#[test]
fn native_hc_injection_matches_dense_partials_and_codec_fp64() -> Result<()> {
    let metal = Metal::new()?;
    let weight = native_weight();
    for rows in [13, 17, 32, 63, 64, 65, 128, 512, 2048] {
        compare(&metal, &weight, rows, &inputs(rows), 0, false)?;
    }
    for (rows, offset) in [(65, 2), (512, 4), (2048, 0)] {
        compare(&metal, &weight, rows, &inputs(rows), offset, true)?;
    }
    let op = DenseBatch::new(&metal, &weight)?;
    let mut dense = DenseBatch::from_matrix(op.weight.clone())?;
    dense.project = metal.compile_msl_strict(
        &format!("{}\n{}", crate::kquant::METAL_SOURCE, METAL_SOURCE),
        "dense_batch_q6_k",
    )?;
    for rows in [1, 2, 3, 10, 12] {
        assert_eq!(
            op.run_bf16(&inputs(rows), rows)?,
            dense.run_bf16(&inputs(rows), rows)?
        );
    }
    Ok(())
}

#[test]
fn gguf_hc_injection_matches_dense_shader_partials_and_fp64() -> Result<()> {
    let metal = Metal::new()?;
    let weight = matrix(Codec::F16, 4, 10240, false);
    for rows in [2, 17, 32, 63, 64, 65, 128, 512, 2048] {
        compare(&metal, &weight, rows, &inputs(rows), 0, false)?;
    }
    for offset in [2, 4] {
        compare(&metal, &weight, 65, &inputs(65), offset, true)?;
    }
    Ok(())
}

#[test]
fn gguf_hc_injection_keeps_finite_extremes_cancellation_and_split_boundaries() -> Result<()> {
    let metal = Metal::new()?;
    for (value, coefficient) in [
        (65536.0, 0.5),
        (2.0f32.powi(-30), 65504.0),
        (bf16::MAX.to_f32(), 2.0f32.powi(-24)),
        (1.0, 2.0f32.powi(-24)),
        (-1.0, -2.0f32.powi(-24)),
    ] {
        for at in [319, 320, 10239] {
            let mut weight = matrix(Codec::F16, 4, 10240, true);
            weight.bytes.fill(0);
            for col in 0..4 {
                let index = (col * 10240 + at) * 2;
                weight.bytes[index..index + 2]
                    .copy_from_slice(&f16::from_f32(coefficient).to_le_bytes());
            }
            let mut input = vec![0; 65 * 10240];
            input[64 * 10240 + at] = bf16::from_f32(value).to_bits();
            let actual = compare(&metal, &weight, 65, &input, 0, false)?;
            let expected = bf16::from_f32(
                bf16::from_f32(value).to_f32() * f16::from_f32(coefficient).to_f32(),
            )
            .to_bits();
            assert!(actual[..64 * 4].iter().all(|&v| v == 0));
            assert!(actual[64 * 4..].iter().all(|&v| v == expected));
        }
    }
    let mut weight = matrix(Codec::F16, 4, 10240, true);
    for (i, pair) in weight.bytes.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        pair.copy_from_slice(
            &f16::from_f32(if i % 4 < 2 { 65504.0 } else { -65504.0 }).to_le_bytes(),
        );
    }
    compare(
        &metal,
        &weight,
        65,
        &vec![bf16::ONE.to_bits(); 65 * 10240],
        0,
        false,
    )?;
    Ok(())
}

#[test]
fn gguf_hc_injection_keeps_single_row_and_retains_encoded_storage() -> Result<()> {
    let metal = Metal::new()?;
    let weight = matrix(Codec::F16, 4, 10240, false);
    let op = DenseBatch::new(&metal, &weight)?;
    let mut dense = DenseBatch::from_matrix(op.weight.clone())?;
    dense.project = metal.compile_msl_strict(
        &format!("{}\n{}", crate::kquant::METAL_SOURCE, METAL_SOURCE),
        "dense_batch_f16",
    )?;
    assert_eq!(op.run_bf16(&inputs(1), 1)?, dense.run_bf16(&inputs(1), 1)?);
    let plan = DenseBatchPlan::new(op.geometry, 65)?;
    let x = metal.shared_buffer(plan.input_bytes())?;
    x.write_bytes(0, &vec![0; plan.input_bytes()])?;
    let y = Guarded::tail(&metal, plan.output_bytes())?;
    let scratch = DenseBatchScratch::new(&metal, plan.scratch_bytes())?;
    let owner = op.weight.binding().buffer.clone();
    let mut batch = metal.batch()?;
    // SAFETY: The input holds complete zero rows, the split workspace is exact
    // and the guarded output is disjoint, while the command retains every
    // owner dropped below before completion.
    unsafe {
        op.encode_rows_into(&mut batch, &x, y.buffer(), 65, &scratch)?;
    }
    assert!(owner.read_bytes(0, &mut []).is_err());
    drop(dense);
    drop(op);
    drop(owner);
    drop(weight);
    drop(x);
    drop(scratch);
    batch.submit().wait()?;
    assert!(y.read()?.iter().all(|&v| v == 0));
    Ok(())
}

#[test]
#[ignore = "requires MOESPRESSO_TEST_PACKAGE and exclusive GPU ownership"]
fn selected_real_gguf_hc_injection_matches_dense_shader_and_fp64() -> Result<()> {
    let package = crate::package::Package::open(std::env::var("MOESPRESSO_TEST_PACKAGE")?)?;
    let metal = Metal::new()?;
    for module in [
        "layers.0.attention_residual.block_inject_weight",
        "layers.0.mlp_residual.block_inject_weight",
        "layers.2.attention_residual.block_inject_weight",
    ] {
        let weight = package.direct_weight(module)?;
        assert_eq!(weight.shape, [4, 10240]);
        for rows in [32, 128, 512, 2048] {
            compare(&metal, &weight, rows, &inputs(rows), 0, false)?;
        }
    }
    Ok(())
}
