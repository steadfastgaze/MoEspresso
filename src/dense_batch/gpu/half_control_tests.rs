use super::*;
use crate::dense_batch::half_control_tests::{ADDITIONAL_Q8_BINDINGS, dot, matrix};
use crate::ggml::Codec;
use crate::metal::testing::Guarded;
use half::f16;

fn source() -> String {
    format!("{}\n{}", crate::kquant::METAL_SOURCE, METAL_SOURCE)
}

fn control(metal: &Metal, weight: &DirectWeight, force: bool) -> Result<DenseBatch> {
    let mut op = DenseBatch::new(metal, weight)?;
    if force && op.gguf_half_control.is_none() {
        let name = if op.geometry.wire() == DenseWire::F16 {
            "dense_batch_gguf_f16_half_control"
        } else {
            "dense_batch_gguf_q8_half_control"
        };
        op.gguf_half_control = Some(metal.compile_msl_strict(&source(), name)?);
    }
    Ok(op)
}

fn inputs(rows: usize, k: usize) -> Vec<u16> {
    (0..rows * k)
        .map(|i| bf16::from_f32(((i * 43 % 127) as f32 - 63.0) / 128.0).to_bits())
        .collect()
}

// The test may force the concrete kernels on small ragged shapes, while the
// production selector remains restricted to the listed geometries.
unsafe fn encode_guarded(
    op: &DenseBatch,
    batch: &mut Batch,
    x: &Guarded,
    y: &Guarded,
    partials: &Guarded,
    plan: DenseBatchPlan,
    half: bool,
) -> Result<()> {
    let dims = plan.dimensions()?;
    let pipeline = if half {
        op.gguf_half_control.as_ref().unwrap()
    } else {
        &op.project
    };
    // SAFETY: The test allocates each logical extent between guard bytes,
    // uses a checked matmul plan, and retains every bound allocation.
    unsafe {
        batch.dispatch_1d_with_inline(
            pipeline,
            &[
                op.weight.binding(),
                x.binding(),
                y.binding(),
                partials.binding(),
            ],
            &[&dims],
            plan.grid_threads()?,
            128,
        )?;
        if plan.partitions > 1 {
            batch.dispatch_1d_with_inline(
                &op.sum,
                &[partials.binding(), y.binding()],
                &[&dims],
                plan.rows * plan.output,
                128,
            )?;
        }
    }
    Ok(())
}

fn compare_guarded(
    metal: &Metal,
    weight: &DirectWeight,
    rows: usize,
    input: &[u16],
    exact: bool,
) -> Result<Vec<u16>> {
    let op = control(metal, weight, true)?;
    let mut plan = DenseBatchPlan::new(op.geometry, rows)?;
    plan.method = DenseBatchMethod::Matmul;
    let input_bytes: Vec<_> = input.iter().flat_map(|word| word.to_le_bytes()).collect();
    let x = Guarded::with(metal, &input_bytes, 0)?;
    let mut outputs = Vec::new();
    let mut intermediate = Vec::new();
    for half in [false, true] {
        let y = Guarded::new(metal, plan.output_bytes(), 0)?;
        let partials = Guarded::new(metal, plan.scratch_bytes(), 0)?;
        let mut batch = metal.batch()?;
        // SAFETY: Each complete logical input/output/partial span has a disjoint
        // guarded allocation, including the 16-column split-K tail case.
        unsafe { encode_guarded(&op, &mut batch, &x, &y, &partials, plan, half)? };
        assert!(op.weight.binding().buffer.read_bytes(0, &mut []).is_err());
        batch.submit().wait()?;
        outputs.push(y.read()?);
        intermediate.push(partials.read()?);
    }
    if exact {
        assert_eq!(outputs[1], outputs[0]);
        assert_eq!(intermediate[1], intermediate[0]);
    }
    let actual = outputs[1]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect::<Vec<_>>();
    for row in [0, rows / 2, rows - 1] {
        for col in [0, plan.output / 2, plan.output - 1] {
            let (expected, magnitude) = dot(
                weight,
                col,
                &input[row * plan.input..(row + 1) * plan.input],
            );
            let value = bf16::from_bits(actual[row * plan.output + col]).to_f64();
            // Inputs and coefficients retain their values, so the bound covers
            // FP32 product/accumulation, the partition fold and one final BF16
            // rounding.
            let epsilon = (plan.input + plan.partitions + 8) as f64 * f64::from(f32::EPSILON);
            let accumulated = epsilon / (1.0 - epsilon) * magnitude;
            let bound = accumulated + (expected.abs() + accumulated) / 256.0 + 1e-7;
            ensure!(
                value.is_finite() && (value - expected).abs() <= bound,
                "half control FP64 mismatch: rows {rows}, row {row}, col {col}, {value} != {expected}, bound {bound}"
            );
        }
    }
    assert_eq!(x.read()?, input_bytes);
    let binding = op.weight.binding();
    let mut retained = vec![0; weight.bytes.len()];
    binding.buffer.read_bytes(binding.offset, &mut retained)?;
    assert_eq!(retained, weight.bytes);
    Ok(actual)
}

#[test]
fn gguf_half_control_representable_operands_match_exact_shapes_and_f32_path_bits() -> Result<()> {
    let metal = Metal::new()?;
    for (codec, n, k) in [
        (Codec::F16, 320, 10240),
        (Codec::F16, 10240, 320),
        (Codec::Q8_0, 10240, 2560),
        (Codec::Q8_0, 6144, 2560),
        (Codec::Q8_0, 2560, 6144),
        (Codec::Q8_0, 640, 2560),
        (Codec::Q8_0, 2560, 640),
        (Codec::Q8_0, 12288, 2560),
        (Codec::Q8_0, 512, 2560),
    ] {
        let weight = matrix(codec, n, k, true);
        let op = control(&metal, &weight, false)?;
        assert!(op.gguf_half_control.is_some());
        let mut legacy = DenseBatch::from_matrix(op.weight.clone())?;
        legacy.gguf_half_control = None;
        for rows in [63, 64, 65] {
            let input = inputs(rows, k);
            let expected = legacy.run_bf16(&input, rows)?;
            let actual = op.run_bf16(&input, rows)?;
            assert_eq!(actual, expected);
            for row in 0..rows {
                for col in 0..n {
                    let coefficient = if codec == Codec::F16 { 0.5 } else { 0.25 };
                    assert_eq!(
                        actual[row * n + col],
                        bf16::from_f32(
                            bf16::from_bits(input[row * k + col % k]).to_f32() * coefficient
                        )
                        .to_bits()
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn gguf_half_control_ragged_tiles_and_split_tails_match_fp64_with_guards() -> Result<()> {
    let metal = Metal::new()?;
    for codec in [Codec::F16, Codec::Q8_0] {
        for (rows, n, k) in [(65, 65, 96), (2, 9, 320), (65, 33, 320)] {
            let weight = matrix(codec, n, k, false);
            compare_guarded(&metal, &weight, rows, &inputs(rows, k), false)?;
        }
    }
    Ok(())
}

#[test]
fn gguf_half_control_fallback_keeps_overflow_tiny_and_q8_boundary_values() -> Result<()> {
    let metal = Metal::new()?;
    for (value, coefficient) in [
        (65536.0, 0.5),
        (2.0f32.powi(-30), 65504.0),
        (2.0f32.powi(-20) * (1.0 + 1.0 / 128.0), 1.0),
        (1.0, 2.0f32.powi(-24)),
    ] {
        let (rows, n, k) = (65, 65, 96);
        let mut weight = matrix(Codec::F16, n, k, true);
        weight.bytes.fill(0);
        for col in 0..n {
            let offset = (col * k + 32) * 2;
            weight.bytes[offset..offset + 2]
                .copy_from_slice(&f16::from_f32(coefficient).to_le_bytes());
        }
        let mut input = vec![0; rows * k];
        for row in [31, rows - 1] {
            input[row * k + 32] = bf16::from_f32(value).to_bits();
        }
        let actual = compare_guarded(&metal, &weight, rows, &input, true)?;
        let expected =
            bf16::from_f32(bf16::from_f32(value).to_f32() * f16::from_f32(coefficient).to_f32())
                .to_bits();
        for row in 0..rows {
            let expected = if row == 31 || row == rows - 1 {
                expected
            } else {
                0
            };
            assert!(
                actual[row * n..(row + 1) * n]
                    .iter()
                    .all(|&word| word == expected)
            );
        }
    }
    for large in [false, true] {
        let (rows, n, k) = (65, 65, 64);
        let mut weight = matrix(Codec::Q8_0, n, k, true);
        weight.bytes.fill(0);
        for col in 0..n {
            if large && col != n - 1 {
                continue;
            }
            let offset = col * 68;
            let scale = if large { 1024.0 } else { 1.0 + 1.0 / 1024.0 };
            weight.bytes[offset..offset + 2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
            weight.bytes[offset + 2] = 127;
            if !large {
                weight.bytes[offset + 34..offset + 36].copy_from_slice(&f16::ONE.to_le_bytes());
                weight.bytes[offset + 36] = (-127i8) as u8;
            }
        }
        let input = vec![bf16::ONE.to_bits(); rows * k];
        let actual = compare_guarded(&metal, &weight, rows, &input, true)?;
        let expected = if large {
            bf16::from_f32(130048.0).to_bits()
        } else {
            0
        };
        for row in 0..rows {
            for col in 0..n {
                assert_eq!(
                    actual[row * n + col],
                    if !large || col == n - 1 { expected } else { 0 }
                );
            }
        }
    }
    Ok(())
}

#[test]
fn gguf_half_control_retains_storage_and_preserves_nonfinite_contract() -> Result<()> {
    let metal = Metal::new()?;
    let weight = matrix(Codec::F16, 65, 96, true);
    let op = control(&metal, &weight, true)?;
    let mut invalid = inputs(65, 96);
    invalid[0] = bf16::NAN.to_bits();
    assert!(op.run_bf16(&invalid, 65).is_err());
    let input = metal.shared_buffer(65 * 96 * 2)?;
    input.write_bytes(0, &vec![0; input.byte_len()])?;
    let output = Guarded::tail(&metal, 65 * 65 * 2)?;
    let scratch = DenseBatchScratch::new(&metal, 4)?;
    let owner = op.weight.binding().buffer.clone();
    let mut batch = metal.batch()?;
    // SAFETY: Complete zero rows and disjoint retained output/partition storage.
    unsafe { op.encode_rows_into(&mut batch, &input, output.buffer(), 65, &scratch)? };
    assert!(owner.read_bytes(0, &mut []).is_err());
    drop(op);
    drop(weight);
    drop(owner);
    drop(scratch);
    batch.submit().wait()?;
    assert!(output.read()?.iter().all(|&byte| byte == 0));
    Ok(())
}

#[test]
#[ignore = "requires MOESPRESSO_TEST_PACKAGE and exclusive GPU ownership"]
fn selected_real_gguf_half_control_matches_source_coefficients_and_fp64() -> Result<()> {
    let package = crate::package::Package::open(std::env::var("MOESPRESSO_TEST_PACKAGE")?)?;
    let metal = Metal::new()?;
    for module in [
        "layers.0.attention_residual.input_mix_weight_down",
        "layers.0.attention_residual.input_mix_weight_up",
        "layers.0.mixer.module.in_proj_qkv",
        "layers.0.mixer.module.in_proj_z",
        "layers.0.mixer.module.out_proj",
    ] {
        let weight = package.direct_weight(module)?;
        assert!(gguf_half_control_name(DenseGeometry::from_weight(&weight)?).is_some());
        compare_guarded(&metal, &weight, 65, &inputs(65, weight.shape[1]), false)?;
    }
    for (module, _, _) in ADDITIONAL_Q8_BINDINGS {
        let weight = package.direct_weight(module)?;
        compare_guarded(&metal, &weight, 65, &inputs(65, weight.shape[1]), true)?;
    }
    Ok(())
}
