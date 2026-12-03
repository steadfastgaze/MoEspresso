use super::*;
use crate::dense_batch::half_control_tests::{
    ADDITIONAL_Q8_BINDINGS, ADDITIONAL_Q8_SHAPES, dot, matrix,
};
use crate::ggml::Codec;
use crate::metal::testing::Guarded;
use half::f16;

fn source() -> String {
    format!(
        "{}\n{}\nDB_GGUF_HALF_VECTOR(dense_batch_f16_float_tile_reference, 3, float)",
        crate::kquant::METAL_SOURCE,
        METAL_SOURCE
    )
}

fn inputs(rows: usize, k: usize) -> Vec<u16> {
    (0..rows * k)
        .map(|i| bf16::from_f32(((i * 43 % 257) as f32 - 128.0) / 137.0).to_bits())
        .collect()
}

fn compare(
    metal: &Metal,
    weight: &DirectWeight,
    rows: usize,
    input: &[u16],
    weight_delta: usize,
    input_delta: usize,
    force: bool,
) -> Result<Vec<u16>> {
    compare_impl(
        metal,
        weight,
        rows,
        input,
        (weight_delta, input_delta),
        force,
        false,
    )
}

fn compare_impl(
    metal: &Metal,
    weight: &DirectWeight,
    rows: usize,
    input: &[u16],
    offsets: (usize, usize),
    force: bool,
    float_reference: bool,
) -> Result<Vec<u16>> {
    let (weight_delta, input_delta) = offsets;
    let mut op = DenseBatch::new(metal, weight)?;
    if force && op.gguf_half_control.is_none() {
        let name = if op.geometry.wire() == DenseWire::F16 {
            "dense_batch_gguf_f16_half_control"
        } else {
            "dense_batch_gguf_q8_half_control"
        };
        op.gguf_half_control = Some(metal.compile_msl_strict(&source(), name)?);
        op.gguf_half_vector = Some(metal.compile_msl_strict(&source(), &format!("{name}_vector"))?);
    }
    let mut plan = DenseBatchPlan::new(op.geometry, rows)?;
    if force {
        plan.method = DenseBatchMethod::Matmul;
    }
    let weights = Guarded::with(metal, &weight.bytes, weight_delta)?;
    let packed: Vec<_> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let x = Guarded::with(metal, &packed, input_delta)?;
    let dimensions = plan.dimensions()?;
    let compare_float_tiles = float_reference
        || (op.geometry.wire() == DenseWire::Q8_0
            && ADDITIONAL_Q8_SHAPES.contains(&(plan.output, plan.input))
            && rows >= 64);
    let float_tile_reference = if op.geometry.wire() == DenseWire::F16
        && weight_delta.is_multiple_of(8)
        && input_delta == 0
        && (rows >= 64 || force)
    {
        Some(metal.compile_msl_strict(&source(), "dense_batch_f16_float_tile_reference")?)
    } else {
        None
    };
    let mut outputs = Vec::new();
    let mut partials = Vec::new();
    for variant in
        0..2 + usize::from(compare_float_tiles) + usize::from(float_tile_reference.is_some())
    {
        let y = Guarded::new(metal, plan.output_bytes(), 0)?;
        let scratch = Guarded::new(metal, plan.scratch_bytes(), 0)?;
        let pipeline = if variant == 0 {
            if rows < 64 && !force {
                &op.project
            } else {
                op.gguf_half_control.as_ref().unwrap()
            }
        } else if variant >= 2 {
            if let (2, Some(reference)) = (variant, float_tile_reference.as_ref()) {
                // The F16 float-tile reference keeps weights as float in threadgroup memory.
                reference
            } else {
                // Float fragments retain every source operand value.
                &op.project
            }
        } else if force && gguf_half_control_name(op.geometry).is_none() {
            // Concrete ragged/tail fixtures do not broaden selection.
            assert!(weight_delta == 0 && input_delta == 0);
            op.gguf_half_vector.as_ref().unwrap()
        } else {
            let selected = op.matmul_pipeline(plan, weights.binding(), x.binding())?;
            let expected = if rows < 64 {
                &op.project
            } else if input_delta == 0
                && (if op.geometry.wire() == DenseWire::F16 {
                    weight_delta.is_multiple_of(8)
                } else {
                    weight_delta.is_multiple_of(2)
                })
            {
                op.gguf_half_vector.as_ref().unwrap()
            } else {
                op.gguf_half_control.as_ref().unwrap()
            };
            assert!(
                std::ptr::eq(selected, expected),
                "actual binding alignment selected wrong pipeline"
            );
            selected
        };
        let mut batch = metal.batch()?;
        // SAFETY: Complete independently guarded spans, actual pointer alignment
        // checked above, stable source bytes and the checked tile plan.
        unsafe {
            batch.dispatch_1d_with_inline(
                pipeline,
                &[
                    weights.binding(),
                    x.binding(),
                    y.binding(),
                    scratch.binding(),
                ],
                &[&dimensions],
                plan.grid_threads()?,
                128,
            )?;
            if plan.partitions > 1 {
                batch.dispatch_1d_with_inline(
                    &op.sum,
                    &[scratch.binding(), y.binding()],
                    &[&dimensions],
                    rows * plan.output,
                    128,
                )?;
            }
        }
        assert!(weights.binding().buffer.read_bytes(0, &mut []).is_err());
        batch.submit().wait()?;
        outputs.push(y.read()?);
        partials.push(scratch.read()?);
    }
    for variant in 1..outputs.len() {
        assert_eq!(
            outputs[0], outputs[variant],
            "scalar/vector/previous-reference output differs at{}x{} rows{rows}, offsets{weight_delta}/{input_delta}, variant{variant}",
            plan.output, plan.input
        );
        assert_eq!(
            partials[0], partials[variant],
            "scalar/vector/previous-reference F32 partials differ, variant{variant}"
        );
    }
    let actual: Vec<_> = outputs[1]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect();
    for row in [0, rows / 2, rows - 1] {
        for col in [0, plan.output / 2, plan.output - 1] {
            let (expected, magnitude) = dot(
                weight,
                col,
                &input[row * plan.input..(row + 1) * plan.input],
            );
            let value = bf16::from_bits(actual[row * plan.output + col]).to_f64();
            if !expected.is_finite() {
                assert_eq!(value.is_nan(), expected.is_nan());
                assert_eq!(value.is_infinite(), expected.is_infinite());
                if expected.is_infinite() {
                    assert_eq!(value.is_sign_negative(), expected.is_sign_negative());
                }
                continue;
            }
            let epsilon = (plan.input + plan.partitions + 8) as f64 * f64::from(f32::EPSILON);
            let accumulated = epsilon / (1.0 - epsilon) * magnitude;
            let bound = accumulated + (expected.abs() + accumulated) / 256.0 + 1e-7;
            ensure!(
                value.is_finite() && (value - expected).abs() <= bound,
                "independent FP64 mismatch {value}/{expected} bound{bound}"
            );
        }
    }
    assert_eq!(weights.read()?, weight.bytes);
    assert_eq!(x.read()?, packed);
    Ok(actual)
}

#[test]
fn gguf_dense_vector_staging_matches_scalar_bits_and_fp64_on_all_shapes() -> Result<()> {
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
        let weight = matrix(codec, n, k, false);
        for rows in [63, 64, 65, 128, 512] {
            compare(&metal, &weight, rows, &inputs(rows, k), 0, 0, false)?;
        }
    }
    for codec in [Codec::F16, Codec::Q8_0] {
        for (rows, n, k) in [(65, 65, 96), (2, 9, 320), (65, 33, 320)] {
            compare(
                &metal,
                &matrix(codec, n, k, false),
                rows,
                &inputs(rows, k),
                0,
                0,
                true,
            )?;
        }
    }
    Ok(())
}

#[test]
fn gguf_dense_vector_staging_uses_scalar_for_misalignment_and_rejects_bad_spans() -> Result<()> {
    let metal = Metal::new()?;
    for (codec, n, k) in [
        (Codec::F16, 320, 10240),
        (Codec::Q8_0, 2560, 6144),
        (Codec::Q8_0, 640, 2560),
        (Codec::Q8_0, 2560, 640),
        (Codec::Q8_0, 12288, 2560),
        (Codec::Q8_0, 512, 2560),
    ] {
        let weight = matrix(codec, n, k, false);
        let input = inputs(65, k);
        for (wo, xo) in [(0, 2), (0, 4), (2, 0), (4, 0), (2, 4)] {
            compare(&metal, &weight, 65, &input, wo, xo, false)?;
        }
        if codec == Codec::Q8_0 {
            compare(&metal, &weight, 65, &input, 1, 0, false)?;
        }
        let op = DenseBatch::new(&metal, &weight)?;
        let plan = DenseBatchPlan::new(op.geometry, 65)?;
        let short_x = metal.shared_buffer(plan.input_bytes())?;
        let error = op
            .matmul_pipeline(
                plan,
                op.weight.binding(),
                Binding {
                    buffer: &short_x,
                    offset: 2,
                },
            )
            .err()
            .context("misaligned invalid input span accepted")?;
        assert!(error.to_string().contains("span exceeds allocation"));
        let valid_misaligned = Guarded::new(&metal, plan.input_bytes(), 2)?;
        let wb = op.weight.binding();
        let error = op
            .matmul_pipeline(
                plan,
                Binding {
                    buffer: wb.buffer,
                    offset: 1,
                },
                valid_misaligned.binding(),
            )
            .err()
            .context("bad weight span hidden by scalar fallback")?;
        assert!(error.to_string().contains("span exceeds allocation"));
    }
    Ok(())
}

#[test]
fn gguf_dense_vector_staging_keeps_each_component_vote_and_q8_rounding() -> Result<()> {
    let metal = Metal::new()?;
    for component in 0..4 {
        for (value, coefficient) in [
            (65536.0, 0.5),
            (2.0f32.powi(-30), 65504.0),
            (2.0f32.powi(-20) * (1.0 + 1.0 / 128.0), 1.0),
            (1.0, 2.0f32.powi(-24)),
        ] {
            let mut weight = matrix(Codec::F16, 65, 96, true);
            weight.bytes.fill(0);
            for row in 0..65 {
                let at = (row * 96 + 32 + component) * 2;
                weight.bytes[at..at + 2].copy_from_slice(&f16::from_f32(coefficient).to_le_bytes());
            }
            let mut input = vec![0; 65 * 96];
            input[64 * 96 + 32 + component] = bf16::from_f32(value).to_bits();
            let actual = compare(&metal, &weight, 65, &input, 0, 0, true)?;
            let expected = bf16::from_f32(
                bf16::from_f32(value).to_f32() * f16::from_f32(coefficient).to_f32(),
            )
            .to_bits();
            assert!(actual[64 * 65..].iter().all(|&v| v == expected));
        }
    }
    for large in [false, true] {
        let mut weight = matrix(Codec::Q8_0, 65, 64, true);
        weight.bytes.fill(0);
        for row in 0..65 {
            let at = row * 68;
            weight.bytes[at..at + 2].copy_from_slice(
                &f16::from_f32(if large { 1024.0 } else { 1.0 + 1.0 / 1024.0 }).to_le_bytes(),
            );
            weight.bytes[at + 2..at + 34].fill(127);
            if !large {
                weight.bytes[at + 34..at + 36].copy_from_slice(&f16::ONE.to_le_bytes());
                weight.bytes[at + 36..at + 68].fill((-127i8) as u8);
            }
        }
        let actual = compare(
            &metal,
            &weight,
            65,
            &vec![bf16::ONE.to_bits(); 65 * 64],
            0,
            0,
            true,
        )?;
        let expected = if large {
            bf16::from_f32(32.0 * 130048.0).to_bits()
        } else {
            0
        };
        assert!(actual.iter().all(|&v| v == expected));
    }
    Ok(())
}

fn mixed_half_storage_case(
    metal: &Metal,
    codec: Codec,
    n: usize,
    k: usize,
    weight_only: bool,
) -> Result<()> {
    let rows = if weight_only { 129 } else { 65 };
    let mut weight = matrix(codec, n, k, false);
    let mut input = vec![bf16::from_f32(0.5).to_bits(); rows * k];
    if !weight_only {
        // Consecutive safe/unsafe/safe K tiles reject input conversion through
        // each of the four staging SIMD groups and all vector components.
        for (voter, value) in [
            65536.0,
            2.0f32.powi(-30),
            2.0f32.powi(-20) * (1.0 + 1.0 / 128.0),
            -65536.0,
        ]
        .into_iter()
        .enumerate()
        {
            let col = (2 * voter + 1) * 32 + voter;
            input[(voter * 4) * k + col] = bf16::from_f32(value).to_bits();
        }
        input[0] = bf16::from_f32(2.0f32.powi(-24)).to_bits();
        input[k] = bf16::NEG_ZERO.to_bits();
        // A different partial/M tile also rejects after its first safe tile.
        let plan = DenseBatchPlan::new(DenseGeometry::from_weight(&weight)?, rows)?;
        let col = if plan.partitions > 1 {
            plan.partition_width + 35
        } else {
            k - 29
        };
        input[64 * k + col] = bf16::from_f32(65536.0).to_bits();
    } else {
        assert_eq!(codec, Codec::Q8_0);
        // Only the final output tile rejects these K tiles, whose BF16
        // coefficient 130048 is finite, while other N tiles and intervening K
        // tiles stay safe.
        for voter in 0..4 {
            let row = n - 64 + voter * 4;
            let at = (row * (k / 32) + (2 * voter + 1)) * 34;
            weight.bytes[at..at + 34].fill(0);
            weight.bytes[at..at + 2].copy_from_slice(&f16::from_f32(1024.0).to_le_bytes());
            weight.bytes[at + 2 + voter] = 127;
        }
    }
    if codec == Codec::Q8_0 {
        // A separate output row is an exact cancellation discriminator for
        // the Q8 coefficient BF16 round, with half-safe operands.
        let begin = 64 * (k / 32) * 34;
        weight.bytes[begin..begin + (k / 32) * 34].fill(0);
        let at = begin + 2 * 34;
        weight.bytes[at..at + 2].copy_from_slice(&f16::from_f32(1.0 + 1.0 / 1024.0).to_le_bytes());
        weight.bytes[at + 5] = 127;
        let at = begin + 4 * 34;
        weight.bytes[at..at + 2].copy_from_slice(&f16::ONE.to_le_bytes());
        weight.bytes[at + 5] = (-127i8) as u8;
    }
    let output = compare_impl(metal, &weight, rows, &input, (0, 0), false, true)?;
    if codec == Codec::Q8_0 {
        assert!((0..rows).all(|row| output[row * n + 64] == 0));
    }
    Ok(())
}

#[test]
fn gguf_dense_half_storage_mixed_input_tiles_keep_float_and_scalar_bits() -> Result<()> {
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
        mixed_half_storage_case(&metal, codec, n, k, false)?;
    }
    Ok(())
}

#[test]
fn gguf_dense_half_storage_mixed_weight_tiles_keep_float_and_scalar_bits() -> Result<()> {
    let metal = Metal::new()?;
    for (n, k) in [
        (10240, 2560),
        (6144, 2560),
        (2560, 6144),
        (640, 2560),
        (2560, 640),
        (12288, 2560),
        (512, 2560),
    ] {
        mixed_half_storage_case(&metal, Codec::Q8_0, n, k, true)?;
    }
    Ok(())
}

#[test]
fn gguf_dense_half_storage_safe_input_subnormal_remains_exact() -> Result<()> {
    let metal = Metal::new()?;
    for codec in [Codec::F16, Codec::Q8_0] {
        let mut weight = matrix(codec, 65, 96, true);
        weight.bytes.fill(0);
        for row in 0..65 {
            if codec == Codec::F16 {
                let at = row * 96 * 2;
                weight.bytes[at..at + 2].copy_from_slice(&f16::ONE.to_le_bytes());
            } else {
                let at = row * 3 * 34;
                weight.bytes[at..at + 2].copy_from_slice(&f16::ONE.to_le_bytes());
                weight.bytes[at + 2] = 1;
            }
        }
        let mut input = vec![0; 65 * 96];
        input[0] = bf16::NEG_ZERO.to_bits();
        input[64 * 96] = bf16::from_f32(2.0f32.powi(-24)).to_bits();
        let output = compare_impl(&metal, &weight, 65, &input, (0, 0), true, true)?;
        assert!(output[..64 * 65].iter().all(|&v| v == 0));
        assert!(
            output[64 * 65..]
                .iter()
                .all(|&v| v == bf16::from_f32(2.0f32.powi(-24)).to_bits())
        );
    }
    Ok(())
}

#[test]
fn gguf_dense_additional_q8_shapes_keep_range_fallback_and_coefficient_rounding() -> Result<()> {
    let metal = Metal::new()?;
    for (n, k) in ADDITIONAL_Q8_SHAPES {
        for (fixture, (value, scale, code, cancel)) in [
            (1.0, 1.0 + 1.0 / 1024.0, 127i8, true),
            (1.0, 1024.0, 127, false),
            (65536.0, 0.5, 1, false),
            (2.0f32.powi(-30), 32768.0, 1, false),
            (1.0, 2.0f32.powi(-24), 1, false),
        ]
        .into_iter()
        .enumerate()
        {
            let component = fixture % 4;
            let mut weight = matrix(Codec::Q8_0, n, k, true);
            weight.bytes.fill(0);
            let at = ((n - 1) * (k / 32) + (k - 64) / 32) * 34;
            weight.bytes[at..at + 2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
            weight.bytes[at + 2 + component] = code as u8;
            if cancel {
                weight.bytes[at + 34..at + 36].copy_from_slice(&f16::ONE.to_le_bytes());
                weight.bytes[at + 36 + component] = (-127i8) as u8;
            }
            let mut input = vec![0; 65 * k];
            input[64 * k + k - 64 + component] = bf16::from_f32(value).to_bits();
            if cancel {
                input[64 * k + k - 32 + component] = bf16::ONE.to_bits();
            }
            let actual = compare(&metal, &weight, 65, &input, 0, 0, false)?;
            let coefficient = bf16::from_f32(f16::from_f32(scale).to_f32() * f32::from(code));
            let expected = if cancel {
                0
            } else {
                bf16::from_f32(bf16::from_f32(value).to_f32() * coefficient.to_f32()).to_bits()
            };
            for (index, &bits) in actual.iter().enumerate() {
                assert_eq!(bits, if index == 65 * n - 1 { expected } else { 0 });
            }
        }
    }
    Ok(())
}

#[test]
fn gguf_dense_f16_shared_tiles_preserve_all_coefficient_bits_and_range_votes() -> Result<()> {
    let metal = Metal::new()?;
    let probe_source = format!(
        "{}\n{}",
        source(),
        r#"
kernel void dense_batch_f16_tile_probe(
    device const uchar* w [[buffer(0)]], device const ushort* x [[buffer(1)]],
    device ushort* y [[buffer(2)]], device uint* result [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup ushort xs[64 * 40];
    threadgroup half ws[64 * 40];
    threadgroup uint votes[4];
    const uint kb = group * 32;
    const bool needs_float = db_control_vector_stage<3, half>(
        w, x, xs, ws, 64, 64, 1024, 0, 0, kb, kb + 32, tid);
    const uint vote = uint(simd_any(needs_float));
    if (lane == 0) votes[simd] = vote;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < 64 * 32; p += 128) {
        const uint row = p / 32, k = p % 32;
        y[row * 1024 + kb + k] = as_type<ushort>(ws[row * 40 + k]);
    }
    if (tid == 0) result[group] = votes[0] | votes[1] | votes[2] | votes[3];
}
"#
    );
    let pipeline = metal.compile_msl_strict(&probe_source, "dense_batch_f16_tile_probe")?;
    for finite_only in [false, true] {
        let words: Vec<_> = (0..=u16::MAX)
            .map(|bits| {
                if finite_only && !f16::from_bits(bits).is_finite() {
                    0
                } else {
                    bits
                }
            })
            .collect();
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let w = Guarded::with(&metal, &bytes, 0)?;
        let mut input = vec![0u16; words.len()];
        if finite_only {
            // Each component must participate in the same uniform range vote.
            for (component, value) in [65536.0, 2.0f32.powi(-30), -65536.0, -2.0f32.powi(-30)]
                .into_iter()
                .enumerate()
            {
                input[32 + component] = bf16::from_f32(value).to_bits();
            }
        }
        let input_bytes: Vec<_> = input.iter().flat_map(|word| word.to_le_bytes()).collect();
        let x = Guarded::with(&metal, &input_bytes, 0)?;
        let y = Guarded::new(&metal, bytes.len(), 0)?;
        let votes = Guarded::new(&metal, 32 * 4, 0)?;
        let mut batch = metal.batch()?;
        // SAFETY: Aligned complete 64x1024 spans and 32 vote words are guarded,
        // with one disjoint K tile per 128-thread group and retained bindings.
        unsafe {
            batch.dispatch_1d(
                &pipeline,
                &[w.binding(), x.binding(), y.binding(), votes.binding()],
                32 * 128,
                128,
            )?;
        }
        batch.submit().wait()?;
        assert_eq!(y.read()?, bytes, "F16 shared storage changed original bits");
        for (group, vote) in votes.read()?.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(
                u32::from_le_bytes(*vote),
                u32::from(!finite_only || group == 1)
            );
        }
        assert_eq!(w.read()?, bytes);
        assert_eq!(x.read()?, input_bytes);
    }
    Ok(())
}

#[test]
fn gguf_dense_f16_shared_tiles_keep_subnormals_signed_zero_and_f32_fallback() -> Result<()> {
    let metal = Metal::new()?;
    for coefficient in [
        f16::from_bits(1),
        f16::from_bits(0x8001),
        f16::ZERO,
        f16::NEG_ZERO,
        f16::MAX,
        f16::INFINITY,
        f16::NEG_INFINITY,
        f16::NAN,
    ] {
        for value in [1.0, 65536.0, 2.0f32.powi(-30)] {
            let mut weight = matrix(Codec::F16, 65, 96, true);
            weight.bytes.fill(0);
            for row in 0..65 {
                let at = (row * 96 + 35) * 2;
                weight.bytes[at..at + 2].copy_from_slice(&coefficient.to_le_bytes());
            }
            let mut input = vec![bf16::ONE.to_bits(); 65 * 96];
            for row in 0..65 {
                input[row * 96 + 35] = bf16::from_f32(value).to_bits();
            }
            compare(&metal, &weight, 65, &input, 0, 0, true)?;
        }
    }
    Ok(())
}

#[test]
fn gguf_dense_f16_shared_tiles_keep_nonfinite_input_rejection_and_retained_storage() -> Result<()> {
    let metal = Metal::new()?;
    let weight = matrix(Codec::F16, 10240, 320, true);
    let op = DenseBatch::new(&metal, &weight)?;
    let plan = DenseBatchPlan::new(op.geometry, 65)?;
    for value in [bf16::NAN, bf16::INFINITY, bf16::NEG_INFINITY] {
        let mut invalid = vec![0; 65 * 320];
        invalid[319] = value.to_bits();
        assert!(
            op.run_bf16(&invalid, 65)
                .unwrap_err()
                .to_string()
                .contains("activations must be finite")
        );
    }
    let input = metal.shared_buffer(plan.input_bytes())?;
    input.write_bytes(0, &vec![0; plan.input_bytes()])?;
    let output = Guarded::tail(&metal, plan.output_bytes())?;
    let scratch = DenseBatchScratch::new(&metal, plan.scratch_bytes())?;
    assert!(std::ptr::eq(
        op.matmul_pipeline(
            plan,
            op.weight.binding(),
            Binding {
                buffer: &input,
                offset: 0,
            },
        )?,
        op.gguf_half_vector.as_ref().unwrap()
    ));
    let owner = op.weight.binding().buffer.clone();
    let mut batch = metal.batch()?;
    // SAFETY: The full zero input is checked, and the guarded output, scratch
    // and original weights are disjoint. The batch retains every allocation
    // until GPU completion.
    unsafe { op.encode_rows_into(&mut batch, &input, output.buffer(), 65, &scratch)? };
    assert!(owner.read_bytes(0, &mut []).is_err());
    drop(op);
    drop(weight);
    drop(owner);
    drop(input);
    drop(scratch);
    batch.submit().wait()?;
    assert!(output.read()?.iter().all(|&b| b == 0));
    Ok(())
}

#[test]
#[ignore = "requires MOESPRESSO_TEST_PACKAGE and exclusive GPU ownership"]
fn selected_real_gguf_dense_vector_staging_matches_scalar_and_fp64() -> Result<()> {
    let metal = Metal::new()?;
    let package = crate::package::Package::open(std::env::var("MOESPRESSO_TEST_PACKAGE")?)?;
    for name in [
        "layers.0.attention_residual.input_mix_weight_down",
        "layers.0.attention_residual.input_mix_weight_up",
        "layers.0.mixer.module.in_proj_qkv",
        "layers.0.mixer.module.in_proj_z",
        "layers.0.mixer.module.out_proj",
    ] {
        let weight = package.direct_weight(name)?;
        let k = weight.shape[1];
        assert!(gguf_half_control_name(DenseGeometry::from_weight(&weight)?).is_some());
        compare(&metal, &weight, 65, &inputs(65, k), 0, 0, false)?;
    }
    for (module, shape, _) in ADDITIONAL_Q8_BINDINGS {
        let weight = package.direct_weight(module)?;
        assert_eq!(weight.shape, shape);
        for rows in [64, 65] {
            compare(&metal, &weight, rows, &inputs(rows, shape[1]), 0, 0, false)?;
        }
    }
    Ok(())
}
