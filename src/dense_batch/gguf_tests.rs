use super::*;
use crate::ggml::Codec;
use crate::package::gguf::qwen::Semantics;
use crate::package::{DirectWeight, WeightFormat};

fn geometry(codec: Codec, n: usize, k: usize) -> Result<DenseGeometry> {
    DenseGeometry::from_weight(&DirectWeight {
        role: "synthetic GGUF planning matrix".into(),
        format: WeightFormat::Gguf {
            codec,
            semantics: Semantics::Plain,
        },
        shape: vec![n, k],
        bytes: vec![0; n * codec.row_bytes(k)?],
    })
}

#[test]
fn gguf_real_dense_shapes_plan_through_common_capacity() -> Result<()> {
    for (codec, n, k) in [
        (Codec::F16, 320, 10240),
        (Codec::F16, 10240, 320),
        (Codec::F16, 4, 10240),
        (Codec::F32, 512, 2560),
        (Codec::F32, 1, 2560),
        (Codec::Bf16, 512, 2560),
        (Codec::Q8_0, 640, 2560),
        (Codec::Q8_0, 2560, 640),
    ] {
        let geometry = geometry(codec, n, k)?;
        for rows in [1, 2, 3, 12, 13, 17, 64, 65, 2048, 4096, MAX_ROWS] {
            let plan = DenseBatchPlan::new(geometry, rows)?;
            assert_eq!(plan.input_bytes(), rows * k * 2);
            assert_eq!(plan.output_bytes(), rows * n * 2);
            assert!(plan.grid_threads()? > 0);
            assert!(plan.partition_width > 0);
            assert!(plan.partition_width * (plan.partitions - 1) < k);
            assert_eq!(plan.dimensions()?.len(), 20);
            if n == 1 {
                assert_eq!(plan.method(), DenseBatchMethod::Matvec);
                assert_eq!(plan.partitions(), 1);
            } else if matches!(codec, Codec::F16 | Codec::F32) && rows > 1 {
                assert_eq!(plan.method(), DenseBatchMethod::Matmul);
            }
        }
        assert!(DenseBatchPlan::new(geometry, MAX_ROWS + 1).is_err());
    }
    Ok(())
}

#[test]
fn gguf_compatible_storage_uses_native_batch_plans() -> Result<()> {
    for (codec, native) in [
        (Codec::Bf16, WeightFormat::Bf16),
        (Codec::Q8_0, WeightFormat::Q8_0),
    ] {
        let original = DenseGeometry::from_weight(&DirectWeight {
            role: "synthetic native matrix".into(),
            format: native,
            shape: vec![512, 2560],
            bytes: vec![0; 512 * codec.row_bytes(2560)?],
        })?;
        let gguf = geometry(codec, 512, 2560)?;
        assert_ne!(original.format(), gguf.format());
        for rows in 1..=MAX_ROWS {
            assert_eq!(
                DenseBatchPlan::new(original, rows)?,
                DenseBatchPlan::new(gguf, rows)?
            );
        }
    }
    Ok(())
}

#[test]
fn gguf_raw_split_k_keeps_nonempty_partitions() -> Result<()> {
    for codec in [Codec::F16, Codec::F32] {
        let narrow = geometry(codec, 9, 320)?;
        let plan = DenseBatchPlan::new(narrow, 2)?;
        assert_eq!((plan.partitions(), plan.partition_width), (16, 16));
        assert_eq!(plan.scratch_bytes(), 2 * 9 * 16 * 4);
        assert_eq!(plan.grid_threads()?, 16 * 128);
        assert!(DenseBatchPlan::new(geometry(codec, 9, 33)?, 2).is_err());
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn gguf_raw_batch_matches_independent_cpu_arithmetic() -> Result<()> {
    use crate::kquant::gguf_tests::{dot, raw_matrix};
    use crate::metal::Metal;
    use half::bf16;

    let metal = Metal::new()?;
    for codec in [Codec::F16, Codec::F32] {
        // Exact dyadic fixtures keep intermediate sums within FP32 precision,
        // and the CPU computes each FP64 dot from the original weight scalars.
        for n in [1, 9, 65] {
            let matrix = raw_matrix(codec, n, 320);
            let projection = DenseBatch::new(&metal, &matrix)?;
            for rows in [1, 2, 17, 65] {
                let input: Vec<u16> = (0..rows * 320)
                    .map(|i| bf16::from_f32(((i * 37 % 127) as f32 - 63.0) / 128.0).to_bits())
                    .collect();
                let actual = projection.run_bf16(&input, rows)?;
                for row in 0..rows {
                    let input = &input[row * 320..(row + 1) * 320];
                    for column in 0..n {
                        let expected = bf16::from_f64(dot(&matrix, column, input).0);
                        assert_eq!(
                            actual[row * n + column],
                            expected.to_bits(),
                            "{codec:?} rows {rows}, columns {n}, row {row}, column {column}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn gguf_raw_batch_keeps_weight_precision_at_capacity_and_guards() -> Result<()> {
    use crate::metal::Metal;
    use crate::metal::testing::Guarded;
    use half::{bf16, f16};

    let metal = Metal::new()?;
    for (codec, delta) in [(Codec::F16, 1.0 / 1024.0), (Codec::F32, 1.0 / 65536.0)] {
        let mut bytes = Vec::new();
        for column in 0..9 {
            for k in 0..320 {
                let value = match k {
                    0 => 1.0 + delta * (column + 1) as f32,
                    1 => -1.0,
                    _ => 0.0,
                };
                match codec {
                    Codec::F16 => bytes.extend_from_slice(&f16::from_f32(value).to_le_bytes()),
                    Codec::F32 => bytes.extend_from_slice(&value.to_le_bytes()),
                    _ => unreachable!(),
                }
            }
        }
        let projection = DenseBatch::new(
            &metal,
            &DirectWeight {
                role: "synthetic GGUF precision matrix".into(),
                format: WeightFormat::Gguf {
                    codec,
                    semantics: Semantics::Plain,
                },
                shape: vec![9, 320],
                bytes,
            },
        )?;
        for rows in [2, 65, MAX_ROWS] {
            let input = metal.shared_buffer(rows * 320 * 2)?;
            input.write_bytes(
                0,
                &(0..rows)
                    .flat_map(|row| {
                        bf16::from_f32((row % 13 + 1) as f32)
                            .to_le_bytes()
                            .repeat(320)
                    })
                    .collect::<Vec<_>>(),
            )?;
            let length = rows * 9 * 2;
            let output = Guarded::tail(&metal, length)?;
            let mut command = metal.batch()?;
            // SAFETY: Complete finite input and distinct output with a guarded suffix.
            unsafe { projection.encode_rows(&mut command, &input, output.buffer(), rows)? };
            command.submit().wait()?;
            let actual = output.read()?;
            for row in 0..rows {
                for column in 0..9 {
                    let expected = delta * (column + 1) as f32 * (row % 13 + 1) as f32;
                    let index = (row * 9 + column) * 2;
                    assert_eq!(
                        &actual[index..index + 2],
                        &bf16::from_f32(expected).to_le_bytes(),
                        "{codec:?} rows {rows}, row {row}, column {column}"
                    );
                }
            }
        }
    }
    Ok(())
}
