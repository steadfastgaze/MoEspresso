use super::*;
use crate::ggml::Codec;
use crate::metal::testing::Guarded;
use crate::package::gguf::qwen::Semantics;
use half::f16;

fn format(codec: Codec) -> WeightFormat {
    WeightFormat::Gguf {
        codec,
        semantics: Semantics::Plain,
    }
}

pub(crate) fn raw_matrix(codec: Codec, n: usize, k: usize) -> DirectWeight {
    let mut bytes = Vec::new();
    for index in 0..n * k {
        // Both formats include values that a BF16 weight round would change.
        let value = ((index * 37 % 257) as f32 - 128.0) / 1024.0 + 1.0 / 8192.0;
        match codec {
            Codec::F16 => bytes.extend_from_slice(&f16::from_f32(value).to_le_bytes()),
            Codec::F32 => bytes.extend_from_slice(&value.to_le_bytes()),
            _ => unreachable!(),
        }
    }
    DirectWeight {
        role: "synthetic GGUF raw projection".into(),
        format: format(codec),
        shape: vec![n, k],
        bytes,
    }
}

// Decode source scalars directly, independently of GGML and Metal helpers.
fn raw_value(weight: &DirectWeight, index: usize) -> f64 {
    match weight.format {
        WeightFormat::Gguf {
            codec: Codec::F16, ..
        } => {
            f16::from_le_bytes(weight.bytes[2 * index..2 * index + 2].try_into().unwrap()).to_f64()
        }
        WeightFormat::Gguf {
            codec: Codec::F32, ..
        } => f64::from(f32::from_le_bytes(
            weight.bytes[4 * index..4 * index + 4].try_into().unwrap(),
        )),
        _ => unreachable!(),
    }
}

pub(crate) fn dot(weight: &DirectWeight, row: usize, input: &[u16]) -> (f64, f64) {
    let k = weight.shape[1];
    input
        .iter()
        .enumerate()
        .fold((0.0, 0.0), |(sum, magnitude), (col, &word)| {
            let term = raw_value(weight, row * k + col) * bf16::from_bits(word).to_f64();
            (sum + term, magnitude + term.abs())
        })
}

#[test]
fn gguf_dense_geometry_preserves_source_format() -> Result<()> {
    for (codec, wire) in [
        (Codec::Bf16, DenseWire::Bf16),
        (Codec::F16, DenseWire::F16),
        (Codec::F32, DenseWire::F32),
        (Codec::Q8_0, DenseWire::Q8_0),
    ] {
        let bytes = vec![0x42; 9 * codec.row_bytes(320)?];
        let weight = DirectWeight {
            role: "synthetic GGUF matrix".into(),
            format: format(codec),
            shape: vec![9, 320],
            bytes: bytes.clone(),
        };
        let geometry = DenseGeometry::from_weight(&weight)?;
        assert_eq!(geometry.format(), format(codec));
        assert_eq!(geometry.wire(), wire);
        assert_eq!(geometry.matrix_bytes(), bytes.len());
        assert_eq!(geometry.input_bytes(), 640);
        assert_eq!(geometry.output_bytes(OutputPrecision::F32)?, 36);
        assert_eq!(geometry.grid_threads()?, 128);
    }
    Ok(())
}

#[test]
fn gguf_dense_geometry_rejects_semantic_and_storage_mismatches() -> Result<()> {
    for codec in [Codec::Bf16, Codec::F16, Codec::F32, Codec::Q8_0] {
        let mut weight = DirectWeight {
            role: "synthetic GGUF matrix".into(),
            format: format(codec),
            shape: vec![9, 320],
            bytes: vec![0; 9 * codec.row_bytes(320)?],
        };
        for semantics in [Semantics::Gamma, Semantics::NegativeExponential] {
            weight.format = WeightFormat::Gguf { codec, semantics };
            assert!(DenseGeometry::from_weight(&weight).is_err());
        }
        weight.format = format(codec);
        weight.bytes.pop();
        assert!(DenseGeometry::from_weight(&weight).is_err());
    }
    for codec in [Codec::Q4K, Codec::Iq2Xxs, Codec::Q2K] {
        let weight = DirectWeight {
            role: "unsupported dense GGUF codec".into(),
            format: format(codec),
            shape: vec![9, 256],
            bytes: vec![0; 9 * codec.row_bytes(256)?],
        };
        assert!(DenseGeometry::from_weight(&weight).is_err());
    }
    // Raw matvec permits a partial SIMD group along the input axis.
    for codec in [Codec::F16, Codec::F32] {
        DenseGeometry::from_weight(&raw_matrix(codec, 1, 33))?;
    }
    Ok(())
}

#[test]
fn raw_gguf_cpu_oracle_distinguishes_bf16_weight_rounding() {
    for (codec, delta) in [(Codec::F16, 1.0 / 1024.0), (Codec::F32, 1.0 / 65536.0)] {
        let mut weight = raw_matrix(codec, 1, 2);
        weight.bytes = match codec {
            Codec::F16 => [1.0 + delta, -1.0]
                .into_iter()
                .flat_map(|value| f16::from_f32(value).to_le_bytes())
                .collect(),
            Codec::F32 => [1.0 + delta, -1.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
            _ => unreachable!(),
        };
        let input = [bf16::ONE.to_bits(); 2];
        assert_eq!(dot(&weight, 0, &input).0, f64::from(delta));
        let rounded: f64 = (0..2)
            .map(|index| bf16::from_f64(raw_value(&weight, index)).to_f64())
            .sum();
        assert_eq!(rounded, 0.0);
    }
}

#[test]
fn gguf_parallel_raw_matvec_dispatch_preserves_other_paths() -> Result<()> {
    for codec in [Codec::F16, Codec::F32] {
        for (n, k, parallel) in [
            (1, 2560, true),
            (4, 10240, true),
            (48, 2560, true),
            (320, 10240, true),
            (512, 2560, true),
            (9, 1024, true),
            (9, 1028, true),
            (1, 33, false),
            (9, 320, false),
            (9, 1023, false),
            (9, 1025, false),
            (513, 2560, false),
            (10240, 320, false),
        ] {
            let geometry =
                DenseGeometry::from_parts(format(codec), &[n, k], n * codec.row_bytes(k)?)?;
            assert_eq!(
                geometry.parallel_raw_matvec(),
                parallel,
                "{codec:?} {n}x{k}"
            );
            assert_eq!(
                geometry.matvec_dispatch()?,
                if parallel {
                    (n * 256, 256)
                } else {
                    (n.div_ceil(8) * 64, 64)
                }
            );
        }
    }
    for (format, row_bytes) in [
        (WeightFormat::Bf16, 2560 * 2),
        (WeightFormat::Q6K, 10 * 210),
        (WeightFormat::Q8_0, 80 * 34),
        (format(Codec::Bf16), 2560 * 2),
        (format(Codec::Q8_0), 80 * 34),
    ] {
        let geometry = DenseGeometry::from_parts(format, &[4, 2560], 4 * row_bytes)?;
        assert!(!geometry.parallel_raw_matvec());
        assert_eq!(geometry.matvec_dispatch()?, (64, 64));
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn gguf_raw_matvec_matches_independent_cpu_arithmetic() -> Result<()> {
    let metal = crate::metal::Metal::new()?;
    for codec in [Codec::F16, Codec::F32] {
        for (n, k) in [(1, 33), (9, 320), (4, 10240), (512, 2560)] {
            let matrix = raw_matrix(codec, n, k);
            let kernel = DenseMatvec::new(&metal, &matrix)?;
            let input: Vec<u16> = (0..k)
                .map(|i| bf16::from_f32(((i * 37 % 127) as f32 - 63.0) / 128.0).to_bits())
                .collect();
            let gpu = kernel.run_f32(&metal, &input)?;
            let rounded = kernel.run_bf16(&metal, &input)?;
            for row in 0..n {
                let (expected, magnitude) = dot(&matrix, row, &input);
                // Bound sequential FP32 lane accumulation and the final SIMD tree.
                let operations = k.div_ceil(32) + 5;
                let bound = operations as f64 * f64::from(f32::EPSILON) * magnitude + 1e-7;
                assert!(
                    (f64::from(gpu[row]) - expected).abs() <= bound,
                    "{codec:?} {n}x{k} row {row}: GPU {}, CPU {expected}, bound {bound}",
                    gpu[row]
                );
                assert_eq!(rounded[row], bf16::from_f32(gpu[row]).to_bits());
            }
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn gguf_raw_matvec_retains_weight_precision_and_output_guards() -> Result<()> {
    let metal = crate::metal::Metal::new()?;
    for (codec, delta) in [(Codec::F16, 1.0 / 1024.0), (Codec::F32, 1.0 / 65536.0)] {
        for (n, k) in [(9, 33), (4, 10240), (48, 2560), (9, 1028)] {
            let mut matrix = raw_matrix(codec, n, k);
            matrix.bytes.clear();
            for row in 0..n {
                for col in 0..k {
                    let value = match col {
                        0 => 1.0 + delta * (row + 1) as f32,
                        1 => -1.0,
                        _ => 0.0,
                    };
                    match codec {
                        Codec::F16 => matrix
                            .bytes
                            .extend_from_slice(&f16::from_f32(value).to_le_bytes()),
                        Codec::F32 => matrix.bytes.extend_from_slice(&value.to_le_bytes()),
                        _ => unreachable!(),
                    }
                }
            }
            let kernel = DenseMatvec::new(&metal, &matrix)?;
            let x = metal.shared_buffer(k * 2)?;
            x.write_bytes(0, &bf16::ONE.to_le_bytes().repeat(k))?;
            for precision in [OutputPrecision::Bf16, OutputPrecision::F32] {
                let length = kernel.geometry().output_bytes(precision)?;
                let y = Guarded::tail(&metal, length)?;
                let mut command = metal.batch()?;
                // SAFETY: Complete finite input and a distinct output with a guarded suffix.
                unsafe { kernel.encode(&mut command, &x, y.buffer(), precision)? };
                command.submit().wait()?;
                let bytes = y.read()?;
                for row in 0..n {
                    let expected = delta * (row + 1) as f32;
                    match precision {
                        OutputPrecision::Bf16 => assert_eq!(
                            &bytes[2 * row..2 * row + 2],
                            &bf16::from_f32(expected).to_le_bytes()
                        ),
                        OutputPrecision::F32 => {
                            assert_eq!(&bytes[4 * row..4 * row + 4], &expected.to_le_bytes())
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn gguf_parallel_raw_matvec_matches_fp64_with_guards() -> Result<()> {
    let metal = crate::metal::Metal::new()?;
    for codec in [Codec::F16, Codec::F32] {
        for (n, k) in [
            (1, 2560),
            (4, 10240),
            (48, 2560),
            (320, 10240),
            (512, 2560),
            (9, 1028),
        ] {
            let mut matrix = raw_matrix(codec, n, k);
            matrix.bytes.clear();
            for index in 0..n * k {
                let scale = [1.0 / 128.0, 1.0 / 8.0, 1.0, 8.0][index % 4];
                let value = ((index * 59 % 521) as f32 - 260.0) / 311.0 * scale;
                match codec {
                    Codec::F16 => matrix
                        .bytes
                        .extend_from_slice(&f16::from_f32(value).to_le_bytes()),
                    Codec::F32 => matrix.bytes.extend_from_slice(&value.to_le_bytes()),
                    _ => unreachable!(),
                }
            }
            let kernel = DenseMatvec::new(&metal, &matrix)?;
            assert!(kernel.geometry().parallel_raw_matvec());
            let input: Vec<u16> = (0..k)
                .map(|i| bf16::from_f32(((i * 43 % 251) as f32 - 125.0) / 137.0).to_bits())
                .collect();
            let x = metal.shared_buffer(k * 2)?;
            x.write_bytes(
                0,
                &input
                    .iter()
                    .flat_map(|word| word.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
            let mut f32_output = Vec::new();
            for precision in [OutputPrecision::F32, OutputPrecision::Bf16] {
                let length = kernel.geometry().output_bytes(precision)?;
                let y = Guarded::tail(&metal, length)?;
                let mut command = metal.batch()?;
                // SAFETY: Finite complete input and a disjoint guarded output.
                unsafe { kernel.encode(&mut command, &x, y.buffer(), precision)? };
                command.submit().wait()?;
                let bytes = y.read()?;
                for row in 0..n {
                    match precision {
                        OutputPrecision::F32 => {
                            let actual =
                                f32::from_le_bytes(bytes[4 * row..4 * row + 4].try_into()?);
                            let (expected, magnitude) = dot(&matrix, row, &input);
                            // Four independent accumulation chains, one product
                            // round, the component sum and two SIMD reductions.
                            let operations = k.div_ceil(1024) + 13;
                            let epsilon = operations as f64 * f64::from(f32::EPSILON);
                            let bound = epsilon / (1.0 - epsilon) * magnitude + 1e-7;
                            assert!(actual.is_finite());
                            assert!(
                                (f64::from(actual) - expected).abs() <= bound,
                                "{codec:?} {n}x{k} row {row}: GPU {actual}, CPU {expected}, bound {bound}"
                            );
                            f32_output.push(actual);
                        }
                        OutputPrecision::Bf16 => {
                            let word = u16::from_le_bytes(bytes[2 * row..2 * row + 2].try_into()?);
                            assert_eq!(word, bf16::from_f32(f32_output[row]).to_bits());
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn gguf_parallel_raw_matvec_nonfinite_input_preserves_output_bounds() -> Result<()> {
    let metal = crate::metal::Metal::new()?;
    for codec in [Codec::F16, Codec::F32] {
        let matrix = raw_matrix(codec, 9, 1028);
        let kernel = DenseMatvec::new(&metal, &matrix)?;
        let x = metal.shared_buffer(1028 * 2)?;
        for value in [0x7fc0u16, 0x7f80, 0xff80] {
            let input = vec![value; 1028];
            assert!(kernel.run_bf16(&metal, &input).is_err());
            assert!(kernel.run_f32(&metal, &input).is_err());
            x.write_bytes(0, &value.to_le_bytes().repeat(1028))?;
            for precision in [OutputPrecision::F32, OutputPrecision::Bf16] {
                let length = kernel.geometry().output_bytes(precision)?;
                let y = Guarded::tail(&metal, length)?;
                let mut command = metal.batch()?;
                // SAFETY: The input is initialized, the output is disjoint, and
                // nonfinite activations do not participate in address calculations.
                unsafe { kernel.encode(&mut command, &x, y.buffer(), precision)? };
                command.submit().wait()?;
                y.read()?;
            }
        }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn paired_raw_f16_matvec_equals_separate_dispatches_bit_for_bit() -> Result<()> {
    let metal = crate::metal::Metal::new()?;
    let matrices = [
        DenseMatvec::new(&metal, &raw_matrix(Codec::F16, 320, 10240))?,
        DenseMatvec::new(&metal, &raw_matrix(Codec::F16, 4, 10240))?,
    ];
    let pair = gpu::RawF16Pair::new(&metal, &matrices[0], &matrices[1])?
        .context("HC down and injection geometry takes the pair")?;
    let input: Vec<u8> = (0..10240)
        .flat_map(|i| bf16::from_f32(((i * 37 % 127) as f32 - 63.0) / 128.0).to_le_bytes())
        .collect();
    let x = metal.shared_buffer(input.len())?;
    x.write_bytes(0, &input)?;
    let guarded = |rows: usize| Guarded::tail(&metal, rows * 2);
    let separate = [guarded(320)?, guarded(4)?];
    let paired = [guarded(320)?, guarded(4)?];
    let mut command = metal.batch()?;
    // SAFETY: One complete input and distinct guarded outputs.
    unsafe {
        for (matrix, output) in matrices.iter().zip(&separate) {
            matrix.encode(&mut command, &x, output.buffer(), OutputPrecision::Bf16)?;
        }
        pair.encode(
            &mut command,
            [&matrices[0], &matrices[1]],
            &x,
            [paired[0].buffer(), paired[1].buffer()],
        )?;
    }
    command.submit().wait()?;
    for (a, b) in separate.iter().zip(&paired) {
        assert_eq!(a.read()?, b.read()?);
    }
    assert!(
        gpu::RawF16Pair::new(
            &metal,
            &matrices[0],
            &DenseMatvec::new(&metal, &raw_matrix(Codec::F32, 4, 10240))?
        )?
        .is_none()
    );
    Ok(())
}
