use super::*;
use crate::ggml::Codec;
use crate::package::gguf::qwen::Semantics;
use half::f16;

fn q8_format() -> WeightFormat {
    WeightFormat::Gguf {
        codec: Codec::Q8_0,
        semantics: Semantics::Plain,
    }
}

fn matrix(n: usize, k: usize) -> DirectWeight {
    let mut bytes = Vec::with_capacity(n * k / 32 * 34);
    for row in 0..n {
        for block in 0..k / 32 {
            let scale = [
                0.0,
                -0.0,
                2.0f32.powi(-24),
                2.0f32.powi(-14),
                1.0 + 1.0 / 1024.0,
                -1.0 / 32.0,
                8.0,
            ][(row + block) % 7];
            bytes.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
            for i in 0..32 {
                bytes.push(((row * 31 + block * 17 + i * 43) % 256) as u8);
            }
        }
    }
    DirectWeight {
        role: "synthetic GGUF Q8 row projection".into(),
        format: q8_format(),
        shape: vec![n, k],
        bytes,
    }
}

// Original source coefficients, without the separate batch path's BF16 round.
fn dot(weight: &DirectWeight, row: usize, input: &[u16]) -> (f64, f64) {
    let row_bytes = input.len() / 32 * 34;
    input
        .iter()
        .enumerate()
        .fold((0.0, 0.0), |(sum, magnitude), (col, &word)| {
            let block = row * row_bytes + col / 32 * 34;
            let scale =
                f16::from_le_bytes(weight.bytes[block..block + 2].try_into().unwrap()).to_f64();
            let q = weight.bytes[block + 2 + col % 32] as i8;
            let term = scale * f64::from(q) * bf16::from_bits(word).to_f64();
            (sum + term, magnitude + term.abs())
        })
}

#[test]
fn q8_row_selection_keeps_native_and_other_gguf_shapes() -> Result<()> {
    for format in [q8_format(), WeightFormat::Q8_0] {
        for (n, k, eligible) in [
            (640, 2560, true),
            (2560, 640, false),
            (512, 2560, true),
            (10240, 2560, true),
            (6144, 2560, true),
            (2560, 6144, true),
            (12288, 2560, true),
            (639, 2560, false),
            (641, 2560, false),
            (640, 2528, false),
            (640, 2592, false),
            (512, 2528, false),
            (2560, 608, false),
            (2560, 672, false),
            (10239, 2560, false),
            (12289, 2560, false),
            (6144, 2528, false),
            (2560, 2560, false),
            (248320, 2560, false),
        ] {
            let geometry = DenseGeometry::from_parts(format, &[n, k], n * k / 32 * 34)?;
            let selected = format == q8_format() && eligible;
            assert_eq!(geometry.parallel_q8_matvec(), selected);
            assert_eq!(
                geometry.matvec_dispatch()?,
                (n.div_ceil(if selected { 2 } else { 8 }) * 64, 64)
            );
        }
    }
    for codec in [Codec::Bf16, Codec::F16, Codec::F32] {
        let format = WeightFormat::Gguf {
            codec,
            semantics: Semantics::Plain,
        };
        let geometry =
            DenseGeometry::from_parts(format, &[640, 2560], 640 * codec.row_bytes(2560)?)?;
        assert!(!geometry.parallel_q8_matvec());
        assert_eq!(geometry.matvec_dispatch()?, (80 * 64, 64));
    }
    Ok(())
}

#[cfg(target_os = "macos")]
mod gpu {
    use super::*;
    use crate::metal::testing::Guarded;
    use crate::metal::{Binding, Metal};

    fn compare(metal: &Metal, weight: &DirectWeight, input: &[u16], sampled: bool) -> Result<()> {
        let [n, k] = weight.shape.as_slice() else {
            anyhow::bail!("test matrix shape")
        };
        let w = Guarded::with(metal, &weight.bytes, 0)?;
        let packed: Vec<_> = input.iter().flat_map(|word| word.to_le_bytes()).collect();
        let x = Guarded::with(metal, &packed, 0)?;
        let dims = metal.shared_buffer(8)?;
        dims.write_bytes(
            0,
            &[(*k as u32).to_le_bytes(), (*n as u32).to_le_bytes()].concat(),
        )?;
        let mut floats = Vec::new();
        for (precision, old_name, new_name) in [
            (
                OutputPrecision::F32,
                "dense_q8_0_f32",
                "dense_gguf_q8_0_row_f32",
            ),
            (
                OutputPrecision::Bf16,
                "dense_q8_0_bf16",
                "dense_gguf_q8_0_row_bf16",
            ),
        ] {
            let size = n * if precision == OutputPrecision::F32 {
                4
            } else {
                2
            };
            let mut results = Vec::new();
            for (name, rows) in [(old_name, 8usize), (new_name, 2)] {
                let pipeline = metal.compile_msl_strict(METAL_SOURCE, name)?;
                let y = Guarded::new(metal, size, 0)?;
                let mut batch = metal.batch()?;
                // SAFETY: The packed geometry is exact, the guarded bindings
                // are disjoint and the inputs are complete and initialized.
                // Odd row/tail fixtures exercise this concrete shader without
                // broadening product selection.
                unsafe {
                    batch.dispatch_1d(
                        &pipeline,
                        &[
                            w.binding(),
                            x.binding(),
                            y.binding(),
                            Binding {
                                buffer: &dims,
                                offset: 0,
                            },
                        ],
                        n.div_ceil(rows) * 64,
                        64,
                    )?;
                }
                batch.submit().wait()?;
                results.push(y.read()?);
            }
            assert_eq!(
                results[0], results[1],
                "Q8 row fold differs at {n}x{k} {precision:?}"
            );
            if precision == OutputPrecision::F32 {
                floats = results[1]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|v| f32::from_le_bytes(*v))
                    .collect();
                assert!(floats.iter().all(|value| value.is_finite()));
                for (row, &actual) in floats.iter().enumerate() {
                    if sampled
                        && ![0, 1, 31, 32, 127, 255, 319, 320, 511, 638, 639].contains(&row)
                        && row != n / 2
                        && row + 1 != *n
                    {
                        continue;
                    }
                    let (expected, magnitude) = dot(weight, row, input);
                    // Eight local terms, block scale, ten (or fewer/more in
                    // forced tail fixtures) lane additions, then SIMD reduction.
                    let operations = 2 * k.div_ceil(256) + 16;
                    let epsilon = operations as f64 * f64::from(f32::EPSILON);
                    let bound = epsilon / (1.0 - epsilon) * magnitude + 1e-7;
                    assert!(
                        actual.is_finite() && (f64::from(actual) - expected).abs() <= bound,
                        "{n}x{k} row{row}: GPU{actual} FP64{expected} bound{bound}"
                    );
                }
            } else {
                for (row, word) in results[1].as_chunks::<2>().0.iter().enumerate() {
                    assert_eq!(
                        u16::from_le_bytes(*word),
                        bf16::from_f32(floats[row]).to_bits()
                    );
                }
            }
        }
        assert_eq!(w.read()?, weight.bytes);
        assert_eq!(x.read()?, packed);
        // Exercise the public selection and ordinary retained-weight path too.
        let product = DenseMatvec::new(metal, weight)?;
        assert_eq!(
            product
                .run_f32(metal, input)?
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            floats.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        Ok(())
    }

    fn input(k: usize) -> Vec<u16> {
        (0..k)
            .map(|i| bf16::from_f32(((i * 53 % 257) as f32 - 128.0) / 137.0).to_bits())
            .collect()
    }

    #[test]
    fn gguf_q8_row_parallel_matches_plain_matvec_bits_and_fp64_with_mapping_tail_guards()
    -> Result<()> {
        let metal = Metal::new()?;
        for (n, k) in [(640, 2560), (1, 32), (3, 96), (9, 288), (641, 2560)] {
            compare(&metal, &matrix(n, k), &input(k), false)?;
        }
        Ok(())
    }

    #[test]
    fn gguf_q8_row_remaining_decode_shapes_match_plain_matvec_bits_and_fp64() -> Result<()> {
        let metal = Metal::new()?;
        for (n, k) in [
            (2560, 640),
            (512, 2560),
            (10240, 2560),
            (6144, 2560),
            (2560, 6144),
            (12288, 2560),
        ] {
            let weight = matrix(n, k);
            assert_eq!(
                DenseGeometry::from_weight(&weight)?.parallel_q8_matvec(),
                (n, k) != (2560, 640),
                "shared down remains a legacy-selection correctness control"
            );
            compare(&metal, &weight, &input(k), true)?;
        }
        Ok(())
    }

    #[test]
    fn gguf_q8_row_parallel_preserves_exact_cancellation_and_last_chunk() -> Result<()> {
        let metal = Metal::new()?;
        for (n, k) in [(640, 2560), (2560, 640), (2560, 6144)] {
            let mut weight = matrix(n, k);
            let blocks = k / 32;
            let row_bytes = blocks * 34;
            weight.bytes.fill(0);
            for row in 0..n {
                let start = row * row_bytes;
                weight.bytes[start..start + 2]
                    .copy_from_slice(&f16::from_f32(1.0 + 1.0 / 1024.0).to_le_bytes());
                weight.bytes[start + 2..start + 34].fill(127);
                weight.bytes[start + 34..start + 36].copy_from_slice(&f16::ONE.to_le_bytes());
                weight.bytes[start + 36..start + 68].fill((-127i8) as u8);
                let last = start + (blocks - 1) * 34;
                weight.bytes[last..last + 2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
                weight.bytes[start + row_bytes - 1] = ((row % 31) as i8 - 15) as u8;
            }
            let input = vec![bf16::ONE.to_bits(); k];
            compare(&metal, &weight, &input, false)?;
            let product = DenseMatvec::new(&metal, &weight)?;
            for (row, actual) in product.run_f32(&metal, &input)?.into_iter().enumerate() {
                assert_eq!(actual, 3.96875 + ((row % 31) as f32 - 15.0) * 0.5);
            }
        }
        Ok(())
    }

    #[test]
    fn gguf_q8_row_parallel_retains_storage_and_nonfinite_output_guards() -> Result<()> {
        let metal = Metal::new()?;
        let weights = matrix(640, 2560);
        let product = DenseMatvec::new(&metal, &weights)?;
        for word in [0x7fc0u16, 0x7f80, 0xff80] {
            let values = vec![word; 2560];
            assert!(product.run_bf16(&metal, &values).is_err());
            assert!(product.run_f32(&metal, &values).is_err());
        }
        for word in [bf16::ZERO.to_bits(), 0x7fc0, 0x7f80, 0xff80] {
            let product = DenseMatvec::new(&metal, &weights)?;
            let x = metal.shared_buffer(2560 * 2)?;
            x.write_bytes(0, &word.to_le_bytes().repeat(2560))?;
            let y = Guarded::tail(&metal, 640 * 4)?;
            let owner = product.shared_matrix();
            let mut batch = metal.batch()?;
            // SAFETY: The input is initialized and the output is separate.
            // Arbitrary BF16 values affect only arithmetic, since geometry
            // determines addresses.
            unsafe {
                product.encode(&mut batch, &x, y.buffer(), OutputPrecision::F32)?;
            }
            assert!(owner.binding().buffer.read_bytes(0, &mut [0]).is_err());
            drop(owner);
            drop(product);
            drop(x);
            batch.submit().wait()?;
            for value in y
                .read()?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
            {
                if word == 0 {
                    assert_eq!(value, 0.0);
                } else {
                    assert!(!value.is_finite());
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires MOESPRESSO_TEST_PACKAGE and exclusive GPU ownership"]
    fn selected_real_gguf_q8_row_parallel_shared_and_index_match_plain_matvec_and_fp64()
    -> Result<()> {
        let package = crate::package::Package::open(std::env::var("MOESPRESSO_TEST_PACKAGE")?)?;
        let metal = Metal::new()?;
        for name in [
            "layers.0.mlp.shared_expert.gate_proj",
            "layers.0.mlp.shared_expert.up_proj",
            "layers.3.mixer.module.indexer.index_qk_proj",
            "layers.47.mlp.shared_expert.gate_proj",
            "layers.47.mlp.shared_expert.up_proj",
            "layers.0.mlp.shared_expert.down_proj",
            "layers.0.mixer.module.in_proj_qkv",
            "layers.0.mixer.module.in_proj_z",
            "layers.0.mixer.module.out_proj",
            "layers.3.mixer.module.q_proj",
            "layers.3.mixer.module.k_proj",
            "layers.3.mixer.module.v_proj",
            "layers.3.mixer.module.o_proj",
            "layers.1.ple.key_proj",
        ] {
            let weight = package.direct_weight(name)?;
            let geometry = DenseGeometry::from_weight(&weight)?;
            assert_eq!(
                geometry.parallel_q8_matvec(),
                name != "layers.0.mlp.shared_expert.down_proj",
                "real consumer {name} selected the wrong mapping"
            );
            compare(&metal, &weight, &input(geometry.input()), true)?;
        }
        Ok(())
    }
}
