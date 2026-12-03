use super::*;
use crate::ggml::Codec;
use crate::metal::testing::Guarded;
use crate::package::gguf::qwen::Semantics;
use half::f16;

fn source() -> String {
    format!(
        "{}\n{}",
        include_str!("../../../kernels/metal/hc_batch.metal"),
        crate::hc::GGUF_SOURCE
    )
}

fn separate_reference(block: &mut HcBlock) -> Result<()> {
    block.fused_f16_up = false;
    block.epilogue = block.metal.compile_msl_strict(&source(), "hc_batch_mix")?;
    Ok(())
}

fn bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn values(count: usize, seed: usize, scale: f32) -> Vec<u16> {
    (0..count)
        .map(|i| bf16::from_f32(((i * 37 + seed) % 127) as f32 * scale - 63.0 * scale).to_bits())
        .collect()
}

fn weights() -> [DirectWeight; 4] {
    let norm = DirectWeight {
        role: "synthetic HC gamma".into(),
        shape: vec![EXPANDED],
        format: WeightFormat::Gguf {
            codec: Codec::F32,
            semantics: Semantics::Gamma,
        },
        bytes: (0..EXPANDED)
            .flat_map(|i| (0.75 + (i % 17) as f32 / 32.0).to_le_bytes())
            .collect(),
    };
    let down = super::gguf_tests::matrix(Codec::F16, LOWRANK, EXPANDED, 0.25);
    let mut up = super::gguf_tests::matrix(Codec::F16, EXPANDED, LOWRANK, 0.0);
    up.bytes = (0..EXPANDED * LOWRANK)
        .flat_map(|i| {
            let scale = [1.0 / 1024.0, 1.0 / 32.0, 0.5, 4.0][i % 4];
            f16::from_f32(((i * 59 % 521) as f32 - 260.0) / 311.0 * scale).to_le_bytes()
        })
        .collect();
    let injection = super::gguf_tests::matrix(Codec::F32, BRANCHES, EXPANDED, 0.5);
    [norm, down, up, injection]
}

fn compare_stages(actual: &HcStages, expected: &HcStages) {
    assert_eq!(actual.updated_bf16, expected.updated_bf16);
    assert_eq!(actual.normalized_bf16, expected.normalized_bf16);
    assert_eq!(actual.projected_down_bf16, expected.projected_down_bf16);
    assert_eq!(
        actual.projected_injection_bf16,
        expected.projected_injection_bf16
    );
    assert_eq!(actual.lowrank_bf16, expected.lowrank_bf16);
    assert_eq!(actual.injection_bf16, expected.injection_bf16);
    assert_eq!(actual.projected_up_bf16, expected.projected_up_bf16);
    assert_eq!(actual.mixed_bf16, expected.mixed_bf16);
}

fn capture(block: &HcBlock) -> Result<HcStages> {
    Ok(HcStages {
        updated_bf16: PendingHc::read(&block.scratch.updated)?,
        normalized_bf16: PendingHc::read(&block.scratch.normalized)?,
        projected_down_bf16: PendingHc::read(&block.scratch.projected_down)?,
        projected_injection_bf16: block
            .injection
            .as_ref()
            .map(|_| PendingHc::read(&block.scratch.projected_injection))
            .transpose()?,
        lowrank_bf16: PendingHc::read(&block.scratch.lowrank)?,
        injection_bf16: block
            .injection
            .as_ref()
            .map(|_| PendingHc::read(&block.scratch.injection))
            .transpose()?,
        projected_up_bf16: PendingHc::read(&block.scratch.projected_up)?,
        mixed_bf16: PendingHc::read(&block.scratch.mixed)?,
    })
}

fn compare_complete(
    metal: &Metal,
    norm: &DirectWeight,
    down: &DirectWeight,
    up: &DirectWeight,
    injection: Option<&DirectWeight>,
) -> Result<()> {
    let mut fused = HcBlock::from_weights(metal, norm, down, up, injection, 1e-6)?;
    let mut separate = HcBlock::from_weights(metal, norm, down, up, injection, 1e-6)?;
    assert!(fused.fused_f16_up && separate.fused_f16_up);
    separate_reference(&mut separate)?;
    for scale in [0.0, 1.0 / 32.0, 8.0] {
        let residual = bytes(&values(EXPANDED, 7, scale));
        let pending = bytes(&values(WIDTH, 19, scale * 0.25));
        let inject = bytes(&values(BRANCHES, 41, 1.0 / 64.0));
        for pending in [None, Some((pending.as_slice(), inject.as_slice()))] {
            let expected = separate.submit(&residual, pending)?.wait_stages()?;
            let actual = fused.submit(&residual, pending)?.wait_stages()?;
            compare_stages(&actual, &expected);
        }
    }
    // A row view must include its matching pending operands without touching
    // earlier rows or copying those inputs into the owner's host buffers.
    let upload = |words: Vec<u16>| -> Result<Buffer> {
        let bytes = bytes(&words);
        let buffer = metal.shared_buffer(bytes.len())?;
        buffer.write_bytes(0, &bytes)?;
        Ok(buffer)
    };
    let residual = upload(values(3 * EXPANDED, 11, 1.0 / 32.0))?;
    let pending = upload(values(3 * WIDTH, 23, 1.0 / 128.0))?;
    let injection = upload(values(3 * BRANCHES, 43, 1.0 / 64.0))?;
    let input_bytes = [
        PendingHc::read(&residual)?,
        PendingHc::read(&pending)?,
        PendingHc::read(&injection)?,
    ];
    let mut snapshots = Vec::new();
    for block in [&separate, &fused] {
        let mut command = metal.batch()?;
        // SAFETY: Three complete immutable input rows contain matching operands.
        unsafe {
            block.encode_device_row(&mut command, &residual, Some((&pending, &injection)), 2)?
        };
        assert!(block.scratch.mixed.read_bytes(0, &mut []).is_err());
        assert!(
            block
                .up
                .shared_matrix()
                .binding()
                .buffer
                .read_bytes(0, &mut [])
                .is_err()
        );
        command.submit().wait()?;
        snapshots.push(capture(block)?);
    }
    compare_stages(&snapshots[1], &snapshots[0]);
    assert_eq!(PendingHc::read(&residual)?, input_bytes[0]);
    assert_eq!(PendingHc::read(&pending)?, input_bytes[1]);
    assert_eq!(PendingHc::read(&injection)?, input_bytes[2]);
    let mut invalid = bytes(&values(EXPANDED, 7, 1.0 / 32.0));
    invalid[..2].copy_from_slice(&bf16::NAN.to_le_bytes());
    assert!(fused.submit(&invalid, None).is_err());
    let valid = bytes(&values(EXPANDED, 7, 1.0 / 32.0));
    let mut bad_pending = bytes(&values(WIDTH, 19, 1.0 / 64.0));
    bad_pending[..2].copy_from_slice(&bf16::INFINITY.to_le_bytes());
    let valid_inject = bytes(&values(BRANCHES, 41, 1.0 / 64.0));
    assert!(
        fused
            .submit(&valid, Some((&bad_pending, &valid_inject)))
            .is_err()
    );
    let valid_pending = bytes(&values(WIDTH, 19, 1.0 / 64.0));
    let mut bad_inject = valid_inject;
    bad_inject[..2].copy_from_slice(&bf16::NAN.to_le_bytes());
    assert!(
        fused
            .submit(&valid, Some((&valid_pending, &bad_inject)))
            .is_err()
    );
    let (binding, expected) = (fused.up.shared_matrix(), &up.bytes);
    let mut retained = vec![0; expected.len()];
    binding
        .binding()
        .buffer
        .read_bytes(binding.binding().offset, &mut retained)?;
    assert_eq!(&retained, expected);
    Ok(())
}

#[test]
fn gguf_f16_up_mix_complete_path_matches_separate_bits_with_pending_rows() -> Result<()> {
    let metal = Metal::new()?;
    let [norm, down, up, injection] = weights();
    for injection in [None, Some(&injection)] {
        compare_complete(&metal, &norm, &down, &up, injection)?;
    }
    Ok(())
}

#[test]
fn gguf_f16_up_mix_preserves_guarded_outputs_and_nonfinite_device_behavior() -> Result<()> {
    let metal = Metal::new()?;
    let [norm, down, up, _] = weights();
    let block = HcBlock::from_weights(&metal, &norm, &down, &up, None, 1e-6)?;
    let mix = metal.compile_msl_strict(&source(), "hc_batch_mix")?;
    let matrix = block.up.shared_matrix();
    let normal_before = bytes(&values(EXPANDED, 3, 1.0 / 64.0));
    let normalized = Guarded::with(&metal, &normal_before, 0)?;
    let hidden = metal.shared_buffer(LOWRANK * 2)?;
    for input in [None, Some(bf16::NAN), Some(bf16::INFINITY)] {
        let mut words = values(LOWRANK, 13, 1.0 / 64.0);
        if let Some(value) = input {
            words[0] = value.to_bits();
        }
        hidden.write_bytes(0, &bytes(&words))?;
        let fused_up = Guarded::new(&metal, EXPANDED * 2, 0)?;
        let fused_mix = Guarded::new(&metal, WIDTH * 2, 0)?;
        let separate_up = metal.shared_buffer(EXPANDED * 2)?;
        let separate_mix = Guarded::new(&metal, WIDTH * 2, 0)?;
        let mut command = metal.batch()?;
        // SAFETY: Arbitrary BF16 bits remain memory-safe in the dense encoder;
        // each output and the normalized binding have checked fixed extents.
        unsafe {
            block
                .up
                .encode(&mut command, &hidden, &separate_up, OutputPrecision::Bf16)?;
            command.dispatch_1d(
                &mix,
                &[
                    Binding {
                        buffer: &separate_up,
                        offset: 0,
                    },
                    normalized.binding(),
                    separate_mix.binding(),
                ],
                WIDTH,
                256,
            )?;
            command.dispatch_1d(
                &block.epilogue,
                &[
                    Binding {
                        buffer: &hidden,
                        offset: 0,
                    },
                    matrix.binding(),
                    normalized.binding(),
                    fused_mix.binding(),
                    fused_up.binding(),
                ],
                (WIDTH / 2) * 64,
                64,
            )?;
        }
        command.submit().wait()?;
        let expected_up = PendingHc::read(&separate_up)?;
        for (actual, expected) in [
            (fused_up.read()?, expected_up),
            (fused_mix.read()?, separate_mix.read()?),
        ] {
            for (actual, expected) in actual
                .as_chunks::<2>()
                .0
                .iter()
                .zip(expected.as_chunks::<2>().0)
            {
                let actual = bf16::from_le_bytes(*actual);
                let expected = bf16::from_le_bytes(*expected);
                if expected.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(actual.to_bits(), expected.to_bits());
                }
            }
        }
        assert_eq!(normalized.read()?, normal_before);
        assert_eq!(PendingHc::read(&hidden)?, bytes(&words));
    }
    Ok(())
}

#[test]
#[ignore = "requires MOESPRESSO_TEST_PACKAGE and exclusive GPU ownership"]
fn selected_real_gguf_f16_up_mix_matches_complete_separate_hc_bits() -> Result<()> {
    let package = crate::package::Package::open(std::env::var("MOESPRESSO_TEST_PACKAGE")?)?;
    ensure!(
        package.gguf_model().is_some(),
        "HC reference requires GGUF weights"
    );
    let metal = Metal::new()?;
    for prefix in [
        "layers.0.attention_residual",
        "layers.0.mlp_residual",
        "layers.2.attention_residual",
        "layers.2.mlp_residual",
        "final_residual",
    ] {
        let norm = package.direct_weight(&format!("{prefix}.hc_norm"))?;
        let down = package.direct_weight(&format!("{prefix}.input_mix_weight_down"))?;
        let up = package.direct_weight(&format!("{prefix}.input_mix_weight_up"))?;
        let injection = if prefix == "final_residual" {
            None
        } else {
            Some(package.direct_weight(&format!("{prefix}.block_inject_weight"))?)
        };
        compare_complete(&metal, &norm, &down, &up, injection.as_ref())?;
    }
    Ok(())
}
