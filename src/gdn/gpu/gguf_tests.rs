use super::*;
use crate::gdn_batch::GdnBatch;
use crate::ggml::Codec;
use crate::metal::testing::Guarded;
use crate::package::WeightFormat;
use crate::package::gguf::qwen::Semantics;
use half::f16;

fn raw(shape: Vec<usize>, values: Vec<f32>, semantics: Semantics) -> DirectWeight {
    DirectWeight {
        role: "synthetic GDN parameter".into(),
        shape,
        format: WeightFormat::Gguf {
            codec: Codec::F32,
            semantics,
        },
        bytes: values.into_iter().flat_map(f32::to_le_bytes).collect(),
    }
}

fn q8(n: usize, k: usize, sparse: bool) -> DirectWeight {
    let row_bytes = k / 32 * 34;
    let mut bytes = vec![0; n * row_bytes];
    for row in 0..n {
        bytes[row * row_bytes..row * row_bytes + 2]
            .copy_from_slice(&f16::from_f32(1.0 / 16.0).to_le_bytes());
        bytes[row * row_bytes + 2] = if sparse && row % 128 != 0 {
            0
        } else {
            (row / 128 % 7 + 1) as u8
        };
    }
    DirectWeight {
        role: "synthetic GDN Q8 projection".into(),
        shape: vec![n, k],
        bytes,
        format: WeightFormat::Gguf {
            codec: Codec::Q8_0,
            semantics: Semantics::Plain,
        },
    }
}

fn values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|word| bf16::from_bits(u16::from_le_bytes(*word)).to_f32())
        .collect()
}

#[test]
fn gguf_gdn_rates_convolution_and_shared_batch_preserve_source_semantics() -> Result<()> {
    let metal = Metal::new()?;
    let qkv = q8(CONV, HIDDEN, true);
    let gate = q8(VALUE, HIDDEN, false);
    let projection = |offset: i32| {
        raw(
            vec![HEADS, HIDDEN],
            (0..HEADS * HIDDEN)
                .map(|i| {
                    if i % HIDDEN == 0 {
                        ((i / HIDDEN % 7) as i32 + offset) as f32 / 32.0
                    } else {
                        0.0
                    }
                })
                .collect(),
            Semantics::Plain,
        )
    };
    let beta = projection(1);
    let decay = projection(-3);
    let output = q8(HIDDEN, VALUE, false);
    let taps = [0.25, -0.5, 0.125, 0.75 + 1.0 / 65536.0];
    let conv = raw(vec![CONV, 1, 4], taps.repeat(CONV), Semantics::Plain);
    let rates: Vec<f32> = (0..HEADS)
        .map(|i| -0.25 - i as f32 / 64.0 - 1.0 / 65536.0)
        .collect();
    let biases: Vec<f32> = (0..HEADS)
        .map(|i| 0.125 + i as f32 / 128.0 + 1.0 / 65536.0)
        .collect();
    let rate = raw(vec![HEADS], rates.clone(), Semantics::NegativeExponential);
    let bias = raw(vec![HEADS], biases.clone(), Semantics::Plain);
    let norm = raw(
        vec![128],
        vec![1.125 + 1.0 / 65536.0; 128],
        Semantics::Plain,
    );
    let weights = || GdnWeights {
        qkv: &qkv,
        gate: &gate,
        beta: &beta,
        decay: &decay,
        output: &output,
        conv: &conv,
        a_log: &rate,
        dt_bias: &bias,
        norm: &norm,
        eps: 1e-6,
    };
    let mut cell = GdnCell::new(&metal, weights())?;
    assert!(cell.gguf_tiled);
    let shared = cell.shared_weights();
    assert_eq!(shared.a_log.byte_len(), HEADS * 4);
    assert_eq!(shared.norm.byte_len(), 128 * 4);
    let batch = GdnBatch::from_decode(&metal, &cell)?;
    let input: Vec<u8> = [1.0, 0.5, 1.5]
        .into_iter()
        .flat_map(|value| {
            (0..HIDDEN)
                .flat_map(move |i| bf16::from_f32(if i == 0 { value } else { 0.0 }).to_le_bytes())
        })
        .collect();
    let zero = GdnState::zero(&metal)?;
    let full = batch.submit(&input, 3, &zero)?.wait_stages()?;
    let mut state = GdnState::zero(&metal)?;
    for token in 0..3 {
        let stages = cell
            .submit(
                &input[token * HIDDEN * 2..(token + 1) * HIDDEN * 2],
                &mut state,
            )?
            .wait_stages()?;
        let logits = values(&stages.decay_logits_bf16);
        for head in 0..HEADS {
            let x = f64::from(logits[head]) + f64::from(biases[head]);
            let expected = (f64::from(rates[head]) * x.exp().ln_1p()).exp();
            let actual =
                f32::from_le_bytes(stages.decay_f32[head * 4..head * 4 + 4].try_into().unwrap());
            assert!((f64::from(actual) - expected).abs() <= 6.0 * f64::from(f32::EPSILON));
        }
        let recurrence = values(&stages.recurrence_bf16);
        let gate = values(&stages.gate_bf16);
        let norm_gate = values(&stages.norm_gate_bf16);
        for head in 0..HEADS {
            let start = head * 128;
            let square: f64 = recurrence[start..start + 128]
                .iter()
                .map(|&value| f64::from(value).powi(2))
                .sum();
            let inverse = (square / 128.0 + f64::from(1e-6f32)).sqrt().recip();
            for dimension in 0..128 {
                let index = start + dimension;
                let normalized = bf16::from_f64(f64::from(recurrence[index]) * inverse).to_f64();
                let weighted =
                    bf16::from_f64(normalized * f64::from(1.125f32 + 1.0 / 65536.0)).to_f64();
                let expected = bf16::from_f64(weighted / (1.0 + (-f64::from(gate[index])).exp()));
                assert_eq!(norm_gate[index], expected.to_f32());
            }
        }
        for (name, bytes, width) in [
            ("qkv_bf16", &stages.qkv_bf16, CONV * 2),
            ("decay_f32", &stages.decay_f32, HEADS * 4),
            ("query_bf16", &stages.query_bf16, KEY * 2),
            ("key_bf16", &stages.key_bf16, KEY * 2),
            ("recurrence_bf16", &stages.recurrence_bf16, VALUE * 2),
            ("norm_gate_bf16", &stages.norm_gate_bf16, VALUE * 2),
            ("output_bf16", &stages.output_bf16, HIDDEN * 2),
        ] {
            assert_eq!(
                bytes,
                &full.stages[name][token * width..(token + 1) * width],
                "{name} token {token}"
            );
        }
    }
    let projected = values(&full.stages["qkv_bf16"]);
    let convolved = values(&full.stages["conv_bf16"]);
    for token in 0..3 {
        for channel in 0..CONV {
            let expected: f64 = taps
                .iter()
                .enumerate()
                .map(|(tap, &weight)| {
                    let position = token + tap;
                    let value = if position < 3 {
                        0.0
                    } else {
                        projected[(position - 3) * CONV + channel]
                    };
                    f64::from(weight) * f64::from(value)
                })
                .sum();
            assert_eq!(
                convolved[token * CONV + channel],
                bf16::from_f64(expected).to_f32()
            );
        }
    }
    assert_eq!(state.snapshot()?, full.output.state.snapshot()?);
    assert_eq!(state.frontier()?, 3);
    drop(cell);
    assert_eq!(
        batch.submit(&input, 3, &zero)?.wait_stages()?.stages,
        full.stages
    );
    Ok(())
}

#[test]
fn gguf_gdn_tiled_heads_match_fp64_in_decode_and_both_batch_scans() -> Result<()> {
    let metal = Metal::new()?;
    let source = format!("{}\n{}", SOURCE, crate::gdn_batch::METAL_SOURCE);
    let rows = 9;
    let data = |count: usize, seed: &mut u32| -> Vec<f32> {
        (0..count)
            .map(|_| {
                *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                bf16::from_f32(((*seed >> 24) as f32 - 128.0) / 4096.0).to_f32()
            })
            .collect()
    };
    let mut seed = 37;
    let query = data(rows * KEY, &mut seed);
    let key = data(rows * KEY, &mut seed);
    let value = data(rows * VALUE, &mut seed);
    let beta: Vec<f32> = (0..rows * HEADS)
        .map(|i| 0.125 + (i % 7) as f32 / 32.0)
        .collect();
    let decay: Vec<f32> = (0..rows * HEADS)
        .map(|i| 0.875 + (i % 5) as f32 / 64.0)
        .collect();
    let initial = data(HEADS * 128 * 128, &mut seed);
    let mut expected_state: Vec<f64> = initial.iter().map(|&v| f64::from(v)).collect();
    let mut expected_output = vec![0.0; rows * VALUE];
    for token in 0..rows {
        for head in 0..HEADS {
            let kb = token * KEY + (head % 16) * 128;
            for row in 0..128 {
                let base = (head * 128 + row) * 128;
                let state = &mut expected_state[base..base + 128];
                let mut memory = 0.0;
                for (d, state) in state.iter_mut().enumerate() {
                    *state *= f64::from(decay[token * HEADS + head]);
                    memory += *state * f64::from(key[kb + d]);
                }
                let index = token * VALUE + head * 128 + row;
                let correction =
                    (f64::from(value[index]) - memory) * f64::from(beta[token * HEADS + head]);
                for (d, state) in state.iter_mut().enumerate() {
                    *state += correction * f64::from(key[kb + d]);
                    expected_output[index] += *state * f64::from(query[kb + d]);
                }
            }
        }
    }
    let upload_bf = |values: &[f32]| {
        uploaded(
            &metal,
            &values
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
                .collect::<Vec<_>>(),
        )
    };
    let q = upload_bf(&query)?;
    let k = upload_bf(&key)?;
    let v = upload_bf(&value)?;
    let b = upload_bf(&beta)?;
    let g = uploaded(
        &metal,
        &decay
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    for name in [
        "gdn_recurrence_gguf",
        "gdn_batch_recurrence_gguf",
        "gdn_batch_recurrence_r4_gguf",
    ] {
        let pipeline = metal.compile_msl_strict(&source, name)?;
        let guarded_state = Guarded::tail(&metal, RECURRENT_BYTES)?;
        let state = guarded_state.buffer();
        state.write_bytes(
            0,
            &initial
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        let guarded_output = Guarded::tail(&metal, rows * VALUE * 2)?;
        let output = guarded_output.buffer();
        let mut command = metal.batch()?;
        if name == "gdn_recurrence_gguf" {
            for token in 0..rows {
                let bindings = [
                    (&q, token * KEY * 2),
                    (&k, token * KEY * 2),
                    (&v, token * VALUE * 2),
                    (&g, token * HEADS * 4),
                    (&b, token * HEADS * 2),
                    (state, 0),
                    (output, token * VALUE * 2),
                ]
                .map(|(buffer, offset)| Binding { buffer, offset });
                // SAFETY: Each command owns disjoint state rows and one output row, ordered in time.
                unsafe {
                    command.dispatch_1d(&pipeline, &bindings, HEADS * 32 * 128, 128)?;
                }
            }
        } else {
            let threads = if name.ends_with("r4_gguf") { 32 } else { 128 };
            let bindings = [&q, &k, &v, &g, &b, state, state, output]
                .map(|buffer| Binding { buffer, offset: 0 });
            // SAFETY: Inputs cover all rows; each group owns disjoint in-place recurrent elements.
            unsafe {
                command.dispatch_1d_with_inline(
                    &pipeline,
                    &bindings,
                    &[&(rows as u32).to_le_bytes()],
                    HEADS * 32 * threads,
                    threads,
                )?;
            }
        }
        command.submit().wait()?;
        let bytes = guarded_state.read()?;
        // Bounded magnitudes and nine recurrence steps use the native scan oracle allowance.
        let allowance = 32.0 * f64::from(f32::EPSILON) * (rows + 1) as f64 / 32.0;
        for (word, &expected) in bytes.as_chunks::<4>().0.iter().zip(&expected_state) {
            let actual = f64::from(f32::from_le_bytes(*word));
            assert!(
                actual.is_finite() && (actual - expected).abs() <= allowance,
                "{name} state"
            );
        }
        for (word, &expected) in guarded_output
            .read()?
            .as_chunks::<2>()
            .0
            .iter()
            .zip(&expected_output)
        {
            let actual = bf16::from_bits(u16::from_le_bytes(*word)).to_f64();
            let rounded = bf16::from_f64(expected.abs());
            let ulp = bf16::from_bits(rounded.to_bits() + 1).to_f64() - rounded.to_f64();
            assert!(
                actual.is_finite() && (actual - expected).abs() <= ulp + allowance,
                "{name} output"
            );
        }
    }
    Ok(())
}
