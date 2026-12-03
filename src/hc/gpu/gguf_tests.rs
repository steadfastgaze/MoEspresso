use super::*;
use crate::ggml::Codec;
use crate::hc_batch::HcBatch;
use crate::package::gguf::qwen::Semantics;
use half::f16;

pub(super) fn matrix(codec: Codec, n: usize, k: usize, scale: f32) -> DirectWeight {
    let mut bytes = vec![0; n * k * if codec == Codec::F32 { 4 } else { 2 }];
    for row in 0..n {
        let column = if n == 4 { row * 2560 } else { row % k };
        let index = row * k + column;
        if codec == Codec::F32 {
            bytes[index * 4..index * 4 + 4].copy_from_slice(&scale.to_le_bytes());
        } else {
            bytes[index * 2..index * 2 + 2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
        }
    }
    DirectWeight {
        role: "synthetic HC projection".into(),
        shape: vec![n, k],
        bytes,
        format: WeightFormat::Gguf {
            codec,
            semantics: Semantics::Plain,
        },
    }
}

fn words(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|word| u16::from_le_bytes(*word))
        .collect()
}

fn round(value: f32) -> f32 {
    bf16::from_f32(value).to_f32()
}
fn sigmoid(value: f32) -> f32 {
    let tail = round(1.0 / round(1.0 + round(value.abs().exp())));
    if value < 0.0 { tail } else { round(1.0 - tail) }
}

#[test]
fn gguf_hc_gamma_stages_and_shared_batch_match_independent_reference() -> Result<()> {
    let metal = Metal::new()?;
    let gamma: Vec<f32> = (0..EXPANDED)
        .map(|i| 0.5 + (i % 7) as f32 / 8.0 + 1.0 / 65536.0)
        .collect();
    let norm = DirectWeight {
        role: "synthetic HC gamma".into(),
        shape: vec![EXPANDED],
        format: WeightFormat::Gguf {
            codec: Codec::F32,
            semantics: Semantics::Gamma,
        },
        bytes: gamma.iter().flat_map(|v| v.to_le_bytes()).collect(),
    };
    let down_scale = 0.125 + 1.0 / 8192.0;
    let up_scale = 0.5 + 1.0 / 1024.0;
    let injection_scale = 0.5 + 1.0 / 65536.0;
    let down = matrix(Codec::F16, LOWRANK, EXPANDED, down_scale);
    let up = matrix(Codec::F16, EXPANDED, LOWRANK, up_scale);
    let inject = matrix(Codec::F32, 4, EXPANDED, injection_scale);
    for with_injection in [false, true] {
        let mut cell = HcBlock::from_weights(
            &metal,
            &norm,
            &down,
            &up,
            with_injection.then_some(&inject),
            1e-6,
        )?;
        let batch = HcBatch::from_decode(&metal, &cell)?;
        let residual: Vec<u16> = (0..2 * EXPANDED)
            .map(|i| bf16::from_f32(((i * 7 % 17) as f32 - 8.0) / 8.0).to_bits())
            .collect();
        let pending: Vec<u16> = (0..2 * WIDTH)
            .map(|i| bf16::from_f32((i % 5) as f32 / 16.0).to_bits())
            .collect();
        let injections: Vec<u16> = (0..8)
            .map(|i| bf16::from_f32((i % 4 + 1) as f32 / 2.0).to_bits())
            .collect();
        let full = batch.run_stages(&residual, Some((&pending, &injections)), 2)?;
        for row in 0..2 {
            let res = &residual[row * EXPANDED..(row + 1) * EXPANDED];
            let out = &pending[row * WIDTH..(row + 1) * WIDTH];
            let injection = &injections[row * 4..(row + 1) * 4];
            let bytes = |values: &[u16]| {
                values
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>()
            };
            let stages = cell
                .submit(&bytes(res), Some((&bytes(out), &bytes(injection))))?
                .wait_stages()?;
            let updated: Vec<f32> = (0..EXPANDED)
                .map(|i| {
                    round(
                        bf16::from_bits(res[i]).to_f32()
                            + round(
                                bf16::from_bits(out[i % WIDTH]).to_f32()
                                    * bf16::from_bits(injection[i / WIDTH]).to_f32(),
                            ),
                    )
                })
                .collect();
            let mut normalized = Vec::new();
            for branch in 0..4 {
                let sum: f64 = updated[branch * WIDTH..(branch + 1) * WIDTH]
                    .iter()
                    .map(|&x| f64::from(x).powi(2))
                    .sum();
                for d in 0..WIDTH {
                    let i = branch * WIDTH + d;
                    normalized.push(
                        bf16::from_f64(
                            f64::from(updated[i])
                                / (sum / WIDTH as f64 + f64::from(1e-6f32)).sqrt()
                                * f64::from(gamma[i]),
                        )
                        .to_bits(),
                    );
                }
            }
            assert_eq!(words(&stages.normalized_bf16), normalized);
            let projected_down: Vec<f32> = normalized[..LOWRANK]
                .iter()
                .map(|&v| round(bf16::from_bits(v).to_f32() * down_scale))
                .collect();
            let lowrank: Vec<f32> = projected_down
                .iter()
                .map(|&v| {
                    let x = round(v * 0.25);
                    round(x * sigmoid(x))
                })
                .collect();
            let projected_up: Vec<f32> = (0..EXPANDED)
                .map(|i| round(lowrank[i % LOWRANK] * up_scale))
                .collect();
            let mixed: Vec<u16> = (0..WIDTH)
                .map(|d| {
                    let sum = (0..4).fold(0.0, |sum, b| {
                        let i = b * WIDTH + d;
                        round(
                            sum + round(
                                sigmoid(projected_up[i]) * bf16::from_bits(normalized[i]).to_f32(),
                            ),
                        )
                    });
                    bf16::from_f32(sum * 0.25).to_bits()
                })
                .collect();
            assert_eq!(
                words(&stages.projected_down_bf16),
                projected_down
                    .iter()
                    .map(|&v| bf16::from_f32(v).to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(words(&stages.mixed_bf16), mixed);
            assert_eq!(
                &full.normalized[row * EXPANDED..(row + 1) * EXPANDED],
                normalized
            );
            assert_eq!(&full.mixed[row * WIDTH..(row + 1) * WIDTH], mixed);
            assert_eq!(
                words(&stages.projected_up_bf16),
                projected_up
                    .iter()
                    .map(|&v| bf16::from_f32(v).to_bits())
                    .collect::<Vec<_>>()
            );
            if with_injection {
                let expected: Vec<u16> = (0..4)
                    .map(|b| {
                        bf16::from_f32(
                            2.0 * sigmoid(round(
                                round(
                                    bf16::from_bits(normalized[b * WIDTH]).to_f32()
                                        * injection_scale,
                                ) * 0.25,
                            )),
                        )
                        .to_bits()
                    })
                    .collect();
                assert_eq!(words(stages.injection_bf16.as_ref().unwrap()), expected);
                assert_eq!(
                    &full.injection.as_ref().unwrap()[row * 4..(row + 1) * 4],
                    expected
                );
            }
        }
        drop(cell);
        assert_eq!(
            batch
                .run_stages(&residual, Some((&pending, &injections)), 2)?
                .mixed,
            full.mixed
        );
    }
    Ok(())
}
