//! GDN parameter representations shared by decode and prefill.

use super::GdnWeights;
use crate::package::gguf::qwen::Semantics;
use crate::package::{DirectWeight, WeightFormat};
use anyhow::{Result, ensure};

pub(crate) struct Parameters {
    pub conv: Vec<u8>,
    pub rate: Vec<u8>,
    pub bias: Vec<u8>,
    pub norm: Vec<u8>,
    pub gguf_tiled: bool,
}

/// GGUF decay rates arrive negated; native packages store the log rate.
fn small(
    weight: &DirectWeight,
    shape: &[usize],
    semantics: Semantics,
    gguf_tiled: bool,
) -> Result<Vec<u8>> {
    let parameter = weight.small_parameter(shape, semantics)?;
    ensure!(
        parameter.f32 == gguf_tiled,
        "{} storage differs from the other GDN parameters",
        weight.role
    );
    ensure!(
        !parameter.f32
            || semantics != Semantics::NegativeExponential
            || parameter.values.iter().all(|&value| value <= 0.0),
        "GDN GGUF decay rates must be nonpositive"
    );
    Ok(parameter.bytes)
}

pub(crate) fn resolve(weights: &GdnWeights<'_>) -> Result<Parameters> {
    let gguf_tiled = matches!(weights.a_log.format, WeightFormat::Gguf { .. });
    for (weight, shape) in [
        (weights.qkv, [10240, 2560]),
        (weights.gate, [6144, 2560]),
        (weights.beta, [48, 2560]),
        (weights.decay, [48, 2560]),
        (weights.output, [2560, 6144]),
    ] {
        ensure!(
            weight.format.is_dense_storage(WeightFormat::Q6K) && weight.shape == shape,
            "GDN projection format or shape differs"
        );
        crate::kquant::DenseGeometry::from_weight(weight)?;
    }
    ensure!(
        weights.eps.is_finite() && weights.eps > 0.0,
        "GDN epsilon must be finite and positive"
    );
    ensure!(
        weights.conv.shape == [10240, 1, 4] || (!gguf_tiled && weights.conv.shape == [10240, 4, 1]),
        "GDN convolution parameter geometry differs"
    );
    Ok(Parameters {
        conv: small(
            weights.conv,
            &weights.conv.shape,
            Semantics::Plain,
            gguf_tiled,
        )?,
        rate: small(
            weights.a_log,
            &[48],
            Semantics::NegativeExponential,
            gguf_tiled,
        )?,
        bias: small(weights.dt_bias, &[48], Semantics::Plain, gguf_tiled)?,
        norm: small(weights.norm, &[128], Semantics::Plain, gguf_tiled)?,
        gguf_tiled,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml::Codec;
    use half::{bf16, f16};

    #[test]
    fn raw_parameters_preserve_rates_and_promote_without_rounding() -> Result<()> {
        let rates = [-0.0f32, -0.50001526, -3.125];
        let weight = DirectWeight {
            role: "GDN rate".into(),
            shape: vec![3],
            format: WeightFormat::Gguf {
                codec: Codec::F32,
                semantics: Semantics::NegativeExponential,
            },
            bytes: rates.into_iter().flat_map(f32::to_le_bytes).collect(),
        };
        assert_eq!(
            small(&weight, &[3], Semantics::NegativeExponential, true)?,
            weight.bytes
        );
        for codec in [Codec::F16, Codec::Bf16] {
            let value = match codec {
                Codec::F16 => f16::from_f32(1.0 + 1.0 / 1024.0).to_f32(),
                _ => 1.125,
            };
            let bytes = match codec {
                Codec::F16 => f16::from_f32(value).to_le_bytes(),
                _ => bf16::from_f32(value).to_le_bytes(),
            };
            let weight = DirectWeight {
                role: "GDN parameter".into(),
                shape: vec![1],
                bytes: bytes.to_vec(),
                format: WeightFormat::Gguf {
                    codec,
                    semantics: Semantics::Plain,
                },
            };
            assert_eq!(
                small(&weight, &[1], Semantics::Plain, true)?,
                value.to_le_bytes()
            );
        }
        Ok(())
    }

    #[test]
    fn rates_reject_positive_nonfinite_and_semantic_mismatches() {
        for value in [0.5, f32::NAN, f32::NEG_INFINITY] {
            let weight = DirectWeight {
                role: "GDN rate".into(),
                shape: vec![1],
                bytes: value.to_le_bytes().to_vec(),
                format: WeightFormat::Gguf {
                    codec: Codec::F32,
                    semantics: Semantics::NegativeExponential,
                },
            };
            assert!(small(&weight, &[1], Semantics::NegativeExponential, true).is_err());
            assert!(small(&weight, &[1], Semantics::Plain, true).is_err());
        }
        let native = DirectWeight {
            role: "GDN A_log".into(),
            shape: vec![1],
            format: WeightFormat::Bf16,
            bytes: bf16::from_f32(0.5).to_le_bytes().to_vec(),
        };
        assert_eq!(
            small(&native, &[1], Semantics::NegativeExponential, false).unwrap(),
            native.bytes
        );
        assert!(small(&native, &[1], Semantics::NegativeExponential, true).is_err());
    }
}
