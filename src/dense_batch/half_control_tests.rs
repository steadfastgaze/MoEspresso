use super::*;
use crate::ggml::Codec;
use crate::package::gguf::qwen::Semantics;
use crate::package::{DirectHeader, DirectWeight, WeightFormat};
use half::{bf16, f16};

pub(super) const ADDITIONAL_Q8_SHAPES: [(usize, usize); 4] =
    [(640, 2560), (2560, 640), (12288, 2560), (512, 2560)];

pub(super) const ADDITIONAL_Q8_BINDINGS: [(&str, [usize; 2], &[&str]); 7] = [
    (
        "layers.0.mlp.shared_expert.gate_proj",
        [640, 2560],
        &["blk.0.ffn_gate_shexp.weight"],
    ),
    (
        "layers.0.mlp.shared_expert.up_proj",
        [640, 2560],
        &["blk.0.ffn_up_shexp.weight"],
    ),
    (
        "layers.0.mlp.shared_expert.down_proj",
        [2560, 640],
        &["blk.0.ffn_down_shexp.weight"],
    ),
    (
        "layers.3.mixer.module.q_proj",
        [12288, 2560],
        &["blk.3.attn_q.weight"],
    ),
    (
        "layers.3.mixer.module.k_proj",
        [512, 2560],
        &["blk.3.attn_k.weight"],
    ),
    (
        "layers.3.mixer.module.v_proj",
        [512, 2560],
        &["blk.3.attn_v.weight"],
    ),
    (
        "layers.3.mixer.module.indexer.index_qk_proj",
        [640, 2560],
        &["blk.3.indexer.q_proj.weight", "blk.3.indexer.k_proj.weight"],
    ),
];

pub(super) fn format(codec: Codec) -> WeightFormat {
    WeightFormat::Gguf {
        codec,
        semantics: Semantics::Plain,
    }
}

fn geometry(format: WeightFormat, n: usize, k: usize) -> Result<DenseGeometry> {
    let row = match format {
        WeightFormat::Gguf { codec, .. } => codec.row_bytes(k)?,
        WeightFormat::Q8_0 => Codec::Q8_0.row_bytes(k)?,
        WeightFormat::Bf16 => k * 2,
        WeightFormat::Q6K => k / 256 * 210,
    };
    DenseGeometry::from_header(&DirectHeader {
        module_path: "synthetic".into(),
        role: "synthetic".into(),
        format,
        shape: vec![n, k],
        bytes: n * row,
    })
}

#[test]
fn half_control_scope_keeps_native_formats_and_batch_plans() -> Result<()> {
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
        let geometry = geometry(format(codec), n, k)?;
        assert!(gguf_half_control_name(geometry).is_some());
        for rows in [1, 2, 12, 13, 63, 64, 65, 128, 512, 2048] {
            let plan = DenseBatchPlan::new(geometry, rows)?;
            assert_eq!(plan.input_bytes(), rows * k * 2);
            assert_eq!(plan.output_bytes(), rows * n * 2);
            if codec == Codec::Q8_0 {
                assert_eq!(plan.partitions(), 1);
            }
            if rows >= 64 {
                assert_eq!(plan.method(), DenseBatchMethod::Matmul);
            }
        }
    }
    for (format, n, k) in [
        (WeightFormat::Q8_0, 10240, 2560),
        (WeightFormat::Q6K, 10240, 2560),
        (WeightFormat::Bf16, 320, 10240),
        (format(Codec::Bf16), 10240, 2560),
        (format(Codec::F32), 320, 10240),
        (format(Codec::F16), 9, 320),
        (format(Codec::Q8_0), 608, 2560),
        (format(Codec::Q8_0), 2560, 608),
        (format(Codec::Q8_0), 12224, 2560),
        (format(Codec::Q8_0), 512, 2528),
        (format(Codec::Q8_0), 10240, 6144),
        (format(Codec::F32), 512, 2560),
        (format(Codec::F16), 512, 2560),
        (format(Codec::F32), 48, 2560),
        (format(Codec::F16), 4, 10240),
    ] {
        assert!(gguf_half_control_name(geometry(format, n, k)?).is_none());
    }
    for (rows, parts, width) in [(64, 32, 320), (65, 32, 320), (128, 16, 640), (512, 4, 2560)] {
        let plan = DenseBatchPlan::new(geometry(format(Codec::F16), 320, 10240)?, rows)?;
        assert_eq!((plan.partitions, plan.partition_width), (parts, width));
    }
    let plan = DenseBatchPlan::new(geometry(format(Codec::F16), 9, 320)?, 2)?;
    assert_eq!((plan.partitions, plan.partition_width), (16, 16));
    Ok(())
}

#[test]
fn additional_q8_half_scope_keeps_native_storage_and_exact_plans() -> Result<()> {
    for (n, k) in ADDITIONAL_Q8_SHAPES {
        let selected = geometry(format(Codec::Q8_0), n, k)?;
        for native_format in [WeightFormat::Q8_0, WeightFormat::Bf16] {
            let native = geometry(native_format, n, k)?;
            assert!(gguf_half_control_name(native).is_none());
            assert!(!gguf_vector_addresses_aligned(native, 0x1000, 0x2000));
        }
        for rows in [1, 2, 3, 12, 13, 63, 64, 65, 128, 512, 2048, 4096] {
            let actual = DenseBatchPlan::new(selected, rows)?;
            let native = geometry(WeightFormat::Q8_0, n, k)?;
            assert_eq!(actual, DenseBatchPlan::new(native, rows)?);
            assert_eq!(actual.partitions(), 1);
            assert_eq!(actual.scratch_bytes(), 4);
            assert_eq!(actual.output_bytes(), rows * n * 2);
            assert_eq!(actual.input_bytes(), rows * k * 2);
        }
        for semantics in [Semantics::Gamma, Semantics::NegativeExponential] {
            assert!(
                geometry(
                    WeightFormat::Gguf {
                        codec: Codec::Q8_0,
                        semantics,
                    },
                    n,
                    k,
                )
                .is_err()
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires MOESPRESSO_TEST_PACKAGE; CPU-only retained binding inspection"]
fn selected_real_gguf_additional_q8_half_bindings_are_packed_sources() -> Result<()> {
    let package = crate::package::Package::open(std::env::var("MOESPRESSO_TEST_PACKAGE")?)?;
    let model = package.gguf_model().context("expected a GGUF model")?;
    let headers = package.direct_headers()?;
    for (module, shape, sources) in ADDITIONAL_Q8_BINDINGS {
        let header = headers
            .iter()
            .find(|header| header.module_path == module)
            .context("missing selected direct header")?;
        assert_eq!(header.shape, shape, "{module}");
        assert_eq!(header.format, format(Codec::Q8_0), "{module}");
        assert_eq!(header.bytes, shape[0] * Codec::Q8_0.row_bytes(shape[1])?);
        let parameter = &model.parameters[module];
        assert_eq!(parameter.sources.len(), sources.len());
        for (source, name) in parameter.sources.iter().zip(sources) {
            assert!(source.same_source(&model.files.tensors[*name]));
        }
        assert!(gguf_half_control_name(DenseGeometry::from_header(header)?).is_some());
        println!(
            "additional_q8_binding module={module} shape={shape:?} bytes={} sources={sources:?}",
            header.bytes
        );
    }
    for ((n, k), count) in ADDITIONAL_Q8_SHAPES.into_iter().zip([108, 48, 12, 24]) {
        assert_eq!(
            headers
                .iter()
                .filter(|h| h.format == format(Codec::Q8_0) && h.shape == [n, k])
                .count(),
            count,
        );
    }
    for module in [
        "layers.0.mlp.gate",
        "layers.0.mixer.module.in_proj_a",
        "layers.0.mixer.module.in_proj_b",
        "layers.0.attention_residual.block_inject_weight",
    ] {
        let header = headers.iter().find(|h| h.module_path == module).unwrap();
        assert!(gguf_half_control_name(DenseGeometry::from_header(header)?).is_none());
        println!(
            "unchanged_dense_binding module={module} format={:?} shape={:?}",
            header.format, header.shape
        );
    }
    Ok(())
}

pub(super) fn matrix(codec: Codec, n: usize, k: usize, exact: bool) -> DirectWeight {
    let mut bytes = Vec::with_capacity(n * codec.row_bytes(k).unwrap());
    if codec == Codec::F16 {
        for row in 0..n {
            for col in 0..k {
                let value = if exact {
                    if col == row % k { 0.5 } else { 0.0 }
                } else {
                    ((row * 37 + col * 17) % 257) as f32 / 1024.0 - 0.125 + 1.0 / 8192.0
                };
                bytes.extend_from_slice(&f16::from_f32(value).to_le_bytes());
            }
        }
    } else {
        for row in 0..n {
            for block in 0..k / 32 {
                let scale = if exact {
                    1.0 / 256.0
                } else {
                    [1.0 / 1024.0, -1.0 / 32.0, 0.0, 1.0 / 128.0][(row + block) % 4]
                };
                bytes.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
                for col in 0..32 {
                    let quant = if exact {
                        if block * 32 + col == row % k { 64 } else { 0 }
                    } else {
                        ((row * 17 + block * 13 + col * 7) % 256) as i32 - 128
                    };
                    bytes.push(quant as i8 as u8);
                }
            }
        }
    }
    DirectWeight {
        role: "synthetic GGUF half control".into(),
        format: format(codec),
        shape: vec![n, k],
        bytes,
    }
}

// Decode coefficients independently of Metal/GGML helpers, retaining the
// Q8 BF16 coefficient boundary before FP64 accumulation.
pub(super) fn coefficient(weight: &DirectWeight, row: usize, col: usize) -> f64 {
    let k = weight.shape[1];
    match weight.format {
        WeightFormat::Gguf {
            codec: Codec::F16, ..
        } => {
            let offset = (row * k + col) * 2;
            f16::from_le_bytes(weight.bytes[offset..offset + 2].try_into().unwrap()).to_f64()
        }
        WeightFormat::Gguf {
            codec: Codec::Q8_0, ..
        } => {
            let offset = (row * (k / 32) + col / 32) * 34;
            let d =
                f16::from_le_bytes(weight.bytes[offset..offset + 2].try_into().unwrap()).to_f32();
            bf16::from_f32(d * f32::from(weight.bytes[offset + 2 + col % 32] as i8)).to_f64()
        }
        _ => unreachable!(),
    }
}

pub(super) fn dot(weight: &DirectWeight, row: usize, input: &[u16]) -> (f64, f64) {
    input
        .iter()
        .enumerate()
        .fold((0.0, 0.0), |(sum, magnitude), (col, &bits)| {
            let product = coefficient(weight, row, col) * bf16::from_bits(bits).to_f64();
            (sum + product, magnitude + product.abs())
        })
}
