use super::*;
use crate::ggml::Codec;
use crate::package::gguf::qwen::Semantics;
use crate::package::{DirectHeader, WeightFormat};

fn geometry(format: WeightFormat, n: usize, k: usize) -> Result<DenseGeometry> {
    let bytes = match format {
        WeightFormat::Gguf { codec, .. } => n * codec.row_bytes(k)?,
        WeightFormat::Bf16 => n * k * 2,
        WeightFormat::Q8_0 => n * Codec::Q8_0.row_bytes(k)?,
        WeightFormat::Q6K => n * (k / 256 * 210),
    };
    DenseGeometry::from_header(&DirectHeader {
        module_path: "HC injection fixture".into(),
        role: "HC injection fixture".into(),
        format,
        shape: vec![n, k],
        bytes,
    })
}

#[test]
fn hc_injection_scope_preserves_other_formats_and_partition_plans() -> Result<()> {
    let format = WeightFormat::Gguf {
        codec: Codec::F16,
        semantics: Semantics::Plain,
    };
    let g = geometry(format, 4, 10240)?;
    assert!(gguf_hc_injection(g));
    assert!(gguf_half_control_name(g).is_none());
    for (rows, parts, width, bytes) in [
        (32, 32, 320, 16384),
        (128, 32, 320, 65536),
        (512, 32, 320, 262144),
        (2048, 16, 640, 524288),
    ] {
        let p = DenseBatchPlan::new(g, rows)?;
        assert_eq!(
            (p.partitions, p.partition_width, p.scratch_bytes()),
            (parts, width, bytes)
        );
        assert_eq!(p.method, DenseBatchMethod::Matmul);
    }
    assert_eq!(DenseBatchPlan::new(g, 1)?.method, DenseBatchMethod::Matvec);
    for (n, k) in [
        (3, 10240),
        (5, 10240),
        (4, 10208),
        (4, 10272),
        (320, 10240),
        (10240, 320),
    ] {
        assert!(!gguf_hc_injection(geometry(format, n, k)?));
    }
    for format in [
        WeightFormat::Bf16,
        WeightFormat::Q8_0,
        WeightFormat::Q6K,
        WeightFormat::Gguf {
            codec: Codec::Q8_0,
            semantics: Semantics::Plain,
        },
        WeightFormat::Gguf {
            codec: Codec::F32,
            semantics: Semantics::Plain,
        },
    ] {
        assert!(!gguf_hc_injection(geometry(format, 4, 10240)?));
    }
    Ok(())
}

#[test]
fn native_hc_injection_scope_keeps_quantized_row_methods_and_unsplit_plans() -> Result<()> {
    let g = geometry(WeightFormat::Q6K, 4, 10240)?;
    assert!(native_hc_injection(g));
    assert!(!gguf_hc_injection(g));
    assert!(!native_hc_injection(geometry(
        WeightFormat::Bf16,
        512,
        2560
    )?));
    for rows in [1, 2, 3, 10, 12, 13, 17, 63, 64, 65, 128, 512, 2048, 8192] {
        let plan = DenseBatchPlan::new(g, rows)?;
        let expected = if rows <= 2 {
            DenseBatchMethod::Matvec
        } else if rows <= 12 {
            DenseBatchMethod::MultiVector
        } else {
            DenseBatchMethod::Matmul
        };
        assert_eq!(plan.method(), expected);
        assert_eq!(plan.partitions(), 1);
        assert_eq!(plan.scratch_bytes(), 4);
    }
    for (n, k) in [(3, 10240), (5, 10240), (4, 9984), (4, 10496), (320, 10240)] {
        assert!(!native_hc_injection(geometry(WeightFormat::Q6K, n, k)?));
    }
    for format in [
        WeightFormat::Bf16,
        WeightFormat::Q8_0,
        WeightFormat::Gguf {
            codec: Codec::F16,
            semantics: Semantics::Plain,
        },
    ] {
        assert!(!native_hc_injection(geometry(format, 4, 10240)?));
    }
    Ok(())
}
