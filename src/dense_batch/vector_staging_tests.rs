use super::*;
use crate::ggml::Codec;
use crate::package::gguf::qwen::Semantics;
use crate::package::{DirectHeader, WeightFormat};

fn geometry(codec: Codec, n: usize, k: usize) -> Result<DenseGeometry> {
    DenseGeometry::from_header(&DirectHeader {
        module_path: "alignment fixture".into(),
        role: "alignment fixture".into(),
        format: WeightFormat::Gguf {
            codec,
            semantics: Semantics::Plain,
        },
        shape: vec![n, k],
        bytes: n * codec.row_bytes(k)?,
    })
}

#[test]
fn dense_vector_alignment_requires_actual_addresses_and_exact_scope() -> Result<()> {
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
        let geometry = geometry(codec, n, k)?;
        assert!(gguf_vector_addresses_aligned(geometry, 0x1000, 0x2000));
        for input in [0, 0x1002, 0x1004] {
            assert!(!gguf_vector_addresses_aligned(geometry, input, 0x2000));
        }
        assert!(!gguf_vector_addresses_aligned(geometry, 0x1000, 0));
        for offset in 0..8 {
            assert_eq!(
                gguf_vector_addresses_aligned(geometry, 0x1000, 0x2000 + offset),
                offset % if codec == Codec::F16 { 8 } else { 2 } == 0
            );
        }
        for rows in [64, 65, 128, 512, 2048] {
            let plan = DenseBatchPlan::new(geometry, rows)?;
            assert!(plan.partition_width.is_multiple_of(4));
            // Partition bounds are multiples of four, so no four-value load
            // crosses into the next partition.
            for partition in 0..plan.partitions {
                let begin = partition * plan.partition_width;
                let end = if partition + 1 == plan.partitions {
                    k
                } else {
                    begin + plan.partition_width
                };
                assert!(begin.is_multiple_of(4) && end.is_multiple_of(4));
            }
        }
    }
    assert!(!gguf_vector_addresses_aligned(
        geometry(Codec::Q8_0, 608, 2560)?,
        0x1000,
        0x2000
    ));
    let mut header = DirectHeader {
        module_path: "native".into(),
        role: "native".into(),
        format: WeightFormat::Q8_0,
        shape: vec![10240, 2560],
        bytes: 10240 * 80 * 34,
    };
    assert!(!gguf_vector_addresses_aligned(
        DenseGeometry::from_header(&header)?,
        0x1000,
        0x2000
    ));
    header.format = WeightFormat::Q6K;
    header.bytes = 10240 * 10 * 210;
    assert!(!gguf_vector_addresses_aligned(
        DenseGeometry::from_header(&header)?,
        0x1000,
        0x2000
    ));
    Ok(())
}
