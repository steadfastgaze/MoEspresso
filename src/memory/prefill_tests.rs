use super::*;
use crate::ggml::Codec;
use crate::package::{DirectWeight, gguf::qwen::Semantics};

fn header(name: &str, codec: Codec, n: usize, k: usize) -> DirectHeader {
    DirectHeader {
        module_path: name.into(),
        role: "synthetic dense parameter".into(),
        format: WeightFormat::Gguf {
            codec,
            semantics: Semantics::Plain,
        },
        shape: vec![n, k],
        bytes: n * codec.row_bytes(k).unwrap(),
    }
}

#[test]
fn header_geometry_matches_payload_validation_without_loading_weights() -> Result<()> {
    for codec in [Codec::F16, Codec::F32, Codec::Bf16, Codec::Q8_0] {
        let header = header("layers.0.mlp.gate", codec, 9, 320);
        let direct = DirectWeight {
            role: header.role.clone(),
            format: header.format,
            shape: header.shape.clone(),
            bytes: vec![0; header.bytes],
        };
        assert_eq!(
            crate::kquant::DenseGeometry::from_header(&header)?,
            crate::kquant::DenseGeometry::from_weight(&direct)?
        );
        let mut invalid = header;
        invalid.bytes -= 1;
        assert!(crate::kquant::DenseGeometry::from_header(&invalid).is_err());
    }
    Ok(())
}

#[test]
fn gguf_prefill_inventory_charges_raw_hc_peak_and_fp32_routed_scratch() -> Result<()> {
    let headers = [
        header(
            "layers.0.attention_residual.input_mix_weight_down",
            Codec::F16,
            320,
            10240,
        ),
        header(
            "layers.0.attention_residual.input_mix_weight_up",
            Codec::F16,
            10240,
            320,
        ),
        header(
            "layers.0.attention_residual.block_inject_weight",
            Codec::F16,
            4,
            10240,
        ),
        header("layers.0.mlp.gate", Codec::F32, 512, 2560),
        header("layers.0.mlp.shared_expert_gate", Codec::F32, 1, 2560),
        header("layers.3.mixer.module.o_proj", Codec::Q8_0, 2560, 6144),
    ];
    let layout = PrefillWorkspaceLayout::from_headers(&headers, true)?;
    assert_eq!(layout.dense, [4_587_520; 4]);
    let peak = crate::dense_batch::DenseBatchPlan::new(
        crate::kquant::DenseGeometry::from_header(&headers[0])?,
        224,
    )?;
    assert_eq!((peak.partitions(), peak.scratch_bytes()), (16, 4_587_520));
    for (index, capacity) in [512, 2048, 4096, 8192].into_iter().enumerate() {
        let old = native_prefill_workspace_bytes_for_capacity(131072, capacity)?;
        let expected =
            old - PrefillWorkspaceLayout::NATIVE.dense[index] + 4_587_520 + capacity * 89_600;
        assert_eq!(layout.requested_bytes(131072, capacity)?, expected);
    }
    assert!(layout.requested_bytes(131072, 513).is_err());
    Ok(())
}

#[test]
fn native_prefill_recipe_and_terminal_projection_exclusion_remain_exact() -> Result<()> {
    let mut router = header("layers.0.mlp.gate", Codec::Bf16, 512, 2560);
    router.format = WeightFormat::Bf16;
    let final_residual = header(
        "final_residual.input_mix_weight_down",
        Codec::F16,
        320,
        10240,
    );
    let layout = PrefillWorkspaceLayout::from_headers(&[router, final_residual], false)?;
    assert_eq!(layout, PrefillWorkspaceLayout::NATIVE);
    for capacity in [512, 2048, 4096, 8192] {
        assert_eq!(
            layout.requested_bytes(4096, capacity)?,
            native_prefill_workspace_bytes_for_capacity(4096, capacity)?
        );
    }
    Ok(())
}
