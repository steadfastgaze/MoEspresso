use super::*;
use crate::ggml::Codec;
use crate::package::gguf::qwen::Semantics;

fn gguf_report() -> PackageFootprint {
    let mut footprint = ordinary_report();
    footprint.prefill_layout = PrefillWorkspaceLayout {
        gguf: true,
        dense: [4_587_520; 4],
    };
    footprint.direct.resident_parameter_extra_bytes = 143_360;
    let projection = [422_400, 422_400, 645_120];
    for layer in &mut footprint.expert_layers {
        layer.projection_bytes_per_slot = projection;
        layer.packed_bytes_per_slot = 1_489_920;
        layer.full_bundle_payload_bytes = 512 * 1_489_920;
    }
    footprint.packed_expert_bytes_per_uniform_slot = 48 * 1_489_920;
    footprint.full_expert_bundle_payload_bytes =
        512 * footprint.packed_expert_bytes_per_uniform_slot;
    footprint
}

#[test]
fn gguf_pool_core_metadata_and_replacement_address_bytes_are_explicit() -> Result<()> {
    let footprint = gguf_report();
    let other_core = ORDINARY_CORE_BUFFER_BYTES - 48 * NATIVE_EXPERT_CORE_BYTES;
    for capacity in [10, 16, 93, 511, 512] {
        let fixed = footprint.core_reserve_bytes()? - other_core
            + footprint.expert_storage_metadata_bytes(capacity)?;
        assert_eq!(fixed, 48 * if capacity == 512 { 204_028 } else { 204_004 });
    }
    assert_eq!(footprint.expert_storage_metadata_bytes(16)?, 48 * 12_268);
    assert_eq!(footprint.expert_storage_metadata_bytes(512)?, 48 * 12_292);
    let estimate = footprint.estimate_ordinary_path(ordinary_input(32, 17, 96))?;
    let plan = plan_from_ordinary_estimate(
        &estimate,
        footprint.packed_expert_bytes_per_uniform_slot,
        96,
        estimate.accounted_component_sum_bytes,
        estimate.accounted_component_sum_bytes,
    )?;
    let control = ExpertCapacityControlBudget::from_admission(&footprint, &estimate, &plan)?;
    assert_eq!(control.replacement_address_table_overlap_bytes, 48 * 12_264);
    assert_eq!(control.prefill_layout, footprint.prefill_layout);
    Ok(())
}

#[test]
fn small_parameter_promotions_and_ple_duplicates_are_charged_beyond_source_bytes() -> Result<()> {
    let embedding = DirectHeader {
        module_path: "embedding".into(),
        role: "embedding".into(),
        format: WeightFormat::Gguf {
            codec: Codec::Bf16,
            semantics: Semantics::Plain,
        },
        shape: vec![248320, 2560],
        bytes: 248320 * 2560 * 2,
    };
    let small = |name: &str, codec, count: usize, gamma| DirectHeader {
        module_path: name.into(),
        role: "small parameter".into(),
        format: WeightFormat::Gguf {
            codec,
            semantics: if gamma {
                Semantics::Gamma
            } else {
                Semantics::Plain
            },
        },
        shape: vec![count],
        bytes: count * if codec == Codec::F32 { 4 } else { 2 },
    };
    let headers = [
        embedding,
        small(
            "layers.0.attention_residual.hc_norm",
            Codec::F16,
            10240,
            true,
        ),
        small("layers.3.mixer.module.q_norm", Codec::Bf16, 256, true),
        small("layers.1.ple.norm_key", Codec::F32, 10240, true),
        small("layers.1.ple.norm_query", Codec::F16, 10240, true),
        small("layers.1.ple.norm_conv", Codec::Bf16, 10240, true),
        small("layers.1.ple.conv1d", Codec::F32, 40960, false),
    ];
    let config = serde_json::json!({"vocab_size": 248320, "hidden_size": 2560});
    let direct = direct_payload(&headers, &config)?;
    assert_eq!(
        direct.auxiliary_bytes,
        headers[1..].iter().map(|h| h.bytes as u64).sum::<u64>()
    );
    let promoted_other = (10240 + 256) * 2;
    let ple = 10240 * 2 + 10240 * 4 + 10240 * 4 + 40960 * 2;
    assert_eq!(direct.resident_parameter_extra_bytes, promoted_other + ple);
    let mut footprint = gguf_report();
    footprint.direct.resident_parameter_extra_bytes = 0;
    let before = footprint.estimate_ordinary_path(ordinary_input(32, 17, 16))?;
    footprint.direct.resident_parameter_extra_bytes = direct.resident_parameter_extra_bytes;
    let after = footprint.estimate_ordinary_path(ordinary_input(32, 17, 16))?;
    assert_eq!(
        after.direct_wire_payload_bytes,
        before.direct_wire_payload_bytes
    );
    assert_eq!(
        after.startup_phase_peak_bytes - before.startup_phase_peak_bytes,
        direct.resident_parameter_extra_bytes
    );
    assert_eq!(
        after.engine_construction_phase_peak_bytes - before.engine_construction_phase_peak_bytes,
        direct.resident_parameter_extra_bytes
    );
    assert_eq!(
        after.serving_phase_peak_bytes - before.serving_phase_peak_bytes,
        direct.resident_parameter_extra_bytes
    );
    Ok(())
}

#[test]
fn ple_owned_parameter_payloads_match_source_and_duplicate_accounting() -> Result<()> {
    for format in [
        WeightFormat::Bf16,
        WeightFormat::Gguf {
            codec: Codec::F32,
            semantics: Semantics::Plain,
        },
        WeightFormat::Gguf {
            codec: Codec::F16,
            semantics: Semantics::Plain,
        },
        WeightFormat::Gguf {
            codec: Codec::Bf16,
            semantics: Semantics::Plain,
        },
    ] {
        let mut headers = vec![DirectHeader {
            module_path: "embedding".into(),
            role: "embedding".into(),
            format: WeightFormat::Q8_0,
            shape: vec![1, 32],
            bytes: 34,
        }];
        let mut owned = 0;
        for name in ["norm_key", "norm_query", "norm_conv", "conv1d"] {
            let norm = name != "conv1d";
            let shape = if norm { vec![10240] } else { vec![10240, 1, 4] };
            let elements = shape.iter().product::<usize>();
            let format = match format {
                WeightFormat::Gguf { codec, .. } => WeightFormat::Gguf {
                    codec,
                    semantics: if norm {
                        Semantics::Gamma
                    } else {
                        Semantics::Plain
                    },
                },
                other => other,
            };
            let scalar_bytes = if matches!(
                format,
                WeightFormat::Gguf {
                    codec: Codec::F32,
                    ..
                }
            ) {
                4
            } else {
                2
            };
            let weight = crate::package::DirectWeight {
                role: format!("ple.{name}"),
                format,
                shape: shape.clone(),
                bytes: vec![0; elements * scalar_bytes],
            };
            let semantics = if norm {
                Semantics::Gamma
            } else {
                Semantics::Plain
            };
            let parameter = weight.small_parameter(&shape, semantics)?;
            // The owner retains bytes and values, and uploads one exact byte copy.
            owned += 2 * parameter.bytes.len() as u64 + 4 * parameter.values.len() as u64;
            headers.push(DirectHeader {
                module_path: format!("layers.1.ple.{name}"),
                role: weight.role,
                format,
                shape,
                bytes: weight.bytes.len(),
            });
        }
        let direct = direct_payload(
            &headers,
            &serde_json::json!({"vocab_size": 1, "hidden_size": 32}),
        )?;
        assert_eq!(
            owned,
            direct.auxiliary_bytes
                + 71_680 * 2
                + 71_680 * 4
                + direct.resident_parameter_extra_bytes
        );
    }
    Ok(())
}

#[test]
fn gguf_queued_projection_maps_and_packed_startup_have_separate_bounds() -> Result<()> {
    let rows = 17;
    let native = runtime_workspaces(rows, 512, 0, false)?[1];
    let gguf = runtime_workspaces(rows, 512, 0, true)?[1];
    assert_eq!(
        gguf.metal_requested_bytes - native.metal_requested_bytes,
        48 * (4096 - 2064)
    );
    let native_bounded = runtime_workspaces(rows, 16, 0, false)?[1];
    let gguf_bounded = runtime_workspaces(rows, 16, 0, true)?[1];
    let native_mlp = 2048 + 16 * 64 + 80 * rows as u64;
    let gguf_mlp = 2048 * 65 + 40 * rows as u64;
    assert_eq!(
        gguf_bounded.metal_requested_bytes - native_bounded.metal_requested_bytes,
        48 * (gguf_mlp - native_mlp)
    );
    let mut footprint = gguf_report();
    footprint.direct.largest_direct_payload_bytes = 0;
    let estimate = footprint.estimate_ordinary_path(ordinary_input(32, rows, 96))?;
    assert_eq!(
        estimate
            .startup_workspace_across_candidates
            .host_logical_bytes,
        expert_reader_workspace_bytes(1_489_920, 96)?
    );
    Ok(())
}

#[test]
fn gguf_phase_returns_and_width_admission_use_the_same_workspace_recipe() -> Result<()> {
    let footprint = gguf_report();
    let context = 4096;
    let old = footprint.prefill_layout.requested_bytes(context, 2048)? as u64;
    let new = footprint.prefill_layout.requested_bytes(context, 4096)? as u64;
    let per_slot = footprint.packed_expert_bytes_per_uniform_slot;
    let other = 8u64 << 30;
    let root = ExpertCapacityControlBudget {
        initial_capacity: 96,
        maximum_capacity: 96,
        startup_budget_bytes: other + old + 96 * per_slot,
        effective_budget_bytes: other + old + 96 * per_slot + 48 * 12_264,
        initial_serving_peak_bytes: other + old + 96 * per_slot,
        packed_expert_bytes_per_slot: per_slot,
        replacement_address_table_overlap_bytes: 48 * 12_264,
        process_overhead_allowance_bytes: 2 << 30,
        operating_growth: true,
        prefill_layout: footprint.prefill_layout,
    };
    let available = root.workspace_budget_after_release(context, 2048, 64)?;
    assert_eq!(available, old + 32 * per_slot + 48 * 12_264);
    assert!(new <= available);
    let wide = root.with_prefill_width(&footprint, context, 2048, 4096)?;
    assert_eq!(wide.prefill_layout, root.prefill_layout);
    let mut wrong = gguf_report();
    wrong.prefill_layout = PrefillWorkspaceLayout::NATIVE;
    assert!(
        root.with_prefill_width(&wrong, context, 2048, 4096)
            .is_err()
    );
    let estimate = footprint.estimate_ordinary_path(ordinary_input(513, 17, 96))?;
    let ceiling = estimate.accounted_component_sum_bytes + (4u64 << 30);
    let plan = plan_from_ordinary_estimate(&estimate, per_slot, 96, ceiling, ceiling)?;
    let (upgraded, _, rows) = footprint.upgrade_prefill_capacity_to(513, estimate, plan, 2048)?;
    assert_eq!(rows, 2048);
    assert_eq!(
        upgraded.prefill_workspace_requested_bytes,
        footprint.prefill_layout.requested_bytes(513, 2048)? as u64
    );
    Ok(())
}

const SERVING_CONTEXT: usize = 131072;

fn drafting_report() -> PackageFootprint {
    let mut footprint = gguf_report();
    footprint.prediction_payload_bytes = 1 << 30;
    footprint
}

/// Budget that holds exactly `slots` bounded expert slots with nothing
/// reserved for drafting, under the serving defaults of `plan_speculation`.
fn budget_for_slots(footprint: &PackageFootprint, slots: u64) -> Result<u64> {
    let (_, probe) = footprint.plan_ordinary_capacity_with_cache_budgets(
        SERVING_CONTEXT,
        u64::MAX,
        24 << 30,
        2 << 30,
        1 << 30,
        512 << 20,
    )?;
    let per_slot = footprint.packed_expert_bytes_per_uniform_slot;
    Ok(probe.accounted_peak_bytes - probe.slots as u64 * per_slot + slots * per_slot)
}

fn plan_speculation(
    footprint: &PackageFootprint,
    budget: u64,
    requested: Option<bool>,
) -> Result<(CapacityPlan, Speculation)> {
    let (_, plan, speculation) = footprint.plan_ordinary_capacity_with_speculation(
        SERVING_CONTEXT,
        u64::MAX,
        budget,
        2 << 30,
        1 << 30,
        512 << 20,
        requested,
    )?;
    Ok((plan, speculation))
}

#[test]
fn default_speculation_drafts_while_its_reserve_keeps_the_adaptive_floor() -> Result<()> {
    let footprint = drafting_report();
    let reserve_bytes = footprint.speculation_reserve_bytes(SERVING_CONTEXT)?;
    let reserved_slots = reserve_bytes.div_ceil(footprint.packed_expert_bytes_per_uniform_slot);
    for slots in [ADAPTIVE_FLOOR_SLOTS as u64 + reserved_slots, 200, 400] {
        let budget = budget_for_slots(&footprint, slots)?;
        let (plan, speculation) = plan_speculation(&footprint, budget, None)?;
        assert_eq!(speculation, Speculation::On { reserve_bytes });
        assert_eq!(plan.slots as u64, slots - reserved_slots);
    }
    Ok(())
}

#[test]
fn default_speculation_is_dropped_when_its_reserve_breaks_the_adaptive_floor() -> Result<()> {
    let footprint = drafting_report();
    let reserve_bytes = footprint.speculation_reserve_bytes(SERVING_CONTEXT)?;
    let reserved_slots = reserve_bytes.div_ceil(footprint.packed_expert_bytes_per_uniform_slot);
    let floor = ADAPTIVE_FLOOR_SLOTS as u64;
    assert!(reserved_slots > 10);

    // One slot short of the floor with the reserve. Without it the pool lies
    // in the bounded range at or above the floor, which adaptive memory manages.
    let budget = budget_for_slots(&footprint, floor + reserved_slots - 1)?;
    let (plan, speculation) = plan_speculation(&footprint, budget, None)?;
    assert_eq!(
        speculation,
        Speculation::BelowFloor {
            reserve_bytes,
            slots: Some(ADAPTIVE_FLOOR_SLOTS - 1),
        }
    );
    assert!(!speculation.enabled());
    assert_eq!(speculation.reserve_bytes(), 0);
    assert_eq!(plan.slots as u64, floor + reserved_slots - 1);
    assert!((ADAPTIVE_FLOOR_SLOTS..512).contains(&plan.slots));
    assert_eq!(plan, plan_speculation(&footprint, budget, Some(false))?.0);

    // A budget the reserve does not fit in still admits without drafting.
    let budget = budget_for_slots(&footprint, 10)?;
    let (plan, speculation) = plan_speculation(&footprint, budget, None)?;
    assert_eq!(
        speculation,
        Speculation::BelowFloor {
            reserve_bytes,
            slots: None,
        }
    );
    assert_eq!(plan.slots, 10);
    Ok(())
}

#[test]
fn required_speculation_drafts_below_the_adaptive_floor() -> Result<()> {
    let footprint = drafting_report();
    let reserve_bytes = footprint.speculation_reserve_bytes(SERVING_CONTEXT)?;
    let reserved_slots = reserve_bytes.div_ceil(footprint.packed_expert_bytes_per_uniform_slot);
    let budget = budget_for_slots(&footprint, ADAPTIVE_FLOOR_SLOTS as u64 + reserved_slots - 1)?;
    let (plan, speculation) = plan_speculation(&footprint, budget, Some(true))?;
    assert_eq!(speculation, Speculation::On { reserve_bytes });
    assert_eq!(plan.slots, ADAPTIVE_FLOOR_SLOTS - 1);
    assert!(plan_speculation(&footprint, budget_for_slots(&footprint, 10)?, Some(true)).is_err());
    Ok(())
}

#[test]
fn package_without_a_prediction_block_is_admitted_as_before() -> Result<()> {
    let footprint = ordinary_report();
    for slots in [10, ADAPTIVE_FLOOR_SLOTS as u64 - 1, 201] {
        let budget = budget_for_slots(&footprint, slots)?;
        let before = footprint.plan_ordinary_capacity_with_cache_budgets(
            SERVING_CONTEXT,
            u64::MAX,
            budget,
            2 << 30,
            1 << 30,
            512 << 20,
        )?;
        assert_eq!(before.1.slots as u64, slots);
        for requested in [None, Some(false)] {
            let (estimate, plan, speculation) = footprint.plan_ordinary_capacity_with_speculation(
                SERVING_CONTEXT,
                u64::MAX,
                budget,
                2 << 30,
                1 << 30,
                512 << 20,
                requested,
            )?;
            assert_eq!((estimate, plan), before);
            assert_eq!(speculation, Speculation::Off);
        }
        assert!(plan_speculation(&footprint, budget, Some(true)).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires MOESPRESSO_TEST_PACKAGE; checks exact Qwen GGUF headers without Metal"]
fn selected_gguf_runtime_inventory_preserves_header_only_accounting() -> Result<()> {
    let package = Package::open(std::env::var("MOESPRESSO_TEST_PACKAGE")?)?;
    let footprint = PackageFootprint::from_package(&package)?;
    assert_eq!(footprint.prefill_layout.dense, [4_587_520; 4]);
    assert_eq!(footprint.direct.resident_parameter_extra_bytes, 143_360);
    assert_eq!(
        footprint.packed_expert_bytes_per_uniform_slot,
        48 * package.expert_layer(0)?.row_bytes as u64
    );
    assert_eq!(footprint.expert_storage_metadata_bytes(16)?, 48 * 12_268);
    assert_eq!(footprint.expert_storage_metadata_bytes(512)?, 48 * 12_292);
    for capacity in [512, 2048, 4096, 8192] {
        let estimated = footprint.estimate_fixed_capacity_prefill(17, 16, capacity, 2 << 30)?;
        assert_eq!(
            estimated.prefill_workspace_requested_bytes,
            footprint.prefill_layout.requested_bytes(17, capacity)? as u64
        );
    }
    Ok(())
}
