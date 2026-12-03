use super::*;
use crate::package::DirectWeight;

fn projection(metal: &Metal, row: &[u16; EXPERTS]) -> Result<DenseMatvec> {
    let mut weights = vec![0; EXPERTS * HIDDEN * 2];
    for (expert, bits) in row.iter().enumerate() {
        weights[expert * HIDDEN * 2..expert * HIDDEN * 2 + 2].copy_from_slice(&bits.to_le_bytes());
    }
    DenseMatvec::new(
        metal,
        &DirectWeight {
            role: "resident router fixture".into(),
            format: WeightFormat::Bf16,
            shape: vec![EXPERTS, HIDDEN],
            bytes: weights,
        },
    )
}

fn route(
    metal: &Metal,
    projection: &DenseMatvec,
    selector: &CachePriorRouter,
    hidden: &Buffer,
    scratch: &RouterScratch,
    map: Option<&[u32; EXPERTS]>,
    mode: RoutingMode,
) -> Result<(Vec<u16>, RoutingOutput)> {
    let mut batch = metal.batch()?;
    let encoded = encode_router(projection, selector, &mut batch, hidden, map, mode, scratch)?;
    batch.submit().wait()?;
    encoded.read()
}

fn same(left: &(Vec<u16>, RoutingOutput), right: &(Vec<u16>, RoutingOutput)) {
    assert_eq!(left.0, right.0);
    assert_eq!(left.1.ids, right.1.ids);
    assert_eq!(left.1.scores_bf16, right.1.scores_bf16);
    assert_eq!(left.1.changed, right.1.changed);
}

#[test]
fn resident_selector_matches_full_hints_on_ties_and_requested_modes() -> Result<()> {
    let metal = Metal::new()?;
    let hidden = metal.shared_buffer(HIDDEN * 2)?;
    hidden.write_bytes(0, &vec![0; HIDDEN * 2])?;
    hidden.write_bytes(0, &bf16::ONE.to_bits().to_le_bytes())?;
    let selector = CachePriorRouter::new(&metal)?;
    let original = RouterScratch::new(&metal)?;
    let resident = RouterScratch::new(&metal)?;
    let full = std::array::from_fn(|index| index as u32);
    let untouched = (EXPERTS as u32).to_le_bytes().repeat(EXPERTS);
    for row in [
        [0; EXPERTS],
        [bf16::from_f32(1000.0).to_bits(); EXPERTS],
        std::array::from_fn(|index| bf16::from_f32((index % 17) as f32 / 4.0 - 2.0).to_bits()),
    ] {
        let projection = projection(&metal, &row)?;
        for mode in [RoutingMode::Unbiased, RoutingMode::CachePrior] {
            let expected = route(
                &metal,
                &projection,
                &selector,
                &hidden,
                &original,
                Some(&full),
                mode,
            )?;
            let actual = route(
                &metal,
                &projection,
                &selector,
                &hidden,
                &resident,
                None,
                RoutingMode::Unbiased,
            )?;
            same(&actual, &expected);
            assert_eq!(actual.1.changed, [0]);
            let mut bytes = vec![0; untouched.len()];
            resident.map.read_bytes(0, &mut bytes)?;
            assert_eq!(bytes, untouched);
        }
    }
    let projection = projection(&metal, &[0; EXPERTS])?;
    let mut bounded = [EXPERTS as u32; EXPERTS];
    bounded[0] = 0;
    let expected = selector.route(
        &metal,
        &[0; EXPERTS],
        [&bounded; 3],
        RoutingMode::CachePrior,
    )?;
    let actual = route(
        &metal,
        &projection,
        &selector,
        &hidden,
        &original,
        Some(&bounded),
        RoutingMode::CachePrior,
    )?;
    assert_eq!(actual.1.ids, expected.ids);
    assert_eq!(actual.1.scores_bf16, expected.scores_bf16);
    assert_eq!(actual.1.changed, expected.changed);
    assert!(actual.1.changed[0] > 0 && actual.1.ids.contains(&0));
    assert!(
        route(
            &metal,
            &projection,
            &selector,
            &hidden,
            &resident,
            None,
            RoutingMode::CachePrior
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn unused_map_preserves_reservation_and_cancelled_retry() -> Result<()> {
    let metal = Metal::new()?;
    let projection = projection(&metal, &[0; EXPERTS])?;
    let selector = CachePriorRouter::new(&metal)?;
    let hidden = metal.shared_buffer(HIDDEN * 2)?;
    hidden.write_bytes(0, &vec![0; HIDDEN * 2])?;
    let scratch = RouterScratch::new(&metal)?;
    let mut batch = metal.batch()?;
    encode_router(
        &projection,
        &selector,
        &mut batch,
        &hidden,
        None,
        RoutingMode::Unbiased,
        &scratch,
    )?;
    assert!(
        encode_router(
            &projection,
            &selector,
            &mut batch,
            &hidden,
            None,
            RoutingMode::Unbiased,
            &scratch
        )
        .is_err()
    );
    assert!(scratch.map.write_bytes(0, &0u32.to_le_bytes()).is_err());
    assert!(scratch.map.check_host_access(0, EXPERTS * 4).is_err());
    drop(batch);
    scratch.map.check_host_access(0, EXPERTS * 4)?;
    assert!(scratch.map.check_host_access(0, EXPERTS * 4 + 1).is_err());
    let result = route(
        &metal,
        &projection,
        &selector,
        &hidden,
        &scratch,
        None,
        RoutingMode::Unbiased,
    )?;
    assert_eq!(result.1.changed, [0]);
    Ok(())
}

#[test]
fn native_router_rounds_sub_bf16_projection_gaps_before_selection() -> Result<()> {
    let metal = Metal::new()?;
    let mut weights = vec![0; EXPERTS * HIDDEN * 2];
    for expert in 0..EXPERTS {
        weights[expert * HIDDEN * 2..expert * HIDDEN * 2 + 2]
            .copy_from_slice(&bf16::ONE.to_bits().to_le_bytes());
    }
    weights[2..4].copy_from_slice(&bf16::from_f32(1.0 / 1024.0).to_bits().to_le_bytes());
    let projection = DenseMatvec::new(
        &metal,
        &DirectWeight {
            role: "BF16 router boundary fixture".into(),
            format: WeightFormat::Bf16,
            shape: vec![EXPERTS, HIDDEN],
            bytes: weights,
        },
    )?;
    let hidden = metal.shared_buffer(HIDDEN * 2)?;
    hidden.write_bytes(0, &vec![0; HIDDEN * 2])?;
    hidden.write_bytes(0, &bf16::ONE.to_bits().to_le_bytes().repeat(2))?;
    let selector = CachePriorRouter::new(&metal)?;
    let full = std::array::from_fn(|index| index as u32);
    // Exact binary sums are 1 + 2^-10 for expert zero and 1 elsewhere.
    // Both round to BF16 1, so the selector must see a complete tie.
    let logits = [bf16::ONE.to_bits(); EXPERTS];
    let expected = selector.route(&metal, &logits, [&full; 3], RoutingMode::Unbiased)?;
    for (map, mode) in [
        (Some(&full), RoutingMode::CachePrior),
        (None, RoutingMode::Unbiased),
    ] {
        let scratch = RouterScratch::new(&metal)?;
        let actual = route(&metal, &projection, &selector, &hidden, &scratch, map, mode)?;
        assert_eq!(actual.0, logits);
        assert_eq!(actual.1.ids, expected.ids);
        assert_eq!(actual.1.scores_bf16, expected.scores_bf16);
        assert_eq!(actual.1.changed, expected.changed);
    }
    Ok(())
}

#[test]
#[ignore = "requires MOESPRESSO_TEST_PACKAGE and exclusive GPU ownership"]
fn selected_full_resident_mlp_matches_hint_path() -> Result<()> {
    let package = Package::open(std::env::var("MOESPRESSO_TEST_PACKAGE")?)?;
    let metal = Metal::new()?;
    let mut mlp = Qwen4Mlp::new(&metal, &package, 2, EXPERTS)?;
    assert!(!mlp.experts.is_full_identity_resident());
    let input = metal.shared_buffer(HIDDEN * 2)?;
    let values: Vec<_> = (0..HIDDEN)
        .map(|i| bf16::from_f32((i % 17) as f32 / 16.0 - 0.5).to_bits())
        .collect();
    input.write_bytes(0, &words_to_bytes(&values))?;
    let status = DeviceStatus::new(&metal)?;
    {
        let mut stream = metal.stream()?;
        let error = mlp
            .run_device(&mut stream, &input, RoutingMode::Unbiased, &status)
            .err()
            .context("unpublished full-capacity pool was accepted")?;
        assert!(format!("{error:#}").contains("full identity residency"));
    }
    mlp.seed_residents(&(0..EXPERTS as u32).collect::<Vec<_>>())?;
    assert!(mlp.experts.is_full_identity_resident());
    for mode in [RoutingMode::Unbiased, RoutingMode::CachePrior] {
        status.reset()?;
        let mut stream = metal.stream()?;
        let hints = mlp.experts.residency_map()?;
        let router = mlp.encode_router_device(stream.batch()?, &input, &hints, mode)?;
        status.encode_bf16(stream.batch()?, &input)?;
        status.encode_bf16(stream.batch()?, &router.logits)?;
        let routed = mlp.experts.encode_full_resident_device(
            stream.batch()?,
            &input,
            &router.ids,
            &router.scores,
            &router.changed,
            status.flag_buffer(),
            None,
        )?;
        mlp.encode_shared_device(stream.batch()?, &input, &routed)?;
        status.encode_bf16(stream.batch()?, &mlp.scratch.final_output)?;
        stream.wait()?;
        status.check()?;
        let expected = read_words(&mlp.scratch.final_output, HIDDEN)?;
        let expected_route = router.read()?;
        status.reset()?;
        let mut stream = metal.stream()?;
        let output = mlp.run_device(&mut stream, &input, mode, &status)?;
        stream.wait()?;
        status.check()?;
        assert_eq!(read_words(&output.output, HIDDEN)?, expected);
        assert_eq!(output.changed_routes, 0);
        let actual_route = CachePriorRouter::read_output(
            RoutingGeometry::new(1)?,
            &mlp.router_scratch.ids,
            &mlp.router_scratch.scores,
            &mlp.router_scratch.changed,
        )?;
        assert_eq!(actual_route.ids, expected_route.1.ids);
        assert_eq!(actual_route.scores_bf16, expected_route.1.scores_bf16);
        assert_eq!(actual_route.changed, expected_route.1.changed);
    }
    Ok(())
}

#[test]
#[ignore = "requires explicit Qwen GGUF and exclusive Metal ownership"]
fn selected_gguf_joined_shared_expert_matches_separate_branch() -> Result<()> {
    let package = Package::open(std::env::var("MOESPRESSO_TEST_PACKAGE")?)?;
    let metal = Metal::new()?;
    let status = DeviceStatus::new(&metal)?;
    let input = metal.shared_buffer(HIDDEN * 2)?;
    let mut state = 0x2545_f491_u32;
    for layer in [0, 47] {
        let mut mlp = Qwen4Mlp::new(&metal, &package, layer, EXPERTS)?;
        assert!(mlp.joined_shared.is_some());
        mlp.seed_residents(&(0..EXPERTS as u32).collect::<Vec<_>>())?;
        for _ in 0..8 {
            let values: Vec<_> = (0..HIDDEN)
                .map(|i| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let unit = (state >> 8) as f32 / (1 << 24) as f32 - 0.5;
                    let scale = if i % 251 == 0 { 24.0 } else { 3.0 };
                    bf16::from_f32(unit * scale).to_bits()
                })
                .collect();
            input.write_bytes(0, &words_to_bytes(&values))?;
            let poison = |buffer: &Buffer| buffer.write_bytes(0, &vec![0xff; buffer.byte_len()]);
            status.reset()?;
            let mut stream = metal.stream()?;
            let hints = mlp.experts.residency_map()?;
            let router =
                mlp.encode_router_device(stream.batch()?, &input, &hints, RoutingMode::Unbiased)?;
            let routed = mlp.experts.encode_full_resident_device(
                stream.batch()?,
                &input,
                &router.ids,
                &router.scores,
                &router.changed,
                status.flag_buffer(),
                None,
            )?;
            mlp.encode_shared_device(stream.batch()?, &input, &routed)?;
            status.encode_bf16(stream.batch()?, &mlp.scratch.final_output)?;
            stream.wait()?;
            status.check()?;
            let expected = read_words(&mlp.scratch.final_output, HIDDEN)?;
            for buffer in [
                &mlp.scratch.activation,
                &mlp.scratch.down,
                &mlp.scratch.scalar_logit,
                &mlp.scratch.final_output,
            ] {
                poison(buffer)?;
            }
            status.reset()?;
            let mut stream = metal.stream()?;
            let output = mlp.run_device(&mut stream, &input, RoutingMode::Unbiased, &status)?;
            stream.wait()?;
            status.check()?;
            assert_eq!(read_words(&output.output, HIDDEN)?, expected);
        }
    }
    Ok(())
}
