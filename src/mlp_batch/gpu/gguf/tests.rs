use super::*;
use crate::metal::testing::Guarded;

#[test]
#[ignore = "requires explicit Qwen GGUF and exclusive Metal ownership"]
fn selected_gguf_prefill_matches_decoded_rows_across_residency() -> Result<()> {
    let package = Package::open(std::env::var("MOESPRESSO_TEST_PACKAGE")?)?;
    check_selected_prefill(&package, &[0], &[17], &[16, EXPERTS])
}

pub(in crate::mlp_batch::gpu) fn check_selected_prefill(
    package: &Package,
    layers: &[usize],
    row_counts: &[usize],
    capacities: &[usize],
) -> Result<()> {
    check_selected_prefill_rows(package, layers, row_counts, capacities, false)
}

#[test]
#[ignore = "requires explicit Qwen GGUF and exclusive Metal ownership"]
fn selected_gguf_tiled_prefill_matches_staged_fp64_across_residency() -> Result<()> {
    let package = Package::open(std::env::var("MOESPRESSO_TEST_PACKAGE")?)?;
    check_selected_prefill_rows(&package, &[0], &[65, 129], &[16, EXPERTS], false)
}

#[test]
#[ignore = "requires explicit Qwen GGUF and exclusive Metal ownership"]
fn selected_gguf_tiled_union_fit_preserves_exact_residency() -> Result<()> {
    let package = Package::open(std::env::var("MOESPRESSO_TEST_PACKAGE")?)?;
    check_selected_prefill_rows(&package, &[0], &[65], &[16, EXPERTS], true)
}

fn check_selected_prefill_rows(
    package: &Package,
    layers: &[usize],
    row_counts: &[usize],
    capacities: &[usize],
    repeated_input: bool,
) -> Result<()> {
    ensure!(
        package.gguf_model().is_some(),
        "selected prefill fixture requires GGUF"
    );
    let metal = Metal::new()?;
    let status = DeviceStatus::new(&metal)?;
    let mut exercised_grouping = false;
    let mut exercised_union_fit = false;
    for &layer in layers {
        let mlp = MlpBatch::new(&metal, package, layer)?;
        let source = package.expert_layer(layer)?;
        mlp.gguf
            .set(Pipelines::new(&metal, source.has_q4_codecs())?)
            .map_err(|_| anyhow::anyhow!("fixture pipelines already initialized"))?;
        for &rows in row_counts {
            let mut random = 71u32;
            let input_bytes: Vec<_> = (0..rows * HIDDEN)
                .flat_map(|index| {
                    if repeated_input && index % HIDDEN == 0 {
                        random = 71;
                    }
                    random = random.wrapping_mul(1664525).wrapping_add(1013904223);
                    bf16::from_f32(((random >> 24) as f32 - 128.0) / 1024.0)
                        .to_bits()
                        .to_le_bytes()
                })
                .collect();
            let input = upload(&metal, &input_bytes)?;
            let scratch = MlpBatchScratch::new_gguf(&metal, rows + 1)?;
            let native = MlpBatchScratch::new(&metal, rows + 1)?;
            assert_eq!(scratch.byte_len() - native.byte_len(), (rows + 1) * 89600);
            drop(native);
            let dense = DenseBatchScratch::new(&metal, mlp.dense_scratch_bytes(rows + 1)?)?;
            let mut across_residency = None;
            for &capacity in capacities {
                let mut pool = BoundedExperts::with_workspace(
                    &metal,
                    source.clone(),
                    capacity,
                    crate::package::ExpertRowWorkspace::with_prefill_reader(source.row_bytes)?,
                )?;
                if capacity == EXPERTS {
                    pool.seed_residents(&(0..512).collect::<Vec<_>>())?;
                }
                let before = pool.snapshot();
                for buffer in [
                    &scratch.packed_activation,
                    scratch.gguf_up.as_ref().unwrap(),
                    &scratch.packed_down,
                    &scratch.base.routed,
                    &scratch.base.output,
                ] {
                    buffer.write_bytes(0, &vec![0x5a; buffer.byte_len()])?;
                }
                status.reset()?;
                let mut stream = metal.stream()?;
                mlp.run_device(
                    &mut stream,
                    &input,
                    rows,
                    &scratch,
                    &dense,
                    &mut pool,
                    None,
                    &status,
                )?;
                stream.wait()?;
                status.check()?;
                if capacity == EXPERTS {
                    assert_eq!(pool.snapshot(), before);
                }
                for (buffer, cells, fp32) in [
                    (&scratch.packed_activation, rows * ROUTES * SHARED, true),
                    (
                        scratch.gguf_up.as_ref().unwrap(),
                        rows * ROUTES * SHARED,
                        true,
                    ),
                    (&scratch.packed_down, rows * ROUTES * HIDDEN, true),
                    (&scratch.base.routed, rows * HIDDEN, false),
                    (&scratch.base.output, rows * HIDDEN, false),
                ] {
                    let bytes = read(buffer)?;
                    let written = cells * if fp32 { 4 } else { 2 };
                    ensure!(
                        bytes[written..].iter().all(|&b| b == 0x5a),
                        "GGUF producer changed the inactive output guard"
                    );
                    let finite = if fp32 {
                        bytes[..written]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .all(|word| f32::from_le_bytes(*word).is_finite())
                    } else {
                        bytes[..written]
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .all(|word| bf16::from_bits(u16::from_le_bytes(*word)).is_finite())
                    };
                    ensure!(finite, "GGUF producer emitted a nonfinite intermediate");
                }
                let ids = read(&scratch.base.ids)?;
                let selected: Vec<_> = ids[..rows * ROUTES * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| u32::from_le_bytes(*b))
                    .collect();
                if capacity != EXPERTS {
                    let (_, groups, sorted) = planned_chunks(&selected, capacity)?;
                    exercised_grouping |= sorted && groups.len() > 1;
                    if repeated_input {
                        ensure!(
                            !sorted && groups.len() == 1 && groups[0].active.len() == ROUTES,
                            "repeated-input fixture must exercise an unsorted complete union"
                        );
                        exercised_union_fit = true;
                    } else if capacity == 16 || rows == *row_counts.iter().max().unwrap() {
                        ensure!(
                            sorted && groups.len() > 1,
                            "bounded check must exercise overlapping sorted groups: layer {layer}, rows {rows}, capacity {capacity}"
                        );
                    }
                }
                let scores = read(&scratch.base.scores)?;
                let routed = read(&scratch.base.routed)?;
                let final_output = read(&scratch.base.output)?;
                let stable = (ids, scores, final_output);
                if let Some(expected) = &across_residency {
                    assert_eq!(
                        &stable, expected,
                        "GGUF unbiased routes or output changed across residency"
                    );
                } else {
                    across_residency = Some(stable.clone());
                }
                if rows > 64 {
                    check_staged_selected_rows(
                        &source,
                        &input_bytes,
                        rows,
                        &selected,
                        &stable.1,
                        &routed,
                        &scratch,
                    )?;
                } else {
                    let mut reference = BoundedExperts::new(&metal, source.clone(), 16)?;
                    for row in 0..rows {
                        let row_ids: Vec<_> = stable.0[row * ROUTES * 4..(row + 1) * ROUTES * 4]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|v| u32::from_le_bytes(*v))
                            .collect();
                        let expected = reference.run(
                            &input_bytes[row * HIDDEN * 2..(row + 1) * HIDDEN * 2],
                            row_ids.as_slice().try_into().unwrap(),
                            &stable.1[row * ROUTES * 2..(row + 1) * ROUTES * 2],
                        )?;
                        assert_eq!(
                            &routed[row * HIDDEN * 2..(row + 1) * HIDDEN * 2],
                            expected,
                            "prefill routed row differs from independently dispatched decode at layer {layer}, row {row}, capacity {capacity}"
                        );
                    }
                }
            }
        }
    }
    ensure!(
        if repeated_input {
            exercised_union_fit
        } else {
            exercised_grouping
        },
        "GGUF fixture did not exercise its bounded reconstruction case"
    );
    Ok(())
}

/// Tiled arithmetic has explicit operand staging and a different FP32
/// accumulation order, so both endpoint rows are checked against independently
/// decoded FP64 projections, while the original top-ten reduction must be
/// preserved exactly.
#[allow(clippy::too_many_arguments)]
fn check_staged_selected_rows(
    source: &ExpertLayer,
    input: &[u8],
    rows: usize,
    ids: &[u32],
    scores: &[u8],
    routed: &[u8],
    scratch: &MlpBatchScratch,
) -> Result<()> {
    let mid = tiles::tests::floats(&scratch.packed_activation)?;
    let up = tiles::tests::floats(scratch.gguf_up.as_ref().unwrap())?;
    let down = tiles::tests::floats(&scratch.packed_down)?;
    for row in [0, rows - 1] {
        let input: Vec<_> = input[row * HIDDEN * 2..(row + 1) * HIDDEN * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|word| bf16::from_le_bytes(*word).to_f32())
            .collect();
        for route in 0..ROUTES {
            let pair = row * ROUTES + route;
            let bytes = source.read_row(ids[pair] as usize)?;
            let projection = Projection::ALL
                .map(|kind| source.projection(kind).bytes(&bytes))
                .into_iter()
                .collect::<Result<Vec<_>>>()?;
            let decoded = tiles::tests::DecodedExpert::new(
                projection.try_into().unwrap(),
                source.has_q4_codecs(),
            )?;
            decoded
                .check_pair(
                    &input,
                    &mid[pair * SHARED..(pair + 1) * SHARED],
                    &up[pair * SHARED..(pair + 1) * SHARED],
                    &down[pair * HIDDEN..(pair + 1) * HIDDEN],
                )
                .with_context(|| format!("staged real GGUF row {row} route {route}"))?;
        }
    }
    for row in 0..rows {
        for col in 0..HIDDEN {
            let mut fused = 0.0f32;
            for route in 0..ROUTES {
                let pair = row * ROUTES + route;
                let score = bf16::from_le_bytes(scores[pair * 2..pair * 2 + 2].try_into()?);
                fused = score.to_f32().mul_add(down[pair * HIDDEN + col], fused);
            }
            let offset = (row * HIDDEN + col) * 2;
            let actual = u16::from_le_bytes(routed[offset..offset + 2].try_into()?);
            ensure!(
                actual == bf16::from_f32(fused).to_bits(),
                "GGUF route-order FMA reduction differs at row {row}, column {col}"
            );
        }
    }
    Ok(())
}

fn reduction_contraction_fixture() -> ([bf16; ROUTES], [f32; ROUTES]) {
    let mut scores = [bf16::ZERO; ROUTES];
    scores[0] = bf16::ONE;
    scores[1] = bf16::from_f32(1.0 + 1.0 / 128.0);
    let mut down = [0.0f32; ROUTES];
    down[1] = f32::from_bits(1.0f32.to_bits() + 1);
    down[0] = -(scores[1].to_f32() * down[1]);
    (scores, down)
}

#[test]
fn packed_prefill_reduction_fuses_routes_in_router_order() -> Result<()> {
    let metal = Metal::new()?;
    let pipelines = Pipelines::new(&metal, false)?;
    let (scores, down) = reduction_contraction_fixture();
    let expected = scores.iter().zip(down).fold(0.0f32, |sum, (score, value)| {
        score.to_f32().mul_add(value, sum)
    });
    let partials = upload(
        &metal,
        &down
            .iter()
            .flat_map(|value| value.to_le_bytes().repeat(HIDDEN))
            .collect::<Vec<_>>(),
    )?;
    let scores = upload(
        &metal,
        &scores
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let output = Guarded::tail(&metal, HIDDEN * 2)?;
    let status = DeviceStatus::new(&metal)?;
    let bind = |buffer| Binding { buffer, offset: 0 };
    let mut command = metal.batch()?;
    // SAFETY: Initialized finite route scores and F32 partials cover one row,
    // the distinct output includes a guarded suffix, and the status starts
    // clear.
    unsafe {
        command.dispatch_1d(
            &pipelines.reduce,
            &[
                bind(&partials),
                bind(&scores),
                bind(output.buffer()),
                bind(status.flag_buffer()),
            ],
            HIDDEN,
            256,
        )?;
    }
    command.submit().wait()?;
    status.check()?;
    for word in output.read()?.as_chunks::<2>().0 {
        assert_eq!(*word, bf16::from_f32(expected).to_le_bytes());
    }
    Ok(())
}
