use super::*;

fn encode_selector(
    selector: &CachePriorRouter,
    batch: &mut Batch,
    scratch: &MlpBatchScratch,
    rows: usize,
) -> Result<()> {
    let base = &scratch.base;
    let hints = &scratch.unbiased_hints;
    let geometry = RoutingGeometry::new(rows)?;
    // SAFETY: The test initializes every active logit and all hints, and the
    // fixed scratch extents cover the geometry with disjoint selector outputs.
    unsafe {
        selector.encode(
            batch,
            RoutingBuffers {
                logits_bf16: &base.logits,
                gate_slots: hints,
                up_slots: hints,
                down_slots: hints,
                ids: &base.ids,
                scores_bf16: &base.scores,
                changed: &base.changed,
            },
            geometry,
            RoutingMode::Unbiased,
        )
    }
}

#[test]
fn shared_prefill_hints_match_fresh_full_and_bounded_maps_and_survive_reuse() -> Result<()> {
    let metal = Metal::new()?;
    let selector = CachePriorRouter::new(&metal)?;
    let rows = 17;
    let values: Vec<f32> = (0..rows * EXPERTS)
        .map(|index| {
            if index < EXPERTS {
                0.0
            } else {
                (index % 19) as f32 / 1024.0
            }
        })
        .collect();
    let bf16_values: Vec<_> = values
        .iter()
        .map(|&value| bf16::from_f32(value).to_bits())
        .collect();
    let full: [u32; EXPERTS] = std::array::from_fn(|index| index as u32);
    let bounded: [u32; EXPERTS] = std::array::from_fn(|index| {
        if index % 3 == 0 {
            (index % 16) as u32
        } else {
            EXPERTS as u32
        }
    });
    for gguf in [false, true] {
        let scratch = if gguf {
            MlpBatchScratch::new_gguf(&metal, rows)?
        } else {
            MlpBatchScratch::new(&metal, rows)?
        };
        let logits: Vec<u8> = bf16_values.iter().flat_map(|v| v.to_le_bytes()).collect();
        scratch.base.logits.write_bytes(0, &logits)?;
        let before_hints = read(&scratch.unbiased_hints)?;
        assert_eq!(before_hints, 512u32.to_le_bytes().repeat(512));
        for map in [&full, &bounded] {
            let expected = selector.route(&metal, &bf16_values, [map; 3], RoutingMode::Unbiased)?;
            let requested = metal.memory_stats()?.live_requested_buffer_bytes;
            let mut stream = metal.stream()?;
            encode_selector(&selector, stream.batch()?, &scratch, rows)?;
            stream.flush()?;
            assert!(scratch.unbiased_hints.write_bytes(0, &[0; 4]).is_err());
            encode_selector(&selector, stream.batch()?, &scratch, rows)?;
            stream.wait()?;
            let actual = CachePriorRouter::read_output(
                RoutingGeometry::new(rows)?,
                &scratch.base.ids,
                &scratch.base.scores,
                &scratch.base.changed,
            )?;
            assert_eq!(actual.ids, expected.ids);
            assert_eq!(actual.scores_bf16, expected.scores_bf16);
            assert_eq!(actual.changed, expected.changed);
            assert!(actual.changed.iter().all(|&count| count == 0));
            assert_eq!(read(&scratch.unbiased_hints)?, before_hints);
            assert_eq!(metal.memory_stats()?.live_requested_buffer_bytes, requested);
        }
        let mut canceled = metal.batch()?;
        encode_selector(&selector, &mut canceled, &scratch, rows)?;
        drop(canceled);
        assert_eq!(read(&scratch.unbiased_hints)?, before_hints);
        assert_eq!(read(&scratch.base.logits)?, logits);
    }
    Ok(())
}
