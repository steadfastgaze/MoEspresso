use super::*;
use crate::metal::testing::{read, upload};
use half::{bf16, f16};

mod fusion_tests;

impl PackedChunks {
    pub(in crate::experts) fn count(&self) -> usize {
        self.slabs.len()
    }

    pub(in crate::experts) fn range(&self, chunk: usize) -> Result<Range<usize>> {
        Ok(self
            .slabs
            .get(chunk)
            .context("GGUF expert slab index exceeds storage")?
            .range
            .clone())
    }

    pub(in crate::experts) fn projection(
        &self,
        chunk: usize,
        kind: Projection,
    ) -> Result<(Binding<'_>, PackedGeometry)> {
        let slab = self
            .slabs
            .get(chunk)
            .context("GGUF expert slab index exceeds storage")?;
        let layout = &self.layouts[match kind {
            Projection::Gate => 0,
            Projection::Up => 1,
            Projection::Down => 2,
        }];
        Ok((
            Binding {
                buffer: &slab.buffer,
                offset: layout.offset,
            },
            PackedGeometry::new(
                layout.ggml_codec.context("GGUF expert codec missing")?,
                layout.stored_in_features,
                layout.logical_in_features,
                layout.out_features,
                slab.range.len(),
                self.row_bytes,
            )?,
        ))
    }
}

fn layouts() -> [crate::package::ProjectionLayout; 3] {
    let mut offset = 0;
    [
        (Codec::Iq2Xxs, 2560, 2560, 640),
        (Codec::Iq2Xxs, 2560, 2560, 640),
        (Codec::Q2K, 768, 640, 2560),
    ]
    .map(|(codec, stored, input, output)| {
        let nbytes = codec.row_bytes(stored).unwrap() * output;
        let layout = crate::package::ProjectionLayout {
            codec: format!("{codec:?}"),
            ggml_codec: Some(codec),
            out_features: output,
            logical_in_features: input,
            stored_in_features: stored,
            offset,
            nbytes,
        };
        offset += nbytes;
        layout
    })
}

#[test]
fn packed_bundle_layout_rejects_mixed_codecs_partial_rows_and_wrong_offsets() -> Result<()> {
    let layouts = layouts();
    for capacity in [10, 17, 64, 511, 512] {
        validate_layouts(&layouts, 1489920, 512, capacity)?;
    }
    for index in 0..3 {
        let mut candidate = layouts.clone();
        candidate[index].ggml_codec = None;
        assert!(validate_layouts(&candidate, 1489920, 512, 64).is_err());
        candidate = layouts.clone();
        candidate[index].nbytes -= 1;
        assert!(validate_layouts(&candidate, 1489920, 512, 64).is_err());
        candidate = layouts.clone();
        candidate[index].offset += 1;
        assert!(validate_layouts(&candidate, 1489920, 512, 64).is_err());
    }
    let mut wrong_tail = layouts.clone();
    wrong_tail[2].logical_in_features = 768;
    assert!(validate_layouts(&wrong_tail, 1489920, 512, 64).is_err());
    assert!(validate_layouts(&layouts, 1489919, 512, 64).is_err());
    assert!(validate_layouts(&layouts, 1489920, 511, 64).is_err());
    for capacity in [0, 9, 513] {
        assert!(validate_layouts(&layouts, 1489920, 512, capacity).is_err());
    }
    Ok(())
}

fn constant_rows(slot: usize) -> [Vec<u8>; 3] {
    layouts().map(|layout| {
        let codec = layout.ggml_codec.unwrap();
        let mut block = vec![0; codec.block_bytes()];
        if codec == Codec::Iq2Xxs {
            let d =
                f16::from_f32((slot + 1) as f32 / if layout.offset == 0 { 4096.0 } else { 8192.0 });
            block[..2].copy_from_slice(&d.to_bits().to_le_bytes());
        } else {
            block[..16].fill(0x11);
            block[80..82].copy_from_slice(&f16::from_f32(0.25).to_bits().to_le_bytes());
            block[82..84].copy_from_slice(
                &f16::from_f32((slot + 1) as f32 / 1024.0)
                    .to_bits()
                    .to_le_bytes(),
            );
            // The unused physical tail has the same nonzero quants and scales as
            // the used elements, although no activation allocation exists for
            // those 128 elements.
            block[16..80].fill(0b11100100);
        }
        block.repeat(layout.nbytes / codec.block_bytes())
    })
}

#[test]
fn packed_storage_copy_growth_release_and_failed_preparation_preserve_prefix() -> Result<()> {
    let metal = Metal::new()?;
    let mut chunks = PackedChunks::new_layouts(&metal, layouts(), 1489920, 512, 17)?;
    assert_eq!(chunks.count(), 2);
    let rows = constant_rows(3);
    // SAFETY: No GPU commands have been encoded against this fresh storage.
    unsafe {
        chunks.write(16, rows.each_ref().map(Vec::as_slice), false, None)?;
    }
    let (slab, local) = chunks.location(16)?;
    assert_eq!(local, 0);
    let original = read(&slab.buffer)?;
    assert_eq!(original, rows.concat());
    let mut wrong_rows = rows.each_ref().map(Vec::as_slice);
    wrong_rows[2] = &wrong_rows[2][..wrong_rows[2].len() - 1];
    // SAFETY: Failed preflight must reject the partial projection before writing.
    assert!(unsafe { chunks.write(16, wrong_rows, false, None) }.is_err());
    assert_eq!(read(&chunks.location(16)?.0.buffer)?, original);
    let addresses = read(&chunks.addresses)?;
    let before_memory = metal.memory_stats()?.live_requested_buffer_bytes;
    let quote = chunks.quote_growth(48)?;
    assert_eq!(quote.added_requested_bytes, 31 * 1489920);
    assert_eq!(
        quote.preparation_requested_bytes,
        quote.added_requested_bytes + 12264
    );
    for fail_after in 0..3 {
        let fault = metal.test_fail_allocation_after(fail_after)?;
        assert!(chunks.prepare_growth(&metal, 48).is_err());
        assert!(fault.fired());
        drop(fault);
        assert_eq!(chunks.capacity(), 17);
        assert_eq!(
            metal.memory_stats()?.live_requested_buffer_bytes,
            before_memory
        );
        assert_eq!(read(&chunks.addresses)?, addresses);
        assert_eq!(read(&chunks.location(16)?.0.buffer)?, original);
    }
    let candidate = chunks.prepare_growth(&metal, 48)?;
    assert_eq!(
        &read(&candidate.addresses)?[..17 * ADDRESS_BYTES],
        &addresses[..17 * ADDRESS_BYTES]
    );
    drop(candidate);
    assert_eq!(
        metal.memory_stats()?.live_requested_buffer_bytes,
        before_memory
    );
    chunks.commit_growth(chunks.prepare_growth(&metal, 48)?);
    assert_eq!(chunks.range(2)?, 17..32);
    assert_eq!(chunks.range(3)?, 32..48);
    assert_eq!(read(&chunks.location(16)?.0.buffer)?, original);
    let (keep, released) = chunks.prepare_suffix(16)?;
    assert_eq!(released, 32 * 1489920);
    chunks.commit_suffix(keep, 16);
    assert_eq!(chunks.capacity(), 16);
    assert!(chunks.location(16).is_err());
    assert_eq!(chunks.quote_growth(17)?.added_requested_bytes, 1489920);
    Ok(())
}

#[test]
fn packed_block_matches_separate_decoded_f64_and_flags_bad_publication() -> Result<()> {
    let metal = Metal::new()?;
    let chunks = PackedChunks::new_layouts(&metal, layouts(), 1489920, 512, 17)?;
    let mut rows = Vec::new();
    for slot in 0..10 {
        let row = constant_rows(slot);
        // SAFETY: Every slot is idle during initial publication.
        unsafe {
            chunks.write(slot, row.each_ref().map(Vec::as_slice), false, None)?;
        }
        rows.push(row);
    }
    let hidden_values: Vec<_> = (0..2560)
        .map(|i| bf16::from_f32((i % 11) as f32 / 128.0 - 0.01))
        .collect();
    let hidden = upload(
        &metal,
        &hidden_values
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let slot_values = [8u32, 2, 7, 1, 9, 0, 6, 4, 5, 3];
    let order_values = [3u32, 8, 0, 6, 1, 9, 2, 4, 7, 5];
    let score_values = order_values.map(|v| bf16::from_f32((v + 1) as f32 / 64.0));
    let slots = upload(
        &metal,
        &slot_values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let order = upload(
        &metal,
        &order_values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let scores = upload(
        &metal,
        &score_values
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let gate = metal.shared_buffer(25600)?;
    let up = metal.shared_buffer(25600)?;
    let activation = metal.shared_buffer(25600)?;
    let down = metal.shared_buffer(102400)?;
    let output = metal.shared_buffer(5120)?;
    let mut batch = metal.batch()?;
    chunks.encode(
        &mut batch,
        BlockBindings {
            hidden: &hidden,
            slots: &slots,
            scores: &scores,
            order: &order,
            gate: &gate,
            up: &up,
            activation: &activation,
            down: &down,
            output: &output,
            publication: None,
        },
    )?;
    assert!(chunks.check_writable().is_err());
    assert!(check_status(&chunks.status).is_err());
    batch.submit().wait()?;
    check_status(&chunks.status)?;
    let mut expected = 0.0f64;
    for route in 0..10 {
        let position = order_values.iter().position(|&v| v == route).unwrap();
        let row = &rows[slot_values[position] as usize];
        let mut decoded_gate = vec![0.0; 2560];
        let mut decoded_up = vec![0.0; 2560];
        let mut decoded_down = vec![0.0; 768];
        Codec::Iq2Xxs.decode(&row[0][..660], &mut decoded_gate)?;
        Codec::Iq2Xxs.decode(&row[1][..660], &mut decoded_up)?;
        Codec::Q2K.decode(&row[2][..252], &mut decoded_down)?;
        let dot = |w: &[f32]| {
            w.iter()
                .zip(&hidden_values)
                .map(|(&w, x)| f64::from(w) * f64::from(x.to_f32()))
                .sum::<f64>()
        };
        let g = dot(&decoded_gate);
        let u = dot(&decoded_up);
        let a = (g / (1.0 + (-g).exp())) * u;
        expected += decoded_down[..640]
            .iter()
            .map(|&w| f64::from(w) * a)
            .sum::<f64>()
            * f64::from(score_values[position].to_f32());
    }
    for bits in read(&output)?.as_chunks::<2>().0 {
        let actual = bf16::from_bits(u16::from_le_bytes(*bits)).to_f32();
        ensure!(
            (f64::from(actual) - expected).abs() <= expected.abs() * 0.004 + 1e-5,
            "GGUF block differs from separate decoded FP64 reference: {actual} != {expected}"
        );
    }
    chunks.ready.write_bytes(0, &0u32.to_le_bytes())?;
    let mut batch = metal.batch()?;
    chunks.encode(
        &mut batch,
        BlockBindings {
            hidden: &hidden,
            slots: &slots,
            scores: &scores,
            order: &order,
            gate: &gate,
            up: &up,
            activation: &activation,
            down: &down,
            output: &output,
            publication: None,
        },
    )?;
    batch.submit().wait()?;
    assert!(check_status(&chunks.status).is_err());
    assert!(
        read(&output)?
            .as_chunks::<2>()
            .0
            .iter()
            .all(|b| bf16::from_bits(u16::from_le_bytes(*b)).is_nan())
    );
    Ok(())
}

#[test]
fn packed_reduction_uses_top_k_order_and_one_bf16_round() -> Result<()> {
    let metal = Metal::new()?;
    let pipeline = metal.compile_msl_strict(&library_source(), "gguf_expert_reduce")?;
    let order_values = [3u32, 8, 0, 6, 1, 9, 2, 4, 7, 5];
    let original = [
        16777216.0f32,
        1.0,
        -16777216.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ];
    let small = [256.0f32, 1.0, -256.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let partials: Vec<_> = order_values
        .iter()
        .flat_map(|&route| {
            (0..2560).flat_map(move |col| {
                if col % 2 == 0 {
                    original[route as usize]
                } else {
                    small[route as usize]
                }
                .to_le_bytes()
            })
        })
        .collect();
    let down = upload(&metal, &partials)?;
    let scores = upload(&metal, &bf16::ONE.to_bits().to_le_bytes().repeat(10))?;
    let order = upload(
        &metal,
        &order_values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let output = metal.shared_buffer(5120)?;
    let status = upload(&metal, &0u32.to_le_bytes())?;
    let mut batch = metal.batch()?;
    // SAFETY: Each fixed row and permutation has exactly the shader's declared extent.
    unsafe {
        batch.dispatch_1d(
            &pipeline,
            &[&down, &scores, &order, &output, &status].map(|buffer| Binding { buffer, offset: 0 }),
            2560,
            128,
        )?;
    }
    batch.submit().wait()?;
    check_status(&status)?;
    // Large cancellation detects route reordering, while the smaller one
    // catches BF16 rounding between additions, which would discard the first
    // unit.
    assert!(
        read(&output)?
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .all(|(col, b)| u16::from_le_bytes(*b)
                == bf16::from_f32(if col % 2 == 0 { 1.0 } else { 2.0 }).to_bits())
    );
    order.write_bytes(0, &order_values[1].to_le_bytes())?;
    let mut batch = metal.batch()?;
    // SAFETY: The invalid permutation remains in bounds and must set sticky status.
    unsafe {
        batch.dispatch_1d(
            &pipeline,
            &[&down, &scores, &order, &output, &status].map(|buffer| Binding { buffer, offset: 0 }),
            2560,
            128,
        )?;
    }
    batch.submit().wait()?;
    assert!(check_status(&status).is_err());
    assert!(
        read(&output)?
            .as_chunks::<2>()
            .0
            .iter()
            .all(|b| bf16::from_bits(u16::from_le_bytes(*b)).is_nan())
    );
    Ok(())
}

// The shared branch compiles mlp.metal with fast math while the routed
// dispatches that join it compile strictly, and their BF16 sigmoid must still
// agree everywhere.
#[test]
fn joined_shared_sigmoid_matches_the_shared_branch_for_every_bf16_word() -> Result<()> {
    let metal = Metal::new()?;
    let words: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    let input = upload(&metal, &words)?;
    let mut outputs = Vec::new();
    for pipeline in [
        metal.compile_msl(SHARED_SOURCE, "qwen4_sigmoid_bf16_words")?,
        metal.compile_msl_strict(&library_source(), "qwen4_sigmoid_bf16_words")?,
    ] {
        let output = metal.shared_buffer(words.len())?;
        let mut batch = metal.batch()?;
        // SAFETY: Both buffers hold all 65,536 BF16 words, and one thread
        // addresses exactly one input and output word.
        unsafe {
            batch.dispatch_1d(
                &pipeline,
                &[
                    Binding {
                        buffer: &input,
                        offset: 0,
                    },
                    Binding {
                        buffer: &output,
                        offset: 0,
                    },
                ],
                65536,
                256,
            )?;
        }
        batch.submit().wait()?;
        outputs.push(read(&output)?);
    }
    assert_eq!(outputs[0], outputs[1]);
    Ok(())
}
