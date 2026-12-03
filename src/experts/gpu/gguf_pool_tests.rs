use super::*;

#[test]
#[ignore = "requires explicit Qwen GGUF and exclusive Metal ownership"]
fn selected_real_gguf_pool_preserves_source_rows_and_residency_variants() -> Result<()> {
    let package = crate::package::Package::open(std::env::var("MOESPRESSO_TEST_PACKAGE")?)?;
    let source = package.expert_layer(0)?;
    let metal = Metal::new()?;
    let hidden: Vec<_> = (0..HIDDEN)
        .flat_map(|i| {
            bf16::from_f32((i % 97) as f32 / 128.0 - 0.35)
                .to_bits()
                .to_le_bytes()
        })
        .collect();
    let sources = [17, 4, 511, 8, 300, 6, 12, 1, 2, 255];
    let scores: Vec<_> = (0..TOP_K)
        .flat_map(|i| {
            bf16::from_f32((i + 1) as f32 / 64.0)
                .to_bits()
                .to_le_bytes()
        })
        .collect();
    let mut expected = None;
    for capacity in [16, 512] {
        let mut pool = BoundedExperts::new(&metal, source.clone(), capacity)?;
        assert!(pool.is_gguf());
        assert!(pool.native.is_none());
        assert_eq!(pool.gguf_chunk_count(), 1);
        assert_eq!(pool.gguf_chunk_range(0)?, 0..capacity);
        let output = pool.run(&hidden, &sources, &scores)?;
        assert!(
            output
                .as_chunks::<2>()
                .0
                .iter()
                .all(|b| bf16::from_bits(u16::from_le_bytes(*b)).is_finite())
        );
        if let Some(reference) = &expected {
            assert_eq!(&output, reference);
        } else {
            expected = Some(output);
        }
        for source_id in [1, 255, 511] {
            let row = source.read_row(source_id as usize)?;
            let slot = pool
                .slot_of(source_id)
                .context("selected source was not published")?;
            for kind in Projection::ALL {
                let (binding, geometry) = pool.gguf_projection(0, kind)?;
                let mut actual = vec![0; geometry.matrix_bytes()];
                binding
                    .buffer
                    .read_bytes(binding.offset + slot * geometry.slot_stride(), &mut actual)?;
                assert_eq!(actual, source.projection(kind).bytes(&row)?);
            }
        }
        if capacity == 16 {
            let before = pool.snapshot();
            let quote = pool.quote_growth_suffix(33)?;
            let row_bytes = source.row_bytes as u64;
            assert_eq!(quote.added_requested_bytes, 17 * row_bytes);
            assert_eq!(quote.preparation_requested_bytes, 17 * row_bytes + 12264);
            let prepared = pool.prepare_growth_suffix(33)?;
            prepared.commit();
            assert_eq!(pool.gguf_chunk_range(1)?, 16..32);
            assert_eq!(pool.gguf_chunk_range(2)?, 32..33);
            pool.prepare_release_suffix(16)?.commit();
            assert_eq!(pool.snapshot(), before);
            assert_eq!(
                pool.run(&hidden, &sources, &scores)?,
                expected.as_ref().unwrap().clone()
            );
        }
    }
    Ok(())
}

/// Decode output of one layer against FP64 arithmetic on CPU-decoded rows,
/// for either GGUF expert encoding.
#[test]
#[ignore = "requires explicit Qwen GGUF and exclusive Metal ownership"]
fn selected_real_gguf_decode_matches_decoded_rows() -> Result<()> {
    let package = crate::package::Package::open(std::env::var("MOESPRESSO_TEST_PACKAGE")?)?;
    let source = package.expert_layer(0)?;
    let metal = Metal::new()?;
    let input: Vec<f64> = (0..HIDDEN)
        .map(|i| f64::from(bf16::from_f32((i % 97) as f32 / 128.0 - 0.35).to_f32()))
        .collect();
    let hidden: Vec<u8> = input
        .iter()
        .flat_map(|&v| bf16::from_f64(v).to_bits().to_le_bytes())
        .collect();
    let sources = [17u32, 4, 511, 8, 300, 6, 12, 1, 2, 255];
    let weights: Vec<bf16> = (0..TOP_K)
        .map(|i| bf16::from_f32((i + 1) as f32 / 64.0))
        .collect();
    let scores: Vec<u8> = weights
        .iter()
        .flat_map(|w| w.to_bits().to_le_bytes())
        .collect();
    let decode = |kind: Projection, row: &[u8]| -> Result<(Vec<f32>, usize)> {
        let layout = source.projection(kind);
        let codec = layout.ggml_codec.context("GGUF projection codec")?;
        let bytes = layout.bytes(row)?;
        let mut values = vec![0.0; bytes.len() / codec.block_bytes() * codec.block_elements()];
        codec.decode(bytes, &mut values)?;
        Ok((values, layout.stored_in_features))
    };
    let mut expected = vec![0.0f64; HIDDEN];
    let mut magnitude = vec![0.0f64; HIDDEN];
    for (&id, weight) in sources.iter().zip(&weights) {
        let row = source.read_row(id as usize)?;
        let (gate, _) = decode(Projection::Gate, &row)?;
        let (up, _) = decode(Projection::Up, &row)?;
        let (down, stored) = decode(Projection::Down, &row)?;
        let activation: Vec<f64> = (0..640)
            .map(|j| {
                let dot = |w: &[f32]| -> f64 {
                    (0..HIDDEN)
                        .map(|k| f64::from(w[j * HIDDEN + k]) * input[k])
                        .sum()
                };
                let (g, u) = (dot(&gate), dot(&up));
                g / (1.0 + (-g).exp()) * u
            })
            .collect();
        let score = weight.to_f64();
        for col in 0..HIDDEN {
            for (j, &a) in activation.iter().enumerate() {
                let term = score * f64::from(down[col * stored + j]) * a;
                expected[col] += term;
                magnitude[col] += term.abs();
            }
        }
    }
    let mut pool = BoundedExperts::new(&metal, source.clone(), 512)?;
    let output = pool.run(&hidden, &sources, &scores)?;
    for (col, word) in output.as_chunks::<2>().0.iter().enumerate() {
        let actual = bf16::from_bits(u16::from_le_bytes(*word)).to_f64();
        // FP32 dots over 2560 and 640 inputs stay far inside 2e-3 of the
        // absolute term sum; the final BF16 round adds 2^-8 of the value.
        let bound = 2e-3 * magnitude[col] + expected[col].abs() / 256.0;
        ensure!(
            (actual - expected[col]).abs() <= bound,
            "column {col}: GPU {actual}, FP64 {}, bound {bound}",
            expected[col]
        );
    }
    Ok(())
}
