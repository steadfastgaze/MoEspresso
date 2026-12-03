use super::*;
use half::f16;

pub(super) fn scalar_reference(metal: &Metal) -> Result<QsaBatchAttention> {
    let mut reference = attention(metal)?;
    let original = metal.compile_msl_strict(SOURCE, "qsa_prefill_indexed_mm")?;
    reference.indexed_mm = original.clone();
    reference.indexed_vec4_mm = original;
    Ok(reference)
}

// Copy the actual shared staging words before the first score operation.
// Both entrypoints still run their production load/conversion/store code,
// and the probe keeps final BF16 rounding from masking subnormal or
// signed-zero differences.
fn staging_probe(source: &str) -> String {
    let marker = "        simdgroup_float8x8 scores[4];";
    assert_eq!(source.matches(marker).count(), 1);
    source.replace(
        marker,
        r#"        if (rows[1] == 1u) {
            for (uint copy = tid; copy < 2u * 16u * 256u; copy += 128u)
                attention[group_index * (2u * 16u * 256u) + copy] = as_type<ushort>(shared.kv[copy]);
            if (exceptional) atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            return;
        }
        simdgroup_float8x8 scores[4];"#,
    )
}

#[derive(Clone, Copy)]
enum Pattern {
    Finite,
    SelectedNan,
    SelectedOverflow,
    UnselectedNan,
    UnselectedOverflow,
}

fn probe_case(
    key_offset: usize,
    value_offset: usize,
    n: usize,
    pattern: Pattern,
    sticky: u32,
) -> Result<()> {
    const TOTAL: usize = 17;
    const STAGED_WORDS: usize = 2 * 2 * 16 * HEAD_DIM;
    let metal = Metal::new()?;
    let raw_bytes = TOTAL * 1024;
    let mut key_words = vec![bf16::from_f32(0.25).to_bits(); TOTAL * 2 * HEAD_DIM];
    let mut value_words = vec![bf16::from_f32(-0.5).to_bits(); key_words.len()];
    let edges = [0x8000, 0, 0x3380, 0x3300, 1, 0x8001, 0x477f, 0xc77f];
    key_words[..edges.len()].copy_from_slice(&edges);
    value_words[..edges.len()].copy_from_slice(&edges);
    match pattern {
        Pattern::Finite => {}
        Pattern::SelectedNan => key_words[2 * HEAD_DIM - 1] = 0x7fc1,
        Pattern::SelectedOverflow => value_words[3] = 0x4780,
        Pattern::UnselectedNan => key_words[n * 2 * HEAD_DIM + 3] = 0x7fc1,
        Pattern::UnselectedOverflow => value_words[n * 2 * HEAD_DIM + 3] = 0x4780,
    }
    let expected_flag = sticky
        | u32::from(matches!(
            pattern,
            Pattern::SelectedNan | Pattern::SelectedOverflow
        ));
    let padded = |words: &[u16], offset: usize| -> Result<Buffer> {
        let buffer = metal.shared_buffer(offset + raw_bytes + 16)?;
        buffer.write_bytes(0, &vec![0xa5; buffer.byte_len()])?;
        buffer.write_bytes(offset, &words_bytes(words.iter().copied()))?;
        Ok(buffer)
    };
    let keys = padded(&key_words, key_offset)?;
    let values = padded(&value_words, value_offset)?;
    let key_before = read(&keys)?;
    let value_before = read(&values)?;
    assert_eq!(keys.gpu_address(0, 2)? % 16, 0);
    assert_eq!(values.gpu_address(0, 2)? % 16, 0);
    let queries = upload(&metal, &vec![0; EXPANDED * 2])?;
    let valid = upload(
        &metal,
        &(0..SELECTED)
            .map(|slot| u8::from(slot < n))
            .collect::<Vec<_>>(),
    )?;
    let ids = upload(
        &metal,
        &(0..SELECTED)
            .flat_map(|slot| {
                let id = if slot < n { slot as i32 } else { -1 };
                id.to_le_bytes()
            })
            .collect::<Vec<_>>(),
    )?;
    let counts = upload(&metal, &(n as u32).to_le_bytes())?;
    let rows = upload(&metal, &[1u32.to_le_bytes(), 1u32.to_le_bytes()].concat())?;
    let geometry = upload(
        &metal,
        &[17u32.to_le_bytes(), 0u32.to_le_bytes(), 17u32.to_le_bytes()].concat(),
    )?;
    let unused = upload(&metal, &0x55aau16.to_le_bytes())?;
    let outputs = [
        metal.shared_buffer(STAGED_WORDS * 2 + 16)?,
        metal.shared_buffer(STAGED_WORDS * 2 + 16)?,
    ];
    let flags = [
        upload(&metal, &sticky.to_le_bytes())?,
        upload(&metal, &sticky.to_le_bytes())?,
    ];
    for output in &outputs {
        output.write_bytes(0, &vec![0xa5; output.byte_len()])?;
    }
    let mut original = attention(&metal)?;
    let old = metal.compile_msl_strict(&staging_probe(SOURCE), "qsa_prefill_indexed_mm")?;
    original.indexed_mm = old.clone();
    original.indexed_vec4_mm = old;
    let mut candidate = attention(&metal)?;
    let source = staging_probe(SOURCE);
    candidate.indexed_mm = metal.compile_msl_strict(&source, "qsa_prefill_indexed_mm")?;
    candidate.indexed_vec4_mm = metal.compile_msl_strict(&source, "qsa_prefill_indexed_vec4_mm")?;
    assert!(candidate.indexed_vec4_mm.max_threads_per_threadgroup() >= 128);
    let key_binding = Binding {
        buffer: &keys,
        offset: key_offset,
    };
    let value_binding = Binding {
        buffer: &values,
        offset: value_offset,
    };
    let pipeline = candidate.indexed_pipeline(key_binding, value_binding, raw_bytes)?;
    assert_eq!(
        std::ptr::eq(pipeline, &candidate.indexed_vec4_mm),
        key_offset.is_multiple_of(16) && value_offset.is_multiple_of(16)
    );
    assert!(
        candidate
            .indexed_pipeline(
                Binding {
                    buffer: &keys,
                    offset: keys.byte_len()
                },
                value_binding,
                raw_bytes
            )
            .is_err()
    );
    assert!(
        candidate
            .indexed_pipeline(key_binding, value_binding, 0)
            .is_err()
    );
    assert!(
        candidate
            .indexed_pipeline(
                Binding {
                    buffer: &keys,
                    offset: usize::MAX
                },
                value_binding,
                raw_bytes
            )
            .is_err()
    );
    let mut batch = metal.batch()?;
    for (index, attention) in [&original, &candidate].into_iter().enumerate() {
        let bindings = [
            Binding {
                buffer: &queries,
                offset: 0,
            },
            Binding {
                buffer: &unused,
                offset: 0,
            },
            key_binding,
            value_binding,
            Binding {
                buffer: &valid,
                offset: 0,
            },
            Binding {
                buffer: &counts,
                offset: 0,
            },
            Binding {
                buffer: &outputs[index],
                offset: 0,
            },
            Binding {
                buffer: &unused,
                offset: 0,
            },
            Binding {
                buffer: &unused,
                offset: 0,
            },
            Binding {
                buffer: &flags[index],
                offset: 0,
            },
            Binding {
                buffer: &rows,
                offset: 0,
            },
            Binding {
                buffer: &ids,
                offset: 0,
            },
            Binding {
                buffer: &geometry,
                offset: 0,
            },
        ];
        let pipeline = attention.indexed_pipeline(key_binding, value_binding, raw_bytes)?;
        // SAFETY: The probe returns uniformly before score/output work, and
        // each KV head copies its complete initialized tile to disjoint output.
        unsafe {
            batch.dispatch_1d(pipeline, &bindings, 2 * 128, 128)?;
        }
    }
    assert!(keys.write_bytes(key_offset, &[0; 2]).is_err());
    batch.submit().wait()?;
    assert_eq!(read(&keys)?, key_before);
    assert_eq!(read(&values)?, value_before);
    assert_eq!(read(&outputs[0])?, read(&outputs[1])?);
    assert_eq!(read(&flags[0])?, expected_flag.to_le_bytes());
    assert_eq!(read(&flags[1])?, expected_flag.to_le_bytes());
    assert_eq!(read(&unused)?, 0x55aau16.to_le_bytes());
    let actual = read(&outputs[1])?;
    assert!(actual[STAGED_WORDS * 2..].iter().all(|&byte| byte == 0xa5));
    let words: Vec<_> = actual[..STAGED_WORDS * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|x| u16::from_le_bytes(*x))
        .collect();
    for head in 0..2 {
        for (orientation, source) in [&key_words, &value_words].into_iter().enumerate() {
            for key in 0..16 {
                for dimension in 0..HEAD_DIM {
                    let at = (head * 2 * 16 + orientation * 16 + key) * HEAD_DIM + dimension;
                    let input = source[(key * 2 + head) * HEAD_DIM + dimension];
                    let value = bf16::from_bits(input).to_f32();
                    if key >= n {
                        assert_eq!(words[at], 0);
                    } else if value.is_finite() {
                        assert_eq!(words[at], f16::from_f32(value).to_bits());
                    }
                }
            }
        }
    }
    assert_eq!(words[0], 0x8000);
    assert_eq!(words[2], 1, "exact half subnormal was lost while staging");
    Ok(())
}

#[test]
fn vector4_staging_bits_preserve_alignment_fallback_and_finite_edges() -> Result<()> {
    for (keys, values) in [(0, 0), (2, 0), (0, 4), (8, 16), (16, 32)] {
        probe_case(keys, values, 3, Pattern::Finite, 0)?;
    }
    Ok(())
}

#[test]
fn vector4_staging_exceptions_remain_selected_and_status_sticky() -> Result<()> {
    for pattern in [
        Pattern::SelectedNan,
        Pattern::SelectedOverflow,
        Pattern::UnselectedNan,
        Pattern::UnselectedOverflow,
    ] {
        probe_case(0, 0, 16, pattern, 2)?;
    }
    probe_case(2, 4, 3, Pattern::SelectedOverflow, 0)
}
