use super::*;
use crate::kvarn::{HEAD_DIM, KV_HEADS, KvarnState, SINK_TOKENS, TAIL_BYTES};
use crate::kvarn_pending::{PendingKvarnView, reconstructed_prefix_rows};
use crate::metal::testing::read;
use crate::package::DirectWeight;
use crate::qsa_index::DeviceQsaChunkSelection;
use half::bf16;

const FRONTIER: usize = SINK_TOKENS;
const SENTINEL: u16 = 0x7fc1;

fn upload(metal: &Metal, data: &[u8]) -> Result<Buffer> {
    let buffer = metal.shared_buffer(data.len().max(2))?;
    buffer.write_bytes(0, data)?;
    Ok(buffer)
}

fn word(token: usize, head: usize, channel: usize, salt: usize) -> u16 {
    let code = ((token * 17 + head * 31 + channel * 7 + salt) % 127) as i32 - 63;
    bf16::from_f32(code as f32 / 128.0).to_bits()
}

fn words_bytes(words: impl IntoIterator<Item = u16>) -> Vec<u8> {
    words.into_iter().flat_map(u16::to_le_bytes).collect()
}

struct Fixture {
    pending: PendingKvarnView,
    selection: DeviceQsaChunkSelection,
    queries: Buffer,
    gates: Buffer,
    selected: PendingKvarnRows,
    valid: Buffer,
    counts: Buffer,
    partials: Buffer,
    rows: usize,
    query_words: Vec<u16>,
    gate_words: Vec<u16>,
}

impl Fixture {
    fn new(metal: &Metal, rows: usize, invalid: bool) -> Result<Self> {
        let committed = |salt| {
            words_bytes((0..KV_HEADS).flat_map(|head| {
                (0..FRONTIER).flat_map(move |token| {
                    (0..HEAD_DIM).map(move |channel| word(token, head, channel, salt))
                })
            }))
        };
        let tail = vec![0; TAIL_BYTES];
        let state = KvarnState::restore(
            FRONTIER + rows,
            FRONTIER,
            &[],
            &committed(3),
            &committed(53),
            &tail,
            &tail,
        )?;
        let pending_words = |salt| {
            words_bytes((0..rows).flat_map(|row| {
                (0..KV_HEADS).flat_map(move |head| {
                    (0..HEAD_DIM).map(move |channel| word(FRONTIER + row, head, channel, salt))
                })
            }))
        };
        let keys = upload(metal, &pending_words(3))?;
        let values = upload(metal, &pending_words(53))?;
        // SAFETY: All finite token-major pending rows are complete and immutable.
        let pending = unsafe { PendingKvarnView::new(metal, &state, &keys, &values, rows)? };
        let mut ids = vec![-1i32; rows * SELECTED];
        let mut valid = vec![0u8; rows * SELECTED];
        let mut counts = Vec::with_capacity(rows);
        for row in 0..rows {
            let visible = FRONTIER + row + 1;
            let positions: Vec<_> = if visible <= SELECTED {
                (0..visible).collect()
            } else {
                let groups = visible / 4;
                (0..512)
                    .flat_map(|i| {
                        let first = i * groups / 512;
                        (0..4).map(move |j| first * 4 + j)
                    })
                    .chain(groups * 4..visible)
                    .collect()
            };
            assert!(positions.len() <= SELECTED);
            counts.push(positions.len() as u32);
            for (slot, position) in positions.into_iter().enumerate() {
                ids[row * SELECTED + slot] = position as i32;
                valid[row * SELECTED + slot] = 1;
            }
        }
        if invalid {
            ids[0] = -9;
            ids[64 * SELECTED] = (FRONTIER + 65) as i32;
            ids[(rows - 1) * SELECTED] = i32::MAX;
            valid[32 * SELECTED] = 2;
            counts[33] += 1;
            ids[34 * SELECTED + FRONTIER + 35] = 0;
        }
        let selection = DeviceQsaChunkSelection {
            ids: upload(
                metal,
                &ids.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
            )?,
            valid: upload(metal, &valid)?,
            count: upload(
                metal,
                &counts
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?,
            status: upload(metal, &0u32.to_le_bytes())?,
            rows,
        };
        let query_words: Vec<_> = (0..rows * EXPANDED)
            .map(|i| word(i / EXPANDED, i / HEAD_DIM % 24, i % HEAD_DIM, 71))
            .collect();
        let gate_words: Vec<_> = (0..rows * EXPANDED)
            .map(|i| word(i / EXPANDED, i / HEAD_DIM % 24, i % HEAD_DIM, 101))
            .collect();
        let queries = upload(metal, &words_bytes(query_words.iter().copied()))?;
        let gates = upload(metal, &words_bytes(gate_words.iter().copied()))?;
        let selected = PendingKvarnRows::new(metal, 64)?;
        let valid = metal.shared_buffer(rows.max(64) * SELECTED + 16)?;
        valid.write_bytes(0, &vec![0xa5; valid.byte_len()])?;
        let counts = metal.shared_buffer(rows.max(64) * 4 + 16)?;
        counts.write_bytes(0, &vec![0xa5; counts.byte_len()])?;
        let partials = metal.shared_buffer(24 * 64 * 258 * 4)?;
        Ok(Self {
            pending,
            selection,
            queries,
            gates,
            selected,
            valid,
            counts,
            partials,
            rows,
            query_words,
            gate_words,
        })
    }

    fn output(&self, metal: &Metal) -> Result<QsaBatchAttentionOutput> {
        let mut output = QsaBatchAttentionOutput::new_device(metal, self.rows)?;
        // Keep one guard row outside the logical capacity, including 8192 rows.
        output.gated = metal.shared_buffer((self.rows + 1) * EXPANDED * 2)?;
        output
            .gated
            .write_bytes(0, &words_bytes(vec![SENTINEL; (self.rows + 1) * EXPANDED]))?;
        output.attention.write_bytes(0, &0x55aau16.to_le_bytes())?;
        output.sigmoid.write_bytes(0, &0x55aau16.to_le_bytes())?;
        Ok(output)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode(
        &self,
        batch: &mut Batch,
        attention: &QsaBatchAttention,
        output: &QsaBatchAttentionOutput,
        status: &Buffer,
        begin: usize,
        count: usize,
        batched: bool,
    ) -> Result<()> {
        let selection = DeviceQsaChunkSelection {
            ids: self.selection.ids.clone(),
            valid: self.selection.valid.clone(),
            count: self.selection.count.clone(),
            status: status.clone(),
            rows: self.rows,
        };
        let mut raw = self.pending.encode_reconstruct(batch, &self.selected)?;
        assert!(raw.is_some());
        let mut prefix = 0;
        if batched {
            prefix = reconstructed_prefix_rows(count);
            if prefix != 0 {
                self.pending.encode_reconstructed_selection_guard(
                    batch,
                    &selection,
                    begin,
                    prefix,
                    &self.valid,
                    &self.counts,
                )?;
                // SAFETY: Reconstruction and guard precede all disjoint query groups.
                unsafe {
                    attention.encode_tile_reconstructed(
                        batch,
                        &self.queries,
                        &self.gates,
                        raw.as_ref().unwrap(),
                        &self.valid,
                        &self.counts,
                        &selection.ids,
                        begin,
                        prefix,
                        output,
                        status,
                    )?;
                }
            }
            raw = None;
        }
        // The preserved scalar 64-row producer/consumer ordering is the control.
        for offset in (begin + prefix..begin + count).step_by(64) {
            let rows = (begin + count - offset).min(64);
            if rows <= 8 {
                raw = None;
            }
            if let Some(raw) = &raw {
                self.pending.encode_selection_guard(
                    batch,
                    &selection,
                    offset,
                    rows,
                    &self.selected,
                    &self.valid,
                    &self.counts,
                )?;
                // SAFETY: The bounded guard and reconstructed row layout match.
                unsafe {
                    attention.encode_tile_reconstructed(
                        batch,
                        &self.queries,
                        &self.gates,
                        raw,
                        &self.valid,
                        &self.counts,
                        &selection.ids,
                        offset,
                        rows,
                        output,
                        status,
                    )?;
                }
            } else {
                self.pending.encode_tile_device_into(
                    batch,
                    &selection,
                    offset,
                    rows,
                    &self.selected,
                    &self.valid,
                    &self.counts,
                )?;
                // SAFETY: Every earlier indexed reader precedes this K/V scratch reuse.
                unsafe {
                    attention.encode_tile_online(
                        batch,
                        &self.queries,
                        &self.gates,
                        &self.selected,
                        &self.valid,
                        &self.counts,
                        offset,
                        rows,
                        output,
                        status,
                        &self.partials,
                    )?;
                }
            }
        }
        Ok(())
    }
}

fn attention(metal: &Metal) -> Result<QsaBatchAttention> {
    QsaBatchAttention::from_projection(
        metal,
        DenseBatch::new(
            metal,
            &DirectWeight {
                role: "unused attention-test projection".into(),
                format: WeightFormat::Bf16,
                shape: vec![32, 32],
                bytes: vec![0; 32 * 32 * 2],
            },
        )?,
    )
}

fn compare(
    rows: usize,
    begin: usize,
    count: usize,
    invalid: bool,
    sampled_f64: bool,
) -> Result<()> {
    let metal = Metal::new()?;
    let fixture = Fixture::new(&metal, rows, invalid)?;
    let attention = attention(&metal)?;
    let scalar_attention = vector_load_tests::scalar_reference(&metal)?;
    let old = fixture.output(&metal)?;
    let new = fixture.output(&metal)?;
    let flags = [
        upload(&metal, &0u32.to_le_bytes())?,
        upload(&metal, &0u32.to_le_bytes())?,
    ];
    let source = read(&fixture.selection.ids)?;
    let mut batch = metal.batch()?;
    fixture.encode(
        &mut batch,
        &scalar_attention,
        &old,
        &flags[0],
        begin,
        count,
        false,
    )?;
    fixture.encode(&mut batch, &attention, &new, &flags[1], begin, count, true)?;
    assert!(fixture.selected.keys.write_bytes(0, &[0; 2]).is_err());
    assert!(fixture.valid.read_bytes(0, &mut [0; 1]).is_err());
    assert!(new.gated.read_bytes(0, &mut [0; 2]).is_err());
    batch.submit().wait()?;
    assert_eq!(read(&old.gated)?, read(&new.gated)?);
    assert_eq!(read(&flags[0])?, read(&flags[1])?);
    assert_eq!(read(&flags[1])?, u32::from(invalid).to_le_bytes());
    assert_eq!(read(&fixture.selection.ids)?, source);
    for buffer in [&fixture.valid, &fixture.counts] {
        assert!(
            read(buffer)?[buffer.byte_len() - 16..]
                .iter()
                .all(|&x| x == 0xa5)
        );
    }
    for output in [&old, &new] {
        assert_eq!(read(&output.attention)?, 0x55aau16.to_le_bytes());
        assert_eq!(read(&output.sigmoid)?, 0x55aau16.to_le_bytes());
        let actual = read(&output.gated)?;
        assert!(
            actual[begin * EXPANDED * 2..(begin + count) * EXPANDED * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .all(|x| bf16::from_bits(u16::from_le_bytes(*x)).is_finite())
        );
        for row in (0..begin).chain(begin + count..rows + 1) {
            assert!(
                actual[row * EXPANDED * 2..(row + 1) * EXPANDED * 2]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .all(|x| u16::from_le_bytes(*x) == SENTINEL)
            );
        }
    }
    if sampled_f64 {
        assert!(!invalid && FRONTIER + rows <= SELECTED);
        let actual = read(&new.gated)?;
        for row in [begin, begin + count - 1] {
            let n = FRONTIER + row + 1;
            for head in [0usize, 11, 12, 23] {
                let base = row * EXPANDED + head * HEAD_DIM;
                let kv_head = head / 12;
                let f = |x| f64::from(bf16::from_bits(x).to_f32());
                let scores: Vec<_> = (0..n)
                    .map(|token| {
                        (0..HEAD_DIM)
                            .map(|dim| {
                                f(fixture.query_words[base + dim]) * f(word(token, kv_head, dim, 3))
                                    / 16.0
                            })
                            .sum::<f64>()
                    })
                    .collect();
                let largest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<_> = scores.iter().map(|x| (x - largest).exp()).collect();
                let denominator: f64 = weights.iter().sum();
                for dim in [0usize, 31, 127, 255] {
                    let attended = weights
                        .iter()
                        .enumerate()
                        .map(|(token, weight)| weight * f(word(token, kv_head, dim, 53)))
                        .sum::<f64>()
                        / denominator;
                    let expected = attended / (1.0 + (-f(fixture.gate_words[base + dim])).exp());
                    let at = (base + dim) * 2;
                    let word = u16::from_le_bytes(actual[at..at + 2].try_into()?);
                    let rounded = bf16::from_f32(expected.abs() as f32).to_bits();
                    let ulp = f(rounded + 1) - f(rounded);
                    let allowance = ulp + 0.5 / 2048.0 + n as f64 * f64::from(f32::EPSILON) * 0.5;
                    assert!(
                        (f(word) - expected).abs() <= allowance,
                        "row={row} head={head} dim={dim} actual={} expected={expected} allowance={allowance}",
                        f(word)
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn prefix_batches_match_per_tile_dispatches_and_bf16_short_tails() -> Result<()> {
    for rows in [9, 64, 65, 72, 73, 137] {
        compare(rows, 0, rows, false, true)?;
    }
    compare(137, 9, 128, false, true)
}

#[test]
fn invalid_prefix_selectors_match_per_tile_sticky_status_and_guards() -> Result<()> {
    compare(137, 0, 137, true, false)
}

#[test]
fn wide4096_and8192_prefixes_match_per_tile_status_and_guards() -> Result<()> {
    // Small cases retain independent sampled F64 checks, while these boundary
    // cases compare every finite output bit and guard across the two dispatch
    // shapes.
    for (rows, invalid) in [
        (4096, false),
        (crate::prefill_capacity::MAX_ROWS, false),
        (crate::prefill_capacity::MAX_ROWS, true),
    ] {
        compare(rows, 0, rows, invalid, false)?;
    }
    Ok(())
}

#[test]
fn reconstructed_guard_does_not_relax_per_tile_gather_extents() -> Result<()> {
    let metal = Metal::new()?;
    let fixture = Fixture::new(&metal, 73, false)?;
    let small_valid = metal.shared_buffer(64 * SELECTED)?;
    let small_counts = metal.shared_buffer(64 * 4)?;
    let mut batch = metal.batch()?;
    assert!(
        fixture
            .pending
            .encode_selection_guard(
                &mut batch,
                &fixture.selection,
                0,
                73,
                &fixture.selected,
                &fixture.valid,
                &fixture.counts,
            )
            .is_err()
    );
    assert!(
        fixture
            .pending
            .encode_tile_device_into(
                &mut batch,
                &fixture.selection,
                0,
                65,
                &fixture.selected,
                &fixture.valid,
                &fixture.counts,
            )
            .is_err()
    );
    assert!(
        fixture
            .pending
            .encode_reconstructed_selection_guard(
                &mut batch,
                &fixture.selection,
                0,
                73,
                &small_valid,
                &fixture.counts,
            )
            .is_err()
    );
    assert!(
        fixture
            .pending
            .encode_reconstructed_selection_guard(
                &mut batch,
                &fixture.selection,
                0,
                73,
                &fixture.valid,
                &small_counts,
            )
            .is_err()
    );
    assert!(
        fixture
            .pending
            .encode_reconstructed_selection_guard(
                &mut batch,
                &fixture.selection,
                usize::MAX,
                73,
                &fixture.valid,
                &fixture.counts,
            )
            .is_err()
    );
    fixture.pending.encode_reconstructed_selection_guard(
        &mut batch,
        &fixture.selection,
        0,
        73,
        &fixture.valid,
        &fixture.counts,
    )?;
    drop(fixture.pending);
    drop(fixture.selection);
    batch.submit().wait()?;
    assert_eq!(
        read(&fixture.counts)?[..4],
        (FRONTIER as u32 + 1).to_le_bytes()
    );
    Ok(())
}

#[test]
fn queued_prefix_consumers_retain_dropped_source_owners() -> Result<()> {
    let metal = Metal::new()?;
    let fixture = Fixture::new(&metal, 73, false)?;
    let attention = attention(&metal)?;
    let old = fixture.output(&metal)?;
    let new = fixture.output(&metal)?;
    let flags = [
        upload(&metal, &0u32.to_le_bytes())?,
        upload(&metal, &0u32.to_le_bytes())?,
    ];
    let mut batch = metal.batch()?;
    fixture.encode(&mut batch, &attention, &old, &flags[0], 0, 73, false)?;
    fixture.encode(&mut batch, &attention, &new, &flags[1], 0, 73, true)?;
    drop(fixture);
    drop(attention);
    batch.submit().wait()?;
    assert_eq!(read(&old.gated)?, read(&new.gated)?);
    assert_eq!(read(&flags[0])?, 0u32.to_le_bytes());
    assert_eq!(read(&flags[1])?, 0u32.to_le_bytes());
    Ok(())
}

#[test]
fn small_capacity_workspaces_keep_64_row_guard_storage() -> Result<()> {
    let metal = Metal::new()?;
    for capacity in [1usize, 8, 63, 64, 65] {
        let scratch = QsaPrefillScratch::new(&metal, capacity, 256)?;
        assert_eq!(
            scratch.effective_valid.byte_len(),
            capacity.max(64) * SELECTED
        );
        assert_eq!(scratch.safe_counts.byte_len(), capacity.max(64) * 4);
        assert_eq!(scratch.selected.queries, 64);
        assert_eq!(scratch.selected.keys.byte_len(), 64 * SELECTED_BYTES);
        assert_eq!(scratch.online_partials.byte_len(), 24 * 64 * 258 * 4);
    }
    Ok(())
}

mod vector_load_tests;
