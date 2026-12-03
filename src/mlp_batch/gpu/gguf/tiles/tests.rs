use super::*;
use crate::ggml::Codec;
use crate::ggml::metal::lookup_tables;
use half::f16;

const GUARD: usize = 32;

/// Tile operands are staged as F16 before the FP32 matrix accumulation.
fn stage(value: f32) -> f64 {
    f16::from_f32(value).to_f64()
}

fn dot(weights: &[f32], input: &[f32]) -> (f64, f64) {
    weights
        .iter()
        .zip(input)
        .fold((0.0, 0.0), |(value, magnitude), (&w, &x)| {
            let term = stage(w) * stage(x);
            (value + term, magnitude + term.abs())
        })
}

fn accumulation_bound(terms: usize, magnitude: f64) -> f64 {
    // A sequential FP32 dot is a conservative bound for the matrix reduction,
    // while operand staging is modeled explicitly before this arithmetic bound.
    let epsilon = (terms + 2) as f64 * f64::from(f32::EPSILON);
    epsilon / (1.0 - epsilon) * magnitude + 1e-10
}

fn near(actual: f32, expected: f64, bound: f64, label: &str) -> Result<()> {
    ensure!(
        actual.is_finite() && (f64::from(actual) - expected).abs() <= bound,
        "{label}: {actual} differs from staged FP64 {expected}, bound {bound}"
    );
    Ok(())
}

pub(in crate::mlp_batch::gpu::gguf) struct DecodedExpert {
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    down_stored: usize,
}

/// Gate/up and down codecs, and the stored down width.
fn codecs(q4: bool) -> (Codec, Codec, usize) {
    if q4 {
        (Codec::Q4K, Codec::Mxfp4, SHARED)
    } else {
        (Codec::Iq2Xxs, Codec::Q2K, DOWN_STORED)
    }
}

impl DecodedExpert {
    pub(in crate::mlp_batch::gpu::gguf) fn new(rows: [&[u8]; 3], q4: bool) -> Result<Self> {
        let decode = |codec: Codec, bytes: &[u8]| -> Result<Vec<f32>> {
            let mut output = vec![0.0; bytes.len() / codec.block_bytes() * codec.block_elements()];
            codec.decode(bytes, &mut output)?;
            Ok(output)
        };
        let (gate_up, down, down_stored) = codecs(q4);
        Ok(Self {
            gate: decode(gate_up, rows[0])?,
            up: decode(gate_up, rows[1])?,
            down: decode(down, rows[2])?,
            down_stored,
        })
    }

    /// Source codecs decode independently on the CPU, and FP64 dots then model
    /// the explicit F16 staging of weights and inputs.
    /// Down consumes the checked, completed F32 mid with its own staging round.
    pub(in crate::mlp_batch::gpu::gguf) fn check_pair(
        &self,
        input: &[f32],
        mid: &[f32],
        up: &[f32],
        down: &[f32],
    ) -> Result<()> {
        let gate_rows = self.gate.len() / HIDDEN;
        ensure!(self.up.len() == self.gate.len(), "reference gate/up differ");
        let down_rows = self.down.len() / self.down_stored;
        ensure!(
            input.len() == HIDDEN
                && mid.len() == SHARED
                && up.len() == SHARED
                && down.len() == HIDDEN,
            "reference projection extent differs"
        );
        let mut expected_mid = Vec::with_capacity(gate_rows);
        let mut expected_up = Vec::with_capacity(gate_rows);
        for row in 0..gate_rows {
            let (g, gm) = dot(&self.gate[row * HIDDEN..(row + 1) * HIDDEN], input);
            let (u, um) = dot(&self.up[row * HIDDEN..(row + 1) * HIDDEN], input);
            let ge = accumulation_bound(HIDDEN, gm);
            let ue = accumulation_bound(HIDDEN, um);
            let silu = g / (1.0 + (-g).exp());
            // |SiLU'| < 1.1 bounds the propagated gate error, and the remaining
            // term covers the FP32 exponential, division and product after the
            // independently bounded dot errors.
            let se = 1.1 * ge + 16.0 * f64::from(f32::EPSILON) * (silu.abs() + 1e-10);
            expected_mid.push((silu * u, se * (u.abs() + ue) + silu.abs() * ue));
            expected_up.push((u, ue));
        }
        for row in 0..SHARED {
            let (value, bound) = expected_mid[row % gate_rows];
            near(mid[row], value, bound, "mid")?;
            let (value, bound) = expected_up[row % gate_rows];
            near(up[row], value, bound, "up")?;
        }
        let expected_down: Vec<_> = (0..down_rows)
            .map(|row| {
                let (value, magnitude) = dot(
                    &self.down[row * self.down_stored..row * self.down_stored + SHARED],
                    mid,
                );
                (value, accumulation_bound(SHARED, magnitude))
            })
            .collect();
        for (row, &actual) in down.iter().enumerate() {
            let (value, bound) = expected_down[row % down_rows];
            near(actual, value, bound, "down")?;
        }
        Ok(())
    }
}

fn words(metal: &Metal, values: &[u32]) -> Result<Buffer> {
    upload(
        metal,
        &values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

pub(in crate::mlp_batch::gpu::gguf) fn floats(buffer: &Buffer) -> Result<Vec<f32>> {
    Ok(read(buffer)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect())
}

fn synthetic_rows(source: usize, q4: bool) -> ([Vec<u8>; 3], DecodedExpert) {
    let (gate_up, down_codec, down_stored) = codecs(q4);
    let mut patterns = [Vec::new(), Vec::new(), Vec::new()];
    for (kind, pattern) in patterns.iter_mut().enumerate() {
        let codec = if kind == 2 { down_codec } else { gate_up };
        let inputs = if kind == 2 { down_stored } else { HIDDEN };
        let blocks = inputs / codec.block_elements();
        let rows = if kind == 2 { 5 } else { 3 };
        for row in 0..rows {
            for block in 0..blocks {
                let mut wire = vec![0; codec.block_bytes()];
                let mut random = (source * 101 + kind * 31 + row * 17 + block * 7 + 1) as u32;
                for byte in &mut wire {
                    random = random.wrapping_mul(1664525).wrapping_add(1013904223);
                    *byte = (random >> 24) as u8;
                }
                let d = f16::from_f32((source + row + 1) as f32 / 32768.0);
                let minimum = f16::from_f32(1.0 / 16384.0);
                match codec {
                    Codec::Q2K => {
                        wire[80..82].copy_from_slice(&d.to_le_bytes());
                        wire[82..84].copy_from_slice(&minimum.to_le_bytes());
                    }
                    Codec::Q4K => {
                        wire[..2].copy_from_slice(&d.to_le_bytes());
                        wire[2..4].copy_from_slice(&minimum.to_le_bytes());
                    }
                    // E8M0 scales from 2^-15 to 2^-12.
                    Codec::Mxfp4 => wire[0] = 112 + ((source + row + block) % 4) as u8,
                    _ => wire[..2].copy_from_slice(&d.to_le_bytes()),
                }
                pattern.extend(wire);
            }
        }
    }
    let decoded = DecodedExpert::new(patterns.each_ref().map(Vec::as_slice), q4).unwrap();
    let complete = std::array::from_fn(|kind| {
        let (pattern_rows, rows) = if kind == 2 { (5, HIDDEN) } else { (3, SHARED) };
        let bytes = patterns[kind].len() / pattern_rows;
        (0..rows)
            .flat_map(|row| {
                let start = row % pattern_rows * bytes;
                patterns[kind][start..start + bytes].iter().copied()
            })
            .collect()
    });
    (complete, decoded)
}

struct Fixture {
    weights: Vec<Buffer>,
    reference: Vec<DecodedExpert>,
    source_ids: Vec<u32>,
    input_values: Vec<f32>,
    buffers: Vec<Buffer>,
    lookup: Buffer,
    pair_count: usize,
    capacity: usize,
}

impl Fixture {
    fn new(metal: &Metal, q4: bool) -> Result<Self> {
        let counts = [
            1, 7, 8, 9, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 31, 32, 33, 65,
        ];
        let pairs: usize = counts.iter().sum();
        // Sources interleave in original pair order, the last expert spans
        // three tiles, and the physical slots are sparse and deliberately
        // permuted.
        let mut source_ids = Vec::with_capacity(pairs);
        for at in 0..65 {
            for (source, &count) in counts.iter().enumerate().rev() {
                if at < count {
                    source_ids.push(source as u32);
                }
            }
        }
        let slots = [
            32usize, 2, 16, 8, 1, 24, 5, 31, 10, 4, 17, 3, 7, 9, 6, 11, 12, 13, 14,
        ];
        let capacity = 33;
        let mut map = vec![512; EXPERTS];
        let mut addresses = vec![0u64; capacity * 3];
        let mut weights = Vec::new();
        let mut reference = Vec::new();
        for source in 0..counts.len() {
            let (rows, decoded) = synthetic_rows(source, q4);
            map[source] = slots[source] as u32;
            reference.push(decoded);
            for (kind, row) in rows.into_iter().enumerate() {
                let buffer = upload(metal, &row)?;
                addresses[slots[source] * 3 + kind] = buffer.gpu_address(0, row.len())?;
                weights.push(buffer);
            }
        }
        let input: Vec<_> = (0..pairs.div_ceil(ROUTES) * HIDDEN)
            .map(|i| bf16::from_f32(((i * 43 % 251) as f32 - 125.0) / 1024.0))
            .collect();
        let input_values = input.iter().map(|v| v.to_f32()).collect();
        let mut order: Vec<u32> = (0..pairs as u32).collect();
        order.sort_by_key(|&pair| source_ids[pair as usize]);
        let guarded = |cells| -> Result<Buffer> { upload(metal, &vec![0xa5; cells * 4 + GUARD]) };
        let buffers = vec![
            upload(
                metal,
                &input
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?,
            upload(
                metal,
                &addresses
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?,
            words(metal, &source_ids)?,
            words(metal, &order)?,
            words(metal, &map)?,
            guarded(pairs * SHARED)?,
            guarded(pairs * SHARED)?,
            guarded(pairs * HIDDEN)?,
            words(metal, &[1])?,
            words(metal, &[0])?,
            guarded((EXPERTS + pairs.div_ceil(32)) * 3)?,
            words(metal, &[0])?,
        ];
        let lookup = lookup_tables(metal)?;
        Ok(Self {
            weights,
            reference,
            source_ids,
            input_values,
            buffers,
            lookup,
            pair_count: pairs,
            capacity,
        })
    }

    fn bindings(&self) -> [Binding<'_>; 13] {
        let bind = |i| Binding {
            buffer: &self.buffers[i],
            offset: 0,
        };
        [
            bind(0),
            bind(1),
            bind(2),
            bind(3),
            bind(4),
            bind(5),
            bind(6),
            bind(7),
            Binding {
                buffer: &self.lookup,
                offset: 0,
            },
            bind(8),
            bind(9),
            bind(10),
            bind(11),
        ]
    }

    fn check(&self) -> Result<()> {
        ensure!(read(&self.buffers[9])? == [0; 4], "tile status is nonzero");
        let schedule = read(&self.buffers[10])?;
        ensure!(
            schedule[schedule.len() - GUARD..] == [0xa5; GUARD],
            "tile schedule guard changed"
        );
        let output = [
            floats(&self.buffers[5])?,
            floats(&self.buffers[6])?,
            floats(&self.buffers[7])?,
        ];
        for (buffer, width) in [
            (&self.buffers[5], SHARED),
            (&self.buffers[6], SHARED),
            (&self.buffers[7], HIDDEN),
        ] {
            ensure!(
                read(buffer)?[self.pair_count * width * 4..] == [0xa5; GUARD],
                "tile output guard changed"
            );
        }
        for pair in 0..self.pair_count {
            let row = pair / ROUTES;
            self.reference[self.source_ids[pair] as usize].check_pair(
                &self.input_values[row * HIDDEN..(row + 1) * HIDDEN],
                &output[0][pair * SHARED..(pair + 1) * SHARED],
                &output[1][pair * SHARED..(pair + 1) * SHARED],
                &output[2][pair * HIDDEN..(pair + 1) * HIDDEN],
            )?;
        }
        Ok(())
    }
}

#[test]
fn packed_tiles_match_staged_fp64_across_tails_and_sparse_slots() -> Result<()> {
    let metal = Metal::new()?;
    for q4 in [false, true] {
        let fixture = Fixture::new(&metal, q4)?;
        let kernels = Pipelines::new(&metal, q4)?;
        let mut command = metal.batch()?;
        command.use_indirect_reads(&fixture.weights.iter().collect::<Vec<_>>())?;
        // SAFETY: The original pairs are unique and source-sorted, the sparse
        // slots are valid, immutable and retained before all addressed reads,
        // and the outputs are disjoint.
        unsafe {
            kernels.encode(
                &mut command,
                &fixture.bindings(),
                Schedule::Sorted,
                fixture.capacity,
                fixture.pair_count,
                fixture.pair_count,
            )?;
        }
        command.submit().wait()?;
        fixture.check()?;
        // Verify the compact schedule independently from its GPU binary search.
        let schedule = read(&fixture.buffers[10])?;
        let order = read(&fixture.buffers[3])?;
        let order: Vec<_> = order
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| u32::from_le_bytes(*v))
            .collect();
        let mut expected = Vec::new();
        for source in 0..fixture.reference.len() as u32 {
            let first = order
                .iter()
                .position(|&pair| fixture.source_ids[pair as usize] == source)
                .unwrap();
            let count = order
                .iter()
                .filter(|&&pair| fixture.source_ids[pair as usize] == source)
                .count();
            for start in (0..count).step_by(32) {
                expected.extend([
                    source,
                    (first + start) as u32,
                    (count - start).min(32) as u32,
                ]);
            }
        }
        assert_eq!(
            &schedule[..expected.len() * 4],
            &expected
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        );
        let reference = [
            read(&fixture.buffers[5])?,
            read(&fixture.buffers[6])?,
            read(&fixture.buffers[7])?,
        ];
        let mut command = metal.batch()?;
        FullSchedule::new(&metal)?.encode(
            &mut command,
            ScheduleBuffers {
                ids: &fixture.buffers[2],
                order: &fixture.buffers[3],
                schedule: &fixture.buffers[10],
                total: &fixture.buffers[11],
                activation: &fixture.buffers[5],
            },
            fixture.pair_count,
        )?;
        command.use_indirect_reads(&fixture.weights.iter().collect::<Vec<_>>())?;
        // SAFETY: FullSchedule produces the same unique original-pair tiles,
        // and the address reservations and output extents are unchanged.
        unsafe {
            kernels.encode(
                &mut command,
                &fixture.bindings(),
                Schedule::Full,
                fixture.capacity,
                fixture.pair_count,
                fixture.pair_count,
            )?;
        }
        command.submit().wait()?;
        for (index, expected) in (5..=7).zip(&reference) {
            assert_eq!(&read(&fixture.buffers[index])?, expected);
        }

        // Two source-aligned bounded groups reuse the schedule storage on the
        // same ordered stream, and each group's binding starts at its own
        // original-pair range.
        let split = order
            .iter()
            .position(|&pair| fixture.source_ids[pair as usize] >= 6)
            .unwrap();
        let mut command = metal.batch()?;
        command.use_indirect_reads(&fixture.weights.iter().collect::<Vec<_>>())?;
        for range in [0..split, split..fixture.pair_count] {
            let mut bindings = fixture.bindings();
            bindings[3].offset = range.start * 4;
            let mut map = vec![512u32; EXPERTS];
            let original_map = read(&fixture.buffers[4])?;
            for &pair in &order[range.clone()] {
                let source = fixture.source_ids[pair as usize] as usize;
                map[source] =
                    u32::from_le_bytes(original_map[source * 4..source * 4 + 4].try_into()?);
            }
            let captured = words(&metal, &map)?;
            bindings[4] = Binding {
                buffer: &captured,
                offset: 0,
            };
            // SAFETY: Each complete source belongs to exactly one group, and the
            // captured map exposes only that group's retained physical slots.
            unsafe {
                kernels.encode(
                    &mut command,
                    &bindings,
                    Schedule::Sorted,
                    fixture.capacity,
                    range.len(),
                    fixture.pair_count,
                )?;
            }
        }
        command.submit().wait()?;
        for (index, expected) in (5..=7).zip(&reference) {
            assert_eq!(&read(&fixture.buffers[index])?, expected);
        }
        fixture.check()?;
    }
    Ok(())
}

#[test]
fn packed_tiles_guard_publication_addresses_pairs_and_nonfinite_inputs() -> Result<()> {
    let metal = Metal::new()?;
    let fixture = Fixture::new(&metal, false)?;
    let kernels = Pipelines::new(&metal, false)?;
    let addresses = read(&fixture.buffers[1])?;
    let original_map = read(&fixture.buffers[4])?;
    let original_order = read(&fixture.buffers[3])?;
    let original_input = read(&fixture.buffers[0])?;
    for case in 0..5 {
        fixture.buffers[9].write_bytes(0, &[0; 4])?;
        fixture.buffers[8].write_bytes(0, &u32::from(case != 0).to_le_bytes())?;
        fixture.buffers[1].write_bytes(0, &addresses)?;
        fixture.buffers[4].write_bytes(0, &original_map)?;
        fixture.buffers[3].write_bytes(0, &original_order)?;
        fixture.buffers[0].write_bytes(0, &original_input)?;
        match case {
            1 => fixture.buffers[1].write_bytes(32 * 24, &[0; 8])?,
            2 => fixture.buffers[4].write_bytes(0, &(fixture.capacity as u32).to_le_bytes())?,
            3 => fixture.buffers[3].write_bytes(0, &(fixture.pair_count as u32).to_le_bytes())?,
            4 => fixture.buffers[0].write_bytes(0, &0x7fc0u16.to_le_bytes())?,
            _ => {}
        }
        let mut command = metal.batch()?;
        command.use_indirect_reads(&fixture.weights.iter().collect::<Vec<_>>())?;
        // SAFETY: A bad publication, address, slot or pair index is checked
        // before any dereference and a NaN input changes only values, while
        // all other bindings and original-pair extents remain valid.
        unsafe {
            kernels.encode(
                &mut command,
                &fixture.bindings(),
                Schedule::Sorted,
                fixture.capacity,
                fixture.pair_count,
                fixture.pair_count,
            )?;
        }
        command.submit().wait()?;
        let status = u32::from_le_bytes(read(&fixture.buffers[9])?.try_into().unwrap());
        assert_ne!(status & if case == 4 { 1 } else { 2 }, 0, "case {case}");
        for (i, width) in [(5, SHARED), (6, SHARED), (7, HIDDEN)] {
            assert_eq!(
                &read(&fixture.buffers[i])?[fixture.pair_count * width * 4..],
                &[0xa5; GUARD]
            );
        }
    }
    Ok(())
}
