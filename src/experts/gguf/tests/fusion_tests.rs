use super::*;
use crate::metal::testing::Guarded;

const SELECTED: [u32; 10] = [32, 2, 17, 1, 31, 0, 16, 4, 15, 3];

struct Stages {
    buffers: [Guarded; 5],
}

impl Stages {
    fn new(metal: &Metal) -> Result<Self> {
        let mut buffers = Vec::new();
        for bytes in [25600, 25600, 25600, 102400, 5120] {
            buffers.push(Guarded::tail(metal, bytes)?);
        }
        Ok(Self {
            buffers: buffers.try_into().ok().context("missing stage buffers")?,
        })
    }

    fn bindings<'a>(
        &'a self,
        hidden: &'a Buffer,
        slots: &'a Buffer,
        scores: &'a Buffer,
        order: &'a Buffer,
    ) -> BlockBindings<'a> {
        BlockBindings {
            hidden,
            slots,
            scores,
            order,
            gate: self.buffers[0].buffer(),
            up: self.buffers[1].buffer(),
            activation: self.buffers[2].buffer(),
            down: self.buffers[3].buffer(),
            output: self.buffers[4].buffer(),
            publication: None,
        }
    }

    fn capture(&self) -> Result<Vec<Vec<u8>>> {
        self.buffers.iter().map(Guarded::read).collect()
    }
}

fn selectors(metal: &Metal) -> Result<[Buffer; 3]> {
    let words = |values: &[u32]| {
        upload(
            metal,
            &values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    };
    Ok([
        words(&SELECTED)?,
        upload(
            metal,
            &(0..10)
                .flat_map(|i| {
                    bf16::from_f32((i + 1) as f32 / 64.0)
                        .to_bits()
                        .to_le_bytes()
                })
                .collect::<Vec<_>>(),
        )?,
        words(&[3, 8, 0, 6, 1, 9, 2, 4, 7, 5])?,
    ])
}

fn synthetic_rows(slot: usize) -> [Vec<u8>; 3] {
    let mut rows = constant_rows(slot);
    let mut random = slot as u32 + 1;
    for row in &mut rows[..2] {
        for (index, block) in row.as_chunks_mut::<66>().0.iter_mut().enumerate() {
            for byte in &mut block[2..] {
                random = random.wrapping_mul(1664525).wrapping_add(1013904223);
                *byte = (random >> 24) as u8;
            }
            let scale = ((slot * 7 + index * 3) % 17) as f32 / 2048.0 - 0.00390625;
            block[..2].copy_from_slice(&f16::from_f32(scale).to_bits().to_le_bytes());
        }
    }
    rows
}

fn decoded_dot(codec: Codec, row: &[u8], hidden: &[bf16]) -> Result<(f64, f64)> {
    let mut weights = vec![0.0; 2560];
    codec.decode(row, &mut weights)?;
    let mut total = 0.0;
    let mut magnitude = 0.0;
    for (weight, input) in weights.into_iter().zip(hidden) {
        let product = f64::from(weight) * f64::from(input.to_f32());
        total += product;
        magnitude += product.abs();
    }
    Ok((total, 2e-6 * magnitude + 1e-6))
}

fn check_decoded_rows(
    codec: Codec,
    rows: &[[Vec<u8>; 3]],
    hidden: &[bf16],
    stages: &[Vec<u8>],
) -> Result<()> {
    let row_bytes = codec.row_bytes(2560)?;
    for (position, rows) in rows.iter().enumerate() {
        for row in [0, 1, 7, 8, 127, 319, 639] {
            let at = row * row_bytes;
            let (gate, gate_error) = decoded_dot(codec, &rows[0][at..at + row_bytes], hidden)?;
            let (up, up_error) = decoded_dot(codec, &rows[1][at..at + row_bytes], hidden)?;
            let offset = (position * 640 + row) * 4;
            for (stage, expected, tolerance) in [(0, gate, gate_error), (1, up, up_error)] {
                let actual = f32::from_le_bytes(stages[stage][offset..offset + 4].try_into()?);
                ensure!(
                    actual.is_finite() && (f64::from(actual) - expected).abs() <= tolerance,
                    "fused decoded FP64 mismatch: stage {stage}, position {position}, row {row}, {actual} != {expected}, tolerance {tolerance}"
                );
            }
            let expected = (gate / (1.0 + (-gate).exp())) * up;
            // Propagate the separately checked dot errors through SiLU, whose
            // derivative magnitude is below 1.2, and allow FP32 activation
            // evaluation error.
            let tolerance = 1.2 * gate_error * (up.abs() + up_error)
                + gate.abs() * up_error
                + 2e-6 * expected.abs()
                + 1e-6;
            let actual = f32::from_le_bytes(stages[2][offset..offset + 4].try_into()?);
            ensure!(
                actual.is_finite() && (f64::from(actual) - expected).abs() <= tolerance,
                "fused activation FP64 mismatch: position {position}, row {row}, {actual} != {expected}, tolerance {tolerance}"
            );
        }
    }
    Ok(())
}

fn check_fused(metal: &Metal, chunks: &PackedChunks, rows: &[[Vec<u8>; 3]]) -> Result<()> {
    let codec = chunks.layouts[0]
        .ggml_codec
        .context("GGUF gate codec missing")?;
    let [slots, scores, order] = selectors(metal)?;
    for scale in [0.0, 0.125, 64.0] {
        let values: Vec<_> = (0..2560)
            .map(|i| bf16::from_f32(((i * 17 % 97) as f32 - 48.0) * scale))
            .collect();
        let bytes: Vec<_> = values
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        let hidden = upload(metal, &bytes)?;
        let fused = Stages::new(metal)?;
        let mut batch = metal.batch()?;
        chunks.encode(&mut batch, fused.bindings(&hidden, &slots, &scores, &order))?;
        assert!(chunks.check_writable().is_err());
        batch.submit().wait()?;
        check_status(&chunks.status)?;
        let actual = fused.capture()?;
        for (index, actual) in actual.iter().enumerate() {
            if index < 4 {
                ensure!(
                    actual
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|b| { f32::from_le_bytes(*b).is_finite() }),
                    "nonfinite fused FP32 stage {index}"
                );
            } else {
                ensure!(
                    actual
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .all(|b| { bf16::from_bits(u16::from_le_bytes(*b)).is_finite() }),
                    "nonfinite fused BF16 output"
                );
            }
        }
        check_decoded_rows(codec, rows, &values, &actual)?;
        assert_eq!(read(&hidden)?, bytes);
    }
    for (&slot, rows) in SELECTED.iter().zip(rows) {
        let (slab, local) = chunks.location(slot as usize)?;
        let mut bytes = vec![0; chunks.row_bytes];
        slab.buffer
            .read_bytes(local * chunks.row_bytes, &mut bytes)?;
        assert_eq!(bytes, rows.concat());
    }
    Ok(())
}

#[test]
fn packed_fused_gate_up_matches_decoded_f64_and_guards() -> Result<()> {
    let metal = Metal::new()?;
    let chunks = PackedChunks::new_layouts(&metal, layouts(), 1489920, 512, 33)?;
    let rows: Vec<_> = SELECTED
        .iter()
        .map(|&slot| synthetic_rows(slot as usize))
        .collect();
    for (&slot, rows) in SELECTED.iter().zip(&rows) {
        // SAFETY: All three slabs are idle before the first command is encoded.
        unsafe {
            chunks.write(
                slot as usize,
                rows.each_ref().map(Vec::as_slice),
                false,
                None,
            )?
        };
    }
    check_fused(&metal, &chunks, &rows)
}

#[test]
fn packed_fused_gate_up_flags_invalid_selectors_publication_addresses_and_nonfinite() -> Result<()>
{
    let metal = Metal::new()?;
    let chunks = PackedChunks::new_layouts(&metal, layouts(), 1489920, 512, 33)?;
    for &slot in &SELECTED {
        let rows = synthetic_rows(slot as usize);
        // SAFETY: No readers exist during initial row publication.
        unsafe {
            chunks.write(
                slot as usize,
                rows.each_ref().map(Vec::as_slice),
                false,
                None,
            )?
        };
    }
    let [slots, scores, order] = selectors(&metal)?;
    let hidden = upload(&metal, &bf16::ONE.to_bits().to_le_bytes().repeat(2560))?;
    let original_slots = read(&slots)?;
    let original_addresses = read(&chunks.addresses)?;
    let original_rows = synthetic_rows(SELECTED[0] as usize);
    let (first_slab, first_local) = chunks.location(SELECTED[0] as usize)?;
    for case in 0..9 {
        chunks.status.write_bytes(0, &0u32.to_le_bytes())?;
        slots.write_bytes(0, &original_slots)?;
        chunks.addresses.write_bytes(0, &original_addresses)?;
        chunks.ready.write_bytes(0, &1u32.to_le_bytes())?;
        hidden.write_bytes(0, &bf16::ONE.to_bits().to_le_bytes())?;
        for (kind, row) in original_rows.iter().enumerate().take(2) {
            first_slab.buffer.write_bytes(
                first_local * 1489920 + chunks.layouts[kind].offset,
                &row[..2],
            )?;
        }
        match case {
            0 => slots.write_bytes(0, &33u32.to_le_bytes())?,
            1 => slots.write_bytes(0, &u32::MAX.to_le_bytes())?,
            2 => chunks.ready.write_bytes(0, &0u32.to_le_bytes())?,
            3 | 4 => chunks.addresses.write_bytes(
                SELECTED[0] as usize * ADDRESS_BYTES + (case - 3) * 8,
                &0u64.to_le_bytes(),
            )?,
            5 => hidden.write_bytes(0, &bf16::NAN.to_bits().to_le_bytes())?,
            6 => hidden.write_bytes(0, &bf16::INFINITY.to_bits().to_le_bytes())?,
            7 | 8 => first_slab.buffer.write_bytes(
                first_local * 1489920 + chunks.layouts[case - 7].offset,
                &f16::INFINITY.to_bits().to_le_bytes(),
            )?,
            _ => unreachable!(),
        }
        let stages = Stages::new(&metal)?;
        let mut batch = metal.batch()?;
        chunks.encode(
            &mut batch,
            stages.bindings(&hidden, &slots, &scores, &order),
        )?;
        batch.submit().wait()?;
        let expected = if case < 5 { 2 } else { 1 };
        assert_eq!(
            u32::from_le_bytes(read(&chunks.status)?.try_into().unwrap()),
            expected
        );
        assert!(check_status(&chunks.status).is_err());
        stages.capture()?;
        assert!(
            stages.buffers[4]
                .read()?
                .as_chunks::<2>()
                .0
                .iter()
                .all(|b| { bf16::from_bits(u16::from_le_bytes(*b)).is_nan() })
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires MOESPRESSO_TEST_PACKAGE and exclusive GPU ownership"]
fn selected_real_packed_fused_gate_up_matches_decoded_f64() -> Result<()> {
    let package = crate::package::Package::open(std::env::var("MOESPRESSO_TEST_PACKAGE")?)?;
    ensure!(
        package.gguf_model().is_some(),
        "fused reference requires GGUF weights"
    );
    let metal = Metal::new()?;
    for layer in [0, 2] {
        let source = package.expert_layer(layer)?;
        let rows: Vec<_> = SELECTED
            .iter()
            .map(|&slot| {
                let row = source.read_row(slot as usize)?;
                Ok([
                    source.projection(Projection::Gate).bytes(&row)?.to_vec(),
                    source.projection(Projection::Up).bytes(&row)?.to_vec(),
                    source.projection(Projection::Down).bytes(&row)?.to_vec(),
                ])
            })
            .collect::<Result<_>>()?;
        for capacity in [33, 512] {
            let chunks = PackedChunks::new(&metal, &source, capacity)?;
            for (&slot, rows) in SELECTED.iter().zip(&rows) {
                // SAFETY: Each selected row is populated before any GPU reader exists.
                unsafe {
                    chunks.write(
                        slot as usize,
                        rows.each_ref().map(Vec::as_slice),
                        false,
                        None,
                    )?
                };
            }
            check_fused(&metal, &chunks, &rows)?;
        }
    }
    Ok(())
}
