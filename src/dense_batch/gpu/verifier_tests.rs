use super::*;
use crate::ggml::Codec;
use crate::package::WeightFormat;
use crate::package::gguf::qwen::Semantics;
use half::f16;

fn gguf_weight(codec: Codec, shape: [usize; 2]) -> DirectWeight {
    let values = (0..shape[0] * shape[1]).map(|i| ((i * 37 % 257) as f32 - 128.0) / 300.0);
    let bytes = match codec {
        Codec::F16 => values
            .flat_map(|v| f16::from_f32(v).to_bits().to_le_bytes())
            .collect(),
        _ => values.flat_map(f32::to_le_bytes).collect(),
    };
    DirectWeight {
        role: "synthetic verifier projection".into(),
        format: WeightFormat::Gguf {
            codec,
            semantics: Semantics::Plain,
        },
        shape: shape.to_vec(),
        bytes,
    }
}

fn input(rows: usize, width: usize) -> Vec<u16> {
    (0..rows * width)
        .map(|i| bf16::from_f32(((i * 13 % 101) as f32 - 50.0) / 25.0).to_bits())
        .collect()
}

fn verifier_rows(
    metal: &Metal,
    batch: &DenseBatch,
    words: &[u16],
    rows: usize,
) -> Result<Vec<u16>> {
    let geometry = batch.geometry();
    let scratch = DenseBatchScratch::new(
        metal,
        DenseBatchPlan::verifier(geometry, rows)?.scratch_bytes(),
    )?;
    scratch.set_verifier(true);
    let source = metal.shared_buffer(rows * geometry.input() * 2)?;
    source.write_bytes(
        0,
        &words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let output = metal.shared_buffer(rows * geometry.output() * 2)?;
    let mut command = metal.batch()?;
    // SAFETY: Complete rows, a distinct output and a private workspace.
    unsafe { batch.encode_rows_into(&mut command, &source, &output, rows, &scratch)? };
    command.submit().wait()?;
    let mut bytes = vec![0; rows * geometry.output() * 2];
    output.read_bytes(0, &mut bytes)?;
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|word| u16::from_le_bytes(*word))
        .collect())
}

fn assert_near(actual: &[u16], expected: &[u16]) {
    for (&a, &b) in actual.iter().zip(expected) {
        let (a, b) = (bf16::from_bits(a).to_f32(), bf16::from_bits(b).to_f32());
        assert!(
            (a - b).abs() <= b.abs().max(1.0) / 64.0,
            "{a} differs from {b}"
        );
    }
}

#[test]
fn verifier_rows_track_single_row_decode_for_each_raw_shape() -> Result<()> {
    let metal = Metal::new()?;
    for (codec, shape) in [
        (Codec::F16, [320, 10240]),
        (Codec::F16, [4, 10240]),
        (Codec::F32, [512, 2560]),
        (Codec::F32, [1, 2560]),
    ] {
        let direct = gguf_weight(codec, shape);
        let decode = DenseMatvec::new(&metal, &direct)?;
        let batch = DenseBatch::from_matvec(&decode)?;
        for rows in [2, 3] {
            let words = input(rows, shape[1]);
            let actual = verifier_rows(&metal, &batch, &words, rows)?;
            for (row, expected) in words.chunks(shape[1]).enumerate() {
                let expected = decode.run_bf16(&metal, expected)?;
                assert_near(&actual[row * shape[0]..(row + 1) * shape[0]], &expected);
            }
        }
    }
    Ok(())
}

#[test]
fn verifier_plans_leave_prefill_rows_and_wide_chunks_unchanged() -> Result<()> {
    let metal = Metal::new()?;
    let batch = DenseBatch::new(&metal, &gguf_weight(Codec::F16, [320, 10240]))?;
    let geometry = batch.geometry();
    assert_eq!(
        DenseBatchPlan::new(geometry, 2)?.method(),
        DenseBatchMethod::Matmul
    );
    assert_eq!(
        DenseBatchPlan::verifier(geometry, 2)?.method(),
        DenseBatchMethod::Pair
    );
    assert_eq!(
        DenseBatchPlan::verifier(geometry, 4)?.method(),
        DenseBatchMethod::Matmul
    );
    Ok(())
}
