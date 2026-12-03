use super::*;
use crate::package::gguf::FileSet;
use anyhow::Context;
use std::io::Write;
use std::process::{Command, Stdio};

const IDS: [u32; 8] = [0, 1, 8, 10, 12, 16, 30, 39];

#[test]
fn row_geometry_rejects_partial_blocks_and_overflow() {
    for id in IDS {
        let codec = Codec::from_id(id).unwrap();
        assert_eq!(codec as u32, id);
        let n = codec.block_elements();
        assert_eq!(codec.row_bytes(n).unwrap(), codec.block_bytes());
        assert!(codec.row_bytes(0).is_err());
        assert!(
            codec
                .decode(&vec![0; codec.block_bytes() - 1], &mut vec![0.0; n])
                .is_err()
        );
        if n > 1 {
            assert!(codec.row_bytes(n - 1).is_err());
        }
    }
    assert!(Codec::from_id(u32::MAX).is_none());
    assert!(Codec::F32.row_bytes(usize::MAX).is_err());
}

#[test]
fn raw_values_keep_signed_zero_and_reject_nonfinite_output() -> Result<()> {
    let mut output = [0.0; 3];
    for codec in [Codec::F32, Codec::F16, Codec::Bf16] {
        let bytes: Vec<_> = [0.0f32, -0.0, 1.5]
            .iter()
            .flat_map(|&v| match codec {
                Codec::F32 => v.to_le_bytes().to_vec(),
                Codec::F16 => f16::from_f32(v).to_bits().to_le_bytes().to_vec(),
                _ => bf16::from_f32(v).to_bits().to_le_bytes().to_vec(),
            })
            .collect();
        codec.decode(&bytes, &mut output)?;
        assert_eq!(
            output.map(f32::to_bits),
            [0.0f32.to_bits(), (-0.0f32).to_bits(), 1.5f32.to_bits()]
        );
    }
    assert!(
        Codec::F32
            .decode(&f32::NAN.to_le_bytes(), &mut output[..1])
            .is_err()
    );
    assert!(
        Codec::F16
            .decode(&0x7c00u16.to_le_bytes(), &mut output[..1])
            .is_err()
    );
    Ok(())
}

#[test]
fn small_codecs_preserve_nibble_order_and_signed_quant_values() -> Result<()> {
    const FP4: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let fp4 = |code: usize| {
        let value = FP4[code & 7];
        if code & 8 == 0 { value } else { -value }
    };
    let mut mxfp4 = vec![127];
    mxfp4.extend((0..16).map(|j| j as u8 | (((15 - j) as u8) * 16)));
    let mut values = [0.0; 32];
    Codec::Mxfp4.decode(&mxfp4, &mut values)?;
    for j in 0..16 {
        assert_eq!(values[j], fp4(j));
        assert_eq!(values[16 + j], fp4(15 - j));
    }
    let mut q8 = f16::from_f32(0.5).to_bits().to_le_bytes().to_vec();
    let quant = |j: usize| (j as i16 * 8 - 128) as i8;
    q8.extend((0..32).map(|j| quant(j) as u8));
    Codec::Q8_0.decode(&q8, &mut values)?;
    for (j, &value) in values.iter().enumerate() {
        assert_eq!(value, f32::from(quant(j)) * 0.5);
    }
    Ok(())
}

struct Case {
    codec: Codec,
    bytes: Vec<u8>,
    elements: usize,
    label: String,
}
fn synthetic(codec: Codec) -> Case {
    let elements = codec.block_elements() * 64;
    let mut bytes = vec![0; codec.row_bytes(elements).unwrap()];
    let mut random = 0x9e3779b9u32 ^ codec as u32;
    for byte in &mut bytes {
        random = random.wrapping_mul(1664525).wrapping_add(1013904223);
        *byte = (random >> 24) as u8;
    }
    for (i, block) in bytes.chunks_exact_mut(codec.block_bytes()).enumerate() {
        let value = (i as f32 - 31.0) / 17.0;
        match codec {
            Codec::F32 => block.copy_from_slice(&value.to_le_bytes()),
            Codec::F16 => block.copy_from_slice(&f16::from_f32(value).to_bits().to_le_bytes()),
            Codec::Bf16 => block.copy_from_slice(&bf16::from_f32(value).to_bits().to_le_bytes()),
            // E8M0 scales run from 2^-9 to 2^6 and avoid the largest exponent,
            // which is not a finite scale.
            Codec::Mxfp4 => block[0] = 118 + (i % 16) as u8,
            _ => {
                let offset = if codec == Codec::Q2K { 80 } else { 0 };
                block[offset..offset + 2]
                    .copy_from_slice(&f16::from_f32(value / 256.0).to_bits().to_le_bytes());
                if matches!(codec, Codec::Q2K | Codec::Q4K) {
                    let offset = if codec == Codec::Q2K { 82 } else { 2 };
                    block[offset..offset + 2]
                        .copy_from_slice(&f16::from_f32(value / 512.0).to_bits().to_le_bytes());
                }
            }
        }
    }
    Case {
        codec,
        bytes,
        elements,
        label: format!("synthetic-{codec:?}"),
    }
}

#[test]
#[ignore = "requires MOESPRESSO_GGML_ORACLE and MOESPRESSO_TEST_PACKAGE; CPU only"]
fn selected_rows_match_external_gguf_oracle() -> Result<()> {
    let path = std::env::var_os("MOESPRESSO_TEST_PACKAGE")
        .context("MOESPRESSO_TEST_PACKAGE is required")?;
    let files = FileSet::open(path)?;
    let cases = selected_cases(&files)?;
    let reference = oracle_bytes(&cases)?;
    let mut position = 0;
    for case in &cases {
        let mut actual = vec![0.0; case.elements];
        case.codec
            .decode(&case.bytes, &mut actual)
            .with_context(|| case.label.clone())?;
        let expected = &reference[position..position + case.elements * 4];
        compare(case, &actual, expected)?;
        position += case.elements * 4;
    }
    println!(
        "GGML_ORACLE codecs={} synthetic_rows={} real_rows={} finite_equal_values={} inventory_tensors={}; independent external CPU decoder, no GPU or model quality claim",
        IDS.len(),
        IDS.len(),
        cases.len() - IDS.len(),
        reference.len() / 4,
        files.tensors.len()
    );
    Ok(())
}

fn selected_cases(files: &FileSet) -> Result<Vec<Case>> {
    let mut cases: Vec<_> = IDS
        .into_iter()
        .map(|id| synthetic(Codec::from_id(id).unwrap()))
        .collect();
    for id in IDS {
        let Some((name, source)) = files
            .tensors
            .iter()
            .find(|(_, s)| s.tensor().storage.id == id)
        else {
            continue;
        };
        let codec = Codec::from_id(id).unwrap();
        let width = usize::try_from(source.tensor().shape[0])?;
        ensure!(
            width <= 1048576,
            "selected GGML row exceeds the external oracle limit"
        );
        let elements = source.tensor().shape.iter().product::<u64>();
        let rows = elements / width as u64;
        let row_bytes = codec.row_bytes(width)?;
        let mut selected = vec![0, rows / 2, rows - 1];
        selected.sort_unstable();
        selected.dedup();
        for row in selected {
            let mut bytes = vec![0; row_bytes];
            source.read_into(row * row_bytes as u64, &mut bytes)?;
            cases.push(Case {
                codec,
                bytes,
                elements: width,
                label: format!("{name}:row{row}"),
            });
        }
    }
    Ok(cases)
}

fn oracle_bytes(cases: &[Case]) -> Result<Vec<u8>> {
    let mut input = Vec::new();
    for case in cases {
        input.extend_from_slice(&(case.codec as u32).to_le_bytes());
        input.extend_from_slice(&u32::try_from(case.elements)?.to_le_bytes());
        input.extend_from_slice(&u32::try_from(case.bytes.len())?.to_le_bytes());
        input.extend_from_slice(&case.bytes);
    }
    run_oracle(input, cases.iter().map(|case| case.elements * 4).sum())
}

/// Decode protocol records with the external decoder named by
/// MOESPRESSO_GGML_ORACLE and check the size of its binary32 output.
pub(super) fn run_oracle(input: Vec<u8>, output_bytes: usize) -> Result<Vec<u8>> {
    let oracle =
        std::env::var_os("MOESPRESSO_GGML_ORACLE").context("MOESPRESSO_GGML_ORACLE is required")?;
    let mut child = Command::new(oracle)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("start external GGML decoder")?;
    let mut stdin = child.stdin.take().context("GGML decoder stdin missing")?;
    let writer = std::thread::spawn(move || -> std::io::Result<()> { stdin.write_all(&input) });
    let result = child.wait_with_output()?;
    let written = writer
        .join()
        .map_err(|_| anyhow::anyhow!("GGML decoder input writer failed"))?;
    ensure!(
        result.status.success(),
        "external GGML decoder failed ({}): {}",
        result.status,
        String::from_utf8_lossy(&result.stderr)
    );
    written?;
    ensure!(
        result.stdout.len() == output_bytes,
        "external GGML decoder output size differs"
    );
    Ok(result.stdout)
}

fn compare(case: &Case, actual: &[f32], expected: &[u8]) -> Result<()> {
    ensure!(
        actual.len() == case.elements && expected.len() == case.elements * 4,
        "GGML comparison extent differs"
    );
    for (index, (&actual, reference)) in actual
        .iter()
        .zip(expected.as_chunks::<4>().0.iter())
        .enumerate()
    {
        let reference = f32::from_le_bytes(*reference);
        ensure!(
            actual.is_finite() && reference.is_finite() && actual == reference,
            "GGML codec mismatch: {} {:?} at {index}: {actual} != {reference}",
            case.label,
            case.codec
        );
    }
    Ok(())
}
