use super::*;
use std::io::Cursor;

pub(super) fn string(out: &mut Vec<u8>, value: &[u8]) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value);
}

pub(super) fn fixture(
    metadata: &[(&str, Vec<u8>)],
    tensors: &[(&str, &[u64], u32, u64)],
) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (key, value) in metadata {
        string(&mut out, key.as_bytes());
        out.extend_from_slice(value);
    }
    for (name, shape, storage, offset) in tensors {
        string(&mut out, name.as_bytes());
        out.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for size in *shape {
            out.extend_from_slice(&size.to_le_bytes());
        }
        out.extend_from_slice(&storage.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
    }
    out
}

fn error(bytes: &[u8], file_bytes: u64, expected: &str) {
    let failure = Header::read(Cursor::new(bytes), file_bytes)
        .err()
        .expect("input should be refused");
    assert!(format!("{failure:#}").contains(expected), "{failure:#}");
}

#[test]
fn inventory_checks_mixed_expert_ranges_without_reading_payloads() -> Result<()> {
    let mut architecture = 8u32.to_le_bytes().to_vec();
    string(&mut architecture, b"qwen4exp");
    let mut tokens = 9u32.to_le_bytes().to_vec();
    tokens.extend_from_slice(&8u32.to_le_bytes());
    tokens.extend_from_slice(&2u64.to_le_bytes());
    string(&mut tokens, b"hello");
    string(&mut tokens, b"<|im_end|>");
    let bytes = fixture(
        &[
            ("general.architecture", architecture),
            ("tokenizer.ggml.tokens", tokens),
        ],
        &[
            ("gate", &[2560, 640, 512], 16, 0),
            ("down", &[768, 2560, 512], 10, 216268800),
        ],
    );
    let header = Header::read(Cursor::new(&bytes), 700_000_000)?;
    assert_eq!(header.metadata["general.architecture"], "qwen4exp");
    assert_eq!(
        header.metadata["tokenizer.ggml.tokens"],
        serde_json::json!(["hello", "<|im_end|>"])
    );
    let gate = &header.tensors["gate"].range;
    let down = &header.tensors["down"].range;
    assert_eq!(gate.end - gate.start, 216268800);
    assert_eq!(down.end - down.start, 330301440);
    assert_eq!(down.start, gate.start + 216268800);
    assert_eq!(header.digest, <[u8; 32]>::from(Sha256::digest(&bytes)));
    Ok(())
}

#[test]
fn inventory_refuses_overlapping_duplicate_and_truncated_tensors() {
    error(
        &fixture(&[], &[("a", &[32], 8, 0), ("b", &[32], 8, 32)]),
        4096,
        "overlapping",
    );
    error(
        &fixture(&[], &[("a", &[32], 8, 0), ("a", &[32], 8, 64)]),
        4096,
        "duplicate GGUF tensor",
    );
    error(
        &fixture(&[], &[("a", &[2560], 8, 0)]),
        128,
        "beyond the file",
    );
    error(&fixture(&[], &[("a", &[32], 8, 1)]), 4096, "unaligned");
}

#[test]
fn inventory_refuses_invalid_storage_shapes_and_arithmetic_overflow() {
    error(
        &fixture(&[], &[("a", &[640, 2560], 10, 0)]),
        4096,
        "whole number of blocks",
    );
    error(
        &fixture(&[], &[("a", &[32], 999, 0)]),
        4096,
        "unsupported GGUF storage",
    );
    error(
        &fixture(&[], &[("a", &[0], 0, 0)]),
        4096,
        "empty GGUF tensor",
    );
    error(
        &fixture(&[], &[("a", &[u64::MAX, 2], 0, 0)]),
        u64::MAX,
        "tensor size overflow",
    );
    error(
        &fixture(&[], &[("a", &[32], 8, u64::MAX - 31)]),
        u64::MAX,
        "tensor offset overflow",
    );
}

#[test]
fn inventory_refuses_invalid_metadata_and_alignment() {
    let integer = [
        4u32.to_le_bytes().as_slice(),
        32u32.to_le_bytes().as_slice(),
    ]
    .concat();
    error(
        &fixture(
            &[("a", integer.clone()), ("a", integer.clone())],
            &[("t", &[1], 0, 0)],
        ),
        4096,
        "duplicate GGUF metadata",
    );
    let unaligned = [4u32.to_le_bytes().as_slice(), 3u32.to_le_bytes().as_slice()].concat();
    error(
        &fixture(&[("general.alignment", unaligned)], &[("t", &[1], 0, 0)]),
        4096,
        "invalid GGUF tensor alignment",
    );
    let boolean = [7u32.to_le_bytes().as_slice(), &[2]].concat();
    error(
        &fixture(&[("a", boolean)], &[("t", &[1], 0, 0)]),
        4096,
        "invalid GGUF boolean",
    );
    let float = [
        6u32.to_le_bytes().as_slice(),
        f32::NAN.to_le_bytes().as_slice(),
    ]
    .concat();
    error(
        &fixture(&[("a", float)], &[("t", &[1], 0, 0)]),
        4096,
        "non-finite GGUF metadata",
    );
}

#[test]
fn inventory_bounds_declared_counts_before_allocating() {
    let mut bytes = fixture(&[], &[("t", &[1], 0, 0)]);
    bytes[8..16].copy_from_slice(&(MAX_TENSORS + 1).to_le_bytes());
    error(&bytes, 4096, "invalid GGUF tensor count");
    let mut bytes = fixture(&[], &[("t", &[1], 0, 0)]);
    bytes[24..32].copy_from_slice(&(MAX_STRING_BYTES + 1).to_le_bytes());
    error(&bytes, 4096, "string exceeds");
    let value = [
        9u32.to_le_bytes().as_slice(),
        8u32.to_le_bytes().as_slice(),
        (MAX_ARRAY_ITEMS + 1).to_le_bytes().as_slice(),
    ]
    .concat();
    error(
        &fixture(&[("a", value)], &[("t", &[1], 0, 0)]),
        4096,
        "array exceeds",
    );
    let nested = [9u32.to_le_bytes().as_slice(), 9u32.to_le_bytes().as_slice()].concat();
    error(
        &fixture(&[("a", nested)], &[("t", &[1], 0, 0)]),
        4096,
        "array element type",
    );
}

#[test]
fn inventory_refuses_bad_versions_utf8_and_incomplete_headers() {
    let mut bytes = fixture(&[], &[("t", &[1], 0, 0)]);
    bytes[4..8].copy_from_slice(&2u32.to_le_bytes());
    error(&bytes, 4096, "version 3");
    bytes[4..8].copy_from_slice(&3u32.to_le_bytes());
    bytes[32] = 255;
    error(&bytes, 4096, "invalid UTF-8");
    let bytes = fixture(&[], &[("t", &[1], 0, 0)]);
    for end in 0..bytes.len() {
        assert!(Header::read(Cursor::new(&bytes[..end]), 4096).is_err());
    }
}

#[test]
#[ignore = "requires an explicit external GGUF file, reads bounded inventories only"]
fn selected_external_gguf_has_bounded_valid_ranges() -> Result<()> {
    let path = std::env::var_os("MOESPRESSO_TEST_PACKAGE")
        .context("MOESPRESSO_TEST_PACKAGE is required")?;
    let files = FileSet::open(&path)?;
    println!(
        "GGUF_SET tensors={} metadata={}",
        files.tensors.len(),
        files.metadata.len()
    );
    Ok(())
}
