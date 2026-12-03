use super::*;
use crate::ggml::Codec;
use std::sync::atomic::{AtomicU64, Ordering};

struct Fixture {
    root: PathBuf,
    path: PathBuf,
    bytes: Vec<u8>,
    layer: ExpertLayer,
}

impl Fixture {
    fn new() -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "moespresso-gguf-experts-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&root)?;
        let path = root.join("experts.gguf");
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&3u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        for (index, name) in ["gate", "up", "down"].into_iter().enumerate() {
            bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
            bytes.extend_from_slice(name.as_bytes());
            bytes.extend_from_slice(&3u32.to_le_bytes());
            for axis in [4u64, 1, 4] {
                bytes.extend_from_slice(&axis.to_le_bytes());
            }
            bytes.extend_from_slice(&(Codec::F32 as u32).to_le_bytes());
            bytes.extend_from_slice(&(index as u64 * 64).to_le_bytes());
        }
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend((0..192).map(|value| value as u8));
        std::fs::write(&path, &bytes)?;
        let layer = Self::open_layer(&path)?;
        Ok(Self {
            root,
            path,
            bytes,
            layer,
        })
    }

    fn open_layer(path: &Path) -> Result<ExpertLayer> {
        let files = gguf::FileSet::open(path)?;
        Ok(ExpertLayer {
            source: ExpertSource::Gguf(
                ["gate", "up", "down"].map(|name| files.tensors[name].clone()),
            ),
            layer: 0,
            num_experts: 4,
            row_bytes: 48,
            projections: std::array::from_fn(|index| ProjectionLayout {
                codec: "F32".into(),
                ggml_codec: Some(Codec::F32),
                out_features: 1,
                logical_in_features: 4,
                stored_in_features: 4,
                offset: index * 16,
                nbytes: 16,
            }),
        })
    }

    fn expected(expert: usize) -> Vec<u8> {
        (0..3)
            .flat_map(|projection| {
                ((projection * 64 + expert * 16)..(projection * 64 + (expert + 1) * 16))
                    .map(|value| value as u8)
            })
            .collect()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.root).unwrap();
    }
}

#[test]
fn disjoint_expert_rows_preserve_projection_order_and_prefill_window() -> Result<()> {
    let fixture = Fixture::new()?;
    let workspace = ExpertRowWorkspace::with_prefill_reader(fixture.layer.row_bytes)?;
    for expert in [3, 0, 2, 1, 3] {
        let mut output = workspace.row(48)?;
        fixture.layer.read_row_into(expert, &mut output)?;
        assert_eq!(&*output, Fixture::expected(expert));
    }
    let mut rows = workspace
        .prefill_rows(&fixture.layer, vec![0, 1, 2, 3])?
        .unwrap();
    for expert in 0..4 {
        assert_eq!(rows.next(expert as u32)?, Fixture::expected(expert));
    }
    rows.finish()?;
    Ok(())
}

#[test]
fn gguf_descriptor_identity_survives_replacement_and_refuses_changed_sources() -> Result<()> {
    let fixture = Fixture::new()?;
    let reopened = Fixture::open_layer(&fixture.path)?;
    assert!(fixture.layer.same_source(&reopened));
    std::fs::rename(&fixture.path, fixture.root.join("retained.gguf"))?;
    std::fs::write(&fixture.path, &fixture.bytes)?;
    let replacement = Fixture::open_layer(&fixture.path)?;
    assert!(!fixture.layer.same_source(&replacement));
    let mut output = vec![0; 48];
    fixture.layer.read_row_into(3, &mut output)?;
    assert_eq!(output, Fixture::expected(3));
    assert_eq!(fixture.layer.read_row(0)?, Fixture::expected(0));
    Ok(())
}

#[test]
fn retained_gguf_eof_fixture_fails_without_replacing_source_descriptors() -> Result<()> {
    let fixture = Fixture::new()?;
    let failing = fixture.layer.at_eof_for_test()?;
    assert!(!fixture.layer.same_source(&failing));
    let mut bytes = [0xaa; 48];
    assert!(failing.read_row_into(0, &mut bytes).is_err());
    assert_eq!(bytes, [0xaa; 48]);
    assert!(failing.read_row(0).is_err());
    fixture.layer.read_row_into(0, &mut bytes)?;
    assert_eq!(bytes, Fixture::expected(0).as_slice());
    Ok(())
}

#[test]
fn failed_disjoint_reads_do_not_publish_rows_and_recover_on_retry() -> Result<()> {
    let fixture = Fixture::new()?;
    let mut output = vec![0xaa; 48];
    assert!(fixture.layer.read_row_into(4, &mut output).is_err());
    assert_eq!(output, [0xaa; 48]);
    assert!(fixture.layer.read_row_into(0, &mut output[..47]).is_err());
    assert_eq!(output, [0xaa; 48]);
    std::fs::OpenOptions::new()
        .write(true)
        .open(&fixture.path)?
        .set_len(fixture.bytes.len() as u64 - 1)?;
    assert!(fixture.layer.read_row_into(3, &mut output).is_err());
    let workspace = ExpertRowWorkspace::with_prefill_reader(48)?;
    let mut rows = workspace
        .prefill_rows(&fixture.layer, vec![0, 1, 2, 3])?
        .unwrap();
    for expert in 0..3 {
        assert_eq!(rows.next(expert as u32)?, Fixture::expected(expert));
    }
    assert!(rows.next(3).is_err());
    drop(rows);
    std::fs::write(&fixture.path, &fixture.bytes)?;
    let mut rows = workspace
        .prefill_rows(&fixture.layer, vec![0, 1, 2, 3])?
        .unwrap();
    for expert in 0..4 {
        assert_eq!(rows.next(expert as u32)?, Fixture::expected(expert));
    }
    rows.finish()?;
    Ok(())
}

#[test]
fn row_ranges_cross_projection_boundaries_and_match_whole_rows() -> Result<()> {
    let fixture = Fixture::new()?;
    for expert in 0..4 {
        let expected = Fixture::expected(expert);
        for (start, end) in [
            (0, 48),
            (0, 16),
            (10, 20),
            (15, 33),
            (31, 48),
            (47, 48),
            (12, 12),
        ] {
            let mut bytes = vec![0xaa; end - start];
            fixture
                .layer
                .source
                .read_range_into(4, 48, expert, start, &mut bytes)?;
            assert_eq!(bytes, expected[start..end]);
        }
    }
    let mut past = [0xaa; 8];
    assert!(
        fixture
            .layer
            .source
            .read_range_into(4, 48, 0, 41, &mut past)
            .is_err()
    );
    assert_eq!(past, [0xaa; 8]);
    Ok(())
}

#[test]
fn split_row_reads_match_whole_rows_and_report_a_short_file() -> Result<()> {
    let fixture = Fixture::new()?;
    let workspace = ExpertRowWorkspace::with_prefill_reader(48)?;
    for expert in [3, 0, 2, 1, 3] {
        assert_eq!(
            &*workspace.read_row(&fixture.layer, expert)?,
            Fixture::expected(expert as usize)
        );
    }
    std::fs::OpenOptions::new()
        .write(true)
        .open(&fixture.path)?
        .set_len(fixture.bytes.len() as u64 - 1)?;
    assert!(workspace.read_row(&fixture.layer, 3).is_err());
    assert_eq!(
        &*workspace.read_row(&fixture.layer, 2)?,
        Fixture::expected(2)
    );
    Ok(())
}
