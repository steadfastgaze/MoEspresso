use super::*;
use crate::package::gguf::tests::fixture;

impl TensorSource {
    pub(crate) fn at_eof_for_test(&self) -> Result<Self> {
        let mut source = self.clone();
        let length = source.tensor.range.end - source.tensor.range.start;
        let start = source.file.metadata()?.len();
        source.tensor.range = start
            ..start
                .checked_add(length)
                .context("test GGUF EOF range overflow")?;
        Ok(source)
    }
}
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);
struct Scratch(std::path::PathBuf);
impl Scratch {
    fn new() -> Result<Self> {
        let path = std::env::temp_dir().join(format!(
            "moespresso-gguf-files-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path)?;
        Ok(Self(path))
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
#[test]
fn split_files_are_refused() -> Result<()> {
    let scratch = Scratch::new()?;
    let path = scratch.0.join("fixture-00001-of-00002.gguf");
    let count = [4u32.to_le_bytes(), 2u32.to_le_bytes()].concat();
    let mut bytes = fixture(&[("split.count", count)], &[("gate", &[8], 0, 0)]);
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    bytes.extend_from_slice(&[17; 32]);
    std::fs::write(&path, &bytes)?;
    assert!(FileSet::open(&path).is_err());
    Ok(())
}

#[test]
fn single_file_has_stable_header_identity_and_bounded_tensor_reads() -> Result<()> {
    let scratch = Scratch::new()?;
    let path = scratch.0.join("single.gguf");
    let mut bytes = fixture(&[], &[("raw", &[1], 0, 0)]);
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    bytes.extend_from_slice(&1.25f32.to_le_bytes());
    std::fs::write(&path, &bytes)?;
    let first = FileSet::open(&path)?;
    let second = FileSet::open(&path)?;
    assert_eq!(first.digest, second.digest);
    assert_eq!(
        first.cache_manifest_digest(),
        second.cache_manifest_digest()
    );
    let mut payload = [0; 4];
    first.tensors["raw"].read_into(0, &mut payload)?;
    assert_eq!(f32::from_le_bytes(payload), 1.25);
    std::fs::write(&path, &bytes[..bytes.len() - 1])?;
    assert!(FileSet::open(&path).is_err());
    assert!(first.tensors["raw"].read_into(0, &mut payload).is_err());
    Ok(())
}

#[test]
fn cache_manifest_changes_for_same_header_length_and_edited_payload() -> Result<()> {
    use std::os::unix::fs::FileExt;
    let scratch = Scratch::new()?;
    let path = scratch.0.join("edited.gguf");
    let mut bytes = fixture(&[], &[("raw", &[1], 0, 0)]);
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    bytes.extend_from_slice(&1.25f32.to_le_bytes());
    std::fs::write(&path, &bytes)?;
    let before = FileSet::open(&path)?;
    let file = std::fs::OpenOptions::new().write(true).open(&path)?;
    let modified = file.metadata()?.modified()?;
    file.write_all_at(
        &2.5f32.to_le_bytes(),
        before.tensors["raw"].tensor().range.start,
    )?;
    // A distinct modification time keeps this check deterministic even
    // on filesystems whose timestamp resolution is coarser than the write.
    file.set_times(
        std::fs::FileTimes::new().set_modified(modified + std::time::Duration::from_secs(2)),
    )?;
    let after = FileSet::open(&path)?;
    assert_eq!(file.metadata()?.len(), bytes.len() as u64);
    assert_eq!(before.digest, after.digest);
    assert_ne!(
        before.cache_manifest_digest(),
        after.cache_manifest_digest()
    );
    let mut value = [0; 4];
    after.tensors["raw"].read_into(0, &mut value)?;
    assert_eq!(f32::from_le_bytes(value), 2.5);
    assert_eq!(
        after.cache_manifest_digest(),
        FileSet::open(&path)?.cache_manifest_digest()
    );
    Ok(())
}

#[test]
fn cache_manifest_distinguishes_copies_and_retained_descriptor_replacements() -> Result<()> {
    let scratch = Scratch::new()?;
    let path = scratch.0.join("original.gguf");
    let copy_path = scratch.0.join("copy.gguf");
    let mut bytes = fixture(&[], &[("raw", &[1], 0, 0)]);
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    bytes.extend_from_slice(&1.25f32.to_le_bytes());
    std::fs::write(&path, &bytes)?;
    let original = FileSet::open(&path)?;
    let identity = original.cache_manifest_digest();
    std::fs::copy(&path, &copy_path)?;
    let copied = FileSet::open(&copy_path)?;
    assert_eq!(original.digest, copied.digest);
    assert_ne!(identity, copied.cache_manifest_digest());
    std::fs::rename(&path, scratch.0.join("retained.gguf"))?;
    let size = bytes.len();
    bytes[size - 4..].copy_from_slice(&7.0f32.to_le_bytes());
    std::fs::write(&path, &bytes)?;
    let replacement = FileSet::open(&path)?;
    assert_eq!(original.digest, replacement.digest);
    assert_eq!(original.cache_manifest_digest(), identity);
    assert_ne!(identity, replacement.cache_manifest_digest());
    assert!(!original.tensors["raw"].same_source(&replacement.tensors["raw"]));
    let mut value = [0; 4];
    original.tensors["raw"].read_into(0, &mut value)?;
    assert_eq!(f32::from_le_bytes(value), 1.25);
    replacement.tensors["raw"].read_into(0, &mut value)?;
    assert_eq!(f32::from_le_bytes(value), 7.0);
    Ok(())
}
