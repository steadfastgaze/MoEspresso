//! Checked single-file inventory with descriptor-bound positional tensor reads.

use super::{Header, Tensor};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{File, Metadata};
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

#[cfg(all(test, unix))]
mod tests;

/// Tensor offsets belong to the retained file descriptor, which clones share,
/// so renaming or replacing the source path cannot redirect reads.
#[derive(Clone)]
pub struct TensorSource {
    tensor: Tensor,
    file: Arc<File>,
}

impl TensorSource {
    pub fn tensor(&self) -> &Tensor {
        &self.tensor
    }

    pub(crate) fn same_source(&self, other: &Self) -> bool {
        let same_file = Arc::ptr_eq(&self.file, &other.file);
        #[cfg(unix)]
        let same_file = same_file
            || self
                .file
                .metadata()
                .ok()
                .zip(other.file.metadata().ok())
                .is_some_and(|(left, right)| {
                    use std::os::unix::fs::MetadataExt;
                    left.dev() == right.dev() && left.ino() == right.ino()
                });
        same_file && self.tensor == other.tensor
    }

    /// Read a bounded byte range relative to this tensor's payload.
    #[cfg(unix)]
    pub fn read_into(&self, offset: u64, bytes: &mut [u8]) -> Result<()> {
        use std::os::unix::fs::FileExt;
        let length = self.tensor.range.end - self.tensor.range.start;
        ensure!(
            offset
                .checked_add(bytes.len() as u64)
                .is_some_and(|end| end <= length),
            "GGUF tensor read exceeds its payload"
        );
        let absolute = self
            .tensor
            .range
            .start
            .checked_add(offset)
            .context("GGUF tensor read offset overflow")?;
        self.file
            .read_exact_at(bytes, absolute)
            .context("read GGUF tensor payload")
    }
}

/// One GGUF file, whose metadata and ranges are checked without loading
/// payloads. The digest covers the header and length but does not
/// independently verify tensor contents.
pub struct FileSet {
    pub metadata: BTreeMap<String, Value>,
    pub tensors: BTreeMap<String, TensorSource>,
    pub digest: [u8; 32],
    source_generation: [u8; 32],
}

/// Conservative filesystem generation, computed without reading tensor
/// payloads. Timestamp or inode changes can invalidate unchanged bytes, since
/// the fingerprint is not a cryptographic identity of those bytes.
fn filesystem_generation(metadata: &Metadata) -> Result<[u8; 32]> {
    ensure!(metadata.is_file(), "GGUF source is not a regular file");
    let mut hash = Sha256::new();
    hash.update(b"moespresso-gguf-filesystem-generation-v1");
    hash.update(metadata.len().to_le_bytes());
    use std::os::unix::fs::MetadataExt;
    hash.update(b"unix");
    hash.update(metadata.dev().to_le_bytes());
    hash.update(metadata.ino().to_le_bytes());
    hash.update(metadata.mtime().to_le_bytes());
    hash.update(metadata.mtime_nsec().to_le_bytes());
    hash.update(metadata.ctime().to_le_bytes());
    hash.update(metadata.ctime_nsec().to_le_bytes());
    Ok(hash.finalize().into())
}

fn open(path: &Path) -> Result<(Arc<File>, Header, [u8; 32])> {
    let file =
        Arc::new(File::open(path).with_context(|| format!("open GGUF file {}", path.display()))?);
    let metadata = file.metadata()?;
    let generation = filesystem_generation(&metadata)?;
    let header = Header::read(BufReader::new(file.as_ref()), metadata.len())?;
    ensure!(
        generation == filesystem_generation(&file.metadata()?)?,
        "GGUF source changed while reading its header"
    );
    Ok((file, header, generation))
}

impl FileSet {
    /// Checkpoint manifest identity for this captured filesystem generation.
    /// The header digest remains content-based, while this additional binding
    /// rejects ordinary file replacement and in-place writes across package
    /// opens. Sources must remain immutable while readers or engines retain
    /// them.
    pub(crate) fn cache_manifest_digest(&self) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(b"moespresso-gguf-cache-manifest-v1");
        hash.update(self.digest);
        hash.update(self.source_generation);
        hash.finalize().into()
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let (file, header, generation) = open(path.as_ref())?;
        ensure!(
            !header.metadata.keys().any(|key| key.starts_with("split.")),
            "split GGUF files are unsupported"
        );
        // The hashed shard count of one and shard index zero keep checkpoint
        // and quality-baseline identities stable.
        let mut digest = Sha256::new();
        digest.update(b"moespresso-gguf-headers-v1");
        digest.update(1u64.to_le_bytes());
        digest.update(header.digest);
        digest.update(header.file_bytes.to_le_bytes());
        let mut source_generation = Sha256::new();
        source_generation.update(b"moespresso-gguf-filesystem-generations-v1");
        source_generation.update(1u64.to_le_bytes());
        source_generation.update(0u64.to_le_bytes());
        source_generation.update(generation);
        let tensors = header
            .tensors
            .into_iter()
            .map(|(name, tensor)| {
                let file = file.clone();
                (name, TensorSource { tensor, file })
            })
            .collect();
        Ok(Self {
            metadata: header.metadata,
            tensors,
            digest: digest.finalize().into(),
            source_generation: source_generation.finalize().into(),
        })
    }
}
