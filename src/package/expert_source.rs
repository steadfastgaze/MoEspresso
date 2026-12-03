//! Retained native bundles and disjoint GGUF expert projection sources.

use super::{checked_mul, gguf::TensorSource};
use anyhow::{Context, Result, ensure};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Clone)]
pub(super) enum ExpertSource {
    Bundle {
        file: Arc<File>,
        #[cfg(unix)]
        identity: (u64, u64),
        path: PathBuf,
        data_start: u64,
    },
    Gguf([TensorSource; 3]),
}

impl ExpertSource {
    #[cfg(unix)]
    pub(super) fn read_into(
        &self,
        experts: usize,
        row_bytes: usize,
        expert: usize,
        bytes: &mut [u8],
    ) -> Result<()> {
        ensure!(
            bytes.len() == row_bytes,
            "expert row destination length differs"
        );
        self.read_range_into(experts, row_bytes, expert, 0, bytes)
    }

    /// Read bytes `start..start + bytes.len()` of one expert row. A GGUF row
    /// is its gate, up and down projections in order, so a range may span
    /// several tensors.
    #[cfg(unix)]
    pub(super) fn read_range_into(
        &self,
        experts: usize,
        row_bytes: usize,
        expert: usize,
        start: usize,
        bytes: &mut [u8],
    ) -> Result<()> {
        ensure!(expert < experts, "expert ID out of range");
        let end = start
            .checked_add(bytes.len())
            .filter(|&end| end <= row_bytes)
            .context("expert row range exceeds its row")?;
        match self {
            Self::Bundle {
                file, data_start, ..
            } => {
                use std::os::unix::fs::FileExt;
                let offset = data_start
                    .checked_add(checked_mul(expert, row_bytes)? as u64)
                    .and_then(|row| row.checked_add(start as u64))
                    .context("expert offset overflow")?;
                // Positional exact reads retry interruptions and short reads. A
                // failed row stays unpublished regardless of bytes already staged.
                file.read_exact_at(bytes, offset)
                    .context("read expert row range")
            }
            Self::Gguf(sources) => {
                let mut cursor = 0usize;
                for source in sources {
                    let payload = source.tensor().range.end - source.tensor().range.start;
                    ensure!(
                        payload.is_multiple_of(experts as u64),
                        "GGUF expert payload does not divide its count"
                    );
                    let length = usize::try_from(payload / experts as u64)?;
                    let projection_end = cursor
                        .checked_add(length)
                        .context("GGUF expert projection extent overflow")?;
                    let (from, to) = (start.max(cursor), end.min(projection_end));
                    if from < to {
                        let offset = checked_mul(expert, length)? + (from - cursor);
                        source.read_into(offset as u64, &mut bytes[from - start..to - start])?;
                    }
                    cursor = projection_end;
                }
                ensure!(
                    cursor == row_bytes,
                    "GGUF expert projections do not fill row extent"
                );
                Ok(())
            }
        }
    }

    pub(super) fn read_allocating(
        &self,
        experts: usize,
        row_bytes: usize,
        expert: usize,
    ) -> Result<Vec<u8>> {
        ensure!(expert < experts, "expert ID out of range");
        let mut bytes = vec![0; row_bytes];
        match self {
            Self::Bundle {
                path,
                data_start,
                #[cfg(unix)]
                identity,
                ..
            } => {
                let offset = data_start
                    .checked_add(checked_mul(expert, row_bytes)? as u64)
                    .context("expert offset overflow")?;
                let mut file = File::open(path)?;
                #[cfg(unix)]
                ensure!(
                    super::file_identity(&file.metadata()?) == *identity,
                    "expert bundle path no longer names the validated file"
                );
                file.seek(SeekFrom::Start(offset))?;
                file.read_exact(&mut bytes)
                    .context("read complete expert row")?;
            }
            Self::Gguf(_) => self.read_into(experts, row_bytes, expert, &mut bytes)?,
        }
        Ok(bytes)
    }

    pub(super) fn same_source(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Bundle {
                    file,
                    path,
                    data_start,
                    #[cfg(unix)]
                    identity,
                },
                Self::Bundle {
                    file: other_file,
                    path: other_path,
                    data_start: other_start,
                    #[cfg(unix)]
                        identity: other_identity,
                },
            ) => {
                let same_file = Arc::ptr_eq(file, other_file);
                #[cfg(unix)]
                let same_file = same_file || identity == other_identity;
                same_file && path == other_path && data_start == other_start
            }
            (Self::Gguf(sources), Self::Gguf(other_sources)) => sources
                .iter()
                .zip(other_sources)
                .all(|(left, right)| left.same_source(right)),
            _ => false,
        }
    }
}
