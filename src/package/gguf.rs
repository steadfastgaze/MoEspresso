//! Bounded GGUF v3 inventory reads without loading tensor payloads.

use anyhow::{Context, Result, ensure};
use serde_json::{Number, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Read;
use std::ops::Range;

mod files;
pub mod qwen;
pub use files::{FileSet, TensorSource};

const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;
const MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;
const MAX_ARRAY_ITEMS: u64 = 1024 * 1024;
const MAX_TENSORS: u64 = 65536;
const MAX_METADATA: u64 = 4096;

/// A supported GGML storage identifier and its block geometry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StorageType {
    pub id: u32,
    pub block_elements: u64,
    pub block_bytes: u64,
}

impl StorageType {
    fn parse(id: u32) -> Result<Self> {
        let codec = crate::ggml::Codec::from_id(id)
            .with_context(|| format!("unsupported GGUF storage type {id}"))?;
        Ok(Self {
            id,
            block_elements: codec.block_elements() as u64,
            block_bytes: codec.block_bytes() as u64,
        })
    }
}

/// Absolute payload range in the file whose header supplied this record.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Tensor {
    pub shape: Vec<u64>,
    pub storage: StorageType,
    pub range: Range<u64>,
}

/// Parsed metadata and checked tensor ranges for one file. The digest covers
/// the encoded header, excluding alignment padding and tensor payloads.
pub struct Header {
    pub metadata: BTreeMap<String, Value>,
    pub tensors: BTreeMap<String, Tensor>,
    pub file_bytes: u64,
    pub digest: [u8; 32],
}

struct Parser<R> {
    reader: R,
    position: u64,
    digest: Sha256,
}

impl<R: Read> Parser<R> {
    fn read(&mut self, bytes: &mut [u8]) -> Result<()> {
        let end = self
            .position
            .checked_add(bytes.len() as u64)
            .context("GGUF header position overflow")?;
        ensure!(
            end <= MAX_HEADER_BYTES,
            "GGUF header exceeds the read limit"
        );
        self.reader
            .read_exact(bytes)
            .context("truncated GGUF header")?;
        self.digest.update(&*bytes);
        self.position = end;
        Ok(())
    }

    fn word<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut bytes = [0; N];
        self.read(&mut bytes)?;
        Ok(bytes)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.word()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.word()?))
    }

    fn string(&mut self) -> Result<String> {
        let bytes = self.u64()?;
        ensure!(
            bytes <= MAX_STRING_BYTES && bytes <= MAX_HEADER_BYTES - self.position,
            "GGUF string exceeds the read limit"
        );
        let mut value = vec![0; usize::try_from(bytes)?];
        self.read(&mut value)?;
        String::from_utf8(value).context("invalid UTF-8 in GGUF string")
    }

    fn scalar(&mut self, kind: u32) -> Result<Value> {
        Ok(match kind {
            0 => u8::from_le_bytes(self.word()?).into(),
            1 => i8::from_le_bytes(self.word()?).into(),
            2 => u16::from_le_bytes(self.word()?).into(),
            3 => i16::from_le_bytes(self.word()?).into(),
            4 => self.u32()?.into(),
            5 => i32::from_le_bytes(self.word()?).into(),
            6 => Value::Number(
                Number::from_f64(f32::from_le_bytes(self.word()?) as f64)
                    .context("non-finite GGUF metadata")?,
            ),
            7 => {
                let value = self.word::<1>()?[0];
                ensure!(value <= 1, "invalid GGUF boolean");
                Value::Bool(value != 0)
            }
            8 => Value::String(self.string()?),
            10 => self.u64()?.into(),
            11 => i64::from_le_bytes(self.word()?).into(),
            12 => Value::Number(
                Number::from_f64(f64::from_le_bytes(self.word()?))
                    .context("non-finite GGUF metadata")?,
            ),
            _ => anyhow::bail!("unsupported GGUF metadata scalar type {kind}"),
        })
    }

    fn value(&mut self) -> Result<Value> {
        let kind = self.u32()?;
        if kind != 9 {
            return self.scalar(kind);
        }
        let element = self.u32()?;
        ensure!(
            element <= 12 && element != 9,
            "unsupported GGUF array element type {element}"
        );
        let count = self.u64()?;
        ensure!(
            count <= MAX_ARRAY_ITEMS,
            "GGUF array exceeds the item limit"
        );
        let mut values = Vec::with_capacity(usize::try_from(count)?);
        for _ in 0..count {
            values.push(self.scalar(element)?);
        }
        Ok(Value::Array(values))
    }
}

impl Header {
    /// Reads one header from the beginning of a stream. `file_bytes` is the
    /// full file length, used to check ranges without visiting their payloads.
    pub fn read(reader: impl Read, file_bytes: u64) -> Result<Self> {
        let mut parser = Parser {
            reader,
            position: 0,
            digest: Sha256::new(),
        };
        ensure!(parser.word::<4>()? == *b"GGUF", "invalid GGUF magic");
        ensure!(parser.u32()? == 3, "only GGUF version 3 is supported");
        let tensor_count = parser.u64()?;
        let metadata_count = parser.u64()?;
        ensure!(
            tensor_count > 0 && tensor_count <= MAX_TENSORS,
            "invalid GGUF tensor count"
        );
        ensure!(
            metadata_count <= MAX_METADATA,
            "GGUF metadata exceeds the entry limit"
        );
        let mut metadata = BTreeMap::new();
        for _ in 0..metadata_count {
            let key = parser.string()?;
            ensure!(
                !key.is_empty() && !key.contains('\0'),
                "invalid GGUF metadata key"
            );
            let value = parser.value()?;
            ensure!(
                metadata.insert(key, value).is_none(),
                "duplicate GGUF metadata key"
            );
        }
        let alignment = metadata
            .get("general.alignment")
            .map(|value| value.as_u64().context("invalid GGUF tensor alignment"))
            .transpose()?
            .unwrap_or(32);
        ensure!(
            alignment.is_power_of_two() && alignment <= 1024 * 1024,
            "invalid GGUF tensor alignment"
        );
        let mut tensors = BTreeMap::new();
        for _ in 0..tensor_count {
            let name = parser.string()?;
            ensure!(
                !name.is_empty() && !name.contains('\0'),
                "invalid GGUF tensor name"
            );
            let dimensions = parser.u32()?;
            ensure!(
                (1..=4).contains(&dimensions),
                "invalid GGUF tensor dimensions"
            );
            let mut shape = Vec::with_capacity(dimensions as usize);
            let mut elements = 1u64;
            for _ in 0..dimensions {
                let size = parser.u64()?;
                ensure!(size > 0, "empty GGUF tensor dimension");
                elements = elements
                    .checked_mul(size)
                    .context("GGUF tensor size overflow")?;
                shape.push(size);
            }
            let storage = StorageType::parse(parser.u32()?)?;
            ensure!(
                shape[0].is_multiple_of(storage.block_elements),
                "GGUF tensor row is not a whole number of blocks"
            );
            let bytes = (elements / storage.block_elements)
                .checked_mul(storage.block_bytes)
                .context("GGUF tensor byte count overflow")?;
            let offset = parser.u64()?;
            ensure!(
                offset.is_multiple_of(alignment),
                "unaligned GGUF tensor offset"
            );
            let end = offset
                .checked_add(bytes)
                .context("GGUF tensor offset overflow")?;
            ensure!(
                tensors
                    .insert(
                        name,
                        Tensor {
                            shape,
                            storage,
                            range: offset..end
                        }
                    )
                    .is_none(),
                "duplicate GGUF tensor name"
            );
        }
        let data_start = parser
            .position
            .checked_add(alignment - 1)
            .context("GGUF data offset overflow")?
            / alignment
            * alignment;
        ensure!(
            data_start <= file_bytes,
            "GGUF data starts after the file ends"
        );
        for tensor in tensors.values_mut() {
            tensor.range.start = tensor
                .range
                .start
                .checked_add(data_start)
                .context("GGUF tensor start overflow")?;
            tensor.range.end = tensor
                .range
                .end
                .checked_add(data_start)
                .context("GGUF tensor end overflow")?;
            ensure!(
                tensor.range.end <= file_bytes,
                "GGUF tensor extends beyond the file"
            );
        }
        let mut ranges: Vec<_> = tensors.values().map(|tensor| &tensor.range).collect();
        ranges.sort_unstable_by_key(|range| range.start);
        ensure!(
            ranges.windows(2).all(|pair| pair[0].end <= pair[1].start),
            "overlapping GGUF tensors"
        );
        Ok(Self {
            metadata,
            tensors,
            file_bytes,
            digest: parser.digest.finalize().into(),
        })
    }
}

#[cfg(test)]
mod tests;
