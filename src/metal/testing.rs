//! Buffer helpers shared by synthetic Metal tests.

use anyhow::{Result, ensure};

use super::{Binding, Buffer, Metal};

/// Byte value written around every guarded range.
pub(crate) const GUARD: u8 = 0xa5;

const LEAD: usize = 16;
const TAIL: usize = 32;

/// Every byte of a buffer.
pub(crate) fn read(buffer: &Buffer) -> Result<Vec<u8>> {
    let mut bytes = vec![0; buffer.byte_len()];
    buffer.read_bytes(0, &mut bytes)?;
    Ok(bytes)
}

pub(crate) fn upload(metal: &Metal, bytes: &[u8]) -> Result<Buffer> {
    let buffer = metal.shared_buffer(bytes.len())?;
    buffer.write_bytes(0, bytes)?;
    Ok(buffer)
}

/// A bound range with guard bytes on both sides, so that reading it fails a
/// test whose kernel wrote outside its extent. The range starts `offset` bytes
/// past a 16-byte aligned position, which lets `offset` set its address
/// alignment.
pub(crate) struct Guarded {
    buffer: Buffer,
    offset: usize,
    bytes: usize,
}

impl Guarded {
    pub(crate) fn new(metal: &Metal, bytes: usize, offset: usize) -> Result<Self> {
        Self::build(metal, LEAD + offset, bytes)
    }

    /// Guard bytes after the range only, for encoders that bind a whole
    /// buffer from offset zero.
    pub(crate) fn tail(metal: &Metal, bytes: usize) -> Result<Self> {
        Self::build(metal, 0, bytes)
    }

    fn build(metal: &Metal, offset: usize, bytes: usize) -> Result<Self> {
        let buffer = metal.shared_buffer(offset + bytes + TAIL)?;
        ensure!(
            buffer
                .gpu_address(0, buffer.byte_len())?
                .is_multiple_of(LEAD as u64),
            "guarded test buffer is not 16-byte aligned"
        );
        buffer.write_bytes(0, &vec![GUARD; buffer.byte_len()])?;
        Ok(Self {
            buffer,
            offset,
            bytes,
        })
    }

    pub(crate) fn with(metal: &Metal, contents: &[u8], offset: usize) -> Result<Self> {
        let guarded = Self::new(metal, contents.len(), offset)?;
        guarded.buffer.write_bytes(guarded.offset, contents)?;
        Ok(guarded)
    }

    pub(crate) fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    pub(crate) fn binding(&self) -> Binding<'_> {
        Binding {
            buffer: &self.buffer,
            offset: self.offset,
        }
    }

    /// The guarded range, after checking every guard byte.
    pub(crate) fn read(&self) -> Result<Vec<u8>> {
        let bytes = read(&self.buffer)?;
        let end = self.offset + self.bytes;
        ensure!(
            bytes[..self.offset]
                .iter()
                .chain(&bytes[end..])
                .all(|&b| b == GUARD),
            "a kernel wrote outside its guarded range"
        );
        Ok(bytes[self.offset..end].to_vec())
    }
}
