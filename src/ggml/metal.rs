//! Packed GGUF expert matrix geometry and the IQ2_XXS lookup tables read by
//! the packed expert kernels.
//!
//! A slot is one row-major matrix in a slab of equally spaced slots.

use super::Codec;
use super::tables::{IQ2XXS_GRID, KSIGNS_IQ2XS};
use crate::metal::{Buffer, Metal};
use anyhow::{Context, Result, ensure};

pub const METAL_SOURCE: &str = include_str!("../../kernels/metal/ggml_projection.metal");

/// Checked packed matrix dimensions and the distance between resident slots.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PackedGeometry {
    codec: Codec,
    stored_input: usize,
    input: usize,
    output: usize,
    slots: usize,
    row_bytes: usize,
    matrix_bytes: usize,
    slot_stride: usize,
    packed_bytes: usize,
}

impl PackedGeometry {
    pub fn new(
        codec: Codec,
        stored_input: usize,
        input: usize,
        output: usize,
        slots: usize,
        slot_stride: usize,
    ) -> Result<Self> {
        ensure!(
            matches!(
                codec,
                Codec::Iq2Xxs | Codec::Q2K | Codec::Q4K | Codec::Mxfp4
            ),
            "packed projection supports IQ2_XXS, Q2_K, Q4_K and MXFP4"
        );
        ensure!(
            input > 0 && input <= stored_input && output > 0 && slots > 0,
            "packed projection dimensions must be positive and logical input must fit storage"
        );
        ensure!(
            [stored_input, input, output, slots]
                .iter()
                .all(|&v| u32::try_from(v).is_ok()),
            "packed projection dimensions exceed Metal uint indexing"
        );
        let row_bytes = codec.row_bytes(stored_input)?;
        let matrix_bytes = row_bytes
            .checked_mul(output)
            .context("packed projection matrix byte size overflow")?;
        ensure!(
            slot_stride >= matrix_bytes,
            "packed projection slot stride is smaller than a matrix"
        );
        let packed_bytes = (slots - 1)
            .checked_mul(slot_stride)
            .and_then(|v| v.checked_add(matrix_bytes))
            .context("packed projection slot extent overflow")?;
        Ok(Self {
            codec,
            stored_input,
            input,
            output,
            slots,
            row_bytes,
            matrix_bytes,
            slot_stride,
            packed_bytes,
        })
    }

    pub fn matrix_bytes(self) -> usize {
        self.matrix_bytes
    }
}

/// Upload the immutable IQ2_XXS grid and sign bytes bound by packed kernels.
pub fn lookup_tables(metal: &Metal) -> Result<Buffer> {
    let mut bytes: Vec<_> = IQ2XXS_GRID.iter().flat_map(|v| v.to_le_bytes()).collect();
    bytes.extend_from_slice(&KSIGNS_IQ2XS);
    let tables = metal.shared_buffer(bytes.len())?;
    tables.write_bytes(0, &bytes)?;
    Ok(tables)
}

#[cfg(test)]
mod tests;
