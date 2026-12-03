//! GGML block geometry and bounded CPU row decoding.
//!
//! The codecs are those stored by the two supported Qwen GGUF files, and
//! quantized bytes retain their GGUF layout. CPU decoding serves embedding and
//! PLE rows, small parameters and test references.
//!
//! Adapted from ggml's `ggml-quants.c` and `ggml-common.h` (MIT).
//! See THIRD-PARTY-NOTICES.

use anyhow::{Result, ensure};
use half::{bf16, f16};

mod tables;
use tables::*;

pub mod metal;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum Codec {
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
    Q2K = 10,
    Q4K = 12,
    Iq2Xxs = 16,
    Bf16 = 30,
    Mxfp4 = 39,
}

impl Codec {
    pub fn from_id(id: u32) -> Option<Self> {
        Some(match id {
            0 => Self::F32,
            1 => Self::F16,
            8 => Self::Q8_0,
            10 => Self::Q2K,
            12 => Self::Q4K,
            16 => Self::Iq2Xxs,
            30 => Self::Bf16,
            39 => Self::Mxfp4,
            _ => return None,
        })
    }

    pub fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q8_0 | Self::Mxfp4 => 32,
            Self::Q2K | Self::Q4K | Self::Iq2Xxs => 256,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q8_0 => 34,
            Self::Mxfp4 => 17,
            Self::Q2K => 84,
            Self::Q4K => 144,
            Self::Iq2Xxs => 66,
        }
    }

    pub fn row_bytes(self, elements: usize) -> Result<usize> {
        ensure!(
            elements > 0 && elements.is_multiple_of(self.block_elements()),
            "GGML row must contain complete nonempty blocks"
        );
        (elements / self.block_elements())
            .checked_mul(self.block_bytes())
            .ok_or_else(|| anyhow::anyhow!("GGML row byte size overflow"))
    }

    /// Decode exactly one bounded row into `output`, which the caller must
    /// discard if decoding fails.
    pub fn decode(self, bytes: &[u8], output: &mut [f32]) -> Result<()> {
        ensure!(
            bytes.len() == self.row_bytes(output.len())?,
            "GGML row byte length differs"
        );
        for (block, values) in bytes
            .chunks_exact(self.block_bytes())
            .zip(output.chunks_exact_mut(self.block_elements()))
        {
            self.decode_block(block, values);
        }
        ensure!(
            output.iter().all(|v| v.is_finite()),
            "nonfinite decoded GGML row"
        );
        Ok(())
    }

    fn decode_block(self, b: &[u8], out: &mut [f32]) {
        match self {
            Self::F32 => out[0] = f32::from_le_bytes(b.try_into().expect("checked block")),
            Self::F16 => out[0] = half(b, 0),
            Self::Bf16 => out[0] = bf16::from_bits(word(b, 0)).to_f32(),
            Self::Q8_0 => {
                let d = half(b, 0);
                for (j, y) in out.iter_mut().enumerate() {
                    *y = d * f32::from(b[2 + j] as i8);
                }
            }
            Self::Mxfp4 => {
                const VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
                let scale = f32::from_bits(if b[0] == 0 {
                    0x0040_0000
                } else {
                    u32::from(b[0]) << 23
                });
                for (j, y) in out.iter_mut().enumerate() {
                    let code = (b[1 + j % 16] >> (4 * (j / 16))) & 15;
                    let value = VALUES[usize::from(code & 7)];
                    *y = scale * if code & 8 == 0 { value } else { -value };
                }
            }
            Self::Q2K => {
                let d = half(b, 80);
                let minimum = half(b, 82);
                for (j, y) in out.iter_mut().enumerate() {
                    let group = j / 16;
                    let lane = j % 16;
                    let offset = 32 * (group / 8) + 16 * (group % 2) + lane;
                    let q = (b[16 + offset] >> (2 * ((group / 2) % 4))) & 3;
                    let scale = b[group];
                    *y = (d * f32::from(scale & 15)) * f32::from(q)
                        - minimum * f32::from(scale >> 4);
                }
            }
            Self::Q4K => {
                let d = half(b, 0);
                let minimum = half(b, 2);
                for (j, y) in out.iter_mut().enumerate() {
                    let g = j / 32;
                    let (scale, min) = scale_min(&b[4..16], g);
                    let q = (b[16 + 32 * (j / 64) + j % 32] >> (4 * (g % 2))) & 15;
                    *y = (d * f32::from(scale)) * f32::from(q) - minimum * f32::from(min);
                }
            }
            Self::Iq2Xxs => {
                let d = half(b, 0);
                for (j, y) in out.iter_mut().enumerate() {
                    let g = j / 32;
                    let l = (j % 32) / 8;
                    let lane = j % 8;
                    let aux = dword(b, 6 + 8 * g);
                    let grid = IQ2XXS_GRID[b[2 + 8 * g + l] as usize];
                    let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                    let scale = (aux >> 28) as f32 + 0.5;
                    let value = ((grid >> (8 * lane)) & 255) as f32;
                    *y = ((d * scale) * 0.25) * value * sign(signs, lane);
                }
            }
        }
    }
}

fn word(b: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([b[offset], b[offset + 1]])
}
fn dword(b: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(b[offset..offset + 4].try_into().expect("checked block"))
}
fn half(b: &[u8], offset: usize) -> f32 {
    f16::from_bits(word(b, offset)).to_f32()
}
fn sign(signs: u8, lane: usize) -> f32 {
    if signs & (1 << lane) == 0 { 1.0 } else { -1.0 }
}
fn scale_min(s: &[u8], g: usize) -> (u8, u8) {
    if g < 4 {
        (s[g] & 63, s[g + 4] & 63)
    } else {
        (
            (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4),
            (s[g + 4] >> 4) | ((s[g] >> 6) << 4),
        )
    }
}
