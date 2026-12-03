//! Original GGUF expert slabs and their checked slot address table.

use super::chunks::{
    CHUNK_SLOTS, MAX_BOUNDED_SLOTS, MAX_CHUNKS, growth_ranges, growth_target, release_prefix,
};
use crate::ggml::{
    Codec,
    metal::{PackedGeometry, lookup_tables},
};
use crate::metal::{Batch, Binding, Buffer, EventPoint, Metal, Pipeline, PublicationLease};
use crate::package::{ExpertLayer, Projection};
use anyhow::{Context, Result, ensure};
use std::ops::Range;

const ADDRESS_BYTES: usize = 3 * 8;
const SOURCE: &str = include_str!("../../kernels/metal/ggml_expert.metal");
const SHARED_SOURCE: &str = include_str!("../../kernels/metal/mlp.metal");
// Leading threadgroups of the shared expert in the fused dispatches.
const SHARED_GATE_UP_GROUPS: usize = 80;
const SHARED_DOWN_GROUPS: usize = 320;

struct Slab {
    range: Range<usize>,
    buffer: Buffer,
}

pub(super) struct PackedChunks {
    slabs: Vec<Slab>,
    capacity: usize,
    bounded: bool,
    row_bytes: usize,
    layouts: [crate::package::ProjectionLayout; 3],
    pub(super) addresses: Buffer,
    pub(super) ready: Buffer,
    pub(super) status: Buffer,
    lookup: Buffer,
    gate_up: Pipeline,
    down: Pipeline,
    reduction: Pipeline,
    shared: [Pipeline; 3],
}

pub(super) struct PreparedPackedGrowth {
    slabs: Vec<Slab>,
    addresses: Buffer,
    target: usize,
    pub(super) quote: super::chunks::ChunkGrowthQuote,
}

pub(super) struct BlockBindings<'a> {
    pub hidden: &'a Buffer,
    pub slots: &'a Buffer,
    pub scores: &'a Buffer,
    pub order: &'a Buffer,
    pub gate: &'a Buffer,
    pub up: &'a Buffer,
    pub activation: &'a Buffer,
    pub down: &'a Buffer,
    pub output: &'a Buffer,
    pub publication: Option<&'a Buffer>,
}

/// The shared expert of the layer, run inside the routed dispatches with its
/// GGUF Q8_0 gate, up and down matrices as weights. The activation (640), down
/// row (2560), scalar gate logit and layer output are BF16, and the logit is
/// projected before encoding.
pub(crate) struct SharedExpert<'a> {
    pub weights: [Binding<'a>; 3],
    pub activation: &'a Buffer,
    pub down: &'a Buffer,
    pub logit: &'a Buffer,
    pub output: &'a Buffer,
}

fn library_source() -> String {
    format!(
        "{}\n{}\n{}\n{}",
        crate::ggml::metal::METAL_SOURCE,
        crate::kquant::METAL_SOURCE,
        SHARED_SOURCE,
        SOURCE
    )
}

pub(super) fn check_status(status: &Buffer) -> Result<()> {
    let mut bytes = [0; 4];
    status.read_bytes(0, &mut bytes)?;
    ensure!(
        u32::from_le_bytes(bytes) == 0,
        "GGUF expert execution failed device validation"
    );
    Ok(())
}

fn validate_layouts(
    layouts: &[crate::package::ProjectionLayout; 3],
    row_bytes: usize,
    experts: usize,
    capacity: usize,
) -> Result<()> {
    // Q4_K gate/up with unpadded MXFP4 down, or IQ2_XXS with Q2_K padded to
    // 768 inputs. See ExpertLayer::has_q4_codecs.
    let expected = if layouts[0].ggml_codec == Some(Codec::Q4K) {
        [
            (Codec::Q4K, 2560, 2560, 640),
            (Codec::Q4K, 2560, 2560, 640),
            (Codec::Mxfp4, 640, 640, 2560),
        ]
    } else {
        [
            (Codec::Iq2Xxs, 2560, 2560, 640),
            (Codec::Iq2Xxs, 2560, 2560, 640),
            (Codec::Q2K, 768, 640, 2560),
        ]
    };
    for (layout, (codec, stored, input, output)) in layouts.iter().zip(expected) {
        ensure!(
            layout.ggml_codec == Some(codec)
                && layout.stored_in_features == stored
                && layout.logical_in_features == input
                && layout.out_features == output,
            "GGUF Qwen expert projection geometry differs"
        );
        let g = PackedGeometry::new(codec, stored, input, output, 1, layout.nbytes)?;
        ensure!(
            g.matrix_bytes() == layout.nbytes,
            "GGUF expert projection byte extent differs"
        );
    }
    ensure!(
        experts == 512
            && (10..=512).contains(&capacity)
            && layouts[0].offset == 0
            && layouts[1].offset == layouts[0].nbytes
            && layouts[2].offset == layouts[0].nbytes + layouts[1].nbytes
            && row_bytes == layouts.iter().map(|p| p.nbytes).sum::<usize>(),
        "GGUF expert bundle layout differs"
    );
    Ok(())
}

impl PackedChunks {
    pub(super) fn new(metal: &Metal, layer: &ExpertLayer, capacity: usize) -> Result<Self> {
        Self::new_layouts(
            metal,
            Projection::ALL.map(|kind| layer.projection(kind).clone()),
            layer.row_bytes,
            layer.num_experts,
            capacity,
        )
    }

    fn new_layouts(
        metal: &Metal,
        layouts: [crate::package::ProjectionLayout; 3],
        row_bytes: usize,
        experts: usize,
        capacity: usize,
    ) -> Result<Self> {
        validate_layouts(&layouts, row_bytes, experts, capacity)?;
        let bounded = capacity < 512;
        let mut slabs = Vec::new();
        slabs.try_reserve_exact(if bounded { MAX_CHUNKS } else { 1 })?;
        if bounded {
            for range in growth_ranges(0, capacity) {
                slabs.push(Self::allocate(metal, row_bytes, range)?);
            }
        } else {
            slabs.push(Self::allocate(metal, row_bytes, 0..capacity)?);
        }
        let addresses = metal
            .shared_buffer(if bounded { MAX_BOUNDED_SLOTS } else { capacity } * ADDRESS_BYTES)?;
        for slab in &slabs {
            Self::write_addresses(slab, row_bytes, &layouts, &addresses)?;
        }
        let ready = metal.shared_buffer(4)?;
        ready.write_bytes(0, &1u32.to_le_bytes())?;
        let status = metal.shared_buffer(4)?;
        status.write_bytes(0, &0u32.to_le_bytes())?;
        let lookup = lookup_tables(metal)?;
        let source = library_source();
        let (gate_up, down) = if layouts[0].ggml_codec == Some(Codec::Q4K) {
            ("gguf_expert_gate_up_silu_q4k", "gguf_expert_down_mxfp4")
        } else {
            ("gguf_expert_gate_up_silu", "gguf_expert_down")
        };
        let compile = |name: &str| metal.compile_msl_strict(&source, name);
        let shared = [
            compile(&format!("{gate_up}_shared"))?,
            compile(&format!("{down}_shared"))?,
            compile("gguf_expert_reduce_shared")?,
        ];
        let gate_up = compile(gate_up)?;
        let down = compile(down)?;
        let reduction = compile("gguf_expert_reduce")?;
        ensure!(
            [&gate_up, &down, &shared[0], &shared[1]]
                .iter()
                .all(|p| p.max_threads_per_threadgroup() >= 64),
            "GGUF expert projection requires 64-thread groups"
        );
        Ok(Self {
            slabs,
            capacity,
            bounded,
            row_bytes,
            layouts,
            addresses,
            ready,
            status,
            lookup,
            gate_up,
            down,
            reduction,
            shared,
        })
    }

    fn allocate(metal: &Metal, row_bytes: usize, range: Range<usize>) -> Result<Slab> {
        let bytes = range
            .len()
            .checked_mul(row_bytes)
            .context("GGUF expert slab byte size overflow")?;
        Ok(Slab {
            range,
            buffer: metal.shared_buffer(bytes)?,
        })
    }

    fn write_addresses(
        slab: &Slab,
        row_bytes: usize,
        layouts: &[crate::package::ProjectionLayout; 3],
        addresses: &Buffer,
    ) -> Result<()> {
        for slot in slab.range.clone() {
            let local = slot - slab.range.start;
            let mut bytes = Vec::with_capacity(ADDRESS_BYTES);
            for layout in layouts {
                bytes.extend_from_slice(
                    &slab
                        .buffer
                        .gpu_address(local * row_bytes + layout.offset, layout.nbytes)?
                        .to_le_bytes(),
                );
            }
            addresses.write_bytes(slot * ADDRESS_BYTES, &bytes)?;
        }
        Ok(())
    }

    pub(super) fn bounded(&self) -> bool {
        self.bounded
    }
    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }
    pub(super) fn buffers(&self) -> impl Iterator<Item = &Buffer> {
        self.slabs.iter().map(|slab| &slab.buffer)
    }
    pub(super) fn lookup_binding(&self) -> Binding<'_> {
        Binding {
            buffer: &self.lookup,
            offset: 0,
        }
    }

    fn location(&self, slot: usize) -> Result<(&Slab, usize)> {
        ensure!(
            slot < self.capacity,
            "GGUF expert slot exceeds active capacity"
        );
        let slab = self
            .slabs
            .get(self.slabs.partition_point(|slab| slab.range.end <= slot))
            .context("GGUF expert slot is outside physical ranges")?;
        ensure!(
            slab.range.contains(&slot),
            "GGUF expert slot is outside physical ranges"
        );
        Ok((slab, slot - slab.range.start))
    }

    pub(super) fn preflight(&self, slot: usize, rows: [&[u8]; 3]) -> Result<()> {
        self.location(slot)?;
        for (layout, row) in self.layouts.iter().zip(rows) {
            ensure!(
                row.len() == layout.nbytes,
                "GGUF expert projection copy extent differs"
            );
        }
        Ok(())
    }

    pub(super) fn check_writable(&self) -> Result<()> {
        for buffer in self.buffers() {
            buffer.read_bytes(0, &mut [])?;
        }
        Ok(())
    }

    pub(super) fn check_quiescent(&self) -> Result<()> {
        self.check_writable()?;
        for buffer in [
            &self.addresses,
            &self.ready,
            &self.status,
            self.lookup_binding().buffer,
        ] {
            buffer.read_bytes(0, &mut [])?;
        }
        Ok(())
    }

    /// All readers of the destination slot must have retired or wait on `event`.
    pub(super) unsafe fn write(
        &self,
        slot: usize,
        rows: [&[u8]; 3],
        disjoint: bool,
        event: Option<&EventPoint>,
    ) -> Result<()> {
        self.preflight(slot, rows)?;
        let (slab, local) = self.location(slot)?;
        if !disjoint && event.is_none() {
            slab.buffer.read_bytes(0, &mut [])?;
        }
        for (layout, row) in self.layouts.iter().zip(rows) {
            let offset = local * self.row_bytes + layout.offset;
            if let Some(event) = event {
                // SAFETY: The caller excludes all old readers and gates every future reader of this slab.
                unsafe { PublicationLease::new(&slab.buffer, event)? }.write_rows(
                    offset,
                    row,
                    1,
                    row.len(),
                    0,
                    row.len(),
                )?;
            } else if disjoint {
                // SAFETY: The existing prefill scope excludes this physical slot from every outstanding reader.
                unsafe {
                    slab.buffer.write_strided_rows_disjoint(
                        offset,
                        row,
                        1,
                        row.len(),
                        0,
                        row.len(),
                    )?;
                }
            } else {
                slab.buffer.write_bytes(offset, row)?;
            }
        }
        Ok(())
    }

    pub(super) fn retain_addresses(&self, batch: &mut Batch) -> Result<&Buffer> {
        let owners: Vec<_> = self.buffers().collect();
        batch.use_indirect_reads(&owners)?;
        Ok(&self.addresses)
    }

    pub(super) fn prepare_suffix(&self, target: usize) -> Result<(usize, u64)> {
        ensure!(self.bounded, "GGUF suffix release requires bounded storage");
        release_prefix(self.capacity, target)?;
        let keep = self
            .slabs
            .iter()
            .position(|slab| slab.range.end == target)
            .context("GGUF suffix release splits a physical slab")?
            + 1;
        Ok((
            keep,
            self.slabs[keep..]
                .iter()
                .map(|slab| slab.buffer.byte_len() as u64)
                .sum(),
        ))
    }

    pub(super) fn commit_suffix(&mut self, keep: usize, target: usize) {
        self.slabs.truncate(keep);
        self.capacity = target;
    }

    pub(super) fn quote_growth(&self, target: usize) -> Result<super::chunks::ChunkGrowthQuote> {
        ensure!(self.bounded, "GGUF suffix growth requires bounded storage");
        growth_target(self.capacity, target)?;
        let count = self.slabs.len() + growth_ranges(self.capacity, target).count();
        ensure!(
            count <= MAX_CHUNKS && self.slabs.capacity() >= count,
            "GGUF expert growth exceeds retained slab descriptor capacity"
        );
        let mut end = 0;
        for slab in &self.slabs {
            ensure!(
                slab.range.start == end
                    && slab.range.start < slab.range.end
                    && slab.range.end <= self.capacity
                    && slab.range.end <= (slab.range.start / CHUNK_SLOTS + 1) * CHUNK_SLOTS,
                "GGUF expert slabs do not cover retained prefix"
            );
            end = slab.range.end;
        }
        ensure!(
            end == self.capacity && self.addresses.byte_len() == MAX_BOUNDED_SLOTS * ADDRESS_BYTES,
            "GGUF retained capacity or address extent differs"
        );
        let added_requested_bytes = u64::try_from(
            (target - self.capacity)
                .checked_mul(self.row_bytes)
                .context("GGUF growth byte size overflow")?,
        )?;
        Ok(super::chunks::ChunkGrowthQuote {
            added_requested_bytes,
            preparation_requested_bytes: added_requested_bytes + self.addresses.byte_len() as u64,
        })
    }

    pub(super) fn prepare_growth(
        &self,
        metal: &Metal,
        target: usize,
    ) -> Result<PreparedPackedGrowth> {
        let quote = self.quote_growth(target)?;
        self.check_quiescent()?;
        let mut slabs = Vec::new();
        slabs.try_reserve_exact(growth_ranges(self.capacity, target).count())?;
        for range in growth_ranges(self.capacity, target) {
            slabs.push(Self::allocate(metal, self.row_bytes, range)?);
        }
        let addresses = metal.shared_buffer(self.addresses.byte_len())?;
        for slab in self.slabs.iter().chain(&slabs) {
            Self::write_addresses(slab, self.row_bytes, &self.layouts, &addresses)?;
        }
        Ok(PreparedPackedGrowth {
            slabs,
            addresses,
            target,
            quote,
        })
    }

    pub(super) fn commit_growth(&mut self, prepared: PreparedPackedGrowth) {
        let PreparedPackedGrowth {
            mut slabs,
            addresses,
            target,
            ..
        } = prepared;
        self.slabs.append(&mut slabs);
        self.addresses = addresses;
        self.capacity = target;
    }

    pub(super) fn encode(&self, batch: &mut Batch, b: BlockBindings<'_>) -> Result<Buffer> {
        self.retain_addresses(batch)?;
        let binding = |buffer| Binding { buffer, offset: 0 };
        let capacity = (self.capacity as u32).to_le_bytes();
        let publication = b.publication.unwrap_or(&self.ready);
        // SAFETY: The active address prefix contains checked packed gate/up matrices,
        // every possible indirect slab is retained, and readers observe publication.
        unsafe {
            batch.dispatch_1d_with_inline(
                &self.gate_up,
                &[
                    binding(b.hidden),
                    binding(&self.addresses),
                    binding(b.slots),
                    binding(b.gate),
                    binding(b.up),
                    binding(b.activation),
                    self.lookup_binding(),
                    binding(publication),
                    binding(&self.status),
                ],
                &[&capacity],
                10 * 80 * 64,
                64,
            )?;
        }
        self.encode_down_and_reduce(batch, b)
    }

    /// Encode the routed experts and the shared expert in three dispatches,
    /// returning the layer output.
    pub(super) fn encode_with_shared(
        &self,
        batch: &mut Batch,
        b: BlockBindings<'_>,
        shared: &SharedExpert<'_>,
    ) -> Result<Buffer> {
        let q8_row = |input: usize| input / 32 * 34;
        for (weight, rows, input) in [
            (shared.weights[0], 640, 2560),
            (shared.weights[1], 640, 2560),
            (shared.weights[2], 2560, 640),
        ] {
            ensure!(
                weight.buffer.byte_len() >= weight.offset + rows * q8_row(input),
                "GGUF shared expert matrix is too small"
            );
        }
        ensure!(
            shared.activation.byte_len() >= 640 * 2
                && shared.down.byte_len() >= 2560 * 2
                && shared.logit.byte_len() >= 2
                && shared.output.byte_len() >= 2560 * 2,
            "GGUF shared expert buffer is too small"
        );
        self.retain_addresses(batch)?;
        let binding = |buffer| Binding { buffer, offset: 0 };
        let capacity = (self.capacity as u32).to_le_bytes();
        let publication = b.publication.unwrap_or(&self.ready);
        // SAFETY: Routed groups keep the contracts of `encode`, while shared
        // groups read checked Q8_0 extents and write only the shared activation
        // and down rows, which the reduction reads after their ordered producers.
        unsafe {
            batch.dispatch_1d_with_inline(
                &self.shared[0],
                &[
                    binding(b.hidden),
                    binding(&self.addresses),
                    binding(b.slots),
                    binding(b.gate),
                    binding(b.up),
                    binding(b.activation),
                    self.lookup_binding(),
                    binding(publication),
                    binding(&self.status),
                    shared.weights[0],
                    shared.weights[1],
                    binding(shared.activation),
                ],
                &[&capacity],
                (SHARED_GATE_UP_GROUPS + 10 * 80) * 64,
                64,
            )?;
            batch.dispatch_1d_with_inline(
                &self.shared[1],
                &[
                    binding(b.activation),
                    binding(&self.addresses),
                    binding(b.slots),
                    binding(b.down),
                    self.lookup_binding(),
                    binding(publication),
                    binding(&self.status),
                    shared.weights[2],
                    binding(shared.activation),
                    binding(shared.down),
                ],
                &[&capacity],
                (SHARED_DOWN_GROUPS + 10 * 320) * 64,
                64,
            )?;
            batch.dispatch_1d(
                &self.shared[2],
                &[
                    binding(b.down),
                    binding(b.scores),
                    binding(b.order),
                    binding(shared.output),
                    binding(&self.status),
                    binding(shared.down),
                    binding(shared.logit),
                ],
                2560,
                128,
            )?;
        }
        Ok(shared.output.clone())
    }

    fn encode_down_and_reduce(&self, batch: &mut Batch, b: BlockBindings<'_>) -> Result<Buffer> {
        self.retain_addresses(batch)?;
        let binding = |buffer| Binding { buffer, offset: 0 };
        let capacity = (self.capacity as u32).to_le_bytes();
        let publication = b.publication.unwrap_or(&self.ready);
        // SAFETY: Down reads exactly 640 logical FP32 elements and writes ten 2560-wide rows.
        unsafe {
            batch.dispatch_1d_with_inline(
                &self.down,
                &[
                    binding(b.activation),
                    binding(&self.addresses),
                    binding(b.slots),
                    binding(b.down),
                    self.lookup_binding(),
                    binding(publication),
                    binding(&self.status),
                ],
                &[&capacity],
                10 * 320 * 64,
                64,
            )?;
            batch.dispatch_1d(
                &self.reduction,
                &[
                    binding(b.down),
                    binding(b.scores),
                    binding(b.order),
                    binding(b.output),
                    binding(&self.status),
                ],
                2560,
                128,
            )?;
        }
        Ok(b.output.clone())
    }
}

#[cfg(test)]
mod tests;
