//! Grouped original GGUF rows with transient F16 matrix operands.

use super::*;

#[cfg(test)]
pub(super) mod tests;

#[derive(Clone, Copy)]
pub(super) enum Schedule {
    Full,
    Sorted,
}

pub(super) struct Pipelines {
    sorted: Pipeline,
    mid: Pipeline,
    down: Pipeline,
}

impl Pipelines {
    pub(super) fn new(metal: &Metal, q4: bool) -> Result<Self> {
        let source = format!(
            "#define GGUF_EXPERT_Q4 {}\n{}\n{}",
            u8::from(q4),
            crate::ggml::metal::METAL_SOURCE,
            include_str!("../../../../kernels/metal/mlp_gguf_tiles.metal")
        );
        let compile = |name, threads| -> Result<Pipeline> {
            let pipeline = metal.compile_msl_strict(&source, name)?;
            ensure!(
                pipeline.max_threads_per_threadgroup() >= threads,
                "GGUF tile threadgroup unsupported"
            );
            Ok(pipeline)
        };
        Ok(Self {
            sorted: compile("mlp_gguf_sorted_tiles", 512)?,
            mid: compile("mlp_gguf_tile_mid", 128)?,
            down: compile("mlp_gguf_tile_down", 128)?,
        })
    }

    /// Bindings retain the input, addresses, original IDs, original-pair order,
    /// captured slot map, F32 mid/up/down, lookup, readiness, status and schedule.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn encode(
        &self,
        batch: &mut Batch,
        buffers: &[Binding<'_>; 13],
        schedule: Schedule,
        capacity: usize,
        count: usize,
        pairs: usize,
    ) -> Result<()> {
        ensure!(
            count > 0 && count <= pairs && pairs <= crate::prefill_capacity::MAX_ROWS * ROUTES,
            "GGUF tile pair extent differs"
        );
        let max_tiles = EXPERTS + count.div_ceil(32);
        ensure!(
            buffers[11].buffer.byte_len() >= max_tiles * 12,
            "GGUF tile schedule is too small"
        );
        let dims = [capacity as u32, pairs as u32, count as u32]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        // SAFETY: The caller captures the published address footprint, and
        // all writes precede the next ordered consumer. Sorted scheduling
        // reads only this group's original pairs, while full scheduling was
        // already encoded.
        unsafe {
            if matches!(schedule, Schedule::Sorted) {
                batch.dispatch_1d_with_inline(
                    &self.sorted,
                    &[
                        buffers[2],
                        buffers[3],
                        buffers[11],
                        buffers[12],
                        buffers[10],
                    ],
                    &[&dims],
                    EXPERTS,
                    EXPERTS,
                )?;
            }
            batch.dispatch_1d_with_inline(
                &self.mid,
                buffers,
                &[&dims],
                max_tiles * 20 * 128,
                128,
            )?;
            batch.dispatch_1d_with_inline(
                &self.down,
                buffers,
                &[&dims],
                max_tiles * 80 * 128,
                128,
            )?;
        }
        Ok(())
    }
}
