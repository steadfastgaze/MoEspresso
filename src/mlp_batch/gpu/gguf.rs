//! Original packed GGUF experts on the shared prefill stream and residency map.

use super::*;

mod tiles;

#[cfg(test)]
pub(super) mod tests;

pub(super) struct Pipelines {
    gate: Pipeline,
    up: Pipeline,
    activation: Pipeline,
    gate_up: Pipeline,
    down: Pipeline,
    reduce: Pipeline,
    verify_finish: Pipeline,
    tiles: tiles::Pipelines,
}

impl Pipelines {
    fn new(metal: &Metal, q4: bool) -> Result<Self> {
        let source = format!(
            "#define GGUF_EXPERT_Q4 {}\n{}\n{}",
            u8::from(q4),
            crate::ggml::metal::METAL_SOURCE,
            include_str!("../../../kernels/metal/mlp_gguf.metal")
        );
        let compile = |name| metal.compile_msl_strict(&source, name);
        Ok(Self {
            gate: compile("mlp_gguf_gate")?,
            up: compile("mlp_gguf_up")?,
            activation: compile("mlp_gguf_silu")?,
            gate_up: compile("mlp_gguf_gate_up_silu")?,
            down: compile("mlp_gguf_down")?,
            reduce: compile("mlp_gguf_reduce")?,
            verify_finish: compile("mlp_gguf_verify_finish")?,
            tiles: tiles::Pipelines::new(metal, q4)?,
        })
    }
}

fn upload_map(metal: &Metal, map: &[u32]) -> Result<Buffer> {
    ensure!(map.len() == EXPERTS, "GGUF MLP slot map extent differs");
    upload(
        metal,
        &map.iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

impl MlpBatch {
    /// Pair order of a verified round, which reads every pair once.
    fn identity_order<'a>(&self, scratch: &'a MlpBatchScratch, rows: usize) -> Result<&'a Buffer> {
        let cell = &scratch.pair_order[rows - 2];
        if cell.get().is_none() {
            let identity: Vec<u8> = (0..(rows * ROUTES) as u32)
                .flat_map(u32::to_le_bytes)
                .collect();
            cell.set(upload(&self.metal, &identity)?)
                .map_err(|_| anyhow::anyhow!("pair order already initialized"))?;
        }
        cell.get().context("pair order is absent")
    }

    fn encode_gguf_full_schedule(
        &self,
        batch: &mut Batch,
        scratch: &MlpBatchScratch,
        pairs: usize,
    ) -> Result<()> {
        if scratch.full_schedule.get().is_none() {
            scratch
                .full_schedule
                .set(FullSchedule::new(&self.metal)?)
                .map_err(|_| anyhow::anyhow!("full schedule already initialized"))?;
        }
        scratch.full_schedule.get().unwrap().encode(
            batch,
            ScheduleBuffers {
                ids: &scratch.base.ids,
                order: &scratch.order,
                schedule: &scratch.schedule,
                total: &scratch.total,
                activation: &scratch.packed_activation,
            },
            pairs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gguf_group(
        &self,
        batch: &mut Batch,
        hidden: &Buffer,
        scratch: &MlpBatchScratch,
        experts: &BoundedExperts,
        order: Binding<'_>,
        count: usize,
        pair_count: usize,
        map: &Buffer,
        publication: &Buffer,
        status: &DeviceStatus,
        tile_schedule: Option<tiles::Schedule>,
        verify: bool,
    ) -> Result<()> {
        let ops = self.gguf.get().context("GGUF MLP pipelines are absent")?;
        let up = scratch
            .gguf_up
            .as_ref()
            .context("GGUF MLP scratch is absent")?;
        ensure!(
            count > 0 && count <= pair_count,
            "GGUF MLP group extent differs"
        );
        let addresses = experts.retain_gguf_addresses(batch)?;
        let bind = |buffer| Binding { buffer, offset: 0 };
        if let Some(schedule) = tile_schedule {
            // SAFETY: The captured group owns every addressed slot through
            // completion, and scheduling and both projections share this stream.
            return unsafe {
                ops.tiles.encode(
                    batch,
                    &[
                        bind(hidden),
                        bind(addresses),
                        bind(&scratch.base.ids),
                        order,
                        bind(map),
                        bind(&scratch.packed_activation),
                        bind(up),
                        bind(&scratch.packed_down),
                        experts.gguf_lookup_binding()?,
                        bind(publication),
                        bind(status.flag_buffer()),
                        bind(&scratch.schedule),
                        bind(&scratch.total),
                    ],
                    schedule,
                    experts.capacity(),
                    count,
                    pair_count,
                )
            };
        }
        let dims = [experts.capacity() as u32, pair_count as u32]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        // SAFETY: Group ownership retains published slots through completion.
        // Order is a unique subset of original pairs, bounded by pair_count;
        // every activation/output uses that original index and fits scratch.
        unsafe {
            if verify {
                batch.dispatch_1d_with_inline(
                    &ops.gate_up,
                    &[
                        bind(hidden),
                        bind(addresses),
                        bind(&scratch.base.ids),
                        order,
                        bind(map),
                        bind(&scratch.packed_activation),
                        experts.gguf_lookup_binding()?,
                        bind(publication),
                        bind(status.flag_buffer()),
                    ],
                    &[&dims],
                    count * (SHARED / 8) * 64,
                    64,
                )?;
            }
            for (pipeline, output) in [(&ops.gate, &scratch.packed_activation), (&ops.up, up)]
                .into_iter()
                .filter(|_| !verify)
            {
                batch.dispatch_1d_with_inline(
                    pipeline,
                    &[
                        bind(hidden),
                        bind(addresses),
                        bind(&scratch.base.ids),
                        order,
                        bind(map),
                        bind(output),
                        experts.gguf_lookup_binding()?,
                        bind(publication),
                        bind(status.flag_buffer()),
                    ],
                    &[&dims],
                    count * (SHARED / 8) * 64,
                    64,
                )?;
            }
            if !verify {
                batch.dispatch_1d_with_inline(
                    &ops.activation,
                    &[
                        bind(&scratch.packed_activation),
                        bind(up),
                        order,
                        bind(status.flag_buffer()),
                    ],
                    &[&(pair_count as u32).to_le_bytes()],
                    count * SHARED,
                    256,
                )?;
            }
            batch.dispatch_1d_with_inline(
                &ops.down,
                &[
                    bind(&scratch.packed_activation),
                    bind(addresses),
                    bind(&scratch.base.ids),
                    order,
                    bind(map),
                    bind(&scratch.packed_down),
                    experts.gguf_lookup_binding()?,
                    bind(publication),
                    bind(status.flag_buffer()),
                ],
                &[&dims],
                count * (HIDDEN / 8) * 64,
                64,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_gguf(
        &self,
        stream: &mut Stream,
        hidden: &Buffer,
        rows: usize,
        scratch: &MlpBatchScratch,
        dense: &DenseBatchScratch,
        experts: &mut BoundedExperts,
        handoff: Option<&mut DecodeHandoff>,
        status: &DeviceStatus,
    ) -> Result<Buffer> {
        ensure!(
            rows <= scratch.capacity
                && hidden.byte_len() >= rows * HIDDEN * 2
                && scratch.gguf_up.is_some(),
            "GGUF MLP input or workspace is too small"
        );
        experts.check_layer(&self.source)?;
        if self.gguf.get().is_none() {
            self.gguf
                .set(Pipelines::new(&self.metal, self.source.has_q4_codecs())?)
                .map_err(|_| anyhow::anyhow!("GGUF MLP pipelines already initialized"))?;
        }
        let ops = self.gguf.get().unwrap();
        let full = experts.capacity() == EXPERTS;
        let residency = experts.residency_map()?;
        if full {
            require_full_identity(experts.capacity(), &residency)?;
        }
        let pairs = rows * ROUTES;
        // A verified round whose expert union always fits the pool takes the
        // decode handoff, and the device waits for its expert rows.
        let mut handoff =
            handoff.filter(|_| !full && dense.verifier() && pairs <= experts.capacity());
        if let Some(handoff) = &mut handoff {
            handoff.begin(stream)?;
            #[cfg(test)]
            self.metal.test_handoff_encoding_checkpoint()?;
        }
        // Each layer keeps its own hints until the stream completes. A full pool
        // needs none, since every expert is resident and the prior changes
        // nothing.
        let hints = (!full
            && dense.verifier()
            && scratch.verifier_routing.get() == RoutingMode::CachePrior)
            .then(|| {
                let bytes = residency.iter().flat_map(|slot| slot.to_le_bytes());
                upload(&self.metal, &bytes.collect::<Vec<_>>())
            })
            .transpose()?;
        let (map, mode) = match &hints {
            Some(hints) => (hints, RoutingMode::CachePrior),
            None => (&scratch.unbiased_hints, RoutingMode::Unbiased),
        };
        let base = &scratch.base;
        let bind = |buffer| Binding { buffer, offset: 0 };
        let batch = stream.batch()?;
        // SAFETY: Dense producers and selector share only ordered scratch.
        let folded_scalar = unsafe {
            let folded = self.router.encode_router_verifier(
                &self.scalar,
                batch,
                hidden,
                &base.logits,
                &base.scalar,
                rows,
                dense,
            )?;
            if !folded {
                self.router
                    .encode_rows_into(batch, hidden, &base.logits, rows, dense)?;
            }
            self.selector.encode(
                batch,
                RoutingBuffers {
                    logits_bf16: &base.logits,
                    gate_slots: map,
                    up_slots: map,
                    down_slots: map,
                    ids: &base.ids,
                    scores_bf16: &base.scores,
                    changed: &base.changed,
                },
                RoutingGeometry::new(rows)?,
                mode,
            )?;
            folded
        };
        // A bounded pool needs routes on the host. Shared projections read only
        // the hidden rows and direct weights, so they stay queued meanwhile.
        status.encode_bf16_pair(batch, hidden, rows * HIDDEN, &base.logits, rows * EXPERTS)?;
        let routed = match &mut handoff {
            Some(handoff) => {
                handoff.encode_verify_export(batch, &base.ids, pairs, status.flag_buffer())?;
                None
            }
            None => (!full).then(|| stream.flush_marked()).transpose()?,
        };
        let batch = stream.batch()?;
        // SAFETY: Dense producers share only ordered scratch.
        unsafe {
            let folded_shared = self.shared_gate.encode_dual_verifier(
                &self.shared_up,
                batch,
                hidden,
                &base.activation,
                &base.up,
                rows,
                dense,
            )?;
            if !folded_shared {
                self.shared_gate
                    .encode_rows_into(batch, hidden, &base.gate, rows, dense)?;
                self.shared_up
                    .encode_rows_into(batch, hidden, &base.up, rows, dense)?;
            }
            if !folded_scalar {
                self.scalar
                    .encode_rows_into(batch, hidden, &base.scalar, rows, dense)?;
            }
            if !folded_shared {
                batch.dispatch_1d(
                    &self.activate,
                    &[bind(&base.gate), bind(&base.up), bind(&base.activation)],
                    rows * SHARED,
                    256,
                )?;
            }
            self.shared_down
                .encode_rows_into(batch, &base.activation, &base.down, rows, dense)?;
        }
        if full {
            let order = if dense.verifier() {
                self.identity_order(scratch, rows)?
            } else {
                self.encode_gguf_full_schedule(batch, scratch, pairs)?;
                &scratch.order
            };
            self.encode_gguf_group(
                batch,
                hidden,
                scratch,
                experts,
                bind(order),
                pairs,
                pairs,
                &upload_map(&self.metal, &residency)?,
                experts.gguf_ready()?,
                status,
                (rows > 64).then_some(tiles::Schedule::Full),
                dense.verifier(),
            )?;
        } else if let Some(handoff) = &handoff {
            // The stream owns release before the wait exists, so every error
            // path opens the gate, and the unset flag stops the readers.
            stream.wait_for_publication(&handoff.pending()?.publication)?;
            self.encode_gguf_group(
                stream.batch()?,
                hidden,
                scratch,
                experts,
                bind(self.identity_order(scratch, rows)?),
                pairs,
                pairs,
                handoff.verify_slots()?,
                handoff.flag(),
                status,
                None,
                true,
            )?;
        } else {
            stream.flush()?;
            let routed = routed.context("GGUF MLP route demand was not flushed")?;
            if dense.verifier() {
                stream.spin_through(routed)
            } else {
                stream.wait_through(routed)
            }
            .context("GGUF MLP route demand boundary")?;
            status.check()?;
            let mut bytes = vec![0u8; pairs * 4];
            base.ids.read_bytes(0, &mut bytes)?;
            let ids = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .collect::<Vec<_>>();
            let (order, chunks, sorted) = planned_chunks(&ids, experts.capacity())?;
            let order = upload(
                &self.metal,
                &order
                    .iter()
                    .flat_map(|&pair| (pair as u32).to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
            if sorted && chunks.len() > 1 {
                let mut scope = PrefillLoadScope::new(experts, stream)?;
                for chunk in &chunks {
                    scope.retire_previous()?;
                    scope.load_group(&chunk.active)?;
                    let range = packed_pair_range(chunk, sorted);
                    // SAFETY: The validated pair range reads only chunk.active.
                    unsafe {
                        scope.submit_group(|batch, pool, map| {
                            self.encode_gguf_group(
                                batch,
                                hidden,
                                scratch,
                                pool,
                                Binding {
                                    buffer: &order,
                                    offset: range.start * 4,
                                },
                                range.len(),
                                pairs,
                                &upload_map(&self.metal, map)?,
                                pool.gguf_ready()?,
                                status,
                                (rows > 64).then_some(tiles::Schedule::Sorted),
                                dense.verifier(),
                            )
                        })?;
                    }
                }
                scope.finish()?;
            } else {
                for (group, chunk) in chunks.iter().enumerate() {
                    // Only an earlier group reads slots this one may replace.
                    if group > 0 {
                        stream.wait()?;
                        status.check()?;
                    }
                    experts.ensure_group(&chunk.active)?;
                    let range = packed_pair_range(chunk, sorted);
                    let (group_order, tile_schedule) = if rows > 64 && !sorted {
                        ensure!(
                            range == (0..pairs),
                            "unsorted GGUF tiles require the complete pair union"
                        );
                        self.encode_gguf_full_schedule(stream.batch()?, scratch, pairs)?;
                        (bind(&scratch.order), Some(tiles::Schedule::Full))
                    } else {
                        (
                            Binding {
                                buffer: &order,
                                offset: range.start * 4,
                            },
                            (rows > 64).then_some(tiles::Schedule::Sorted),
                        )
                    };
                    self.encode_gguf_group(
                        stream.batch()?,
                        hidden,
                        scratch,
                        experts,
                        group_order,
                        range.len(),
                        pairs,
                        &upload_map(&self.metal, &experts.residency_map()?)?,
                        experts.gguf_ready()?,
                        status,
                        tile_schedule,
                        dense.verifier(),
                    )?;
                }
            }
        }
        let batch = stream.batch()?;
        if dense.verifier() {
            // SAFETY: One thread writes each output word after its ordered
            // producers, and every read stays inside the active rows.
            unsafe {
                batch.dispatch_1d(
                    &ops.verify_finish,
                    &[
                        bind(&scratch.packed_down),
                        bind(&base.scores),
                        bind(&base.down),
                        bind(&base.scalar),
                        bind(&base.output),
                    ],
                    rows * HIDDEN,
                    256,
                )?;
            }
            if handoff.is_some() {
                // The owner serves this layer once the device reaches its routes.
                stream.flush()?;
            }
            return Ok(base.output.clone());
        }
        // SAFETY: All pairs have one completed or earlier ordered producer.
        unsafe {
            batch.dispatch_1d(
                &ops.reduce,
                &[
                    bind(&scratch.packed_down),
                    bind(&base.scores),
                    bind(&base.routed),
                    bind(status.flag_buffer()),
                ],
                rows * HIDDEN,
                256,
            )?;
            batch.dispatch_1d(
                &self.finish,
                &[
                    bind(&base.routed),
                    bind(&base.down),
                    bind(&base.scalar),
                    bind(&base.shared),
                    bind(&base.output),
                ],
                rows * HIDDEN,
                256,
            )?;
        }
        status.encode_bf16_count(batch, &base.output, rows * HIDDEN)?;
        Ok(base.output.clone())
    }
}
