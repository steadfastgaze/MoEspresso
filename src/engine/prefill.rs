//! Capacity-bounded layer-major prefill on the decode engine's ordered stream.

use super::{Layer, LayerState, Residual, Session, device_greedy::DeviceGreedy};
use crate::decoder::FinalProjection;
use crate::dense_batch::{DenseBatch, DenseBatchScratch};
use crate::device_status::DeviceStatus;
use crate::embedding::Embedding;
use crate::gdn_batch::{GdnBatch, GdnBatchScratch, GdnRollback};
use crate::hc_batch::{HcBatch, HcBatchRows, HcBatchScratch};
use crate::kvarn::KvarnEncoder;
use crate::kvarn_pending::PendingKvarnView;
use crate::metal::{Binding, Metal, Pipeline, PrefillResidencyGuard, Stream};
use crate::mlp_batch::{MlpBatch, MlpBatchScratch};
use crate::model::{MixerKind, QwenConfig};
use crate::package::Package;
use crate::ple_batch::{PleBatch, PleBatchScratch};
use crate::qsa_batch_attention::{QsaBatchAttention, QsaPrefillScratch};
use crate::qsa_batch_projection::QsaBatchProjector;
use crate::routing::RoutingMode;
use crate::sampling::SamplingOptions;
use anyhow::{Context, Result, ensure};

enum Mixer {
    Gdn(Box<GdnBatch>),
    Qsa(Box<(QsaBatchProjector, QsaBatchAttention)>),
}

struct BatchLayer {
    attention: HcBatch,
    mixer: Mixer,
    mlp_read: HcBatch,
    mlp: MlpBatch,
}

/// Outputs alternate A/B; HC temporaries and each mixer workspace have only
/// ordered consumers. No workspace is multiplied by the number of layers.
struct PrefillWorkspace {
    hc: HcBatchScratch,
    rows: [HcBatchRows; 2],
    dense: DenseBatchScratch,
    gdn: GdnBatchScratch,
    qsa: QsaPrefillScratch,
    mlp: MlpBatchScratch,
    ple: PleBatchScratch,
}

impl PrefillWorkspace {
    fn new(
        metal: &Metal,
        layers: &[BatchLayer],
        ple: &PleBatch,
        max_context: usize,
        capacity: usize,
        layout: crate::memory::PrefillWorkspaceLayout,
    ) -> Result<Self> {
        let mut dense_bytes = 4;
        for layer in layers {
            dense_bytes = dense_bytes
                .max(layer.attention.dense_scratch_bytes(capacity)?)
                .max(layer.mlp_read.dense_scratch_bytes(capacity)?)
                .max(layer.mlp.dense_scratch_bytes(capacity)?);
            dense_bytes = dense_bytes.max(match &layer.mixer {
                Mixer::Gdn(mixer) => mixer.dense_scratch_bytes(capacity)?,
                Mixer::Qsa(mixer) => mixer
                    .0
                    .dense_scratch_bytes(capacity)?
                    .max(mixer.1.dense_scratch_bytes(capacity)?),
            });
        }
        dense_bytes = dense_bytes.max(ple.dense_scratch_bytes(capacity)?);
        let workspace = Self {
            hc: HcBatchScratch::new(metal, capacity)?,
            rows: [
                HcBatchRows::new(metal, capacity)?,
                HcBatchRows::new(metal, capacity)?,
            ],
            dense: DenseBatchScratch::new(metal, dense_bytes)?,
            gdn: GdnBatchScratch::new(metal, capacity)?,
            qsa: QsaPrefillScratch::new(metal, capacity, max_context)?,
            mlp: if layout.is_gguf() {
                MlpBatchScratch::new_gguf(metal, capacity)?
            } else {
                MlpBatchScratch::new(metal, capacity)?
            },
            ple: PleBatchScratch::new(metal, capacity)?,
        };
        let requested = workspace.byte_len();
        let accounted = layout.requested_bytes(max_context, capacity)?;
        ensure!(
            requested == accounted,
            "{capacity}-row prefill workspace requested {requested} bytes but admission accounts for {accounted}"
        );
        Ok(workspace)
    }

    fn byte_len(&self) -> usize {
        self.hc.byte_len()
            + self.rows.iter().map(HcBatchRows::byte_len).sum::<usize>()
            + self.dense.byte_len()
            + self.gdn.byte_len()
            + self.qsa.byte_len()
            + self.mlp.byte_len()
            + self.ple.byte_len()
    }
}

pub(super) struct Prefill {
    capacity: usize,
    metal: Metal,
    layers: Vec<BatchLayer>,
    ple: PleBatch,
    workspace: Option<PrefillWorkspace>,
    write: Pipeline,
    ple_index: usize,
    workspace_lifetime: std::rc::Rc<()>,
    workspace_layout: crate::memory::PrefillWorkspaceLayout,
    pair_head: Option<(HcBatch, DenseBatch)>,
    rollback: Vec<GdnRollback>,
    rollback_active: bool,
    pair_streams: Option<crate::metal::Buffer>,
    pair_argmax: Option<Pipeline>,
    pair_best: Option<crate::metal::Buffer>,
}

/// One in-progress chunk. Stream retirement precedes the residency guard's
/// release, including cancellation and failures before the final layer.
pub(super) struct PrefillProgress {
    pub(super) stream: Stream,
    residual: Residual,
    ple_executed: bool,
    rows: usize,
    frontier: usize,
    _residency: Option<PrefillResidencyGuard>,
    _workspace_lifetime: std::rc::Rc<()>,
}

impl Prefill {
    pub(super) fn workspace_in_progress(&self) -> bool {
        std::rc::Rc::strong_count(&self.workspace_lifetime) > 1
    }

    pub(super) fn workspace_ready(&self) -> bool {
        self.workspace.is_some()
    }

    fn workspace_requested_bytes(&self) -> u64 {
        self.workspace
            .as_ref()
            .map_or(0, |workspace| workspace.byte_len() as u64)
    }

    /// Replace only retired scratch, releasing it before any new allocation.
    /// A failed allocation leaves no scratch and keeps the previous width for
    /// a later rebuild. Committed session state is stored elsewhere.
    pub(super) fn replace_workspace_without_overlap(
        &mut self,
        max_context: usize,
        capacity: usize,
        workspace_budget_bytes: u64,
    ) -> Result<(u64, u64)> {
        crate::prefill_capacity::validate_capacity(capacity)?;
        ensure!(
            !self.workspace_in_progress(),
            "prefill workspace is in progress"
        );
        let old = self.workspace_requested_bytes();
        let new = self
            .workspace_layout
            .requested_bytes(max_context, capacity)? as u64;
        ensure!(
            new <= workspace_budget_bytes,
            "phase workspace exceeds its complete serving budget"
        );
        if capacity == self.capacity && old != 0 {
            return Ok((old, old));
        }
        self.workspace = None;
        let workspace = PrefillWorkspace::new(
            &self.metal,
            &self.layers,
            &self.ple,
            max_context,
            capacity,
            self.workspace_layout,
        )?;
        self.workspace = Some(workspace);
        self.capacity = capacity;
        Ok((old, new))
    }

    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }

    /// Build verification state so a request does not pay for it mid-decode.
    pub(super) fn prepare_verifier(&mut self, head: &FinalProjection) -> Result<()> {
        if self.rollback.is_empty() {
            for layer in &self.layers {
                if matches!(layer.mixer, Mixer::Gdn(_)) {
                    self.rollback.push(GdnRollback::new(&self.metal)?);
                }
            }
        }
        if self.pair_head.is_none() {
            let (mixer, projection) = head.shared_parts();
            self.pair_head = Some((
                HcBatch::from_decode(&self.metal, mixer)?,
                DenseBatch::from_matvec(projection)?,
            ));
        }
        if self.pair_argmax.is_none() {
            self.pair_argmax = Some(
                self.metal
                    .compile_msl_strict(crate::engine::MTP_SOURCE, "mtp_argmax_blocks")?,
            );
        }
        if self.pair_best.is_none() {
            let blocks = crate::engine::VOCABULARY.div_ceil(4096);
            self.pair_best = Some(self.metal.shared_buffer(3 * blocks * 8)?);
        }
        Ok(())
    }

    /// Route later chunk projections through the narrow verifier plans and
    /// capture rollback state for each GDN layer. `None` restores prefill.
    pub(super) fn set_verifier(&mut self, verifier: Option<RoutingMode>) -> Result<()> {
        let workspace = self
            .workspace
            .as_ref()
            .context("prefill workspace is absent")?;
        workspace.dense.set_verifier(verifier.is_some());
        workspace
            .mlp
            .set_verifier_routing(verifier.unwrap_or(RoutingMode::Unbiased));
        self.rollback_active = verifier.is_some();
        Ok(())
    }

    /// Top token of each row of the latest verification.
    pub(super) fn verified_tokens(&self, rows: usize) -> Result<[u32; 3]> {
        let best = self
            .pair_best
            .as_ref()
            .context("verified maxima are absent")?;
        let mut blocks = vec![0u8; best.byte_len()];
        best.read_bytes(0, &mut blocks)?;
        let width = blocks.len() / 3;
        let mut tokens = [u32::MAX; 3];
        for (row, token) in tokens.iter_mut().enumerate().take(rows) {
            *token = super::drafter::best_token(&blocks[row * width..(row + 1) * width])?;
        }
        Ok(tokens)
    }

    /// Residual streams of the latest verified pair, one row per target row.
    pub(super) fn pair_streams(&self) -> Option<&crate::metal::Buffer> {
        self.pair_streams.as_ref()
    }

    /// Restore every GDN layer to `kept` of the last `rows` verified rows.
    pub(super) fn rewind_gdn(
        &mut self,
        session: &mut Session,
        rows: usize,
        kept: usize,
    ) -> Result<()> {
        let mut rollback = self.rollback.iter_mut();
        for state in &mut session.layers {
            if let LayerState::Gdn(state) = state {
                let saved = rollback.next().context("GDN rollback is absent")?;
                state.rewind_verified_rows(
                    rows,
                    kept,
                    &mut saved.recurrent[kept - 1],
                    &saved.conv,
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn new(
        metal: &Metal,
        package: &Package,
        config: &QwenConfig,
        decode_layers: &[Layer],
        ple: &crate::ple::Qwen4Ple,
        max_context: usize,
        capacity: usize,
    ) -> Result<Self> {
        crate::prefill_capacity::validate_capacity(capacity)?;
        ensure!(
            decode_layers.len() == config.layers.len(),
            "prefill/decode layer count differs"
        );
        let mut layers = Vec::with_capacity(config.layers.len());
        for (index, (kind, decode)) in config.layers.iter().zip(decode_layers).enumerate() {
            let (attention, mixer, mlp_read, mlp) = match (kind, decode) {
                (MixerKind::Gdn, Layer::Gdn(block)) => {
                    let (attention, mixer, mlp_read, mlp) = block.shared_parts();
                    (
                        attention,
                        Mixer::Gdn(Box::new(GdnBatch::from_decode(metal, mixer)?)),
                        mlp_read,
                        mlp,
                    )
                }
                (MixerKind::Qsa, Layer::Qsa(block)) => (
                    &block.attention_read,
                    Mixer::Qsa(Box::new((
                        QsaBatchProjector::from_decode(metal, &block.projection)?,
                        QsaBatchAttention::from_decode(metal, &block.attention)?,
                    ))),
                    &block.mlp_read,
                    &block.mlp,
                ),
                _ => anyhow::bail!("prefill/decode layer kinds differ"),
            };
            let layer = BatchLayer {
                attention: HcBatch::from_decode(metal, attention)?,
                mixer,
                mlp_read: HcBatch::from_decode(metal, mlp_read)?,
                mlp: MlpBatch::from_decode(metal, package, index, mlp)?,
            };
            layers.push(layer);
        }
        let ple = PleBatch::from_decode(metal, package, ple)?;
        let workspace_layout = crate::memory::PrefillWorkspaceLayout::from_package(package)?;
        let workspace = PrefillWorkspace::new(
            metal,
            &layers,
            &ple,
            max_context,
            capacity,
            workspace_layout,
        )?;
        Ok(Self {
            capacity,
            metal: metal.clone(),
            layers,
            ple,
            workspace: Some(workspace),
            write: metal.compile_msl_strict(
                include_str!("../../kernels/metal/prefill.metal"),
                "prefill_residual_write",
            )?,
            ple_index: config.ple_layer_index,
            workspace_lifetime: std::rc::Rc::new(()),
            workspace_layout,
            pair_head: None,
            rollback: Vec::new(),
            rollback_active: false,
            pair_streams: None,
            pair_argmax: None,
            pair_best: None,
        })
    }

    pub(super) fn begin(
        &mut self,
        tokens: &[u32],
        frontier: usize,
        embedding: &Embedding,
        status: &DeviceStatus,
    ) -> Result<PrefillProgress> {
        let rows = tokens.len();
        ensure!(
            (2..=self.capacity).contains(&rows),
            "prefill chunk exceeds workspace"
        );
        let workspace = self
            .workspace
            .as_mut()
            .context("prefill workspace is absent")?;
        status.reset()?;
        let mut embedded = vec![0u16; rows * 2560];
        embedding.lookup_into(tokens, &mut embedded)?;
        // B is the initial residual and later the MLP residual. Attention A
        // consumes it before B's first overwrite in the same serial stream.
        for (row, values) in embedded.as_chunks::<2560>().0.iter().enumerate() {
            let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            for branch in 0..4 {
                workspace.rows[1]
                    .updated
                    .write_bytes((row * 10240 + branch * 2560) * 2, &bytes)?;
            }
        }
        let residual = Residual {
            value: workspace.rows[1].updated.clone(),
            pending: None,
        };
        // Keep the prefill residency request outside the stream lifetime so
        // outstanding commands retire before the request ends, including errors.
        // A verified round skips the request, which it is too short to repay.
        let residency = if self.rollback_active {
            None
        } else {
            self.metal.prefill_residency_guard()?
        };
        let stream = self.metal.stream()?;
        Ok(PrefillProgress {
            stream,
            residual,
            ple_executed: false,
            rows,
            frontier,
            _residency: residency,
            _workspace_lifetime: self.workspace_lifetime.clone(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_layer(
        &mut self,
        index: usize,
        tokens: &[u32],
        session: &mut Session,
        decode: &mut Layer,
        encoder: &KvarnEncoder,
        status: &DeviceStatus,
        progress: &mut PrefillProgress,
    ) -> Result<()> {
        let layer = &mut self.layers[index];
        let state = &mut session.layers[index];
        let workspace = self
            .workspace
            .as_mut()
            .context("prefill workspace is absent")?;
        let rows = progress.rows;
        let frontier = progress.frontier;
        let stream = &mut progress.stream;
        let residual = &mut progress.residual;
        let full_resident = match &mut *decode {
            Layer::Gdn(block) => block.experts_mut().capacity() == 512,
            Layer::Qsa(block) => block.mlp.experts_mut().capacity() == 512,
        };
        if index == self.ple_index {
            if let Some((output, injection)) = residual.pending.take() {
                let target = &workspace.rows[0].updated;
                let count = ((rows * 10240) as u32).to_le_bytes();
                let bindings = [&residual.value, &output, &injection, target]
                    .map(|buffer| Binding { buffer, offset: 0 });
                // SAFETY: B residual and pending operands are disjoint from
                // A. PLE consumes A before attention reuses its output rows.
                unsafe {
                    stream.batch()?.dispatch_1d_with_inline(
                        &self.write,
                        &bindings,
                        &[&count],
                        rows * 10240,
                        256,
                    )?;
                }
                residual.value = target.clone();
            }
            residual.value = self.ple.encode_chunk(
                stream,
                &mut session.ple,
                tokens,
                &residual.value,
                &mut workspace.ple,
                &workspace.dense,
                status,
            )?;
            progress.ple_executed = true;
        }
        let attention = unsafe {
            layer.attention.encode_into(
                stream.batch()?,
                &residual.value,
                residual.pending(),
                rows,
                &workspace.hc,
                &workspace.rows[0],
                &workspace.dense,
            )?
        };
        let injection = attention
            .injection
            .as_ref()
            .context("attention injection missing")?;
        let gdn_index = self.layers[..index]
            .iter()
            .filter(|layer| matches!(layer.mixer, Mixer::Gdn(_)))
            .count();
        let layer = &mut self.layers[index];
        let rollback = self
            .rollback_active
            .then(|| self.rollback.get_mut(gdn_index))
            .flatten();
        let mixed = match (&layer.mixer, &mut *state, &mut *decode) {
            (Mixer::Gdn(mixer), LayerState::Gdn(state), Layer::Gdn(_)) => mixer.encode_chunk(
                stream.batch()?,
                &attention.mixed,
                rows,
                state.begin_prefill()?,
                &mut workspace.gdn,
                &workspace.dense,
                status,
                rollback,
            )?,
            (Mixer::Qsa(mixer), LayerState::Qsa(state), Layer::Qsa(decode)) => {
                let scratch = &mut workspace.qsa;
                let batch = stream.batch()?;
                unsafe {
                    mixer.0.encode_into(
                        batch,
                        &attention.mixed,
                        rows,
                        frontier,
                        &scratch.projected,
                        &workspace.dense,
                    )?;
                }
                // Dense index prefixes bypass scoring, and short attention
                // tails share the decode consumer. Validate their logical
                // projection rows without scanning unused capacity.
                for (buffer, width) in [
                    (&scratch.projected.index_queries, 512),
                    (&scratch.projected.raw_index_key, 128),
                    (&scratch.projected.queries, 6144),
                    (&scratch.projected.query_gate, 6144),
                ] {
                    status.encode_bf16_count(batch, buffer, rows * width)?;
                }
                let selection = decode.index.encode_chunk_device(
                    batch,
                    &mut state.index,
                    &scratch.projected.raw_index_key,
                    &scratch.projected.index_queries,
                    rows,
                    &mut scratch.index,
                    status,
                )?;
                // SAFETY: Token-major projection producers precede all
                // gathers. Append occurs only after the final pending read.
                let pending = unsafe {
                    PendingKvarnView::from_device(
                        &self.metal,
                        &state.kv,
                        &scratch.projected.keys,
                        &scratch.projected.values,
                        rows,
                    )?
                };
                let reconstructed = pending.encode_reconstruct(batch, &scratch.selected)?;
                let prefix = if reconstructed.is_some() {
                    crate::kvarn_pending::reconstructed_prefix_rows(rows)
                } else {
                    0
                };
                if let Some(raw) = reconstructed {
                    pending.encode_reconstructed_selection_guard(
                        batch,
                        &selection,
                        0,
                        prefix,
                        &scratch.effective_valid,
                        &scratch.safe_counts,
                    )?;
                    // SAFETY: Reconstruction and guard precede the complete
                    // indexed prefix; query groups write disjoint output rows.
                    unsafe {
                        mixer.1.encode_tile_reconstructed(
                            batch,
                            &scratch.projected.queries,
                            &scratch.projected.query_gate,
                            &raw,
                            &scratch.effective_valid,
                            &scratch.safe_counts,
                            &selection.ids,
                            0,
                            prefix,
                            &scratch.output,
                            &selection.status,
                        )?;
                    }
                }
                // Ending the reconstructed borrow does not retire its GPU
                // readers, but per-tile gathers overwrite the shared K/V
                // scratch only after all prefix readers on this ordered stream.
                for offset in (prefix..rows).step_by(64) {
                    let tile_rows = (rows - offset).min(64);
                    pending.encode_tile_device_into(
                        batch,
                        &selection,
                        offset,
                        tile_rows,
                        &scratch.selected,
                        &scratch.effective_valid,
                        &scratch.safe_counts,
                    )?;
                    // SAFETY: Gather and pending overlay precede the matching
                    // tile consumer on this ordered stream.
                    unsafe {
                        mixer.1.encode_tile_online(
                            batch,
                            &scratch.projected.queries,
                            &scratch.projected.query_gate,
                            &scratch.selected,
                            &scratch.effective_valid,
                            &scratch.safe_counts,
                            offset,
                            tile_rows,
                            &scratch.output,
                            &selection.status,
                            &scratch.online_partials,
                        )?;
                    }
                }
                unsafe {
                    mixer.1.encode_projection_into(
                        batch,
                        &scratch.output,
                        rows,
                        &workspace.dense,
                    )?;
                }
                status.encode_bf16_count(batch, &scratch.output.gated, rows * 6144)?;
                drop(pending);
                status.encode_bf16_count(batch, &scratch.projected.keys, rows * 512)?;
                status.encode_bf16_count(batch, &scratch.projected.values, rows * 512)?;
                state.kv.encode_append_chunk(
                    batch,
                    encoder,
                    &scratch.projected.keys,
                    &scratch.projected.values,
                    rows,
                )?;
                scratch.output.output.clone()
            }
            _ => anyhow::bail!("prefill layer/state kinds differ"),
        };
        let mlp_read = unsafe {
            layer.mlp_read.encode_into(
                stream.batch()?,
                &attention.updated,
                Some((&mixed, injection)),
                rows,
                &workspace.hc,
                &workspace.rows[1],
                &workspace.dense,
            )?
        };
        let (experts, handoff) = match &mut *decode {
            Layer::Gdn(block) => block.mlp_mut(),
            Layer::Qsa(block) => &mut block.mlp,
        }
        .verify_parts();
        let output = layer.mlp.run_device(
            stream,
            &mlp_read.mixed,
            rows,
            &workspace.mlp,
            &workspace.dense,
            experts,
            handoff,
            status,
        )?;
        *residual = Residual {
            value: mlp_read.updated,
            pending: Some((output, mlp_read.injection.context("MLP injection missing")?)),
        };
        if index == 1 && full_resident {
            stream.flush()?;
        }
        Ok(())
    }

    pub(super) fn finish(
        &mut self,
        session: &mut Session,
        head: &FinalProjection,
        status: &DeviceStatus,
        greedy: Option<(&mut DeviceGreedy, &[u32], SamplingOptions)>,
        pair_logits: Option<&crate::metal::Buffer>,
        progress: &mut PrefillProgress,
    ) -> Result<()> {
        let rows = progress.rows;
        let residual = &progress.residual;
        let stream = &mut progress.stream;
        ensure!(
            progress.ple_executed,
            "model did not execute declared PLE layer"
        );
        if let Some(logits) = pair_logits {
            ensure!((2..=3).contains(&rows), "verified head row count differs");
            let (mixer, projection) = self.pair_head.as_ref().context("pair head is absent")?;
            let workspace = self
                .workspace
                .as_ref()
                .context("prefill workspace is absent")?;
            let batch = stream.batch()?;
            // SAFETY: Residual rows retire on this ordered stream before A is
            // overwritten, and HC and dense extents cover every row.
            unsafe {
                let mixed = mixer.encode_into(
                    batch,
                    &residual.value,
                    residual.pending(),
                    rows,
                    &workspace.hc,
                    &workspace.rows[0],
                    &workspace.dense,
                )?;
                status.encode_bf16_count(batch, &mixed.mixed, rows * 2560)?;
                projection.encode_rows_into(batch, &mixed.mixed, logits, rows, &workspace.dense)?;
                self.pair_streams = Some(mixed.updated);
            }
            status.set_verifier(false);
            status.encode_bf16(batch, logits)?;
            let argmax = self.pair_argmax.as_ref().context("pair argmax is absent")?;
            let blocks = crate::engine::VOCABULARY.div_ceil(4096);
            let best = self.pair_best.as_ref().context("pair maxima are absent")?;
            for row in 0..rows {
                // SAFETY: Each block reduction writes one element of this row's
                // maxima after the head on the ordered stream.
                unsafe {
                    batch.dispatch_1d_with_inline(
                        argmax,
                        &[
                            Binding {
                                buffer: logits,
                                offset: row * crate::engine::VOCABULARY * 2,
                            },
                            Binding {
                                buffer: best,
                                offset: row * blocks * 8,
                            },
                        ],
                        &[&(crate::engine::VOCABULARY as u32).to_le_bytes()],
                        blocks * 32,
                        32,
                    )?;
                }
            }
        } else {
            head.encode_last_row(
                stream.batch()?,
                &residual.value,
                residual.pending(),
                rows,
                status,
                &session.logits_device,
            )?;
        }
        if let Some((greedy, history, options)) = greedy {
            greedy.encode(
                stream.batch()?,
                &session.logits_device,
                history,
                options,
                status,
            )?;
        }
        if self.rollback_active {
            stream.spin()
        } else {
            stream.wait()
        }
        .context("prefill graph completion")?;
        status.check()?;
        for state in &mut session.layers {
            match state {
                LayerState::Gdn(state) => {
                    state.publish_prefill_after_wait(rows)?;
                }
                LayerState::Qsa(state) => {
                    state.index.publish_after_wait()?;
                    state.kv.publish_after_wait()?;
                }
            }
        }
        Ok(())
    }
}
