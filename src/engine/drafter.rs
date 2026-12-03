//! One-layer Qwen draft block for speculative decoding.
//!
//! The drafter pairs a committed target row with the following token, runs one
//! sparse-attention layer with its own KV and index state, and proposes a token
//! through the shared vocabulary head. Its rows track committed target rows, so
//! it has no rollback, and they start at generation without prompt history.

use super::{Engine, QsaBlock, QsaState, Residual, Session, encode_qsa_layer};
use crate::decoder::residual_reader;
use crate::dense_batch::{DenseBatch, DenseBatchScratch};
use crate::hc::HcBlock;
use crate::kvarn::DeviceKvarnState;
use crate::metal::{Binding, Buffer, Metal, Pipeline};
use crate::mlp::Qwen4Mlp;
use crate::package::Package;
use crate::qsa_attention::QsaAttention;
use crate::qsa_index::{DeviceQsaIndexState, QsaIndex};
use crate::qsa_projection::QsaProjector;
use crate::routing::RoutingMode;
use crate::sampling::Sampler;
use anyhow::{Context, Result, ensure};

use super::{MTP_SOURCE as SOURCE, VOCABULARY};
const LAYER: usize = 48;
const WIDTH: usize = 2560;
const STREAMS: usize = 4;
// Token IDs follow merge order, so common tokens sit in this prefix.
const DRAFT_PREFIX: usize = 65_536;
// Each token beyond the prefix adds a hit and each other token removes one
// point, so a second hit within three tokens widens drafts to the full head.
const OUTSIDE_HIT: u32 = 4;
const OUTSIDE_LIMIT: u32 = 12;
const FIRST_SPECIAL: usize = 248_000;
// Accepted first drafts in the last eight that make a run strong.
const STRONG_WINDOW: u32 = 7;

pub(super) struct Drafter {
    stage: Pipeline,
    combine: Pipeline,
    fusion: DenseBatch,
    fusion_scratch: DenseBatchScratch,
    embedding_norm: Buffer,
    stream_norm: Buffer,
    eps: Buffer,
    block: QsaBlock,
    residual: HcBlock,
    embedding: Buffer,
    fused: Buffer,
    projected: Buffer,
    streams: Buffer,
    logits: Buffer,
    argmax: Pipeline,
    best: Buffer,
    last_streams: Option<Buffer>,
}

fn norm_buffer(metal: &Metal, package: &Package, name: &str) -> Result<Buffer> {
    let weight = package.direct_weight(name)?;
    let buffer = metal.shared_buffer(weight.bytes.len())?;
    buffer.write_bytes(0, &weight.bytes)?;
    Ok(buffer)
}

impl Drafter {
    pub(super) fn new(metal: &Metal, package: &Package, eps: f32) -> Result<Self> {
        let source = package.prediction_expert_layer()?;
        let workspace = crate::package::ExpertRowWorkspace::new(source.row_bytes)?;
        let prefix = format!("layers.{LAYER}");
        let mut mlp =
            Qwen4Mlp::with_expert_workspace(metal, package, LAYER, 512, source, workspace)?;
        mlp.seed_residents(&(0..512).collect::<Vec<u32>>())?;
        let block = QsaBlock {
            attention_read: residual_reader(
                metal,
                package,
                &format!("{prefix}.attention_residual"),
                eps,
            )?,
            projection: QsaProjector::new(metal, package, LAYER)?,
            index: QsaIndex::new(metal, package, LAYER)?,
            attention: QsaAttention::new(metal, package, LAYER)?,
            mlp_read: residual_reader(metal, package, &format!("{prefix}.mlp_residual"), eps)?,
            mlp,
        };
        let eps_buffer = metal.shared_buffer(4)?;
        eps_buffer.write_bytes(0, &eps.to_le_bytes())?;
        Ok(Self {
            stage: metal.compile_msl_strict(SOURCE, "mtp_stage")?,
            combine: metal.compile_msl_strict(SOURCE, "mtp_combine")?,
            fusion: DenseBatch::new(metal, &package.direct_weight("prediction.eh_proj")?)?,
            fusion_scratch: DenseBatchScratch::new(metal, 4)?,
            embedding_norm: norm_buffer(metal, package, "prediction.enorm")?,
            stream_norm: norm_buffer(metal, package, "prediction.hnorm")?,
            eps: eps_buffer,
            block,
            residual: HcBlock::from_weights(
                metal,
                &package.direct_weight("prediction.residual.hc_norm")?,
                &package.direct_weight("prediction.residual.input_mix_weight_down")?,
                &package.direct_weight("prediction.residual.input_mix_weight_up")?,
                None,
                eps,
            )?,
            embedding: metal.shared_buffer(3 * WIDTH * 2)?,
            fused: metal.shared_buffer((STREAMS + 1) * 2 * WIDTH * 2)?,
            projected: metal.shared_buffer((STREAMS + 1) * WIDTH * 2)?,
            streams: metal.shared_buffer(STREAMS * WIDTH * 2)?,
            logits: metal.shared_buffer(VOCABULARY * 2)?,
            argmax: metal.compile_msl_strict(SOURCE, "mtp_argmax_blocks")?,
            best: metal.shared_buffer(VOCABULARY.div_ceil(4096) * 8)?,
            last_streams: None,
        })
    }
}

/// Where the committed target row for a draft step lives.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DraftRow {
    /// The row of the latest single-token step.
    Step,
    /// One row of the latest verified rows.
    Pair(usize),
    /// The drafter's own latest row, for a chained second proposal.
    Chain,
}

/// One draft row: a committed target row, the token after it, and its position.
#[derive(Clone, Copy, Debug)]
struct DraftInput {
    row: DraftRow,
    next_token: u32,
    position: usize,
}

/// Per-session speculation progress.
#[derive(Default)]
pub(super) struct Speculation {
    proposal: Option<Proposal>,
    cycles: u64,
    accepted: u64,
    chain_row: bool,
    // First-draft outcomes, newest in the low bit.
    window: u32,
    first_drafts: u64,
    engaged: bool,
    second_rejections: u32,
    outside_score: u32,
    // Exact sampling spreads over more tokens, where prefix misses cost drafts.
    full_head: bool,
}

/// Tokens proposed to follow `parent`.
struct Proposal {
    parent: u32,
    first: u32,
    second: Option<u32>,
}

impl Speculation {
    /// Depth policy from ds4: engage a second draft after eight straight first
    /// drafts, and leave at the first sign it stops paying.
    fn depth3(&mut self) -> bool {
        let recent = (self.window & 255).count_ones();
        if !self.engaged {
            self.engaged = recent >= 8 && self.first_drafts >= 8 && self.second_rejections == 0;
        } else if recent < 6 || self.second_rejections >= 2 {
            self.engaged = false;
        }
        self.engaged
    }

    /// Track text tokens beyond the prefix, which English reaches rarely while
    /// other scripts stay there, so only nearby hits widen the next drafts.
    /// Special tokens sit at the top of the vocabulary and say nothing about
    /// the script in use.
    fn note_token(&mut self, token: u32) {
        self.outside_score = if (DRAFT_PREFIX..FIRST_SPECIAL).contains(&(token as usize)) {
            (self.outside_score + OUTSIDE_HIT).min(OUTSIDE_LIMIT)
        } else {
            self.outside_score.saturating_sub(1)
        };
    }

    /// Long accepted runs pay for the full head, because a prefix miss would
    /// break the streak that enables a second draft, while weaker runs take the
    /// cheap head.
    fn draft_vocabulary(&mut self) -> usize {
        let wide = self.outside_score > OUTSIDE_HIT;
        if wide || self.full_head || (self.window & 255).count_ones() >= STRONG_WINDOW {
            VOCABULARY
        } else {
            DRAFT_PREFIX
        }
    }

    fn note_first(&mut self, accepted: bool) {
        self.window = (self.window << 1) | u32::from(accepted);
        self.first_drafts += 1;
    }

    fn note_second(&mut self, accepted: bool) {
        self.second_rejections = if accepted {
            0
        } else {
            self.second_rejections + 1
        };
    }
}

/// One speculative decode round. `accepted` tokens are committed after the
/// caller's token, and `selected` is the next token to feed.
pub(crate) struct SpeculativeStep {
    pub(crate) accepted: [Option<u32>; 2],
    pub(crate) selected: u32,
    pub(crate) frontier: usize,
}

/// Reduce block maxima from `mtp_argmax_blocks`.
pub(crate) fn best_token(blocks: &[u8]) -> Result<u32> {
    let (mut token, mut score) = (u32::MAX, f32::NEG_INFINITY);
    for block in blocks.as_chunks::<8>().0 {
        let value = f32::from_le_bytes([block[0], block[1], block[2], block[3]]);
        let id = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
        if value > score {
            (token, score) = (id, value);
        }
    }
    ensure!(
        (token as usize) < VOCABULARY,
        "draft logits have no finite maximum"
    );
    Ok(token)
}

impl Engine {
    /// Load the draft block from the package and keep it resident. Verified
    /// rows use other kernels, so their caches keep a distinct producer.
    pub fn enable_speculation(&mut self, package: &Package) -> Result<()> {
        if self.drafter.is_none() {
            self.drafter = Some(Drafter::new(&self.metal, package, self.config.eps)?);
            self.prepare_verifier()?;
            self.cache_producer_version = super::snapshot::SPECULATIVE_PRODUCER_VERSION;
        }
        Ok(())
    }

    pub fn speculation_enabled(&self) -> bool {
        self.drafter.is_some()
    }

    /// Verify cycles and accepted drafts on this session.
    pub fn speculation_counts(session: &Session) -> (u64, u64) {
        (session.speculation.cycles, session.speculation.accepted)
    }

    /// Commit `token` and any leading proposals that match the target's top
    /// tokens. A proposal needs no sampling once accepted, so sampled requests
    /// lean toward top tokens. With `exact`, a draw from the first verified row
    /// decides instead: the proposal survives with its target probability and
    /// any other draw replaces it, which leaves the sampling distribution
    /// unchanged. `room` bounds the tokens this round may commit.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn speculate_for_generation(
        &mut self,
        token: u32,
        mode: RoutingMode,
        session: &mut Session,
        history: &[u32],
        sampler: &mut Sampler,
        room: usize,
        stops: &[u32],
        exact: bool,
    ) -> Result<SpeculativeStep> {
        if session.draft.is_none() {
            self.start_draft(session)?;
        }
        let options = sampler.options();
        let exact = exact && options.temperature > 0.0;
        let device_top = options.temperature == 0.0 && options.presence_penalty == 0.0;
        let position = session.frontier()?;
        let usable = |proposed: u32| !stops.contains(&proposed);
        let proposal = session
            .speculation
            .proposal
            .take()
            .filter(|p| p.parent == token && room >= 2 && usable(p.first));
        let mut accepted = [None; 2];
        let (selected, rows) = if let Some(proposal) = proposal {
            let second = proposal.second.filter(|&second| {
                !exact && session.speculation.depth3() && room >= 3 && usable(second)
            });
            let verified: Vec<u32> = [token, proposal.first].into_iter().chain(second).collect();
            let output = self.verify_rows(&verified, mode, session)?;
            session.speculation.cycles += 1;
            let drawn = if exact {
                Some(self.sample_verified(0, output.tokens[0], history, sampler)?)
            } else {
                None
            };
            let first_ok = drawn.unwrap_or(output.tokens[0]) == proposal.first;
            let second_ok = first_ok && second.is_some_and(|s| output.tokens[1] == s);
            session.speculation.note_first(first_ok);
            if second.is_some() && first_ok {
                session.speculation.note_second(second_ok);
            }
            let kept = 1 + usize::from(first_ok) + usize::from(second_ok);
            if first_ok {
                session.speculation.accepted += 1;
                accepted[0] = Some(proposal.first);
            }
            if second_ok {
                session.speculation.accepted += 1;
                accepted[1] = second;
            }
            if kept < verified.len() {
                self.keep_verified_rows(kept, session)?;
            }
            let selected = if let Some(drawn) = drawn.filter(|_| kept == 1) {
                drawn
            } else if device_top {
                output.tokens[kept - 1]
            } else {
                let mut extended = history.to_vec();
                extended.extend(accepted.iter().flatten());
                self.sample_verified(kept - 1, output.tokens[kept - 1], &extended, sampler)?
            };
            // Each kept row pairs with the token after it.
            let mut rows = Vec::with_capacity(kept);
            for row in 0..kept {
                rows.push(DraftInput {
                    row: DraftRow::Pair(row),
                    next_token: verified
                        .get(row + 1)
                        .copied()
                        .filter(|_| row + 1 < kept)
                        .unwrap_or(selected),
                    position: position + row,
                });
            }
            (selected, rows)
        } else {
            let output = self
                .consume_for_generation(&[token], mode, session, history, Some(sampler), None)?
                .context("uncancellable decode did not complete")?;
            let selected = output.selected_id.context("decode selected no token")?;
            let rows = vec![DraftInput {
                row: DraftRow::Step,
                next_token: selected,
                position,
            }];
            (selected, rows)
        };
        session.speculation.note_token(selected);
        if room >= 2 && !stops.contains(&selected) {
            session.speculation.full_head = exact;
            let chain = !exact && session.speculation.depth3() && room >= 4;
            let (first, second) = self.draft_proposals(session, &rows, chain)?;
            session.speculation.proposal = Some(Proposal {
                parent: selected,
                first,
                second,
            });
        }
        Ok(SpeculativeStep {
            accepted,
            selected,
            frontier: session.frontier()?,
        })
    }

    /// Start empty draft state for a generation on this session.
    pub fn start_draft(&mut self, session: &mut Session) -> Result<()> {
        session.draft = Some(QsaState {
            kv: DeviceKvarnState::zero(&self.metal, self.max_context)?,
            index: DeviceQsaIndexState::zero(&self.metal, self.max_context)?,
        });
        Ok(())
    }

    fn draft_proposals(
        &mut self,
        session: &mut Session,
        rows: &[DraftInput],
        chain: bool,
    ) -> Result<(u32, Option<u32>)> {
        objc2::rc::autoreleasepool(|_| {
            if std::mem::take(&mut session.speculation.chain_row) {
                let state = session.draft.as_mut().context("draft state is absent")?;
                state.index.rewind_step()?;
                state.kv.rewind_verified_rows(1)?;
            }
            let vocabulary = session.speculation.draft_vocabulary();
            let first = self.draft_rows(session, rows, vocabulary)?;
            if !chain {
                return Ok((first, None));
            }
            // The chained row conditions on the drafter's own output stream,
            // and target rows replace it before the next proposal.
            let last = rows.last().context("draft has no rows")?;
            let input = DraftInput {
                row: DraftRow::Chain,
                next_token: first,
                position: last.position + 1,
            };
            let second = self.draft_rows(session, &[input], vocabulary)?;
            session.speculation.chain_row = true;
            Ok((first, Some(second)))
        })
    }

    fn draft_rows(
        &mut self,
        session: &mut Session,
        rows: &[DraftInput],
        vocabulary: usize,
    ) -> Result<u32> {
        ensure!(
            (1..=3).contains(&rows.len()),
            "draft covers one to three rows"
        );
        let mut embedding = vec![0u16; rows.len() * WIDTH];
        for (input, target) in rows.iter().zip(embedding.chunks_mut(WIDTH)) {
            self.embedding.lookup_into(&[input.next_token], target)?;
        }
        let drafter = self
            .drafter
            .as_mut()
            .context("speculation is not enabled")?;
        let state = session.draft.as_mut().context("draft state is absent")?;
        drafter
            .embedding
            .write_bytes(0, &super::bytes(&embedding))?;
        let status = &self.graph.status;
        status.reset()?;
        drafter.block.mlp.experts_mut().reset_gguf_status()?;
        let block_count = vocabulary.div_ceil(4096);
        let mut blocks = vec![0u8; block_count * 8];
        for (index, input) in rows.iter().enumerate() {
            // Per-step projection scratch is host written, so rows retire in turn.
            let mut stream = self.metal.stream()?;
            let chain = drafter.last_streams.clone();
            let (source, offset) = match input.row {
                DraftRow::Step => (self.step_streams.as_ref(), 0),
                DraftRow::Pair(row) => (self.prefill.pair_streams(), row * STREAMS * WIDTH * 2),
                DraftRow::Chain => (chain.as_ref(), 0),
            };
            let source = source.context("no target row is available to draft from")?;
            let batch = stream.batch()?;
            let bind = |buffer| Binding { buffer, offset: 0 };
            // SAFETY: One group owns each of the five fused rows, the sources
            // are retired target rows, and each stage reads stages ordered
            // before it.
            unsafe {
                batch.dispatch_1d(
                    &drafter.stage,
                    &[
                        Binding {
                            buffer: &drafter.embedding,
                            offset: index * WIDTH * 2,
                        },
                        Binding {
                            buffer: source,
                            offset,
                        },
                        bind(&drafter.embedding_norm),
                        bind(&drafter.stream_norm),
                        bind(&drafter.fused),
                        bind(&drafter.eps),
                    ],
                    (STREAMS + 1) * 256,
                    256,
                )?;
                drafter.fusion.encode_rows_into(
                    batch,
                    &drafter.fused,
                    &drafter.projected,
                    STREAMS + 1,
                    &drafter.fusion_scratch,
                )?;
                batch.dispatch_1d(
                    &drafter.combine,
                    &[bind(&drafter.projected), bind(&drafter.streams)],
                    STREAMS * WIDTH,
                    256,
                )?;
            }
            let input_streams = Residual {
                value: drafter.streams.clone(),
                pending: None,
            };
            let (residual, _) = encode_qsa_layer(
                &mut drafter.block,
                state,
                &mut stream,
                &input_streams,
                input.position,
                RoutingMode::Unbiased,
                false,
                &self.kv_encoder,
                status,
            )?;
            if index + 1 == rows.len() {
                let batch = stream.batch()?;
                // SAFETY: HC checks its extents, producers precede this
                // reader, and each block reduction owns one output element.
                unsafe {
                    let hidden = drafter.residual.encode_device(
                        batch,
                        &residual.value,
                        residual.pending(),
                    )?;
                    if vocabulary == VOCABULARY {
                        self.head
                            .encode_vocabulary(batch, &hidden.mixed, &drafter.logits)?;
                    } else {
                        self.head.encode_vocabulary_prefix(
                            batch,
                            &hidden.mixed,
                            &drafter.logits,
                            vocabulary,
                        )?;
                    }
                    batch.dispatch_1d_with_inline(
                        &drafter.argmax,
                        &[&drafter.logits, &drafter.best]
                            .map(|buffer| Binding { buffer, offset: 0 }),
                        &[&(vocabulary as u32).to_le_bytes()],
                        block_count * 32,
                        32,
                    )?;
                    drafter.last_streams = Some(hidden.updated);
                }
            }
            stream.spin().context("draft completion")?;
            status.check()?;
            state.index.publish_after_wait()?;
            state.kv.publish_after_wait()?;
        }
        drafter.best.read_bytes(0, &mut blocks)?;
        best_token(&blocks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outcomes(speculation: &mut Speculation, accepted: &[bool]) {
        for &value in accepted {
            speculation.note_first(value);
        }
    }

    #[test]
    fn second_draft_engages_only_after_eight_straight_first_drafts() {
        let mut speculation = Speculation::default();
        outcomes(&mut speculation, &[true; 7]);
        assert!(!speculation.depth3());
        outcomes(&mut speculation, &[true]);
        assert!(speculation.depth3());
    }

    #[test]
    fn second_draft_leaves_on_weak_first_drafts_or_two_rejections() {
        let mut weak = Speculation::default();
        outcomes(&mut weak, &[true; 8]);
        assert!(weak.depth3());
        outcomes(&mut weak, &[false, false, false]);
        assert!(!weak.depth3());

        let mut rejected = Speculation::default();
        outcomes(&mut rejected, &[true; 8]);
        assert!(rejected.depth3());
        rejected.note_second(false);
        assert!(rejected.depth3());
        rejected.note_second(false);
        assert!(!rejected.depth3());
    }

    #[test]
    fn one_token_beyond_the_prefix_keeps_the_prefix() {
        let mut speculation = Speculation::default();
        speculation.note_token(DRAFT_PREFIX as u32);
        assert_eq!(speculation.draft_vocabulary(), DRAFT_PREFIX);
    }

    #[test]
    fn nearby_tokens_beyond_the_prefix_widen_until_they_stop() {
        let mut speculation = Speculation::default();
        for _ in 0..4 {
            speculation.note_token(DRAFT_PREFIX as u32);
        }
        assert_eq!(speculation.draft_vocabulary(), VOCABULARY);
        for _ in 0..OUTSIDE_LIMIT {
            speculation.note_token(1);
        }
        assert_eq!(speculation.draft_vocabulary(), DRAFT_PREFIX);
    }

    #[test]
    fn strong_accepted_runs_score_the_full_vocabulary() {
        let mut speculation = Speculation::default();
        outcomes(&mut speculation, &[true; 6]);
        assert_eq!(speculation.draft_vocabulary(), DRAFT_PREFIX);
        outcomes(&mut speculation, &[true]);
        assert_eq!(speculation.draft_vocabulary(), VOCABULARY);
    }

    #[test]
    fn special_tokens_do_not_widen_drafts() {
        let mut speculation = Speculation::default();
        speculation.note_token(248_068);
        assert_eq!(speculation.draft_vocabulary(), DRAFT_PREFIX);
    }

    #[test]
    fn an_accepted_second_draft_clears_the_rejection_streak() {
        let mut speculation = Speculation::default();
        speculation.note_second(false);
        speculation.note_second(true);
        assert_eq!(speculation.second_rejections, 0);
    }

    #[test]
    fn block_maxima_pick_the_highest_block_and_reject_empty_logits() -> Result<()> {
        let block = |value: f32, id: u32| [value.to_le_bytes(), id.to_le_bytes()].concat();
        let blocks = [block(1.0, 7), block(3.0, 9000), block(2.0, 4100)].concat();
        assert_eq!(best_token(&blocks)?, 9000);
        assert!(best_token(&block(f32::NEG_INFINITY, u32::MAX)).is_err());
        Ok(())
    }
}
