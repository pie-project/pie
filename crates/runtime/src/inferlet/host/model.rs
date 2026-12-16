use crate::inferlet::ProcessCtx;
use crate::inferlet::host::pie;
use crate::model;
use anyhow::Result;

fn axis(axis: poem_ir::InputAxis) -> pie::inferlet::model::InputAxis {
    use pie::inferlet::model::InputAxis;
    match axis {
        poem_ir::InputAxis::Lane => InputAxis::Lane,
        poem_ir::InputAxis::Row => InputAxis::Row,
        poem_ir::InputAxis::Voxel => InputAxis::Voxel,
    }
}

/// An i32 output is read i32, any float one f32.
fn output_decl(
    output: &poem_ir::OutputDecl,
    limits: crate::engine::SchedulerLimits,
) -> pie::inferlet::model::OutputDecl {
    pie::inferlet::model::OutputDecl {
        name: output.name.clone(),
        axis: axis(output.axis),
        width: output.width,
        dtype: match output.dtype {
            poem_ir::Dtype::I32 => pie::inferlet::types::Dtype::I32,
            _ => pie::inferlet::types::Dtype::F32,
        },
        layers: output.layers,
        max_rows: u32::try_from(output_rows(output, limits)).unwrap_or(u32::MAX),
        readout: output.readout,
        planes: output.planes.clone(),
    }
}

/// An i32 input is fed i32, any float one f32.
pub(crate) fn input_decl(input: &poem_ir::InputDecl) -> pie::inferlet::model::InputDecl {
    use pie::inferlet::model::RowCount;
    pie::inferlet::model::InputDecl {
        name: input.name.clone(),
        axis: axis(input.axis),
        width: input.width,
        dtype: match input.dtype {
            poem_ir::Dtype::I32 => pie::inferlet::types::Dtype::I32,
            _ => pie::inferlet::types::Dtype::F32,
        },
        rows: input.rows.map(|rows| match rows {
            poem_ir::RowCount::Exact(n) => RowCount::Exact(n),
            poem_ir::RowCount::Multiple(n) => RowCount::Multiple(n),
        }),
    }
}

impl pie::inferlet::model::Host for ProcessCtx {
    async fn name(&mut self) -> Result<String> {
        Ok(model::model().name().to_string())
    }

    async fn architecture(&mut self) -> Result<String> {
        Ok(model::model().arch().to_string())
    }

    async fn draft_block(&mut self) -> Result<Option<pie::inferlet::model::BlockDrafter>> {
        let caps = model::model().eta_caps();
        Ok(
            (caps.draft_block > 0).then_some(pie::inferlet::model::BlockDrafter {
                rows: caps.draft_block,
                mask_token: caps.draft_mask_token,
                proposals_from: caps.draft_proposals_from,
            }),
        )
    }

    async fn draft_depth(&mut self) -> Result<u32> {
        Ok(model::model().facts().draft_depth.unwrap_or(0))
    }

    async fn switches(&mut self) -> Result<Vec<pie::inferlet::model::SwitchDecl>> {
        Ok(model::model()
            .facts()
            .switches
            .iter()
            .map(|decl| pie::inferlet::model::SwitchDecl {
                name: decl.name.clone(),
                values: decl.values.clone(),
            })
            .collect())
    }

    async fn lane(
        &mut self,
        switches: Vec<(String, String)>,
    ) -> Result<std::result::Result<pie::inferlet::model::LaneDecl, String>> {
        let model = model::model();
        let limits = crate::engine::get_spec(0)?.limits;
        let lane = match model.lane(&switches) {
            Ok(lane) => lane,
            Err(error) => return Ok(Err(error)),
        };
        Ok(Ok(pie::inferlet::model::LaneDecl {
            inputs: lane
                .inputs
                .iter()
                .map(|&id| input_decl(&model.inputs()[id as usize]))
                .collect(),
            state: lane.reads_kv || lane.reads_state,
            embeds: lane.embeds,
            outputs: lane
                .outputs
                .iter()
                .map(|output| output_decl(output, limits))
                .collect(),
        }))
    }

    async fn latent(&mut self) -> Result<Option<pie::inferlet::model::LatentSpace>> {
        Ok(model::model().generative().and_then(|g| g.latent).map(|l| {
            pie::inferlet::model::LatentSpace {
                channels: l.channels,
                spatial_compression: l.spatial_compression,
                temporal_compression: l.temporal_compression,
                first_frames: l.first_frames,
            }
        }))
    }

    async fn conditions(&mut self) -> Result<Vec<pie::inferlet::model::Condition>> {
        use pie::inferlet::model::{Condition, Encoding};
        let stated = model::model().generative().map(|g| g.conditions.clone());
        Ok((stated.unwrap_or_default().into_iter())
            .map(|(input, condition)| Condition {
                input,
                blocks: (condition.blocks.into_iter())
                    .map(|block| {
                        (block.into_iter())
                            .map(|encoding| Encoding {
                                reading: encoding.reading,
                                tokenizer: encoding.tokenizer,
                                output: encoding.output,
                                tokens: encoding.tokens,
                                end_row: encoding.rows == poem::generative::Rows::End,
                            })
                            .collect()
                    })
                    .collect(),
                width: condition.width,
            })
            .collect())
    }

    async fn schedule(&mut self) -> Result<Option<pie::inferlet::model::ScheduleFact>> {
        use pie::inferlet::model::ScheduleKind;
        Ok(model::model()
            .generative()
            .and_then(|g| g.schedule.as_ref())
            .map(|s| pie::inferlet::model::ScheduleFact {
                kind: match s.kind {
                    poem::generative::ScheduleKind::Flow => ScheduleKind::Flow,
                    poem::generative::ScheduleKind::Epsilon => ScheduleKind::Epsilon,
                    poem::generative::ScheduleKind::V => ScheduleKind::V,
                },
                shift: s.shift,
                train_steps: s.train_steps,
                boundary: s.boundary,
                pinned_sigmas: s.pinned_sigmas.clone(),
                stream_shifts: s
                    .stream_shifts
                    .iter()
                    .map(|(stream, shift)| pie::inferlet::model::StreamShift {
                        lane: stream.clone(),
                        shift: *shift,
                    })
                    .collect(),
            }))
    }

    async fn max_pass_rows(&mut self) -> Result<u32> {
        let limits = crate::engine::get_spec(0)?.limits;
        Ok(u32::try_from(limits.max_forward_tokens).unwrap_or(u32::MAX))
    }

    async fn output_vocab_size(&mut self) -> Result<u32> {
        Ok(model::model().vocab_size())
    }

    async fn kv_page_size(&mut self) -> Result<u32> {
        Ok(model::model().kv_page_size())
    }

    async fn max_sequence_tokens(&mut self) -> Result<u32> {
        let tokens = crate::store::registry::all_for_model(0)
            .iter()
            .filter(|s| s.context_pages != 0)
            .map(|s| s.context_pages.saturating_mul(u64::from(s.kv_page_size)))
            .min()
            .unwrap_or(0);
        Ok(u32::try_from(tokens).unwrap_or(u32::MAX))
    }

    async fn frame_size(&mut self) -> Result<u32> {
        Ok(crate::scheduler::configured_frame_size() as u32)
    }

    async fn channel_capacity(&mut self) -> Result<u32> {
        Ok(crate::scheduler::channel_capacity() as u32)
    }

    async fn frames_in_flight(&mut self) -> Result<u32> {
        Ok(crate::scheduler::configured_dispatch_depth().max(1) as u32)
    }

    async fn run_ahead_window(&mut self) -> Result<u32> {
        Ok(crate::scheduler::run_ahead_window() as u32)
    }

    async fn rs_state_size(&mut self) -> Result<u64> {
        Ok(model::model().rs_caps().state_size)
    }
}

/// The most rows one pass reads out of `output`: its layers for a lane's,
/// the readout ceiling for readout rows, else the fire's tokens.
fn output_rows(output: &poem_ir::OutputDecl, limits: crate::engine::SchedulerLimits) -> usize {
    match output.axis {
        poem_ir::InputAxis::Lane => output.layers.max(1) as usize,
        _ if output.readout && limits.max_readouts > 0 => {
            limits.max_readouts.min(limits.max_forward_tokens)
        }
        _ => limits.max_forward_tokens,
    }
}

/// The rows a prefill chunk may take: the fire's token budget, or fewer when
/// the engine prefers it (Metal, while the Neural Engine shares a fire only
/// up to its rows).
pub(crate) fn prefill_budget(limits: crate::engine::SchedulerLimits) -> usize {
    match limits.prefill_rows {
        0 => limits.max_forward_tokens,
        rows => rows.min(limits.max_forward_tokens),
    }
}

/// A step spends one row on each other live lane's decode, so the fires a
/// prefill is cut into get the rest of the forward budget.
pub(crate) fn prefill_share(budget: usize, live: usize, page: usize) -> u32 {
    let page = page.max(1);
    let share = budget.saturating_sub(live.saturating_sub(1)) / page * page;
    share.clamp(page.min(budget.max(1)), budget.max(1)) as u32
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_prefill_chunk_stops_at_the_rows_the_engine_prefers() {
        let limits = |max_forward_tokens, prefill_rows| crate::engine::SchedulerLimits {
            max_readouts: 0,
            readout_store: 0,
            max_replayed_rows: 0,
            max_images: 0,
            max_patch_rows: 0,
            max_clips: 0,
            max_voxel_rows: 0,
            shapes: None,
            max_forward_requests: 8,
            max_forward_tokens,
            max_page_refs: 64,
            max_context: 0,
            prefill_rows,
            prefill_lanes: 0,
        };
        assert_eq!(super::prefill_budget(limits(10240, 0)), 10240);
        assert_eq!(super::prefill_budget(limits(10240, 2048)), 2048);
        assert_eq!(super::prefill_budget(limits(1024, 2048)), 1024);
    }

    #[test]
    fn a_prefill_chunk_keeps_the_budget_the_decoding_lanes_leave() {
        assert_eq!(super::prefill_share(8192, 256, 16), 7936);
        assert_eq!(super::prefill_share(8192, 1, 16), 8192);
        assert_eq!(super::prefill_share(1024, 4096, 16), 16);
    }
}
