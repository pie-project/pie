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

/// An i32 output is read i32, any float one f32. `sequence`: whether the lane
/// that writes it is a sequence's ([`is_sequence`]).
fn output_decl(
    output: &poem_ir::OutputDecl,
    sequence: bool,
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
        max_rows: u32::try_from(output_rows(output, sequence, limits)).unwrap_or(u32::MAX),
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
        // (an unbounded input is seated by its backend, which states the
        // seat as its most: until then a guest reads no bound)
        rows: input.rows.and_then(|rows| match rows {
            poem_ir::RowCount::Exact(n) => Some(RowCount::Exact(n)),
            poem_ir::RowCount::Multiple(n) => Some(RowCount::Multiple(n)),
            // (a padded input bounded: the guest reads both, its clips held
            // to its most by the input's name; one sized at its makers'
            // largest is bounded only where its deployment seats it)
            poem_ir::RowCount::MultipleUpTo {
                multiple,
                sized: true,
                ..
            } => Some(RowCount::Multiple(multiple)),
            poem_ir::RowCount::MultipleUpTo {
                multiple,
                most,
                sized: false,
            } => Some(RowCount::MultipleUpTo(pie::inferlet::model::MultipleUpTo {
                multiple,
                most,
            })),
            // A tiled input's driver reads what one fire of it seats; its
            // tiles are the model's meta's.
            // (one run of a clip read in runs bounds a pass at the run)
            poem_ir::RowCount::Most(n)
            | poem_ir::RowCount::Tiled { most: n, .. }
            | poem_ir::RowCount::Sized {
                most: n,
                of: Some(_),
            } => Some(RowCount::Most(n)),
            poem_ir::RowCount::PatchesPlus { rows, patches } => Some(RowCount::PatchesPlus(
                pie::inferlet::model::RowsPastPatches { rows, patches },
            )),
            // (its makers' largest refuses nothing: a deployment that seats
            // it states its seat as its `Most`; one that does not serves
            // what its rows hold, the guest reading no bound)
            poem_ir::RowCount::Unbounded | poem_ir::RowCount::Sized { of: None, .. } => None,
        }),
    }
}

impl pie::inferlet::model::Host for ProcessCtx {
    async fn name(&mut self) -> Result<String> {
        Ok(model::model().name().to_string())
    }

    async fn meta(&mut self) -> Result<String> {
        Ok(model::model().meta().to_string())
    }

    async fn adapters(&mut self) -> Result<Vec<String>> {
        let served = artifact::adapters::served();
        Ok(served.iter().map(|adapter| adapter.name.clone()).collect())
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
                .map(|output| output_decl(output, is_sequence(&lane), limits))
                .collect(),
        }))
    }

    async fn max_pass_rows(&mut self) -> Result<u32> {
        let limits = crate::engine::get_spec(0)?.limits;
        Ok(u32::try_from(limits.max_forward_tokens).unwrap_or(u32::MAX))
    }

    async fn max_pass_clips(&mut self) -> Result<u32> {
        // (the bound a pass's clips are refused past: `pass_media_fits`)
        let limits = crate::engine::get_spec(0)?.limits;
        Ok(u32::try_from(limits.max_clips).unwrap_or(u32::MAX))
    }

    async fn max_pass_voxels(
        &mut self,
        switches: Vec<(String, String)>,
    ) -> Result<std::result::Result<u32, String>> {
        // (the bound a pass's voxels are refused past: `admit_pass_voxels`)
        Ok(model::model().lane(&switches).map(|lane| {
            (lane.voxel_rows).map_or(0, |rows| u32::try_from(rows).unwrap_or(u32::MAX))
        }))
    }

    async fn cut_clip(
        &mut self,
        switches: Vec<(String, String)>,
        input: String,
        output: String,
        extent: (u32, u32, u32),
        made: u32,
    ) -> Result<std::result::Result<pie::inferlet::model::ClipCut, String>> {
        let model = model::model();
        Ok(model
            .cut_clip(&switches, &input, &output, extent.into(), made)
            .map(|(out, settled, pieces)| {
                let cells = |cells: poem_ir::reach::Cells| pie::inferlet::model::Cells {
                    start: cells.start.into(),
                    extent: cells.extent.into(),
                };
                pie::inferlet::model::ClipCut {
                    extent: out.into(),
                    settled,
                    pieces: (pieces.into_iter())
                        .map(|piece| pie::inferlet::model::ClipPiece {
                            read: cells(piece.read),
                            kept: cells(piece.kept),
                            at: piece.at.into(),
                        })
                        .collect(),
                }
            }))
    }

    async fn holds_pass(&mut self, read: u64, made: u64) -> Result<bool> {
        let room = model::model().eta_caps().pass_room;
        Ok(room.is_none_or(|room| room.holds(read, made)))
    }

    async fn max_picture_blocks(&mut self) -> Result<u32> {
        // Where no picture fits, one block: the cut refuses it by name.
        Ok(super::media::picture_blocks().unwrap_or(1))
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
            .map(|s| s.context)
            .filter(|&context| context != 0)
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

    async fn takes_rows_back(&mut self) -> Result<bool> {
        let model = model::model();
        Ok(if model.rs_caps().has_state() {
            crate::store::registry::all_for_model(0)
                .iter()
                .all(|stores| !stores.rs.lock().unwrap().folds_as_run())
        } else {
            !model
                .classes()
                .classes
                .iter()
                .any(|class| class.reads_state)
        })
    }
}

/// Whether a pass of `lane` lands its rows on a sequence, which binds where
/// they do: one that reads a kv cache, or embeds tokens over a recurrent
/// state. The engine's `max_readouts` counts those lanes' rows alone.
fn is_sequence(lane: &model::Lane) -> bool {
    lane.reads_kv || (lane.reads_state && lane.embeds)
}

/// The most rows one pass reads out of `output`: its layers for a lane's;
/// for readout rows, what the engine's `max_readouts` holds a `sequence`'s
/// lane to, and the plane the program carves at its readouts ceiling
/// (`max_plane_readouts`) any lane, where it carves one; else the fire's
/// tokens.
fn output_rows(
    output: &poem_ir::OutputDecl,
    sequence: bool,
    limits: crate::engine::SchedulerLimits,
) -> usize {
    let carves = limits.max_plane_readouts > 0;
    match output.axis {
        poem_ir::InputAxis::Lane => output.layers.max(1) as usize,
        _ if output.readout && (sequence || carves) => {
            [limits.max_readouts, limits.max_plane_readouts]
                .into_iter()
                .filter(|&bound| bound > 0)
                .fold(limits.max_forward_tokens, usize::min)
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
    /// A padded input its program bounds reaches
    /// the guest as both, not as its multiple alone.
    #[test]
    fn a_padded_input_bounded_reaches_the_guest_with_its_most() {
        use super::pie::inferlet::model::{MultipleUpTo, RowCount};
        let input = |rows| poem_ir::InputDecl {
            name: "latents".into(),
            axis: poem_ir::InputAxis::Voxel,
            width: 64,
            dtype: poem_ir::Dtype::F32,
            rows: Some(rows),
            grid: None,
            mask: 0,
            readers: Vec::new(),
        };
        let seen = super::input_decl(&input(poem_ir::RowCount::MultipleUpTo {
            multiple: 32,
            most: 16384,
            sized: false,
        }));
        assert!(
            matches!(
                seen.rows,
                Some(RowCount::MultipleUpTo(MultipleUpTo {
                    multiple: 32,
                    most: 16384
                }))
            ),
            "{:?}",
            seen.rows
        );
        // (one sized at its makers' largest, which nothing refuses past,
        // its multiple alone: a deployment seating it states its seat)
        let seen = super::input_decl(&input(poem_ir::RowCount::MultipleUpTo {
            multiple: 32,
            most: 16384,
            sized: true,
        }));
        assert!(
            matches!(seen.rows, Some(RowCount::Multiple(32))),
            "{:?}",
            seen.rows
        );
        let seen = super::input_decl(&input(poem_ir::RowCount::Multiple(32)));
        assert!(
            matches!(seen.rows, Some(RowCount::Multiple(32))),
            "{:?}",
            seen.rows
        );
    }

    #[test]
    fn a_prefill_chunk_stops_at_the_rows_the_engine_prefers() {
        let limits = |max_forward_tokens, prefill_rows| crate::engine::SchedulerLimits {
            max_readouts: 0,
            readout_store: 0,
            max_plane_readouts: 0,
            max_replayed_rows: 0,
            max_images: 0,
            max_patch_rows: 0,
            max_clips: 0,
            max_mask_bits: 0,
            shapes: None,
            max_forward_requests: 8,
            max_forward_tokens,
            max_page_refs: 64,
            max_context: 0,
            prefill_rows,
            beside_rows: 0,
            prefill_lanes: 0,
        };
        assert_eq!(super::prefill_budget(limits(10240, 0)), 10240);
        assert_eq!(super::prefill_budget(limits(10240, 2048)), 2048);
        assert_eq!(super::prefill_budget(limits(1024, 2048)), 1024);
    }

    /// A readout output reads out at most the plane its program carves at
    /// the readouts ceiling, where it carves one; where it carves none,
    /// every row of the fire (a DiT's velocity, a flow speaker's features),
    /// or, of a sequence's lane, the engine's readouts.
    #[test]
    fn a_readout_output_reads_out_its_plane_or_the_fire() {
        let limits = |max_plane_readouts| crate::engine::SchedulerLimits {
            max_readouts: 2048,
            readout_store: 0,
            max_plane_readouts,
            max_replayed_rows: 0,
            max_images: 0,
            max_patch_rows: 0,
            max_clips: 0,
            max_mask_bits: 0,
            shapes: None,
            max_forward_requests: 256,
            max_forward_tokens: 65_536,
            max_page_refs: 64,
            max_context: 0,
            prefill_rows: 0,
            beside_rows: 0,
            prefill_lanes: 0,
        };
        let output = poem_ir::OutputDecl {
            name: "velocity".to_string(),
            axis: poem_ir::InputAxis::Row,
            width: 128,
            dtype: poem_ir::Dtype::Bf16,
            layers: 0,
            readout: true,
            tail: 0,
            planes: Vec::new(),
        };
        assert_eq!(super::output_rows(&output, false, limits(0)), 65_536);
        assert_eq!(super::output_rows(&output, false, limits(2048)), 2048);
        assert_eq!(super::output_rows(&output, true, limits(0)), 2048);
        assert_eq!(super::output_rows(&output, true, limits(512)), 512);
    }

    #[test]
    fn a_prefill_chunk_keeps_the_budget_the_decoding_lanes_leave() {
        assert_eq!(super::prefill_share(8192, 256, 16), 7936);
        assert_eq!(super::prefill_share(8192, 1, 16), 8192);
        assert_eq!(super::prefill_share(1024, 4096, 16), 16);
    }
}
