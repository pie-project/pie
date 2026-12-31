use std::sync::Arc;

use anyhow::Result;
use eta_ir::registry::GeometryClass;

use ::engine::program::BindExtents;
use ::engine::{ChannelRegistration, ProgramRegistration};

use crate::engine::{BoundInstance, ChannelEndpoint, ChannelValue, EngineId, InstanceBindingPlan};

use super::worker::PageClone;
use super::{ProcessId, scheduler_handle};

fn seeds_in_declaration_order(
    channel_ids: &[::engine::ChannelId],
    seed_values: Vec<ChannelValue>,
) -> Result<Vec<::engine::channel::ChannelSeed>> {
    seed_values
        .into_iter()
        .map(|value| {
            let at = channel_ids
                .iter()
                .position(|id| *id == value.channel)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "a seed names channel {} and this instance binds {:?}",
                        value.channel,
                        channel_ids
                    )
                })?;
            Ok(::engine::channel::ChannelSeed {
                channel: u32::try_from(at).unwrap_or(u32::MAX),
                bytes: value.bytes,
            })
        })
        .collect()
}

#[allow(
    clippy::too_many_arguments,
    reason = "the one item that crosses to the scheduler"
)]
pub(crate) async fn register_channels_bind_classified(
    engine_idx: EngineId,
    pipeline_id: Option<ProcessId>,
    plans: Vec<ChannelRegistration>,
    program: ProgramRegistration,
    channel_ids: Vec<::engine::ChannelId>,
    seed_values: Vec<ChannelValue>,
    geometry_class: GeometryClass,
    extents: BindExtents,
    device_resolved: eta_ir::registry::PortMask,
    float: bool,
) -> Result<(
    Vec<Arc<ChannelEndpoint>>,
    BoundInstance,
    super::worker::SchedulerHandle,
)> {
    // A program needing a host op the engine does not serve is refused here,
    // before anything is registered or any step submitted.
    crate::engine::backend::refuse_unserved_host_ops(engine_idx, &program.launch)?;
    let handle = scheduler_handle(engine_idx)?;
    let table = waker::WakerTable::global();
    let pacing_wait_id = table.alloc();
    let seeds = match seeds_in_declaration_order(&channel_ids, seed_values) {
        Ok(seeds) => seeds,
        Err(error) => {
            table.free(pacing_wait_id);
            return Err(error);
        }
    };
    let mut bind = InstanceBindingPlan::new(
        engine_idx,
        pacing_wait_id,
        ::engine::ProgramId(0),
        channel_ids,
        seeds,
        geometry_class,
        extents,
        device_resolved,
    );
    bind.float = float;
    match handle
        .register_channels_bind(pipeline_id, plans, program, bind)
        .await
    {
        Ok((channels, bound)) => {
            let closer_handle = handle.clone();
            let closer: crate::engine::ChannelCloser =
                Arc::new(move |channel_id| closer_handle.close_channel(channel_id));
            let endpoints = channels
                .into_iter()
                .map(|channel| {
                    Arc::new(ChannelEndpoint::new(channel).with_closer(Arc::clone(&closer)))
                })
                .collect();
            Ok((endpoints, bound, handle))
        }
        Err(error) => {
            table.free(pacing_wait_id);
            Err(error)
        }
    }
}

pub(crate) fn close_channels(engine_idx: EngineId, ids: Vec<::engine::ChannelId>) -> Result<()> {
    scheduler_handle(engine_idx)?.close_channels(ids)
}

pub(crate) fn clone_pages_tracked(
    engine_idx: EngineId,
    kind: ::engine::wire::PageKind,
    pairs: Vec<(u32, u32)>,
) -> Result<super::ControlCompletion> {
    scheduler_handle(engine_idx)?.copy_tracked(PageClone { kind, pairs })
}
