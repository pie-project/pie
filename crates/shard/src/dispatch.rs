//! Shared wire-frame backend dispatch used by both [`crate::loopback`] and
//! [`crate::remote`] transports so decode/encode errors and async-fire fault
//! synthesis follow one path.

use engine::error::Error;
use engine::wire::{
    Backend, FrameAck, FramePacket, ShardEvent, WireError, WireRequest, WireResponse,
};
use engine::{StepDone, StepOutcome};

/// Executes a synchronous `WireRequest` decoded from `buf` against `backend`.
/// Returns `(response, opened_ok)` so remote servers can arm fatal-disconnect
/// watchdogs once `Open` succeeds.
pub(crate) fn dispatch_sync(backend: &mut dyn Backend, buf: &[u8]) -> (WireResponse, bool) {
    match rmp_serde::from_slice::<WireRequest>(buf) {
        Ok(WireRequest::Open(plan)) => {
            let res = backend.open(*plan).map(Box::new).map_err(WireError::from);
            let ok = res.is_ok();
            (WireResponse::Opened(res), ok)
        }
        Ok(WireRequest::Apply(mutations)) => (
            WireResponse::Applied(backend.apply(mutations).map_err(WireError::from)),
            false,
        ),
        Ok(WireRequest::DrainEvents) => (WireResponse::Events(backend.drain_events()), false),
        Err(err) => (
            WireResponse::Applied(Err(WireError::Invalid(format!(
                "shard wire decode failed: {err}"
            )))),
            false,
        ),
    }
}

/// Executes a synchronous `FramePacket` fire decoded from `buf`.
pub(crate) fn dispatch_sync_fire(
    backend: &mut dyn Backend,
    buf: &[u8],
) -> std::result::Result<FrameAck, WireError> {
    match rmp_serde::from_slice::<FramePacket>(buf) {
        Ok(packet) => backend.fire(packet).map_err(WireError::from),
        Err(err) => Err(WireError::Invalid(format!(
            "shard fire decode failed: {err}"
        ))),
    }
}

/// Encodes a `SyncFire` reply, falling back to an encoded `WireError::Invalid`
/// instead of an empty buffer if encoding ever fails.
pub(crate) fn encode_sync_fire_reply(
    res: &std::result::Result<FrameAck, WireError>,
    out: &mut Vec<u8>,
) {
    out.clear();
    if let Err(err) = rmp_serde::encode::write(out, res) {
        out.clear();
        let fallback: std::result::Result<FrameAck, WireError> = Err(WireError::Invalid(format!(
            "shard fire encode failed: {err}"
        )));
        let _ = rmp_serde::encode::write(out, &fallback);
    }
}

/// Executes an asynchronous pipelined `FramePacket` fire, synthesizing
/// `StepSettled` faults on backend error and `ShardEvent::Fault` on decode error.
pub(crate) fn dispatch_async_fire<F>(backend: &mut dyn Backend, buf: &[u8], mut emit: F)
where
    F: FnMut(ShardEvent),
{
    let packet = match rmp_serde::from_slice::<FramePacket>(buf) {
        Ok(packet) => packet,
        Err(err) => {
            tracing::error!(%err, "async fire decode failed");
            emit(ShardEvent::Fault(format!(
                "shard async fire decode failed: {err}"
            )));
            return;
        }
    };
    let frame_id = packet.frame_id;
    let step_lanes: Vec<u32> = packet
        .steps
        .iter()
        .map(|s| u32::try_from(s.step.lanes.len()).unwrap_or(u32::MAX))
        .collect();
    if let Err(err) = backend.fire(packet) {
        let reason = err.to_string();
        for (step_idx, lanes) in step_lanes.into_iter().enumerate() {
            let outcome = match &err {
                Error::Lanes(faults) => StepOutcome {
                    wrote: Vec::new(),
                    faulted: faults.clone(),
                    beam_common: Vec::new(),
                },
                _ => StepOutcome::lost(lanes, reason.clone()),
            };
            emit(ShardEvent::StepSettled {
                done: StepDone {
                    frame: frame_id,
                    step: u32::try_from(step_idx).unwrap_or(u32::MAX),
                },
                outcome,
                outbound_cells: Vec::new(),
                outbound_drained: false,
            });
        }
    }
}
