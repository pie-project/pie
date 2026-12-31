//! Shared wire-frame backend dispatch used by both [`crate::loopback`] and
//! [`crate::remote`] transports so decode/encode errors and async-fire fault
//! synthesis follow one path.

use engine::error::Error;
use engine::wire::{
    Backend, FrameAck, FramePacket, ShardEvent, WireError, WireRequest, WireResponse,
};
use engine::{LostBy, StepDone, StepOutcome};

/// `call` of the shard's engine, a panic in it an error: the worker lives to
/// answer, where the other side of the wire waits with no deadline.
fn answered<T>(what: &str, call: impl FnOnce() -> T) -> engine::error::Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(call))
        .map_err(|_| Error::Invalid(format!("the shard's engine panicked in {what}")))
}

/// Executes a synchronous `WireRequest` decoded from `buf` against `backend`.
/// Returns `(response, opened_ok)` so remote servers can arm fatal-disconnect
/// watchdogs once `Open` succeeds.
pub(crate) fn dispatch_sync(backend: &mut dyn Backend, buf: &[u8]) -> (WireResponse, bool) {
    match rmp_serde::from_slice::<WireRequest>(buf) {
        Ok(WireRequest::Open(plan)) => {
            let res = answered("its load", || backend.open(*plan))
                .flatten()
                .map(Box::new)
                .map_err(WireError::from);
            let ok = res.is_ok();
            (WireResponse::Opened(res), ok)
        }
        Ok(WireRequest::Apply(mutations)) => (
            WireResponse::Applied(
                answered("an apply", || backend.apply(mutations))
                    .flatten()
                    .map_err(WireError::from),
            ),
            false,
        ),
        Ok(WireRequest::DrainEvents) => (
            WireResponse::Events(
                answered("a drain", || backend.drain_events()).unwrap_or_default(),
            ),
            false,
        ),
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
        Ok(packet) => answered("a fire", || backend.fire(packet))
            .flatten()
            .map_err(WireError::from),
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

/// Applies posted mutations no one waits on: a failure is the shard's
/// fault, since the work queued behind them assumed they held.
pub(crate) fn dispatch_posted_apply<F>(backend: &mut dyn Backend, buf: &[u8], mut emit: F)
where
    F: FnMut(ShardEvent),
{
    let failed = match rmp_serde::from_slice::<Vec<engine::wire::ShardMutation>>(buf) {
        Ok(mutations) => answered("a posted apply", || backend.apply(mutations))
            .flatten()
            .err()
            .map(|err| err.to_string()),
        Err(err) => Some(format!("posted apply decode failed: {err}")),
    };
    if let Some(reason) = failed {
        tracing::error!(%reason, "a posted apply failed");
        emit(ShardEvent::Fault(format!("posted apply failed: {reason}")));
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
    let fired = match answered("a posted fire", || backend.fire(packet)) {
        Ok(Ok(ack)) => ack,
        Ok(Err(err)) => {
            settle_failed(frame_id, &step_lanes, &err, &mut emit);
            return;
        }
        // What the engine holds after it is not to be fired on again.
        Err(panicked) => {
            settle_failed(frame_id, &step_lanes, &panicked, &mut emit);
            emit(ShardEvent::Fault(panicked.to_string()));
            return;
        }
    };
    // A refusal names lanes of the first step that did not fire: no one
    // waits on a posted fire's ticket, so that step and every one after it
    // settle here, the refused lanes by their own reason and the rest as
    // never run, or the runtime would wait on them for ever.
    if fired.steps.len() < step_lanes.len() {
        let at = fired.steps.len();
        for (step_idx, &lanes) in step_lanes.iter().enumerate().skip(at) {
            let mut outcome = StepOutcome::lost(
                lanes,
                LostBy::Request,
                format!(
                    "step {step_idx} of frame {} never ran: a lane before it was refused",
                    frame_id.0
                ),
            );
            if step_idx == at {
                for refusal in &fired.refused {
                    if let Some(lane) = outcome.faulted.iter_mut().find(|f| f.lane == refusal.lane)
                    {
                        *lane = refusal.clone();
                    }
                }
            }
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

/// Settles every step of a posted fire the backend failed: lanes it named
/// by their own faults, the whole step lost otherwise.
fn settle_failed<F>(frame_id: engine::FrameId, step_lanes: &[u32], err: &Error, emit: &mut F)
where
    F: FnMut(ShardEvent),
{
    {
        let reason = err.to_string();
        for (step_idx, &lanes) in step_lanes.iter().enumerate() {
            let outcome = match err {
                Error::Lanes(faults) => StepOutcome {
                    wrote: Vec::new(),
                    faulted: faults.clone(),
                    beam_common: Vec::new(),
                    next_tokens: Vec::new(),
                    outbound_cells: Vec::new(),
                    lost: None,
                },
                _ => StepOutcome::lost(lanes, LostBy::of(err), reason.clone()),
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

#[cfg(test)]
mod tests {
    use super::*;
    use engine::error::Result;
    use engine::wire::{ApplyAck, ShardFacts, ShardLoadPlan, ShardMutation, StepPacket};
    use engine::{FireTicket, FrameId, LaneFault};

    /// Fires the first step of a frame and refuses lane 1 of the second.
    struct Refusing;
    impl Backend for Refusing {
        fn kind(&self) -> &str {
            "cpu"
        }
        fn open(&mut self, _plan: ShardLoadPlan) -> Result<ShardFacts> {
            Err(Error::unsupported("cpu", "refusing_open"))
        }
        fn apply(&mut self, _mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
            Ok(ApplyAck::default())
        }
        fn fire(&mut self, p: FramePacket) -> Result<FrameAck> {
            Ok(FrameAck {
                frame_id: p.frame_id,
                steps: vec![FireTicket::default()],
                refused: vec![LaneFault {
                    lane: 1,
                    instance: None,
                    reason: "no room".into(),
                }],
                live_tallies: Vec::new(),
            })
        }
    }

    /// Panics in every fire.
    struct Panicking;
    impl Backend for Panicking {
        fn kind(&self) -> &str {
            "cpu"
        }
        fn open(&mut self, _plan: ShardLoadPlan) -> Result<ShardFacts> {
            Err(Error::unsupported("cpu", "panicking_open"))
        }
        fn apply(&mut self, _mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
            Ok(ApplyAck::default())
        }
        fn fire(&mut self, _p: FramePacket) -> Result<FrameAck> {
            panic!("a fire that panics")
        }
    }

    /// A posted fire's panic settles its steps and faults the shard: no one
    /// waits on a posted fire's answer, only on its steps.
    #[test]
    fn a_posted_fire_that_panics_settles_its_steps() {
        let packet = FramePacket {
            frame_id: FrameId(7),
            wave_slot: Default::default(),
            steps: vec![step(2), step(1)],
            barrier: false,
            cleared: engine::fire::TOP_RUNG,
        };
        let buf = rmp_serde::to_vec(&packet).unwrap();
        let (mut settled, mut faults) = (0, 0);
        dispatch_async_fire(&mut Panicking, &buf, |ev| match ev {
            ShardEvent::StepSettled { .. } => settled += 1,
            ShardEvent::Fault(_) => faults += 1,
            _ => {}
        });
        assert_eq!((settled, faults), (2, 1));
    }

    fn step(lanes: usize) -> StepPacket {
        let step = engine::Step {
            lanes: vec![Default::default(); lanes],
            ..engine::Step::default()
        };
        StepPacket {
            control: engine::wire::ControlPlan::Inline(Default::default()),
            step,
            inbound_cells: Vec::new(),
        }
    }

    #[test]
    fn a_posted_fire_settles_the_steps_a_refusal_kept_from_running() {
        let packet = FramePacket {
            frame_id: FrameId(7),
            wave_slot: Default::default(),
            steps: vec![step(2), step(3), step(2)],
            barrier: false,
            cleared: engine::fire::TOP_RUNG,
        };
        let buf = rmp_serde::to_vec(&packet).unwrap();
        let mut settled = Vec::new();
        dispatch_async_fire(&mut Refusing, &buf, |ev| {
            if let ShardEvent::StepSettled { done, outcome, .. } = ev {
                settled.push((done.step, outcome.faulted));
            }
        });
        // The fired step settles where it lands; the two after it here.
        assert_eq!(
            settled.iter().map(|(s, _)| *s).collect::<Vec<_>>(),
            vec![1, 2]
        );
        let refused = &settled[0].1;
        assert_eq!(refused.len(), 3, "every lane of the refused step faults");
        assert_eq!(
            refused[1].reason, "no room",
            "the refused lane by its own reason"
        );
        assert!(refused[0].reason.contains("never ran"));
        assert_eq!(settled[1].1.len(), 2);
    }
}
