use super::*;
use crate::scheduler::worker::tests::PanickingEngine;
use ::engine::ChannelId;
use eta_ir::container::HostRole;
use std::sync::atomic::{AtomicBool, Ordering};

#[test]
fn mixed_close_batch_releases_device_channel() {
    let (host, device) = (ChannelId(1), ChannelId(2));
    let released = Arc::new(AtomicBool::new(false));
    let backend = PanickingEngine {
        closes: Some((device, Arc::clone(&released))),
    };
    let mut engine = Some(crate::engine::backend::wrap_test_engine(backend));
    let mut channels = ChannelJoin::new();
    let engine_id = usize::MAX;
    let mut host_channel = RegisteredChannel::new(engine_id, host, 4, 1, 0, 0);
    host_channel.engine_registered = false;
    channels.insert(host_channel, HostRole::Writer);
    channels.insert(
        RegisteredChannel::new(engine_id, device, 4, 1, 0, 0),
        HostRole::None,
    );
    Lane::execute_control(
        engine_id,
        &mut engine,
        &mut channels,
        QueuedItem::CloseChannels {
            ids: vec![host, device],
        },
        false,
    );
    assert!(released.load(Ordering::Relaxed));
    assert!(channels.is_empty());
}

/// Has a step in flight from each submit on, and tells its landing only as
/// its caller waits for the device; or is `lost`, and tells none.
struct ToldWhenDrained {
    lost: bool,
    flying: Vec<::engine::StepDone>,
    sink: Option<::engine::CompletionSink>,
}

impl ::engine::Engine for ToldWhenDrained {
    fn committed_covers(&self) -> &'static [&'static str] {
        &[]
    }

    fn measured_at_load(&self) -> Vec<String> {
        Vec::new()
    }

    fn skips_measuring(&self) -> bool {
        false
    }

    fn kind(&self) -> &'static str {
        "told-when-drained"
    }

    fn load(&mut self, _request: ::engine::LoadRequest) -> ::engine::Result<::engine::Loaded> {
        Err(::engine::Error::Load("no model".into()))
    }

    fn submit(
        &mut self,
        _frame: &::engine::FrameSubmission,
    ) -> ::engine::Result<::engine::FrameTicket> {
        let frame = ::engine::FrameId(7);
        self.flying.push(::engine::StepDone { frame, step: 0 });
        let steps = vec![::engine::FireTicket::default()];
        Ok(::engine::FrameTicket::of(frame, steps, None))
    }

    fn settle_frame(&mut self, _ticket: &mut ::engine::FrameTicket) -> ::engine::Result<()> {
        Ok(())
    }

    fn await_device(&mut self) -> ::engine::Result<()> {
        if self.lost {
            return Err(::engine::Error::Device("lost".into()));
        }
        for at in self.flying.drain(..) {
            self.sink.as_ref().expect("a sink")(at, ::engine::StepOutcome::default());
        }
        Ok(())
    }

    fn completion(&mut self) -> Option<&mut dyn ::engine::Completion> {
        Some(self)
    }
}

impl ::engine::Completion for ToldWhenDrained {
    fn on_complete(&mut self, sink: ::engine::CompletionSink) {
        self.sink = Some(sink);
    }

    fn asynchronous(&self) -> bool {
        true
    }
}

/// A launch the engine took and the runtime then fails (here at a channel's
/// take) waits for what it sent, whose landing only this thread's wait for the
/// device brings out; and never for ever: a device lost ends the wait.
#[test]
fn a_launch_failed_past_its_submit_never_waits_for_ever() {
    for lost in [false, true] {
        let (answers, answer) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut engine = crate::engine::backend::wrap_test_engine(ToldWhenDrained {
                lost,
                flying: Vec::new(),
                sink: None,
            });
            let (_launch, launch) = crate::rt::channel::unbounded();
            let (_control, control) = crate::rt::channel::unbounded();
            let (told, landed) = crate::rt::channel::unbounded();
            engine.on_complete(Arc::new(move |at: ::engine::StepDone, outcome| {
                let (frame, step) = (at.frame, at.step);
                let _ = told.send(LaneRequest::Landed {
                    frame,
                    step,
                    outcome,
                });
            }));
            // (the engine holds no channel: the take after the submit fails)
            let (instance, read) = (::engine::InstanceId(1), ChannelId(3));
            let mut channels = ChannelJoin::new();
            channels.insert(
                RegisteredChannel::new(usize::MAX, read, 4, 1, 0, 0),
                HostRole::Reader,
            );
            channels.bind(instance, vec![read]);
            let step = crate::engine::StepFire {
                submission: ::engine::Step {
                    lanes: vec![::engine::Lane::default()],
                    attachments: vec![::engine::Attachment {
                        lane: 0,
                        lanes: 1,
                        instance,
                        adapter_only: false,
                        scratch: ::engine::ScratchPlace::None,
                    }],
                    ..::engine::Step::default()
                },
                terminal_cells: Vec::new(),
                completions: Vec::new(),
                member_lanes: vec![0, 1],
                instances: vec![instance],
                fire_stamps: Vec::new(),
                pipelines: Vec::new(),
                lane_sets: Vec::new(),
                shapes: None,
            };
            let mut in_flight = HashMap::new();
            let fired = Lane::fire_frame(
                usize::MAX,
                &mut engine,
                &channels,
                &mut crate::engine::FrameFire {
                    steps: vec![step],
                    cleared: 1,
                    wave_slot: 0,
                },
                &Queues {
                    launch,
                    control,
                    landed,
                },
                &mut None,
                &crate::engine::CompletionBroker::new(),
                &crate::engine::completion::FrameSettlements::new(0),
                &InlineFaults::default(),
                &mut in_flight,
                &mut Vec::new(),
            );
            let _ = answers.send((fired.err(), in_flight.len()));
        });
        let answer = answer.recv_timeout(std::time::Duration::from_secs(20));
        let (why, in_flight) = answer.expect("answered, not left waiting");
        let why = why.expect("the take fails the launch");
        assert!(why.starts_with("channel take: "), "{why}");
        assert_eq!(in_flight, 0, "nothing is left owed a landing");
    }
}
