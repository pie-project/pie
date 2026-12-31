//! A lane the engine refuses while it stages a step fails its own request,
//! by the engine's reason; the step goes to the engine again at once without
//! it, and the requests beside it land.

use super::*;
use crate::engine::completion::{
    CellPtr, TERMINAL_OUTCOME_FAILED, TERMINAL_OUTCOME_SUCCESS, TerminalCell,
};

const WHY: &str = "past what a fire keeps for them";

/// Refuses the lane of a step's that brings the most tokens past two, and
/// keeps the tokens of each lane it was asked to fire.
struct RefusingEngine(Arc<Mutex<Vec<Vec<Vec<u32>>>>>);

impl ::engine::Engine for RefusingEngine {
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
        "refusing"
    }

    fn load(&mut self, _request: ::engine::LoadRequest) -> ::engine::Result<::engine::Loaded> {
        Err(::engine::Error::Load("no model".into()))
    }

    fn submit(
        &mut self,
        frame: &::engine::FrameSubmission,
    ) -> ::engine::Result<::engine::FrameTicket> {
        let lanes = &frame.steps[0].lanes;
        let tokens: Vec<Vec<u32>> = lanes.iter().map(|lane| lane.tokens.clone()).collect();
        self.0.lock().unwrap().push(tokens);
        let most = (0u32..)
            .zip(lanes)
            .max_by_key(|(_, lane)| lane.tokens.len());
        match most {
            Some((at, lane)) if lane.tokens.len() > 2 => {
                Err(::engine::Error::request_lane(at, WHY))
            }
            _ => Ok(::engine::FrameTicket {
                steps: vec![::engine::FireTicket::default()],
                ..::engine::FrameTicket::default()
            }),
        }
    }

    fn settle_frame(&mut self, _ticket: &mut ::engine::FrameTicket) -> ::engine::Result<()> {
        Ok(())
    }
}

#[test]
fn a_lane_refused_as_its_step_is_staged_leaves_the_others_to_fire() {
    let asked = Arc::new(Mutex::new(Vec::new()));
    let engine = RefusingEngine(Arc::clone(&asked));
    let mut lane = Lane::spawn(
        0,
        Some(crate::engine::backend::wrap_test_engine(engine)),
        Arc::new(SchedulerStats::default()),
    );
    let brought = [vec![5], vec![9, 9, 9], vec![7]];
    let cells: Vec<CellPtr> = (brought.iter())
        .map(|_| CellPtr(Arc::new(TerminalCell::pending())))
        .collect();
    let completions: Vec<_> = (1..=3)
        .map(|id| crate::engine::WorkItemCompletion::new(id, 0))
        .collect();
    let step = crate::engine::StepFire {
        submission: ::engine::Step {
            lanes: (brought.iter())
                .map(|tokens| ::engine::Lane {
                    tokens: tokens.clone(),
                    ..::engine::Lane::default()
                })
                .collect(),
            ..::engine::Step::default()
        },
        terminal_cells: cells.clone(),
        completions: completions.clone(),
        member_lanes: vec![0, 1, 2, 3],
        instances: (1..=3).map(::engine::InstanceId).collect(),
        fire_stamps: Vec::new(),
        pipelines: Vec::new(),
        lane_sets: Vec::new(),
        shapes: None,
    };
    let frame = crate::engine::FrameFire {
        steps: vec![step],
        cleared: 4,
        wave_slot: 0,
    };
    let answer = lane.fire(frame, false);
    let answer = crate::rt::block_on(async {
        crate::rt::time::timeout(Duration::from_secs(10), answer).await
    });
    let answer = answer.expect("answered in time").expect("answered");
    assert!(answer.is_ok(), "the frame fires without the refused lane");

    let [first, second, third] = brought;
    let whole = vec![first.clone(), second, third.clone()];
    assert_eq!(*asked.lock().unwrap(), [whole, vec![first, third]]);
    let ended: Vec<_> = cells.iter().map(|cell| cell.0.load()).collect();
    let (landed, failed) = (TERMINAL_OUTCOME_SUCCESS, TERMINAL_OUTCOME_FAILED);
    assert_eq!(ended, [landed, failed, landed]);
    let why = crate::rt::block_on(completions[1].clone()).expect_err("the refused request fails");
    let own = format!("refused: [{}] {WHY}", ::engine::REQUEST_REFUSED);
    assert!(format!("{why:#}").contains(&own), "{why:#}");
    drop(lane.shutdown());
}

/// Takes the first step of a frame, in flight until its landing is told, and
/// fails what it is sent next.
struct FailingNext {
    submits: Arc<Mutex<usize>>,
    sink: Arc<Mutex<Option<::engine::CompletionSink>>>,
}

impl ::engine::Engine for FailingNext {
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
        "failing-next"
    }

    fn load(&mut self, _request: ::engine::LoadRequest) -> ::engine::Result<::engine::Loaded> {
        Err(::engine::Error::Load("no model".into()))
    }

    fn submit(
        &mut self,
        _frame: &::engine::FrameSubmission,
    ) -> ::engine::Result<::engine::FrameTicket> {
        let mut submits = self.submits.lock().unwrap();
        *submits += 1;
        if *submits > 1 {
            return Err(::engine::Error::Invalid(WHY.into()));
        }
        Ok(::engine::FrameTicket {
            id: ::engine::FrameId(7),
            steps: vec![::engine::FireTicket::default()],
            ..::engine::FrameTicket::default()
        })
    }

    fn settle_frame(&mut self, _ticket: &mut ::engine::FrameTicket) -> ::engine::Result<()> {
        Ok(())
    }

    fn completion(&mut self) -> Option<&mut dyn ::engine::Completion> {
        Some(self)
    }
}

impl ::engine::Completion for FailingNext {
    fn on_complete(&mut self, sink: ::engine::CompletionSink) {
        *self.sink.lock().unwrap() = Some(sink);
    }

    fn asynchronous(&self) -> bool {
        true
    }
}

/// A launch that fails past a step it sent is answered once that step has
/// landed: its fires fail with the answer, and what they name goes back.
#[test]
fn a_launch_that_fails_past_a_sent_step_is_answered_once_it_landed() {
    let (submits, sink) = (Arc::new(Mutex::new(0)), Arc::new(Mutex::new(None)));
    let engine = FailingNext {
        submits: Arc::clone(&submits),
        sink: Arc::clone(&sink),
    };
    let mut lane = Lane::spawn(
        0,
        Some(crate::engine::backend::wrap_test_engine(engine)),
        Arc::new(SchedulerStats::default()),
    );
    let cells: Vec<CellPtr> = (0..2)
        .map(|_| CellPtr(Arc::new(TerminalCell::pending())))
        .collect();
    let steps = (cells.iter().zip(1..))
        .map(|(cell, id)| crate::engine::StepFire {
            submission: ::engine::Step {
                lanes: vec![::engine::Lane::default()],
                ..::engine::Step::default()
            },
            terminal_cells: vec![cell.clone()],
            completions: vec![crate::engine::WorkItemCompletion::new(id, 0)],
            member_lanes: vec![0, 1],
            instances: vec![::engine::InstanceId(id)],
            fire_stamps: Vec::new(),
            pipelines: Vec::new(),
            lane_sets: Vec::new(),
            shapes: None,
        })
        .collect();
    let mut answer = lane.fire(
        crate::engine::FrameFire {
            steps,
            cleared: 1,
            wave_slot: 0,
        },
        false,
    );
    let ended = || -> Vec<_> { cells.iter().map(|cell| cell.0.load()).collect() };
    let pending = ended();
    // The first step stands on the device: no answer comes, however long.
    let early = crate::rt::block_on(async {
        crate::rt::time::timeout(Duration::from_millis(300), &mut answer).await
    });
    assert_eq!(*submits.lock().unwrap(), 2, "its second step was refused");
    assert!(early.is_err(), "answered with its first step in flight");
    assert_eq!(ended(), pending, "a fire settled with its step in flight");

    let landed = ::engine::StepDone {
        frame: ::engine::FrameId(7),
        step: 0,
    };
    let sink = sink.lock().unwrap().clone().expect("the lane's sink");
    sink(landed, ::engine::StepOutcome::default());
    let answer = crate::rt::block_on(async {
        crate::rt::time::timeout(Duration::from_secs(10), answer).await
    });
    let refused = answer.expect("answered in time").expect("answered");
    let Err(why) = refused else {
        panic!("the launch failed at its second step");
    };
    assert!(why.contains(WHY), "{why}");
    assert_eq!(ended(), [TERMINAL_OUTCOME_FAILED; 2]);
    drop(lane.shutdown());
}
