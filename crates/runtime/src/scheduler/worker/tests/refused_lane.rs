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
