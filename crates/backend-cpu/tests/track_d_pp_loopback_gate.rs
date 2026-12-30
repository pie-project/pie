//! Stages of `backend-cpu` shards behind a `ShardGroup`: uneven stages of uneven rank counts, a
//! fault inside one stage, and a control plan the device overlays.

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use backend_cpu::exchange::{COMM_CONTROL_OVERLAY, MeshComm};
use backend_cpu::forward::{Forward, Values};
use backend_cpu::{CpuBackend, deterministic_weights};
use common::{bits, make_frame, make_load_req, n_layer_trace, rel_rmse, three_stage_trace};
use engine::fire::{FrameId, KvDelta, Lane, Readout, Step};
use engine::wire::{
    CohortId, ControlPlan, FramePacket, MeshDims, ShardCoord, ShardGroupPlan, ShardHandshake,
    ShardLoadPlan, StageAssignment, StepControl, StepPacket, WaveSlot,
};
use poem::Trace;
use poem_compiler::project::{MeshPlan, StageCut, project_all_stages};
use shard::Shard;
use shard::group::ShardGroup;

#[test]
fn track_d_a_mid_stage_fault_is_told_by_name() {
    let whole = three_stage_trace("track-d-3stage", false);
    let mut group = build_group(
        &whole,
        &[1, 1, 1],
        StageCut::Balanced,
        99,
        Some((1, 2, "injected interior stage-1 device fault")),
    );
    assert_eq!(
        group
            .fire_wave(CohortId(0), make_frame(1, 0, &[3, 8], 0))
            .expect("wave 1 succeeds")
            .tail_ack
            .steps
            .len(),
        1
    );

    let err = group
        .fire_wave(CohortId(1), make_frame(2, 1, &[5, 7], 0))
        .expect_err("wave 2 must fail with injected interior stage-1 fault");
    assert!(
        err.to_string()
            .contains("injected interior stage-1 device fault")
            || err.to_string().contains("upstream stage aborted"),
        "unexpected error: {err}"
    );
}

#[test]
fn pp_control_plan_overlay_mixed_batch_matches_the_oracle() {
    let whole = three_stage_trace("track-d-3stage", false);
    let seed = 123u64;
    let lane = |slot, tokens: &[u32], positions: &[u32]| Lane {
        slot,
        tokens: tokens.to_vec(),
        positions: positions.to_vec(),
        kv: KvDelta {
            held: 0,
            ..KvDelta::default()
        },
        readout: Readout::Last,
        ..Lane::default()
    };
    let oracle_step = Step {
        lanes: vec![lane(0, &[3, 7], &[0, 1]), lane(1, &[19], &[0])],
        ..Step::default()
    };

    let mut oracle = Shard::loopback(Box::new(CpuBackend::with_weights(deterministic_weights(
        seed,
    ))));
    oracle
        .open(ShardLoadPlan {
            handshake: ShardHandshake::default(),
            coord: ShardCoord::default(),
            request: make_load_req(whole.clone()),
            comm: Default::default(),
            global_analysis: None,
        })
        .expect("open oracle");
    let oracle_ack = oracle
        .fire(FramePacket {
            frame_id: FrameId(1),
            wave_slot: WaveSlot(0),
            steps: vec![StepPacket {
                control: ControlPlan::Inline(StepControl::from_step(&oracle_step)),
                step: oracle_step.clone(),
                inbound_cells: Vec::new(),
            }],
            barrier: false,
            cleared: engine::fire::TOP_RUNG,
        })
        .expect("oracle fire");
    let oracle_bits: Vec<Vec<u32>> = oracle_ack.steps[0]
        .readouts
        .iter()
        .map(|r| bits(&r.values))
        .collect();

    let projections = project_all_stages(&whole, &MeshPlan::new(2, 1, 1)).expect("project pp=2");
    let grid = MeshComm::build_grid(2, 1, 1);
    let weights = deterministic_weights(seed);
    let open_stage = |s: u32| {
        let mut sh = Shard::loopback(Box::new(CpuBackend::with_mesh(
            Arc::clone(&weights),
            grid[&(s as usize, 0, 0)].clone(),
        )));
        sh.open(ShardLoadPlan {
            handshake: ShardHandshake::default(),
            coord: ShardCoord {
                dp_rank: 0,
                ep_rank: 0,
                ep_size: 1,
                pp_stage: s,
                pp_size: 2,
                tp_rank: 0,
                tp_size: 1,
            },
            request: make_load_req(projections[s as usize].trace.clone()),
            comm: Default::default(),
            global_analysis: None,
        })
        .expect("open stage");
        sh
    };
    let (mut stage0, mut stage1) = (open_stage(0), open_stage(1));
    let mut stage0_step = oracle_step.clone();
    stage0_step.lanes[1].tokens = vec![0];
    let overlay_pkt = |step: Step| FramePacket {
        frame_id: FrameId(1),
        wave_slot: WaveSlot(0),
        steps: vec![StepPacket {
            control: ControlPlan::Overlay {
                host_base: StepControl::from_step(&step),
                device_lane_mask: vec![0b10],
                comm_id: COMM_CONTROL_OVERLAY,
            },
            step,
            inbound_cells: Vec::new(),
        }],
        barrier: false,
        cleared: engine::fire::TOP_RUNG,
    };
    let (pkt0, pkt1) = (overlay_pkt(stage0_step), overlay_pkt(oracle_step));
    let (res0, res1) = std::thread::scope(|s| {
        let h0 = s.spawn(|| stage0.fire(pkt0));
        let h1 = s.spawn(|| stage1.fire(pkt1));
        (h0.join().unwrap(), h1.join().unwrap())
    });
    res0.expect("stage 0 overlay fire succeeds");
    let overlay_bits: Vec<Vec<u32>> = res1.expect("stage 1 overlay fire succeeds").steps[0]
        .readouts
        .iter()
        .map(|r| bits(&r.values))
        .collect();
    assert_eq!(
        overlay_bits, oracle_bits,
        "PP=2 ControlPlan::Overlay mixed-batch logits must match 1-rank oracle bitwise"
    );
}

fn build_group(
    whole: &Trace,
    tp_per_stage: &[u32],
    stage_cuts: StageCut,
    seed: u64,
    fault_shard_frame: Option<(u32, u64, &str)>,
) -> ShardGroup {
    let pp = tp_per_stage.len() as u32;
    let max_tp = tp_per_stage.iter().copied().max().unwrap_or(1);
    let weights = deterministic_weights(seed);
    let mesh = MeshPlan::new(pp, tp_per_stage[0], 1)
        .with_stage_cuts(stage_cuts)
        .with_tp_per_stage(tp_per_stage.to_vec());
    let projections = project_all_stages(whole, &mesh).expect("project hetero stages");
    let tp_usize: Vec<usize> = tp_per_stage.iter().map(|&t| t as usize).collect();
    let grid = MeshComm::build_hetero_grid(&tp_usize, 1);
    let (mut stages, mut shards, mut shard_plans, mut next_id) = (
        Vec::with_capacity(pp as usize),
        BTreeMap::new(),
        BTreeMap::new(),
        0u32,
    );
    for (s, proj) in projections.iter().enumerate() {
        let tp_s = tp_per_stage[s];
        let mut ids = Vec::with_capacity(tp_s as usize);
        for t in 0..tp_s as usize {
            let sid = next_id;
            next_id += 1;
            ids.push(sid);
            let mut backend = CpuBackend::with_mesh(Arc::clone(&weights), grid[&(s, t, 0)].clone());
            if let Some((f_sid, f_frame, reason)) = fault_shard_frame
                && f_sid == sid
            {
                backend = backend.with_fault_on_frame(f_frame, reason);
            }
            shards.insert(sid, Shard::loopback(Box::new(backend)));
            shard_plans.insert(
                sid,
                ShardLoadPlan {
                    handshake: ShardHandshake::default(),
                    coord: ShardCoord {
                        dp_rank: 0,
                        ep_rank: 0,
                        ep_size: 1,
                        pp_stage: s as u32,
                        pp_size: pp,
                        tp_rank: t as u32,
                        tp_size: tp_s,
                    },
                    request: make_load_req(proj.trace.clone()),
                    comm: Default::default(),
                    global_analysis: Some(proj.global.clone()),
                },
            );
        }
        stages.push(StageAssignment {
            pp_stage: s as u32,
            tp_size: tp_s,
            layer_start: proj.stage.layer_start,
            layer_end: proj.stage.layer_end,
            shard_ids: ids,
            backend_kind: "cpu".into(),
        });
    }
    let plan = ShardGroupPlan {
        replica_id: 0,
        mesh: MeshDims {
            dp: 1,
            ep: 1,
            pp,
            tp: max_tp,
        },
        stages,
        wave_depth: pp,
        comm: Default::default(),
    };
    ShardGroup::open(&plan, shard_plans, shards).expect("ShardGroup::open hetero")
}

#[test]
fn track_d_non_uniform_tp_per_stage_matches_oracle() {
    let whole = n_layer_trace("track-d-6layer-hetero-tp", 6, false);
    let weights = deterministic_weights(202);
    let oracle_out = Forward::new(whole.clone(), None, &|n, c| weights(n, c))
        .expect("oracle")
        .step(&[2, 7, 15], 0, 0)
        .expect("oracle step");
    let want_logits = match &oracle_out[0].values {
        Values::F32(v) => v[2 * 32..3 * 32].to_vec(),
        _ => unreachable!(),
    };

    let cases: &[(&[u32], StageCut, usize, u32)] = &[
        // 64GB TP=1 Stage 0 + 128GBx2 TP=2 Stage 1 (weighted 64:256)
        (&[1, 2], StageCut::Weighted(vec![64, 256]), 3, 1),
        // TP=2 Stage 0 -> TP=1 Stage 1 (explicit 4:2)
        (&[2, 1], StageCut::Explicit(vec![(0, 4), (4, 6)]), 3, 2),
        // 3-stage mixed [1, 2, 1] (explicit 1:3:2)
        (
            &[1, 2, 1],
            StageCut::Explicit(vec![(0, 1), (1, 4), (4, 6)]),
            4,
            3,
        ),
    ];

    for (tp_per_stage, stage_cuts, expected_members, expected_eta) in cases {
        let mut group = build_group(&whole, tp_per_stage, stage_cuts.clone(), 202, None);
        assert_eq!(group.spec().member_count(), *expected_members);
        assert_eq!(group.spec().eta_owner().shard_id, *expected_eta);
        for c in 0..(tp_per_stage.len() as u32) {
            let wave = group
                .fire_wave(CohortId(c), make_frame(u64::from(c) + 1, c, &[2, 7, 15], 0))
                .unwrap_or_else(|e| panic!("hetero {tp_per_stage:?} cohort {c} failed: {e}"));
            let err = rel_rmse(&wave.tail_ack.steps[0].readouts[0].values, &want_logits);
            assert!(
                err < 1e-5,
                "hetero {tp_per_stage:?} cohort {c} drifted: rel_rmse={err}"
            );
        }
    }
}
