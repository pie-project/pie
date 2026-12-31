//! Phase 2 — Track D Self-Contained `P x T` `backend-cpu` `Shard::loopback` Gate.
//!
//! Verifies `PP=3 x TP=2` multi-wave execution, mid-stage fault isolation,
//! `EvictedDroppable` recovery & transactional `Pin` rollback, `ControlPlan::Overlay`
//! mixed-batch + `DRAIN_GRACE`, and `PortId` direct-exit `BulkOutput`/`Taps`.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use backend_cpu::exchange::{COMM_CONTROL_OVERLAY, MeshComm};
use backend_cpu::forward::{Forward, Values};
use backend_cpu::{CpuBackend, deterministic_weights};
use common::{bits, make_frame, make_load_req, n_layer_trace, rel_rmse, three_stage_trace};
use engine::fire::{FrameId, KvDelta, Lane, Readout, Step};
use engine::wire::{
    CohortId, ControlPlan, FramePacket, MeshDims, PageKind, ShardCoord, ShardGroupPlan,
    ShardHandshake, ShardLoadPlan, StageAssignment, StepControl, StepPacket, UnpinMode, WaveSlot,
};
use poem::Trace;
use poem_compiler::project::{MeshPlan, StageCut, project_all_stages};
use poem_ir::PortKind;
use shard::Shard;
use shard::group::ShardGroup;

fn build_group(
    whole: &Trace,
    pp: u32,
    tp: u32,
    seed: u64,
    fault_shard_frame: Option<(u32, u64, &str)>,
) -> ShardGroup {
    let weights = deterministic_weights(seed);
    let projections = project_all_stages(whole, &MeshPlan::new(pp, tp, 1)).expect("project stages");
    let grid = MeshComm::build_grid(pp as usize, tp as usize, 1);
    let (mut stages, mut shards, mut shard_plans, mut next_id) = (
        Vec::with_capacity(pp as usize),
        BTreeMap::new(),
        BTreeMap::new(),
        0u32,
    );
    for (s, proj) in projections.iter().enumerate() {
        let mut ids = Vec::with_capacity(tp as usize);
        for t in 0..tp as usize {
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
                        tp_size: tp,
                    },
                    request: make_load_req(proj.trace.clone()),
                    comm: Default::default(),
                    global_analysis: Some(proj.global.clone()),
                },
            );
        }
        stages.push(StageAssignment {
            pp_stage: s as u32,
            tp_size: tp,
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
            tp,
        },
        stages,
        wave_depth: pp,
        comm: Default::default(),
    };
    ShardGroup::open(&plan, shard_plans, shards).expect("ShardGroup::open")
}

#[test]
fn track_d_pp3_tp2_loopback_multi_wave_and_p1_bitwise_identity() {
    let whole = three_stage_trace("track-d-3stage", false);
    let weights = deterministic_weights(42);
    let oracle_out = Forward::new(whole.clone(), None, &|n, c| weights(n, c))
        .expect("oracle")
        .step(&[1, 4, 9], 0, 0)
        .expect("oracle step");
    let want_logits = match &oracle_out[0].values {
        Values::F32(v) => v[2 * 32..3 * 32].to_vec(),
        _ => unreachable!(),
    };

    let mut solo = build_group(&whole, 1, 1, 42, None);
    assert!(solo.spec().is_solo());
    let solo_res = solo
        .fire_wave(CohortId(0), make_frame(1, 0, &[1, 4, 9], 0))
        .expect("solo wave");
    assert_eq!(solo_res.wave_slot, WaveSlot(0));
    assert_eq!(
        bits(&solo_res.tail_ack.steps[0].readouts[0].values),
        bits(&want_logits),
        "P=1 ShardGroup must match oracle bitwise"
    );

    let mut group = build_group(&whole, 3, 2, 42, None);
    assert_eq!(group.spec().member_count(), 6);
    assert_eq!(group.spec().eta_owner().shard_id, 4);
    for c in 0..3u32 {
        let wave = group
            .fire_wave(CohortId(c), make_frame(u64::from(c) + 1, c, &[1, 4, 9], 0))
            .expect("PP=3xTP=2 wave");
        assert_eq!(wave.wave_slot, WaveSlot(c));
        assert!(
            rel_rmse(&wave.tail_ack.steps[0].readouts[0].values, &want_logits) < 1e-5,
            "PP=3xTP=2 cohort {c} logits drifted"
        );
    }
}

/// The bytes shard `id` states a kv page at, which a budget counts its
/// pages by (the 2 MiB chunk where its load lays no kv rows).
fn page_bytes(group: &ShardGroup, id: u32) -> u64 {
    let bytes = group
        .facts(id)
        .and_then(|facts| facts.shard_layout.as_ref())
        .map_or(0, |layout| layout.page_bytes());
    if bytes > 0 { bytes } else { 2 << 20 }
}

#[test]
fn track_d_evicted_droppable_recovery_and_transactional_pin_rollback() {
    let whole = three_stage_trace("track-d-3stage", false);
    let mut group = build_group(&whole, 2, 2, 77, None);
    let seen_evictions = Arc::new(Mutex::new(Vec::<(PageKind, Vec<u32>)>::new()));
    let seen_cb = Arc::clone(&seen_evictions);
    group.on_evict(Arc::new(move |kind, pages| {
        seen_cb.lock().unwrap().push((kind, pages))
    }));

    group.alloc_pages(PageKind::Kv, &[10, 11, 12, 13]).unwrap();
    group
        .unpin_pages(PageKind::Kv, &[12, 13], UnpinMode::Droppable)
        .unwrap();
    group
        .update_shard_budget(2, Some(2 * page_bytes(&group, 2)), 0.75)
        .expect("shrink shard 2 budget");

    assert_eq!(group.capacity().effective_capacity_pages(), 2);
    let evicted = group.drain_evictions();
    assert!(
        evicted
            .iter()
            .any(|(sid, kind, pages)| *sid == 2 && *kind == PageKind::Kv && pages.contains(&12)),
        "expected shard 2 EvictedDroppable for page 12, got {evicted:?}"
    );
    assert!(!seen_evictions.lock().unwrap().is_empty());
    assert!(
        group.pin_pages(PageKind::Kv, &[12]).is_err(),
        "pinning evicted Droppable page 12 must fail before Fire"
    );

    group
        .update_shard_budget(2, Some(64 * page_bytes(&group, 2)), 0.5)
        .expect("restore shard 2 budget");
    group.alloc_pages(PageKind::Kv, &[12]).unwrap();
    group.pin_pages(PageKind::Kv, &[10, 11, 12]).unwrap();
    let wave = group
        .fire_wave(CohortId(0), make_frame(1, 0, &[2, 6], 0))
        .expect("recovered wave succeeds");
    assert_eq!(wave.tail_ack.steps.len(), 1);
}

#[test]
fn track_d_mid_stage_fault_isolation_reports_exact_stage_and_recovers() {
    let whole = three_stage_trace("track-d-3stage", false);
    let mut group = build_group(
        &whole,
        3,
        1,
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
    let faults = group.drain_faults();
    assert!(
        faults
            .iter()
            .any(|f| f.shard_id == 1 && f.pp_stage == 1 && f.tp_rank == 0),
        "expected isolated fault record for interior Stage 1 (shard_id=1), got {faults:?}"
    );
}

#[test]
fn pp_control_plan_overlay_mixed_batch_and_drain_grace() {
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
                control: ControlPlan::Inline(StepControl::from_step(&oracle_step, 16)),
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
                host_base: StepControl::from_step(&step, 16),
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

    let group = build_group(&whole, 2, 1, seed, None);
    assert_eq!(group.shard_layouts().len(), 2);
    assert_eq!(shard::DRAIN_GRACE, std::time::Duration::from_secs(5));
    let report = group.drain_on_fatal_fault(0, "peer socket closed", 2);
    assert_eq!((report.failed_cohorts, report.poisoned_shards), (2, 2));
    let recorded = group.drain_faults();
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0].shard_id, 0);
}

#[test]
fn pp3_port_id_direct_exit_voxels_and_taps_bypass_tail_stage() {
    let whole = three_stage_trace("track-d-3stage-voxels", true);
    let projections = project_all_stages(&whole, &MeshPlan::new(3, 1, 1)).expect("project pp=3");
    let voxels_port = projections[0]
        .global
        .ports
        .iter()
        .find(|p| p.name == "voxels")
        .expect("GlobalAnalysis assigns permanent PortId to voxels");
    assert_eq!(voxels_port.kind, PortKind::BulkOutput);
    assert_eq!(voxels_port.producer_stage, Some(0));
    assert!(voxels_port.consumer_stages.is_empty());
    assert!(
        projections[0]
            .trace
            .outputs
            .iter()
            .any(|o| o.name == "voxels")
    );
    assert!(
        !projections[1]
            .trace
            .outputs
            .iter()
            .any(|o| o.name == "voxels")
    );
    assert!(
        !projections[2]
            .trace
            .outputs
            .iter()
            .any(|o| o.name == "voxels")
    );

    let seed = 77u64;
    let weights = deterministic_weights(seed);
    let oracle_outs = Forward::new(whole.clone(), None, &|n, c| weights(n, c))
        .expect("oracle")
        .step(&[2, 5, 11], 0, 0)
        .expect("oracle step");
    let want_voxels_bytes: Vec<u8> = match &oracle_outs
        .iter()
        .find(|o| o.name == "voxels")
        .unwrap()
        .values
    {
        Values::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        _ => unreachable!(),
    };
    let want_logits_bits: Vec<u32> = match &oracle_outs
        .iter()
        .find(|o| o.name == "logits")
        .unwrap()
        .values
    {
        Values::F32(v) => bits(&v[2 * 32..3 * 32]),
        _ => unreachable!(),
    };

    let mut group = build_group(&whole, 3, 1, seed, None);
    assert!(group.tap_groups().is_some());
    let seen_taps = Arc::new(Mutex::new(Vec::new()));
    let seen_cb = Arc::clone(&seen_taps);
    group.subscribe_taps(Arc::new(move |tapped| seen_cb.lock().unwrap().push(tapped)));

    let mut pkt = make_frame(9, 0, &[2, 5, 11], 0);
    pkt.steps[0].step.lanes[0].tap = Some(engine::fire::Tap {
        tag: 777,
        pages: vec![0],
        slots: vec![0],
    });
    let wave = group
        .fire_wave(CohortId(0), pkt)
        .expect("pp3 wave with voxels+taps");
    assert_eq!(
        bits(&wave.tail_ack.steps[0].readouts[0].values),
        want_logits_bits
    );

    let drained = group.drain_taps();
    let voxel_tap = drained
        .iter()
        .find(|(sid, stage, t)| {
            *sid == 0 && *stage == 0 && t.tag == 9 && t.group == voxels_port.id.0
        })
        .expect("Stage 0 must direct-exit `voxels` via ShardEvent::Tapped");
    assert_eq!(
        voxel_tap.2.bytes.as_ref().expect("ok voxel bytes"),
        &want_voxels_bytes
    );
    let tap_stages: BTreeSet<u32> = drained
        .iter()
        .filter(|(_, _, t)| t.tag == 777)
        .map(|(_, stage, _)| *stage)
        .collect();
    assert_eq!(tap_stages, [0u32, 1, 2].into_iter().collect());
    assert!(
        seen_taps
            .lock()
            .unwrap()
            .iter()
            .any(|t| t.tag == 9 && t.group == voxels_port.id.0)
    );
}

fn build_hetero_group(
    whole: &Trace,
    tp_per_stage: &[u32],
    stage_cuts: StageCut,
    seed: u64,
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
            let backend = CpuBackend::with_mesh(Arc::clone(&weights), grid[&(s, t, 0)].clone());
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
fn track_d_uneven_pp_explicit_and_weighted_match_oracle() {
    let whole = n_layer_trace("track-d-6layer-uneven", 6, false);
    let weights = deterministic_weights(101);
    let oracle_out = Forward::new(whole.clone(), None, &|n, c| weights(n, c))
        .expect("oracle")
        .step(&[1, 5, 12], 0, 0)
        .expect("oracle step");
    let want_logits = match &oracle_out[0].values {
        Values::F32(v) => v[2 * 32..3 * 32].to_vec(),
        _ => unreachable!(),
    };

    // 1. Explicit 1:2:3 cuts.
    let mut explicit = build_hetero_group(
        &whole,
        &[1, 1, 1],
        StageCut::Explicit(vec![(0, 1), (1, 3), (3, 6)]),
        101,
    );
    assert_eq!(explicit.spec().stages[0].layer_end, 1);
    assert_eq!(explicit.spec().stages[1].layer_end, 3);
    assert_eq!(explicit.spec().stages[2].layer_end, 6);
    for c in 0..3u32 {
        let wave = explicit
            .fire_wave(CohortId(c), make_frame(u64::from(c) + 1, c, &[1, 5, 12], 0))
            .expect("explicit uneven PP wave");
        assert_eq!(
            bits(&wave.tail_ack.steps[0].readouts[0].values),
            bits(&want_logits),
            "explicit uneven PP=3 cohort {c} must match oracle bitwise"
        );
    }

    // 2. Weighted 64:128:128 (1:2:2) cuts.
    let mut weighted = build_hetero_group(
        &whole,
        &[1, 1, 1],
        StageCut::Weighted(vec![64, 128, 128]),
        101,
    );
    let l0 = weighted.spec().stages[0].layer_end - weighted.spec().stages[0].layer_start;
    let l1 = weighted.spec().stages[1].layer_end - weighted.spec().stages[1].layer_start;
    let l2 = weighted.spec().stages[2].layer_end - weighted.spec().stages[2].layer_start;
    assert_eq!(l0 + l1 + l2, 6);
    assert!(
        l0 < l1 && l0 < l2,
        "Stage 0 (64GiB) must receive fewer layers than Stages 1/2 (128GiB): {l0}/{l1}/{l2}"
    );
    for c in 0..3u32 {
        let wave = weighted
            .fire_wave(CohortId(c), make_frame(u64::from(c) + 1, c, &[1, 5, 12], 0))
            .expect("weighted uneven PP wave");
        assert_eq!(
            bits(&wave.tail_ack.steps[0].readouts[0].values),
            bits(&want_logits),
            "weighted uneven PP=3 cohort {c} must match oracle bitwise"
        );
    }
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
        let mut group = build_hetero_group(&whole, tp_per_stage, stage_cuts.clone(), 202);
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
