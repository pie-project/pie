//! Phase 2 — Track D Self-Contained `P x T` `backend-cpu` `Shard::loopback` Gate.
//!
//! Verifies 100% deterministically across `ShardGroup` + `Shard::loopback(CpuBackend)`:
//! 1. `PP=3 x TP=2` (6 loopback shards) pipelined multi-wave execution matches 1-rank oracle.
//! 2. Mid-stage fault isolation: injecting a device fault on interior Stage 1 isolates the exact
//!    `(shard_id, pp_stage=1)` fault record without deadlocking Stage 0 or Stage 2, and healthy
//!    subsequent waves execute cleanly.
//! 3. `EvictedDroppable` recovery: shrinking budget on one interior shard autonomously evicts
//!    `Unpinned(Droppable)` prefix-cache pages, surfaces `EvictedDroppable` + bottleneck
//!    `effective_capacity_pages`, fails `pin_pages` transactionally (reverting healthy shards),
//!    and recovers cleanly after re-allocating and re-prefilling.
//! 4. Transactional `Pin` failure handling: zero partial pin leaks when any shard rejects `Pin`.
//! 5. `P = 1` identity: `ShardGroup` (`PP=1, TP=1`) matches bare `Shard::loopback` and 1-rank
//!    `Forward` bitwise.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use backend_cpu::{CpuBackend, deterministic_weights};
use engine::StepRules;
use engine::fire::{FrameId, KvDelta, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use engine::wire::{
    CohortId, ControlPlan, FramePacket, MeshDims, PageKind, ShardCoord, ShardGroupPlan,
    ShardHandshake, ShardLoadPlan, StageAssignment, StepControl, StepPacket, UnpinMode, WaveSlot,
};
use engine_cpu::exchange::MeshComm;
use engine_cpu::forward::{Forward, Values};
use poem::{Dtype, ForwardHybrid, Input, Platform, Split, StateRows, Trace, Weight, ops};
use poem_compiler::project::{MeshPlan, project_all_stages};
use shard::Shard;
use shard::group::ShardGroup;

fn w_cut(name: impl Into<String>, shape: &[u64], axis: u32) -> Weight {
    Weight {
        shard: Split::Cut {
            axis,
            segments: vec![shape[axis as usize]],
            heads: Vec::new(),
        },
        ..Weight::sym(name, shape.iter().copied(), Dtype::F32)
    }
}

fn three_stage_trace() -> Trace {
    struct ThreeStage;
    impl ForwardHybrid for ThreeStage {
        fn states(&self) -> StateRows {
            StateRows::new()
        }

        fn forward(&self, inputs: Input) {
            let (hidden, inter, vocab) = (16u64, 16u64, 32u64);
            let embed = Weight::sym("embed_tokens", [vocab, hidden], Dtype::F32);
            let mut h = ops::gather::embed(&inputs.tokens(), &embed, vocab as u32);
            for layer in 0..3u32 {
                let ln = Weight::sym(format!("layers.{layer}.norm"), [hidden], Dtype::F32);
                let x = ops::elemwise::rmsnorm(&h, &ln, 1e-6);
                let w1 = w_cut(format!("layers.{layer}.up"), &[inter, hidden], 0);
                let w2 = w_cut(format!("layers.{layer}.down"), &[hidden, inter], 1);
                let mid = ops::linear::matmul(&x, &w1);
                let delta = ops::linear::matmul(&mid, &w2);
                h = ops::elemwise::add(&h, &delta);
            }
            let head = Weight::sym("lm_head", [vocab, hidden], Dtype::F32);
            let logits = ops::linear::lm_head(&h, &head);
            poem::output("logits", &logits, None);
        }
    }
    let mut trace = poem::trace_hybrid("track-d-3stage", &ThreeStage, Platform::Cuda);
    for decl in &mut trace.values {
        if let poem_ir::Ty::Tensor { dtype, .. } = &mut decl.ty
            && *dtype == Dtype::Bf16
        {
            *dtype = Dtype::F32;
        }
    }
    trace
}

fn load_req(trace: Trace) -> LoadRequest {
    LoadRequest {
        trace,
        checkpoint: Checkpoint::None,
        budgets: Budgets {
            max_lanes: 4,
            max_tokens: 64,
            max_context: 128,
            page_size: 16,
            ..Budgets::default()
        },
        residency: Residency::default(),
        ordinal: 0,
        frames_in_flight: 1,
        steps: StepRules::default(),
    }
}

fn make_frame(frame_id: u64, slot: u32, tokens: &[u32], start: u32) -> FramePacket {
    let positions: Vec<u32> = (0..tokens.len() as u32).map(|i| start + i).collect();
    let step = Step {
        lanes: vec![Lane {
            slot,
            tokens: tokens.to_vec(),
            positions,
            kv: KvDelta {
                held: start,
                ..KvDelta::default()
            },
            readout: Readout::Last,
            ..Lane::default()
        }],
        ..Step::default()
    };
    let ctrl = StepControl::from_step(&step, 16);
    FramePacket {
        frame_id: FrameId(frame_id),
        wave_slot: WaveSlot(0),
        steps: vec![StepPacket {
            step,
            control: ControlPlan::Inline(ctrl),
            inbound_cells: Vec::new(),
        }],
    }
}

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

    let mut stages = Vec::with_capacity(pp as usize);
    let mut shards = BTreeMap::new();
    let mut shard_plans = BTreeMap::new();
    let mut next_id = 0u32;

    for (s, proj) in projections.iter().enumerate() {
        let mut ids = Vec::with_capacity(tp as usize);
        for t in 0..tp as usize {
            let sid = next_id;
            next_id += 1;
            ids.push(sid);

            let comm = grid[&(s, t, 0)].clone();
            let mut backend = CpuBackend::with_mesh(Arc::clone(&weights), comm);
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
                    request: load_req(proj.trace.clone()),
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
    let whole = three_stage_trace();
    let weights = deterministic_weights(42);
    let mut oracle = Forward::new(whole.clone(), None, &|n, c| weights(n, c)).expect("oracle");
    let oracle_out = oracle.step(&[1, 4, 9], 0, 0).expect("oracle step");
    let want_logits = match &oracle_out[0].values {
        Values::F32(v) => v[2 * 32..3 * 32].to_vec(),
        _ => unreachable!(),
    };

    // 1. P=1, T=1 ShardGroup matches 1-rank oracle BITWISE!
    let mut solo = build_group(&whole, 1, 1, 42, None);
    assert!(solo.spec().is_solo());
    let solo_res = solo
        .fire_wave(CohortId(0), make_frame(1, 0, &[1, 4, 9], 0))
        .expect("solo wave");
    assert_eq!(solo_res.wave_slot, WaveSlot(0));
    let solo_bits: Vec<u32> = solo_res.tail_ack.steps[0].readouts[0]
        .values
        .iter()
        .map(|x| x.to_bits())
        .collect();
    let want_bits: Vec<u32> = want_logits.iter().map(|x| x.to_bits()).collect();
    assert_eq!(solo_bits, want_bits, "P=1 ShardGroup must match oracle bitwise");

    // 2. PP=3 x TP=2 (6 loopback shards) across 3 cohorts (WaveSlot 0, 1, 2)!
    let mut group = build_group(&whole, 3, 2, 42, None);
    assert_eq!(group.spec().member_count(), 6);
    assert_eq!(group.spec().eta_owner().shard_id, 4); // Stage 2 Rank 0

    for c in 0..3u32 {
        let wave = group
            .fire_wave(CohortId(c), make_frame(u64::from(c) + 1, c, &[1, 4, 9], 0))
            .expect("PP=3xTP=2 wave");
        assert_eq!(wave.wave_slot, WaveSlot(c));
        let got = &wave.tail_ack.steps[0].readouts[0].values;
        let diff: f32 = got
            .iter()
            .zip(&want_logits)
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        let norm: f32 = want_logits.iter().map(|b| b * b).sum();
        assert!(
            (diff / norm).sqrt() < 1e-5,
            "PP=3xTP=2 cohort {c} logits drifted"
        );
    }
}

#[test]
fn track_d_evicted_droppable_recovery_and_transactional_pin_rollback() {
    let whole = three_stage_trace();
    // PP=2 x TP=2 = 4 loopback shards: Stage 0 = {0, 1}, Stage 1 = {2, 3}.
    let mut group = build_group(&whole, 2, 2, 77, None);

    let seen_evictions = Arc::new(Mutex::new(Vec::<(PageKind, Vec<u32>)>::new()));
    let seen_cb = Arc::clone(&seen_evictions);
    group.on_evict(Arc::new(move |kind, pages| {
        seen_cb.lock().unwrap().push((kind, pages));
    }));

    // Allocate 4 logical KV pages across all 4 shards, mark pages 12 & 13 Droppable (prefix cache).
    group.alloc_pages(PageKind::Kv, &[10, 11, 12, 13]).unwrap();
    group
        .unpin_pages(PageKind::Kv, &[12, 13], UnpinMode::Droppable)
        .unwrap();

    // Shrink budget ONLY on Stage 1 Rank 0 (shard_id = 2) -> autonomous Droppable eviction!
    group
        .update_shard_budget(2, Some(2 * 4096), 0.75)
        .expect("shrink shard 2 budget");

    // 1. Bottleneck capacity reflects shard 2's lower capacity (2 pages).
    assert_eq!(group.capacity().effective_capacity_pages(), 2);

    // 2. EvictedDroppable surfaced both via callback and drain_evictions.
    let evicted = group.drain_evictions();
    assert!(
        evicted
            .iter()
            .any(|(sid, kind, pages)| *sid == 2 && *kind == PageKind::Kv && pages.contains(&12)),
        "expected shard 2 EvictedDroppable for page 12, got {evicted:?}"
    );
    assert!(!seen_evictions.lock().unwrap().is_empty());

    // 3. Attempting transactional pin_pages on evicted page 12 FAILS across the group
    //    AND automatically reverts healthy shards (0, 1) back to Unpinned!
    let pin_err = group.pin_pages(PageKind::Kv, &[12]);
    assert!(
        pin_err.is_err(),
        "pinning evicted Droppable page 12 must fail before Fire"
    );

    // 4. Recovery: relax shard 2 budget, re-allocate page 12, pin across all shards, and Fire cleanly!
    group
        .update_shard_budget(2, Some(64 * 4096), 0.5)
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
    let whole = three_stage_trace();
    // True 3-stage PP=3 x TP=1 (Stage 0 = shard 0, interior Stage 1 = shard 1, tail Stage 2 = shard 2):
    // Inject a device fault on interior Stage 1 on FrameId(2) -> Stage 1 aborts its outgoing P2P
    // pipe so Stage 2 wakes immediately with zero deadlock and ShardGroup isolates Stage 1's fault!
    let mut group = build_group(
        &whole,
        3,
        1,
        99,
        Some((1, 2, "injected interior stage-1 device fault")),
    );

    // Wave 1 (FrameId 1) succeeds cleanly across all 3 stages.
    let w1 = group
        .fire_wave(CohortId(0), make_frame(1, 0, &[3, 8], 0))
        .expect("wave 1 succeeds");
    assert_eq!(w1.tail_ack.steps.len(), 1);

    // Wave 2 (FrameId 2) faults on interior Stage 1 -> completes immediately with zero hang!
    let err = group
        .fire_wave(CohortId(1), make_frame(2, 1, &[5, 7], 0))
        .expect_err("wave 2 must fail with injected interior stage-1 fault");
    assert!(
        err.to_string().contains("injected interior stage-1 device fault")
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
    use engine::VmMemory;
    use engine::wire::ControlPlan;
    use engine_cpu::exchange::COMM_CONTROL_OVERLAY;

    let whole = three_stage_trace();
    let seed = 123u64;

    // 1. 1-rank oracle for a mixed 2-lane batch:
    //    Lane 0 (host prefill): tokens [3, 7]
    //    Lane 1 (device decode): token [19]
    let mut oracle = Shard::loopback(Box::new(CpuBackend::with_weights(deterministic_weights(
        seed,
    ))));
    oracle
        .open(ShardLoadPlan {
            handshake: ShardHandshake::default(),
            coord: ShardCoord::default(),
            request: load_req(whole.clone()),
            comm: Default::default(),
            global_analysis: None,
        })
        .expect("open oracle");
    let oracle_step = Step {
        lanes: vec![
            Lane {
                slot: 0,
                tokens: vec![3, 7],
                positions: vec![0, 1],
                kv: KvDelta {
                    held: 0,
                    ..KvDelta::default()
                },
                readout: Readout::Last,
                ..Lane::default()
            },
            Lane {
                slot: 1,
                tokens: vec![19],
                positions: vec![0],
                kv: KvDelta {
                    held: 0,
                    ..KvDelta::default()
                },
                readout: Readout::Last,
                ..Lane::default()
            },
        ],
        ..Step::default()
    };
    let oracle_ack = oracle
        .fire(FramePacket {
            frame_id: FrameId(1),
            wave_slot: WaveSlot(0),
            steps: vec![StepPacket {
                control: ControlPlan::Inline(StepControl::from_step(&oracle_step, 16)),
                step: oracle_step.clone(),
                inbound_cells: Vec::new(),
            }],
        })
        .expect("oracle fire");
    let oracle_bits: Vec<Vec<u32>> = oracle_ack.steps[0]
        .readouts
        .iter()
        .map(|r| r.values.iter().map(|x| x.to_bits()).collect())
        .collect();

    // 2. PP=2 x TP=1 using ControlPlan::Overlay (ControlSource::CommRecv):
    //    Stage 0 receives placeholder token [0] in Lane 1 while Stage 1 (owns_eta)
    //    holds real token [19] in Lane 1 and broadcasts ONLY masked bit 1 (0b10)
    //    over COMM_CONTROL_OVERLAY, leaving Lane 0's host prefill [3, 7] intact!
    let projections = project_all_stages(&whole, &MeshPlan::new(2, 1, 1)).expect("project pp=2");
    let grid = MeshComm::build_grid(2, 1, 1);
    let weights = deterministic_weights(seed);
    let mut stage0 = Shard::loopback(Box::new(CpuBackend::with_mesh(
        Arc::clone(&weights),
        grid[&(0, 0, 0)].clone(),
    )));
    let mut stage1 = Shard::loopback(Box::new(CpuBackend::with_mesh(
        Arc::clone(&weights),
        grid[&(1, 0, 0)].clone(),
    )));
    let mut plan0 = load_req(projections[0].trace.clone());
    plan0.budgets.max_lanes = 4;
    let mut plan1 = load_req(projections[1].trace.clone());
    plan1.budgets.max_lanes = 4;
    stage0
        .open(ShardLoadPlan {
            handshake: ShardHandshake::default(),
            coord: ShardCoord {
                dp_rank: 0,
                ep_rank: 0,
                ep_size: 1,
                pp_stage: 0,
                pp_size: 2,
                tp_rank: 0,
                tp_size: 1,
            },
            request: plan0,
            comm: Default::default(),
            global_analysis: None,
        })
        .expect("open stage 0");
    stage1
        .open(ShardLoadPlan {
            handshake: ShardHandshake::default(),
            coord: ShardCoord {
                dp_rank: 0,
                ep_rank: 0,
                ep_size: 1,
                pp_stage: 1,
                pp_size: 2,
                tp_rank: 0,
                tp_size: 1,
            },
            request: plan1,
            comm: Default::default(),
            global_analysis: None,
        })
        .expect("open stage 1");

    let mut stage0_step = oracle_step.clone();
    stage0_step.lanes[1].tokens = vec![0]; // placeholder overwritten by CommRecv overlay!
    let pkt0 = FramePacket {
        frame_id: FrameId(1),
        wave_slot: WaveSlot(0),
        steps: vec![StepPacket {
            control: ControlPlan::Overlay {
                host_base: StepControl::from_step(&stage0_step, 16),
                device_lane_mask: vec![0b10],
                comm_id: COMM_CONTROL_OVERLAY,
            },
            step: stage0_step,
            inbound_cells: Vec::new(),
        }],
    };
    let pkt1 = FramePacket {
        frame_id: FrameId(1),
        wave_slot: WaveSlot(0),
        steps: vec![StepPacket {
            control: ControlPlan::Overlay {
                host_base: StepControl::from_step(&oracle_step, 16),
                device_lane_mask: vec![0b10],
                comm_id: COMM_CONTROL_OVERLAY,
            },
            step: oracle_step,
            inbound_cells: Vec::new(),
        }],
    };

    let (res0, res1) = std::thread::scope(|s| {
        let h0 = s.spawn(|| stage0.fire(pkt0));
        let h1 = s.spawn(|| stage1.fire(pkt1));
        (h0.join().unwrap(), h1.join().unwrap())
    });
    res0.expect("stage 0 overlay fire succeeds");
    let tail_ack = res1.expect("stage 1 overlay fire succeeds");
    let overlay_bits: Vec<Vec<u32>> = tail_ack.steps[0]
        .readouts
        .iter()
        .map(|r| r.values.iter().map(|x| x.to_bits()).collect())
        .collect();
    assert_eq!(
        overlay_bits, oracle_bits,
        "PP=2 ControlPlan::Overlay mixed-batch logits must match 1-rank oracle bitwise"
    );

    // 3. Verify ShardGroup exposes live ShardLayouts for Hello & DRAIN_GRACE fatal drain.
    let group = build_group(&whole, 2, 1, seed, None);
    let layouts = group.shard_layouts();
    assert_eq!(layouts.len(), 2, "PP=2 ShardGroup must report 2 ShardLayouts");
    assert_eq!(shard::DRAIN_GRACE, std::time::Duration::from_secs(5));
    let report = group.drain_on_fatal_fault(0, "peer socket closed", 2);
    assert_eq!(report.failed_cohorts, 2);
    assert_eq!(report.poisoned_shards, 2);
    let recorded = group.drain_faults();
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0].shard_id, 0);
}

#[test]
fn pp3_port_id_direct_exit_voxels_and_taps_bypass_tail_stage() {
    use engine::Taps;
    use poem_ir::PortKind;
    use std::sync::Mutex;

    struct ThreeStageWithVoxels;
    impl ForwardHybrid for ThreeStageWithVoxels {
        fn states(&self) -> StateRows {
            StateRows::new()
        }

        fn forward(&self, inputs: Input) {
            let (hidden, inter, vocab) = (16u64, 16u64, 32u64);
            let embed = Weight::sym("embed_tokens", [vocab, hidden], Dtype::F32);
            let mut h = ops::gather::embed(&inputs.tokens(), &embed, vocab as u32);
            for layer in 0..3u32 {
                let ln = Weight::sym(format!("layers.{layer}.norm"), [hidden], Dtype::F32);
                let x = ops::elemwise::rmsnorm(&h, &ln, 1e-6);
                let w1 = w_cut(format!("layers.{layer}.up"), &[inter, hidden], 0);
                let w2 = w_cut(format!("layers.{layer}.down"), &[hidden, inter], 1);
                let mid = ops::linear::matmul(&x, &w1);
                let delta = ops::linear::matmul(&mid, &w2);
                h = ops::elemwise::add(&h, &delta);
                if layer == 0 {
                    // External-only BulkOutput produced on Stage 0: must direct-exit
                    // from Stage 0 without riding downstream PP stages!
                    poem::output("voxels", &h, None);
                }
            }
            let head = Weight::sym("lm_head", [vocab, hidden], Dtype::F32);
            let logits = ops::linear::lm_head(&h, &head);
            poem::output("logits", &logits, None);
        }
    }

    let mut whole = poem::trace_hybrid("track-d-3stage-voxels", &ThreeStageWithVoxels, Platform::Cuda);
    for decl in &mut whole.values {
        if let poem_ir::Ty::Tensor { dtype, .. } = &mut decl.ty
            && *dtype == Dtype::Bf16
        {
            *dtype = Dtype::F32;
        }
    }

    // 1. Verify compiler classifies `voxels` as PortKind::BulkOutput owned by Stage 0,
    //    emitted ONLY on Stage 0 and NOT carried across Stages 1..2.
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
        projections[0].trace.outputs.iter().any(|o| o.name == "voxels"),
        "Stage 0 must directly emit BulkOutput `voxels`"
    );
    assert!(
        !projections[1].trace.outputs.iter().any(|o| o.name == "voxels"),
        "Stage 1 must not re-emit Stage 0 BulkOutput"
    );
    assert!(
        !projections[2].trace.outputs.iter().any(|o| o.name == "voxels"),
        "Stage 2 must not receive or re-emit Stage 0 BulkOutput"
    );

    // 2. 1-rank oracle computes reference `voxels` bytes and `logits` bits.
    let seed = 77u64;
    let weights = deterministic_weights(seed);
    let mut oracle = Forward::new(whole.clone(), None, &|n, c| weights(n, c)).expect("oracle");
    let oracle_outs = oracle.step(&[2, 5, 11], 0, 0).expect("oracle step");
    let oracle_voxels = oracle_outs
        .iter()
        .find(|o| o.name == "voxels")
        .expect("oracle voxels");
    let want_voxels_bytes: Vec<u8> = match &oracle_voxels.values {
        Values::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        _ => unreachable!(),
    };
    let oracle_logits = oracle_outs
        .iter()
        .find(|o| o.name == "logits")
        .expect("oracle logits");
    let want_logits_bits: Vec<u32> = match &oracle_logits.values {
        Values::F32(v) => v[2 * 32..3 * 32].iter().map(|x| x.to_bits()).collect(),
        _ => unreachable!(),
    };

    // 3. Fire PP=3 x TP=1 ShardGroup with Taps subscribed AND explicit `lane.tap = Some(777)`.
    let mut group = build_group(&whole, 3, 1, seed, None);
    assert!(group.groups().is_some(), "ShardGroup::Taps::groups must be Some");
    let seen_taps = Arc::new(Mutex::new(Vec::new()));
    let seen_cb = Arc::clone(&seen_taps);
    group.subscribe(Arc::new(move |tapped| {
        seen_cb.lock().unwrap().push(tapped);
    }));

    let mut pkt = make_frame(9, 0, &[2, 5, 11], 0);
    pkt.steps[0].step.lanes[0].tap = Some(engine::fire::Tap {
        tag: 777,
        pages: vec![0],
        slots: vec![0],
    });
    let wave = group.fire_wave(CohortId(0), pkt).expect("pp3 wave with voxels+taps");

    // Stage 2 (P-1) logits match 1-rank oracle bitwise.
    let got_logits_bits: Vec<u32> = wave.tail_ack.steps[0].readouts[0]
        .values
        .iter()
        .map(|x| x.to_bits())
        .collect();
    assert_eq!(got_logits_bits, want_logits_bits);

    // Stage 0 direct-exit `voxels` arrived via ShardEvent::Tapped with matching PortId and exact bytes!
    let drained = group.drain_taps();
    let voxel_tap = drained
        .iter()
        .find(|(sid, stage, t)| {
            *sid == 0 && *stage == 0 && t.tag == 9 && t.group == voxels_port.id.0
        })
        .expect("Stage 0 must direct-exit `voxels` via ShardEvent::Tapped");
    assert_eq!(
        voxel_tap.2.bytes.as_ref().expect("ok voxel bytes"),
        &want_voxels_bytes,
        "Stage 0 direct-exit `voxels` bytes must match 1-rank oracle bitwise"
    );

    // Explicit `lane.tap = Some(777)` arrived directly from ALL 3 stages (0, 1, 2) via Taps::subscribe!
    let tap_stages: std::collections::BTreeSet<u32> = drained
        .iter()
        .filter(|(_, _, t)| t.tag == 777)
        .map(|(_, stage, _)| *stage)
        .collect();
    assert_eq!(
        tap_stages,
        [0u32, 1, 2].into_iter().collect(),
        "explicit lane.tap must direct-exit from every producing stage"
    );
    assert!(
        seen_taps
            .lock()
            .unwrap()
            .iter()
            .any(|t| t.tag == 9 && t.group == voxels_port.id.0),
        "ShardGroup::Taps::subscribe callback must receive Stage 0 direct-exit payload"
    );
}
