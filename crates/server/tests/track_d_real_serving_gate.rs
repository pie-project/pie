//! Phase 2 Track D — Real Serving Integration Gate (`CohortScheduler` + `ShardGroup`
//! + `VmTracker` + `backend-cpu` loopback shards).

#![cfg(feature = "net")]

mod common;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use backend_cpu::exchange::MeshComm;
use backend_cpu::{CpuBackend, deterministic_weights};
use common::argmax;
use engine::StepRules;
use engine::fire::{FrameSubmission, KvDelta, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use engine::wire::{
    MeshDims, PageKind, ShardCoord, ShardGroupPlan, ShardHandshake, ShardLoadPlan, StageAssignment,
    UnpinMode, WaveSlot,
};
use poem::{Dtype, ForwardHybrid, Input, Platform, Split, StateRows, Trace, Weight, ops};
use poem_compiler::project::{MeshPlan, project_all_stages};
use runtime::scheduler::ProcessId;
use runtime::scheduler::cohort::{CohortScheduler, StepKind};
use runtime::store::vm::VmTracker;
use shard::Shard;
use shard::group::ShardGroup;

fn four_layer_trace() -> Trace {
    struct FourLayer;
    impl ForwardHybrid for FourLayer {
        fn states(&self) -> StateRows {
            StateRows::new()
        }
        fn forward(&self, inputs: Input) {
            let (hidden, inter, vocab) = (16u64, 16u64, 32u64);
            let w_cut = |n: String, shape: [u64; 2], axis: u32| Weight {
                shard: Split::Cut {
                    axis,
                    segments: vec![shape[axis as usize]],
                    heads: Vec::new(),
                },
                ..Weight::sym(n, shape, Dtype::F32)
            };
            let mut h = ops::gather::embed(
                &inputs.tokens(),
                &Weight::sym("embed_tokens", [vocab, hidden], Dtype::F32),
                vocab as u32,
            );
            for l in 0..4u32 {
                let x = ops::elemwise::rmsnorm(
                    &h,
                    &Weight::sym(format!("layers.{l}.norm"), [hidden], Dtype::F32),
                    1e-6,
                );
                let mid =
                    ops::linear::matmul(&x, &w_cut(format!("layers.{l}.up"), [inter, hidden], 0));
                let delta = ops::linear::matmul(
                    &mid,
                    &w_cut(format!("layers.{l}.down"), [hidden, inter], 1),
                );
                h = ops::elemwise::add(&h, &delta);
            }
            let logits =
                ops::linear::lm_head(&h, &Weight::sym("lm_head", [vocab, hidden], Dtype::F32));
            poem::output("logits", &logits, None);
        }
    }
    let mut trace = poem::trace_hybrid("track-d-real-serving", &FourLayer, Platform::Cuda);
    for decl in &mut trace.values {
        if let poem_ir::Ty::Tensor { dtype, .. } = &mut decl.ty
            && *dtype == Dtype::Bf16
        {
            *dtype = Dtype::F32;
        }
    }
    trace
}

fn load_req(trace: Trace, pp: u32) -> LoadRequest {
    LoadRequest {
        trace,
        checkpoint: Checkpoint::None,
        budgets: Budgets {
            max_lanes: 8,
            max_tokens: 128,
            max_context: 128,
            page_size: 16,
            ..Budgets::default()
        },
        residency: Residency::default(),
        ordinal: 0,
        frames_in_flight: u8::try_from(pp.max(1)).unwrap_or(1),
        steps: StepRules::default(),
        contract: None,
    }
}

fn build_group(
    whole: &Trace,
    pp: u32,
    tp: u32,
    seed: u64,
    fault: Option<(u32, u64, &str)>,
) -> ShardGroup {
    let weights = deterministic_weights(seed);
    let mut stages = Vec::with_capacity(pp as usize);
    let (mut shards, mut shard_plans) = (BTreeMap::new(), BTreeMap::new());
    if pp == 1 && tp == 1 {
        let mut backend = CpuBackend::with_weights(weights);
        if let Some((0, f, r)) = fault {
            backend = backend.with_fault_on_frame(f, r);
        }
        shards.insert(0, Shard::loopback(Box::new(backend)));
        shard_plans.insert(
            0,
            ShardLoadPlan {
                handshake: ShardHandshake::default(),
                coord: ShardCoord::default(),
                request: load_req(whole.clone(), 1),
                comm: Default::default(),
                global_analysis: None,
            },
        );
        stages.push(StageAssignment {
            pp_stage: 0,
            tp_size: 1,
            layer_start: 0,
            layer_end: 4,
            shard_ids: vec![0],
            backend_kind: "cpu".into(),
        });
    } else {
        let projections =
            project_all_stages(whole, &MeshPlan::new(pp, tp, 1)).expect("project stages");
        let grid = MeshComm::build_grid(pp as usize, tp as usize, 1);
        for (s, proj) in projections.iter().enumerate() {
            let mut ids = Vec::with_capacity(tp as usize);
            for t in 0..tp as usize {
                let sid = (s as u32) * tp + (t as u32);
                ids.push(sid);
                let mut backend =
                    CpuBackend::with_mesh(Arc::clone(&weights), grid[&(s, t, 0)].clone());
                if let Some((f_sid, f_frame, reason)) = fault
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
                        request: load_req(proj.trace.clone(), pp),
                        comm: Default::default(),
                        global_analysis: None,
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

fn make_submission(slot: u32, tokens: &[u32], start: u32, kv_pages: &[u32]) -> FrameSubmission {
    let mut lane = Lane {
        slot,
        tokens: tokens.to_vec(),
        positions: (0..tokens.len() as u32).map(|i| start + i).collect(),
        kv: KvDelta {
            held: start,
            ..KvDelta::default()
        },
        readout: Readout::Last,
        ..Lane::default()
    };
    if !kv_pages.is_empty() {
        lane.tables
            .push((engine::chunk::ShapeId(0), kv_pages.to_vec()));
    }
    FrameSubmission {
        steps: vec![Step {
            lanes: vec![lane],
            ..Step::default()
        }],
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn wave_vals(group: &mut ShardGroup, wave: u32, sub: &FrameSubmission) -> Vec<f32> {
    group.submit_wave(wave, sub).unwrap().steps[0].readouts[0]
        .values
        .clone()
}

fn assert_tp_close(got: &[f32], expected: &[f32], label: &str) {
    assert_eq!(got.len(), expected.len(), "{label}");
    let max_diff = got
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff <= 1e-5, "{label}: max diff {max_diff} > 1e-5");
    assert_eq!(argmax(got), argmax(expected), "{label}: argmax mismatch");
}

#[test]
fn pp_cohort_scheduler_and_shard_group_match_oracle_and_isolate_faults() {
    let trace = four_layer_trace();
    let (mut oracle, mut pp2, mut pp2_tp2) = (
        build_group(&trace, 1, 1, 1337, None),
        build_group(&trace, 2, 1, 1337, None),
        build_group(&trace, 2, 2, 1337, None),
    );
    let mut pp2_fault = build_group(&trace, 2, 1, 1337, Some((1, 2, "injected stage-1 fault")));
    assert_eq!(
        (oracle.pp_stages(), pp2.pp_stages(), pp2_tp2.pp_stages()),
        (1, 2, 2)
    );

    let mut sched = CohortScheduler::new(2, 1, 8, 128);
    let (lane_a, lane_b) = (ProcessId::from_u128(101), ProcessId::from_u128(102));
    assert_ne!(sched.admit_lane(lane_a), sched.admit_lane(lane_b));

    let sub_a0 = make_submission(0, &[1, 5, 9, 13], 0, &[]);
    let sub_b0 = make_submission(1, &[2, 6, 10], 0, &[]);
    let sub_a1 = make_submission(0, &[17], 4, &[]);
    let (r_o_a0, r_o_b0, r_o_a1) = (
        wave_vals(&mut oracle, 0, &sub_a0),
        wave_vals(&mut oracle, 0, &sub_b0),
        wave_vals(&mut oracle, 0, &sub_a1),
    );

    let (_, slot_a) = sched.start_step(lane_a, StepKind::PrefillChunk).unwrap();
    let (_, slot_b) = sched.start_step(lane_b, StepKind::PrefillChunk).unwrap();
    assert_ne!(slot_a, slot_b);
    let (r_pp2_a0, r_pp2_b0) = (
        wave_vals(&mut pp2, slot_a.0, &sub_a0),
        wave_vals(&mut pp2, slot_b.0, &sub_b0),
    );
    sched.on_wave_settled(slot_a, &[(lane_a, StepKind::PrefillChunk)]);
    sched.on_wave_settled(slot_b, &[(lane_b, StepKind::PrefillChunk)]);

    let (_, slot_a_dec) = sched.start_step(lane_a, StepKind::Decode).unwrap();
    assert!(sched.start_step(lane_a, StepKind::Decode).is_none());
    let r_pp2_a1 = wave_vals(&mut pp2, slot_a_dec.0, &sub_a1);
    sched.on_wave_settled(slot_a_dec, &[(lane_a, StepKind::Decode)]);

    assert_eq!(bits(&r_pp2_a0), bits(&r_o_a0));
    assert_eq!(bits(&r_pp2_b0), bits(&r_o_b0));
    assert_eq!(bits(&r_pp2_a1), bits(&r_o_a1));

    assert_tp_close(
        &wave_vals(&mut pp2_tp2, 0, &sub_a0),
        &r_o_a0,
        "PP=2xTP=2 A prefill",
    );
    assert_tp_close(
        &wave_vals(&mut pp2_tp2, 1, &sub_b0),
        &r_o_b0,
        "PP=2xTP=2 B prefill",
    );
    assert_tp_close(
        &wave_vals(&mut pp2_tp2, 0, &sub_a1),
        &r_o_a1,
        "PP=2xTP=2 A decode",
    );

    // Mid-pipeline fault isolation: Frame 2 faults on Stage 1 (shard_id=1); Frame 3 stays bitwise exact.
    assert_eq!(bits(&wave_vals(&mut pp2_fault, 0, &sub_a0)), bits(&r_o_a0));
    let (_, fault_slot) = sched.start_step(lane_b, StepKind::PrefillChunk).unwrap();
    assert!(
        pp2_fault
            .submit_wave(fault_slot.0, &sub_b0)
            .unwrap_err()
            .to_string()
            .contains("injected stage-1 fault")
    );
    let faults = pp2_fault.drain_faults();
    assert!(!faults.is_empty() && faults.iter().all(|f| (f.shard_id, f.pp_stage) == (1, 1)));
    sched.on_wave_fault(fault_slot, &[lane_b]);
    assert!(
        sched.can_admit_step(lane_a, StepKind::Decode)
            && sched.can_admit_step(lane_b, StepKind::Decode)
    );
    assert_eq!(bits(&wave_vals(&mut pp2_fault, 0, &sub_a1)), bits(&r_o_a1));
}

#[test]
fn evicted_droppable_pin_failure_and_active_pin_debt_preemption_through_vm_tracker() {
    let mut group = build_group(&four_layer_trace(), 2, 1, 2025, None);
    let tracker = Arc::new(VmTracker::new(128));
    let (t_evict, t_cap) = (Arc::clone(&tracker), Arc::clone(&tracker));
    group.on_evict(Arc::new(move |k, p| t_evict.on_evicted(k, p)));
    group.on_capacity_change(Arc::new(move |u| t_cap.on_capacity(u)));

    let invalidated = Arc::new(Mutex::new(Vec::new()));
    let inv_cb = Arc::clone(&invalidated);
    tracker.set_eviction_handler(Arc::new(move |k, p| {
        if k == PageKind::Kv {
            inv_cb.lock().unwrap().extend_from_slice(p);
        }
    }));

    tracker.note_alloc(PageKind::Kv, &[10, 11, 12, 13]);
    let sub_prefill = make_submission(0, &[3, 7, 11], 0, &[10, 11]);
    tracker.flush_before_fire(&mut group, &sub_prefill).unwrap();
    let baseline = wave_vals(&mut group, 0, &sub_prefill);

    tracker.note_unpin(PageKind::Kv, &[10, 11], UnpinMode::Droppable);
    assert!(tracker.flush_pending_ops(&mut group).unwrap() >= 1);
    group.update_shard_budget(1, Some(2 * 4096), 0.9).unwrap();
    let evicted = invalidated.lock().unwrap().clone();
    assert!(evicted.contains(&10) && evicted.contains(&11));

    assert!(matches!(
        group.pin_pages(PageKind::Kv, &[10]),
        Err(engine::Error::Exhausted { .. })
    ));

    tracker.note_alloc(PageKind::Kv, &[30, 31]);
    let sub_reprefill = make_submission(0, &[3, 7, 11], 0, &[30, 31]);
    tracker
        .flush_before_fire(&mut group, &sub_reprefill)
        .unwrap();
    assert_eq!(
        bits(&wave_vals(&mut group, 0, &sub_reprefill)),
        bits(&baseline)
    );

    let debt_fires = Arc::new(AtomicUsize::new(0));
    let (df_cb, t_debt) = (Arc::clone(&debt_fires), Arc::clone(&tracker));
    tracker.set_debt_handler(Arc::new(move |debt_pages, _| {
        df_cb.fetch_add(1, Ordering::Relaxed);
        if debt_pages > 0 {
            t_debt.note_unpin(PageKind::Kv, &[12, 13], UnpinMode::Preserve);
        }
    }));
    group.update_shard_budget(1, Some(2 * 4096), 0.95).unwrap();
    assert_eq!(
        (
            debt_fires.load(Ordering::Relaxed),
            tracker.active_pin_debt(),
            tracker.unpin_preserve_count()
        ),
        (1, 2, 2)
    );
    assert!(tracker.flush_pending_ops(&mut group).unwrap() >= 1);
    group.update_shard_budget(1, Some(2 * 4096), 0.5).unwrap();
    assert_eq!(
        (
            tracker.active_pin_debt(),
            debt_fires.load(Ordering::Relaxed)
        ),
        (0, 1)
    );
}

#[test]
fn cohort_scheduler_wave_slot_mapping_matches_shard_group_spec() {
    let group = build_group(&four_layer_trace(), 2, 2, 99, None);
    let spec = group.spec();
    assert_eq!(
        (
            spec.mesh.pp,
            spec.mesh.tp,
            spec.eta_owner().coord.pp_stage,
            spec.eta_owner().coord.tp_rank
        ),
        (2, 2, 1, 0)
    );
    assert_eq!(spec.wave_slot_for(engine::wire::CohortId(0)), WaveSlot(0));
    assert_eq!(spec.wave_slot_for(engine::wire::CohortId(1)), WaveSlot(1));
    assert_eq!(spec.wave_slot_for(engine::wire::CohortId(2)), WaveSlot(0));
}

#[test]
fn sixty_four_token_concurrent_multi_prompt_pp_tp_matches_single_rank() {
    let trace = four_layer_trace();
    let (mut oracle, mut pp2, mut pp2_tp2) = (
        build_group(&trace, 1, 1, 4242, None),
        build_group(&trace, 2, 1, 4242, None),
        build_group(&trace, 2, 2, 4242, None),
    );
    let prompts: [&[u32]; 3] = [&[1, 4, 7, 10, 13], &[2, 5, 8, 11, 14, 17], &[3, 6, 9, 12]];
    let decode_steps = 64usize;
    let run = |group: &mut ShardGroup| -> Vec<Vec<u32>> {
        let mut sched = CohortScheduler::new(group.pp_stages(), 1, 8, 128);
        let lanes: Vec<ProcessId> = (0..prompts.len())
            .map(|i| ProcessId::from_u128(500 + i as u128))
            .collect();
        for &l in &lanes {
            sched.admit_lane(l);
        }
        let mut generated = vec![Vec::with_capacity(decode_steps); prompts.len()];
        let mut pos: Vec<u32> = prompts.iter().map(|p| p.len() as u32).collect();
        for (slot, (&prompt, &lane)) in prompts.iter().zip(&lanes).enumerate() {
            let (_, wave) = sched.start_step(lane, StepKind::PrefillChunk).unwrap();
            generated[slot].push(argmax(&wave_vals(
                group,
                wave.0,
                &make_submission(slot as u32, prompt, 0, &[]),
            )));
            sched.on_wave_settled(wave, &[(lane, StepKind::PrefillChunk)]);
        }
        for _ in 1..decode_steps {
            for (slot, &lane) in lanes.iter().enumerate() {
                let (_, wave) = sched.start_step(lane, StepKind::Decode).unwrap();
                let prev = *generated[slot].last().unwrap();
                generated[slot].push(argmax(&wave_vals(
                    group,
                    wave.0,
                    &make_submission(slot as u32, &[prev], pos[slot], &[]),
                )));
                pos[slot] += 1;
                sched.on_wave_settled(wave, &[(lane, StepKind::Decode)]);
            }
        }
        generated
    };
    let (oracle_t, pp2_t, pp2_tp2_t) = (run(&mut oracle), run(&mut pp2), run(&mut pp2_tp2));
    for i in 0..prompts.len() {
        assert_eq!(oracle_t[i].len(), decode_steps);
        assert_eq!(pp2_t[i], oracle_t[i], "PP=2xTP=1 mismatch on prompt {i}");
        assert_eq!(
            pp2_tp2_t[i], oracle_t[i],
            "PP=2xTP=2 mismatch on prompt {i}"
        );
    }
}
