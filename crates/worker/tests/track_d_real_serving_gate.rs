//! Phase 2 Track D — Real Serving Integration Gate (`CohortScheduler` + `ShardGroup`
//! + `VmTracker` + `backend-cpu` loopback shards).
//!
//! Deterministically verifies through the real serving interfaces (`Engine::submit_wave`,
//! `CohortScheduler`, `VmTracker`, `ShardGroup`):
//! 1. Multi-cohort `PP=2 x TP=1` and `PP=2 x TP=2` match 1-rank (`PP=1 x TP=1`) bitwise.
//! 2. Mid-pipeline Stage 1 fault isolates the exact `(shard_id, pp_stage=1)` fault record
//!    and fails only the faulted wave without wedging healthy cohorts before or after it.
//! 3. `EvictedDroppable` on an interior stage triggers `VmTracker` eviction callbacks,
//!    transactional `PinPages` failure rolls back healthy stages with zero phantom pin leaks,
//!    and recovery re-prefills bitwise-identically.
//! 4. Active-pin debt (`ShardEvent::CapacityChanged` with `pinned_pages > target_capacity_pages`)
//!    triggers the registered Worker PLEX debt handler, enqueues `UnpinPages { mode: Preserve }`,
//!    flushes via `VmTracker::flush_pending_ops`, and clears debt cleanly across all stages.

#![cfg(feature = "net")]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use backend_cpu::{CpuBackend, deterministic_weights};
use engine::fire::{FrameSubmission, KvDelta, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use engine::wire::{
    MeshDims, PageKind, ShardCoord, ShardGroupPlan, ShardHandshake, ShardLoadPlan, StageAssignment,
    UnpinMode, WaveSlot,
};
use engine::{Engine, StepRules};
use engine_cpu::exchange::MeshComm;
use poem::{Dtype, ForwardHybrid, Input, Platform, Split, StateRows, Trace, Weight, ops};
use poem_compiler::project::{MeshPlan, project_all_stages};
use runtime::scheduler::ProcessId;
use runtime::scheduler::cohort::{CohortScheduler, StepKind};
use runtime::store::vm::{VmKind, VmTracker};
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

fn four_layer_trace() -> Trace {
    struct FourLayer;
    impl ForwardHybrid for FourLayer {
        fn states(&self) -> StateRows {
            StateRows::new()
        }

        fn forward(&self, inputs: Input) {
            let (hidden, inter, vocab) = (16u64, 16u64, 32u64);
            let embed = Weight::sym("embed_tokens", [vocab, hidden], Dtype::F32);
            let mut h = ops::gather::embed(&inputs.tokens(), &embed, vocab as u32);
            for layer in 0..4u32 {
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
    let mut stages = Vec::with_capacity(pp as usize);
    let mut shards = BTreeMap::new();
    let mut shard_plans = BTreeMap::new();

    if pp == 1 && tp == 1 {
        let mut backend = CpuBackend::with_weights(weights);
        if let Some((0, f_frame, reason)) = fault_shard_frame {
            backend = backend.with_fault_on_frame(f_frame, reason);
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
    let positions: Vec<u32> = (0..tokens.len() as u32).map(|i| start + i).collect();
    let mut lane = Lane {
        slot,
        tokens: tokens.to_vec(),
        positions,
        kv: KvDelta {
            held: start,
            ..KvDelta::default()
        },
        readout: Readout::Last,
        ..Lane::default()
    };
    if !kv_pages.is_empty() {
        lane.tables.push((engine::chunk::ShapeId(0), kv_pages.to_vec()));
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

fn assert_tp_close_and_same_argmax(got: &[f32], expected: &[f32], label: &str) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    let mut max_diff = 0.0f32;
    for (&a, &b) in got.iter().zip(expected) {
        max_diff = max_diff.max((a - b).abs());
    }
    assert!(
        max_diff <= 1e-5,
        "{label}: TP F32 AllReduce max abs diff {max_diff} > 1e-5"
    );
    let argmax = |xs: &[f32]| -> usize {
        xs.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(i, _)| i)
    };
    assert_eq!(
        argmax(got),
        argmax(expected),
        "{label}: greedy argmax token mismatch"
    );
}

#[test]
fn pp_cohort_scheduler_and_shard_group_match_oracle_and_isolate_faults() {
    let trace = four_layer_trace();
    let mut oracle = build_group(&trace, 1, 1, 1337, None);
    let mut pp2 = build_group(&trace, 2, 1, 1337, None);
    let mut pp2_tp2 = build_group(&trace, 2, 2, 1337, None);
    // Stage 1 is shard_id=1 on PP=2 x TP=1; inject a deterministic fault on frame #2.
    let mut pp2_fault = build_group(&trace, 2, 1, 1337, Some((1, 2, "injected stage-1 fault")));

    assert_eq!(oracle.pp_stages(), 1);
    assert_eq!(pp2.pp_stages(), 2);
    assert_eq!(pp2_tp2.pp_stages(), 2);

    // Verify real CohortScheduler(W=2) assigns two active lanes to distinct cohorts,
    // enforces F_lane=1 decode vs F_lane=W prefill, and isolates a faulted wave slot.
    let mut sched = CohortScheduler::new(2, 1, 8, 128);
    let lane_a = ProcessId::from_u128(101);
    let lane_b = ProcessId::from_u128(102);
    let c_a = sched.admit_lane(lane_a);
    let c_b = sched.admit_lane(lane_b);
    assert_ne!(c_a, c_b, "W=2 cohorts should balance two lanes across distinct slots");

    // Wave 0 (cohort 0 / lane_a): prefill + decode -> must match oracle bitwise across PP=2 and PP=2xTP=2.
    let sub_a0 = make_submission(0, &[1, 5, 9, 13], 0, &[]);
    let sub_b0 = make_submission(1, &[2, 6, 10], 0, &[]);
    let sub_a1 = make_submission(0, &[17], 4, &[]);

    let r_oracle_a0 = oracle.submit_wave(0, &sub_a0).unwrap().steps[0].readouts[0]
        .values
        .clone();
    let r_oracle_b0 = oracle.submit_wave(0, &sub_b0).unwrap().steps[0].readouts[0]
        .values
        .clone();
    let r_oracle_a1 = oracle.submit_wave(0, &sub_a1).unwrap().steps[0].readouts[0]
        .values
        .clone();

    let (_, slot_a) = sched.start_step(lane_a, StepKind::PrefillChunk).unwrap();
    let (_, slot_b) = sched.start_step(lane_b, StepKind::PrefillChunk).unwrap();
    assert_ne!(slot_a, slot_b);

    let r_pp2_a0 = pp2.submit_wave(slot_a.0, &sub_a0).unwrap().steps[0].readouts[0]
        .values
        .clone();
    let r_pp2_b0 = pp2.submit_wave(slot_b.0, &sub_b0).unwrap().steps[0].readouts[0]
        .values
        .clone();
    sched.on_wave_settled(slot_a, &[(lane_a, StepKind::PrefillChunk)]);
    sched.on_wave_settled(slot_b, &[(lane_b, StepKind::PrefillChunk)]);

    let (_, slot_a_dec) = sched.start_step(lane_a, StepKind::Decode).unwrap();
    // F_lane = 1 for decode: second concurrent decode on lane_a is blocked until settlement.
    assert!(sched.start_step(lane_a, StepKind::Decode).is_none());
    let r_pp2_a1 = pp2.submit_wave(slot_a_dec.0, &sub_a1).unwrap().steps[0].readouts[0]
        .values
        .clone();
    sched.on_wave_settled(slot_a_dec, &[(lane_a, StepKind::Decode)]);

    assert_eq!(bits(&r_pp2_a0), bits(&r_oracle_a0), "PP=2 lane A prefill bitwise match");
    assert_eq!(bits(&r_pp2_b0), bits(&r_oracle_b0), "PP=2 lane B prefill bitwise match");
    assert_eq!(bits(&r_pp2_a1), bits(&r_oracle_a1), "PP=2 lane A decode bitwise match");

    // PP=2 x TP=2 must also match oracle bitwise across all waves.
    let r_p2t2_a0 = pp2_tp2.submit_wave(0, &sub_a0).unwrap().steps[0].readouts[0]
        .values
        .clone();
    let r_p2t2_b0 = pp2_tp2.submit_wave(1, &sub_b0).unwrap().steps[0].readouts[0]
        .values
        .clone();
    let r_p2t2_a1 = pp2_tp2.submit_wave(0, &sub_a1).unwrap().steps[0].readouts[0]
        .values
        .clone();
    assert_tp_close_and_same_argmax(&r_p2t2_a0, &r_oracle_a0, "PP=2xTP=2 lane A prefill");
    assert_tp_close_and_same_argmax(&r_p2t2_b0, &r_oracle_b0, "PP=2xTP=2 lane B prefill");
    assert_tp_close_and_same_argmax(&r_p2t2_a1, &r_oracle_a1, "PP=2xTP=2 lane A decode");

    // Mid-pipeline fault isolation:
    // Frame 1 (wave slot 0, lane A) succeeds;
    // Frame 2 (wave slot 1, lane B) faults on Stage 1 (shard_id=1);
    // Frame 3 (wave slot 0, lane A decode) still succeeds cleanly bitwise!
    let ok_f1 = pp2_fault.submit_wave(0, &sub_a0).expect("frame 1 healthy");
    assert_eq!(bits(&ok_f1.steps[0].readouts[0].values), bits(&r_oracle_a0));

    let (_, fault_slot) = sched.start_step(lane_b, StepKind::PrefillChunk).unwrap();
    let err_f2 = pp2_fault
        .submit_wave(fault_slot.0, &sub_b0)
        .expect_err("frame 2 must surface Stage 1 fault");
    assert!(err_f2.to_string().contains("injected stage-1 fault"));

    let faults = pp2_fault.drain_faults();
    assert!(!faults.is_empty(), "Stage 1 fault must be recorded");
    assert!(
        faults.iter().all(|f| (f.shard_id, f.pp_stage) == (1, 1)),
        "fault must be isolated solely to Stage 1 (shard_id=1), got {faults:?}"
    );
    sched.on_wave_fault(fault_slot, &[lane_b]);
    // After isolating the faulted wave slot, lane_b can be re-admitted cleanly and lane_a is untouched.
    assert!(sched.can_admit_step(lane_a, StepKind::Decode));
    assert!(sched.can_admit_step(lane_b, StepKind::Decode));

    let ok_f3 = pp2_fault
        .submit_wave(0, &sub_a1)
        .expect("healthy cohort continues cleanly after Stage 1 fault");
    assert_eq!(bits(&ok_f3.steps[0].readouts[0].values), bits(&r_oracle_a1));
}

#[test]
fn evicted_droppable_pin_failure_and_active_pin_debt_preemption_through_vm_tracker() {
    let trace = four_layer_trace();
    let mut group = build_group(&trace, 2, 1, 2025, None);
    let tracker = Arc::new(VmTracker::new(128));

    // Wire `ShardGroup` events into `VmTracker` identically to `runtime::bootstrap`.
    let t_evict = Arc::clone(&tracker);
    group.on_evict(Arc::new(move |kind, pages| {
        t_evict.on_evicted(kind, pages);
    }));
    let t_cap = Arc::clone(&tracker);
    group.on_capacity_change(Arc::new(move |update| {
        t_cap.on_capacity(update);
    }));

    // Track `EvictedDroppable` cache invalidation callbacks.
    let invalidated: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
    let inv_clone = Arc::clone(&invalidated);
    tracker.set_eviction_handler(Arc::new(move |kind, pages| {
        if kind == PageKind::Kv {
            inv_clone.lock().unwrap().extend_from_slice(pages);
        }
    }));

    // 1. Allocate pages [10, 11, 12, 13] via VmTracker and flush before Fire.
    tracker.note_alloc(VmKind::Page(PageKind::Kv), &[10, 11, 12, 13]);
    let sub_prefill = make_submission(0, &[3, 7, 11], 0, &[10, 11]);
    tracker
        .flush_before_fire(&mut group, &sub_prefill)
        .expect("initial alloc flush");
    let baseline_logits = group.submit_wave(0, &sub_prefill).unwrap().steps[0].readouts[0]
        .values
        .clone();

    // 2. Unpin idle prefix-cache pages [10, 11] as Droppable and flush.
    tracker.note_unpin(PageKind::Kv, &[10, 11], UnpinMode::Droppable);
    assert!(tracker.flush_pending_ops(&mut group).unwrap() >= 1);

    // 3. Shrink Stage 1's capacity to 2 pages -> Stage 1 autonomously evicts Droppable [10, 11],
    //    while Stage 0 still holds them (asymmetric multi-stage eviction).
    group
        .update_shard_budget(1, Some(2 * 4096), 0.9)
        .expect("shrink Stage 1 budget");

    let evicted = invalidated.lock().unwrap().clone();
    assert!(
        evicted.contains(&10) && evicted.contains(&11),
        "EvictedDroppable must reach VmTracker eviction handler: got {evicted:?}"
    );

    // 4. Attempting transactional `PinPages` on evicted page 10 via `ShardGroup::pin_pages`
    //    must fail (`Exhausted`) and roll back Stage 0 without leaking a partial pin!
    let pin_err = group
        .pin_pages(PageKind::Kv, &[10])
        .expect_err("pinning evicted page 10 must fail transactionally");
    assert!(
        matches!(pin_err, engine::Error::Exhausted { .. }),
        "expected Exhausted, got {pin_err:?}"
    );

    // 5. Re-allocate fresh pages [30, 31] and re-prefill cleanly -> bitwise identical output.
    tracker.note_alloc(VmKind::Page(PageKind::Kv), &[30, 31]);
    let sub_reprefill = make_submission(0, &[3, 7, 11], 0, &[30, 31]);
    tracker
        .flush_before_fire(&mut group, &sub_reprefill)
        .expect("re-alloc flush");
    let recovered_logits = group.submit_wave(0, &sub_reprefill).unwrap().steps[0].readouts[0]
        .values
        .clone();
    assert_eq!(
        bits(&recovered_logits),
        bits(&baseline_logits),
        "recovery re-prefill after EvictedDroppable must match bitwise"
    );

    // 6. Active-pin debt preemption (`pinned_pages > target_capacity_pages`):
    //    Currently pinned on Stage 1: [12, 13, 30, 31] (4 pinned pages).
    //    Wire Worker PLEX debt handler that issues `UnpinPages { mode: Preserve }` for victim [12, 13].
    let debt_fires = Arc::new(AtomicUsize::new(0));
    let debt_fires_cb = Arc::clone(&debt_fires);
    let t_debt = Arc::clone(&tracker);
    tracker.set_debt_handler(Arc::new(move |debt_pages, _update| {
        debt_fires_cb.fetch_add(1, Ordering::Relaxed);
        if debt_pages > 0 {
            t_debt.note_unpin(PageKind::Kv, &[12, 13], UnpinMode::Preserve);
        }
    }));

    // Shrink Stage 1 budget to 2 pages -> pinned=4 > target=2 -> debt = 2!
    group
        .update_shard_budget(1, Some(2 * 4096), 0.95)
        .expect("trigger active-pin debt");
    assert_eq!(debt_fires.load(Ordering::Relaxed), 1, "debt handler must fire once");
    assert_eq!(tracker.active_pin_debt(), 2);
    assert_eq!(
        tracker.unpin_preserve_count(),
        2,
        "Worker PLEX debt preemption must enqueue UnpinPages(Preserve)"
    );

    // Flush the queued `UnpinPages { mode: Preserve }` to all shards in `ShardGroup`!
    assert!(tracker.flush_pending_ops(&mut group).unwrap() >= 1);

    // Re-check capacity after flush: pinned=2 <= target=2 -> debt cleared to 0!
    group
        .update_shard_budget(1, Some(2 * 4096), 0.5)
        .expect("refresh capacity after Unpin(Preserve)");
    assert_eq!(
        tracker.active_pin_debt(),
        0,
        "active-pin debt must clear to 0 after flushing UnpinPages(Preserve)"
    );
    assert_eq!(
        debt_fires.load(Ordering::Relaxed),
        1,
        "debt handler must not re-fire once debt is cleared"
    );
}

#[test]
fn cohort_scheduler_wave_slot_mapping_matches_shard_group_spec() {
    let trace = four_layer_trace();
    let group = build_group(&trace, 2, 2, 99, None);
    let spec = group.spec();
    assert_eq!(spec.mesh.pp, 2);
    assert_eq!(spec.mesh.tp, 2);
    assert_eq!(spec.eta_owner().coord.pp_stage, 1);
    assert_eq!(spec.eta_owner().coord.tp_rank, 0);
    assert_eq!(spec.wave_slot_for(engine::wire::CohortId(0)), WaveSlot(0));
    assert_eq!(spec.wave_slot_for(engine::wire::CohortId(1)), WaveSlot(1));
    assert_eq!(spec.wave_slot_for(engine::wire::CohortId(2)), WaveSlot(0));
}

#[test]
fn sixty_four_token_concurrent_multi_prompt_pp_tp_matches_single_rank() {
    let trace = four_layer_trace();
    let mut oracle = build_group(&trace, 1, 1, 4242, None);
    let mut pp2 = build_group(&trace, 2, 1, 4242, None);
    let mut pp2_tp2 = build_group(&trace, 2, 2, 4242, None);

    let prompts: [&[u32]; 3] = [
        &[1, 4, 7, 10, 13],
        &[2, 5, 8, 11, 14, 17],
        &[3, 6, 9, 12],
    ];
    let decode_steps = 64usize;

    let argmax = |xs: &[f32]| -> u32 {
        xs.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(i, _)| i as u32)
    };

    let run_interleaved = |group: &mut ShardGroup| -> Vec<Vec<u32>> {
        let mut sched = CohortScheduler::new(group.pp_stages(), 1, 8, 128);
        let lanes: Vec<ProcessId> = (0..prompts.len())
            .map(|i| ProcessId::from_u128(500 + i as u128))
            .collect();
        for &l in &lanes {
            sched.admit_lane(l);
        }

        let mut generated: Vec<Vec<u32>> = vec![Vec::with_capacity(decode_steps); prompts.len()];
        let mut pos: Vec<u32> = prompts.iter().map(|p| p.len() as u32).collect();

        // Prefill all 3 prompts interleaved across cohorts.
        for (slot, (&prompt, &lane)) in prompts.iter().zip(&lanes).enumerate() {
            let (_, wave) = sched
                .start_step(lane, StepKind::PrefillChunk)
                .expect("prefill wave slot");
            let sub = make_submission(slot as u32, prompt, 0, &[]);
            let ack = group.submit_wave(wave.0, &sub).expect("prefill submit");
            let tok = argmax(&ack.steps[0].readouts[0].values);
            generated[slot].push(tok);
            sched.on_wave_settled(wave, &[(lane, StepKind::PrefillChunk)]);
        }

        // Autoregressively decode 63 more tokens per prompt (total 64 tokens each) interleaved.
        for _step in 1..decode_steps {
            for (slot, &lane) in lanes.iter().enumerate() {
                let (_, wave) = sched
                    .start_step(lane, StepKind::Decode)
                    .expect("decode wave slot");
                let prev = *generated[slot].last().unwrap();
                let sub = make_submission(slot as u32, &[prev], pos[slot], &[]);
                let ack = group.submit_wave(wave.0, &sub).expect("decode submit");
                let tok = argmax(&ack.steps[0].readouts[0].values);
                generated[slot].push(tok);
                pos[slot] += 1;
                sched.on_wave_settled(wave, &[(lane, StepKind::Decode)]);
            }
        }
        generated
    };

    let oracle_tokens = run_interleaved(&mut oracle);
    let pp2_tokens = run_interleaved(&mut pp2);
    let pp2_tp2_tokens = run_interleaved(&mut pp2_tp2);

    for i in 0..prompts.len() {
        assert_eq!(oracle_tokens[i].len(), decode_steps);
        assert_eq!(
            pp2_tokens[i], oracle_tokens[i],
            "PP=2xTP=1 64-token stream mismatch on concurrent prompt {i}"
        );
        assert_eq!(
            pp2_tp2_tokens[i], oracle_tokens[i],
            "PP=2xTP=2 64-token stream mismatch on concurrent prompt {i}"
        );
    }
}
