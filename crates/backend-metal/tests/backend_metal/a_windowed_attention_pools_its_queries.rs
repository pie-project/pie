#![cfg(target_vendor = "apple")]

//! Hiera's windowed attention over a clip's voxels: tiled into windows, its
//! queries max-pooled 2 x 2 and tiled at half the window, each pooled window
//! attending its whole window's rows. Read beside a class of wider values,
//! its planes are laid at a fraction of the fire's rows, rounded up past the
//! rows a clip holds, its windows' bounds among them. A larger clip is fired
//! first, which leaves large values where the next one's rows end.
//! backend-cuda's `a_windowed_attention_pools_its_queries` is the same test.

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step, StepVoxels};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use poem::ops::{attn, conv, elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, InputAxis, Platform, Request, StateRows, Value, fact};
use poem_ir::{RaggedMask, RowCount};

use crate::a_refused_lane_is_refused_alone::{contract_for, table, write};

const C: usize = 64;
const WINDOW: usize = 4;
const SHARE: [u32; 2] = [1, 1];
/// The voxels a lane of the windowed class reads at most, and of the wider.
const MOST: [u32; 2] = [48, 25];

struct Windowed;

impl ForwardHybrid for Windowed {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        (inputs.recorder()).declare_switch("stream", &["windows", "wide"]);
        let own = inputs.on(fact::switch_is("stream", "windows"));
        let x = own.input(
            "voxels",
            Dtype::Bf16,
            InputAxis::Voxel,
            C as u32,
            Some(RowCount::Most(MOST[0])),
        );
        let (g, w) = (own.grid(), WINDOW as u32);
        let (rows, kv) = conv::windows(&x, &g, [w, w], SHARE);
        let (q, pg) = conv::max_down(&x, &g, [1, 2, 2]);
        let (qw, qp) = conv::windows(&q, &pg, [w / 2, w / 2], SHARE);
        let scale = 1.0 / (C as f32).sqrt();
        let o = attn::ragged(
            &qw,
            &rows,
            &rows,
            &qp,
            &kv,
            C as u32,
            scale,
            RaggedMask::None,
        )
        .unwrap();
        let y = conv::unwindows(&o, &pg, [w / 2, w / 2], SHARE);
        // Through a plane of large values wide enough to lie over the rest.
        let large = elemwise::mul_scalar(1e9, &elemwise::cast(&y, Dtype::F32));
        let wide = gather::concat_cols(&[&large; 16]);
        let y = elemwise::mul_scalar(1e-9, &gather::slice(&wide, 0, C as u32));
        let pooled = conv::patchify(&y, &pg, [1, 1, 1], &own.token_grid([1, 2, 2]));

        let own = inputs.on(fact::switch_is("stream", "wide"));
        let x = own.input(
            "wide",
            Dtype::F32,
            InputAxis::Voxel,
            4 * C as u32,
            Some(RowCount::Most(MOST[1])),
        );
        let (grid, tokens) = (own.grid(), own.token_grid([1, 1, 1]));
        let (grown, g) = conv::pixel_shuffle(&x, &grid, [1, 2, 2]);
        let (back, _) = conv::max_down(&elemwise::cast(&grown, Dtype::Bf16), &g, [1, 2, 2]);
        let back = elemwise::cast(&back, Dtype::F32);
        let back = conv::patchify(&back, &grid, [1, 1, 1], &tokens);

        let rows = Value::merge(vec![pooled, back]);
        poem::output(
            "logits",
            &gather::gather_rows(&rows, &inputs.readout_rows()),
            None,
        );
    }
}

fn drawn(n: usize) -> Vec<f32> {
    let mut s = 7u64;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            crate::common::bf16_round(((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0)
        })
        .collect()
}

/// The last pooled voxel's row: the most of the last 2 x 2 voxels of the
/// `h x w` clip over the last window's.
fn last(x: &[f32], h: usize, w: usize) -> Vec<f32> {
    let at = |y: usize, x_: usize| &x[(y * w + x_) * C..][..C];
    let q: Vec<f32> = (0..C)
        .map(|c| {
            (0..4)
                .map(|k| at(h - 2 + k / 2, w - 2 + k % 2)[c])
                .fold(f32::NEG_INFINITY, f32::max)
        })
        .collect();
    let keys: Vec<&[f32]> = (0..WINDOW * WINDOW)
        .map(|k| at(h - WINDOW + k / WINDOW, w - WINDOW + k % WINDOW))
        .collect();
    let scores: Vec<f32> = (keys.iter())
        .map(|k| (q.iter().zip(*k).map(|(a, b)| a * b).sum::<f32>() / (C as f32).sqrt()).exp())
        .collect();
    let sum: f32 = scores.iter().sum();
    (0..C)
        .map(|c| keys.iter().zip(&scores).map(|(k, s)| k[c] * s).sum::<f32>() / sum)
        .collect()
}

#[test]
fn a_windowed_attention_pools_its_queries() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-metal-windowed-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let path = dir.join("windowed.zt");
    write(&path, &table());
    let trace = poem::trace_hybrid("windowed-mini", &Windowed, Platform::Metal);
    let mut engine = backend_metal::Metal::new(backend_metal::DeviceBoot::default(), contract_for);
    engine
        .load(LoadRequest {
            trace: trace.clone(),
            checkpoint: Checkpoint::Path(path),
            budgets: Budgets {
                max_lanes: 1,
                max_tokens: 32,
                buckets: vec![32],
                max_adapters: 0,
                page_size: 16,
                max_context: 64,
                context_from: Default::default(),
                slots: 4,
                max_patches: None,
                max_images: None,
                max_voxels: None,
                max_clips: Some(1),
            },
            residency: Residency {
                device: engine::Allowance::WHOLE,
                ..Residency::default()
            },
            ordinal: 0,
            frames_in_flight: 1,
            steps: Default::default(),
            contract: None,
        })
        .expect("the miniature loads");
    let plan = engine.shell_mut().expect("a shell").compiled_model();
    assert!(
        plan.voxel_growth.iter().any(|(_, d)| *d > 1),
        "the windowed class is laid at a fraction: {:?}",
        plan.voxel_growth
    );
    for [h, w] in [[4usize, 12], [4, 8]] {
        let x = drawn(h * w * C);
        let rows = (h * w / 4) as u32;
        let request = Request::new(rows, false).switched("stream", "windows");
        let step = Step {
            lanes: vec![Lane {
                slot: 0,
                word: trace.facts.word(&request),
                tokens: (0..rows).collect(),
                readout: Readout::Last,
                kv_less: true,
                ..Lane::default()
            }],
            attachments: Vec::new(),
            media: Vec::new(),
            voxels: vec![StepVoxels {
                lane: 0,
                clips: vec![[1, h as u32, w as u32]],
                payload: x.clone(),
                input: 0,
            }],
            shape: None,
        };
        let mut ticket = engine
            .submit(&FrameSubmission::of(step))
            .expect("the fire runs");
        engine.settle_frame(&mut ticket).expect("the frame settles");
        let (got, want) = (&ticket.steps[0].readouts[0].values, last(&x, h, w));
        let worst = (got.iter().zip(&want))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(got.len() == C && worst < 2e-2, "{h} x {w}: {worst}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
