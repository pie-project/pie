#![cfg(target_vendor = "apple")]

//! `attn.dense` over one stream's lanes, where another stream's lane comes
//! first in the fire: the selection's lane bounds count its rows packed, so
//! its rows are packed, read between them, and laid back where the fire has
//! them. An image lane, then two text lanes, each text lane's
//! rows attending its own (q, k and v its embedded rows): each lane's last
//! row against the host, and bit for bit the same whatever the lane in front holds, the
//! lane behind it holds, or the fire before it held. backend-gpu's suite
//! holds the same test (`runtime/dense_selection.rs`); this is Metal's,
//! through its own engine.

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Value, Weight, fact, ops};

use crate::a_refused_lane_is_refused_alone::{VOCAB, WIDTH, contract_for, table, write};

const NAME: &str = "dense-selection-mini";

const SCALE: f32 = 0.25;

fn fired<E: std::fmt::Display>(what: &str, got: Result<Vec<Vec<f32>>, E>) -> Vec<Vec<f32>> {
    got.unwrap_or_else(|why| panic!("{what}: {why}"))
}

struct Attending;

impl ForwardHybrid for Attending {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("stream", &["text", "image"]);
        let text = fact::switch_is("stream", "text");
        let txt = inputs.on(text.clone());
        let table = Weight::sym("embed", [u64::from(VOCAB), u64::from(WIDTH)], Dtype::Bf16);
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        let x_txt = x.on(text.clone());
        let perm = txt.row_permutation();
        let packed = ops::gather::pack_rows(&x_txt, &perm);
        let o = ops::attn::dense(&packed, &packed, &packed, &txt.lane_indptr(), WIDTH, SCALE);
        let o = ops::gather::unpack_rows(&o, &perm);
        let x_img = ops::elemwise::cast(&x.on(!text), Dtype::F32);
        let out = Value::merge(vec![
            ops::elemwise::cast(&o, Dtype::F32),
            ops::elemwise::add(&x_img, &x_img),
        ]);
        let out = ops::gather::gather_rows(&out, &inputs.readout_rows());
        poem::output("logits", &out, None);
    }
}

#[test]
fn a_selection_s_dense_attention_keeps_to_its_own_lanes_past_another_stream_s() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-metal-{NAME}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let path = dir.join(format!("metal-{NAME}.zt"));
    let table = table();
    write(&path, &table);
    let trace = poem::trace_hybrid(NAME, &Attending, Platform::Metal);
    let tokens = 16;
    let boot = backend_metal::DeviceBoot {
        top: Some(backend_metal::Top::EveryRung),
        ..backend_metal::DeviceBoot::default()
    };
    let mut engine = backend_metal::Metal::new(boot, contract_for);
    engine
        .load(LoadRequest {
            trace: trace.clone(),
            checkpoint: Checkpoint::Path(path),
            budgets: Budgets {
                max_lanes: 3,
                max_tokens: tokens,
                buckets: vec![tokens],
                max_adapters: 0,
                page_size: 16,
                max_context: 64,
                context_from: Default::default(),
                slots: 3,
                max_patches: None,
                max_images: None,
                max_voxels: None,
                max_clips: None,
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
    engine
        .shell_mut()
        .expect("loaded")
        .raise_whole()
        .expect("the widest rung");
    let width = WIDTH as usize;
    let lane = |slot: u32, stream: &str, tokens: &[u32]| Lane {
        slot,
        word: trace
            .facts
            .word(&Request::new(tokens.len() as u32, false).switched("stream", stream)),
        tokens: tokens.to_vec(),
        // (Metal reads out rows by list only where a guest is attached.)
        readout: Readout::Last,
        kv_less: true,
        ..Lane::default()
    };
    // Fires an image lane, then two text lanes; each lane's readout.
    let mut fire = |front: &[u32], first: &[u32], second: &[u32]| {
        let step = Step {
            lanes: vec![
                lane(0, "image", front),
                lane(1, "text", first),
                lane(2, "text", second),
            ],
            attachments: Vec::new(),
            media: Vec::new(),
            voxels: Vec::new(),
            shape: None,
        };
        engine
            .submit(&FrameSubmission::of(step))
            .and_then(|mut ticket| engine.settle_frame(&mut ticket).map(|()| ticket))
            .map(|ticket| {
                ticket.steps[0]
                    .readouts
                    .iter()
                    .map(|r| r.values.clone())
                    .collect::<Vec<_>>()
            })
    };
    let (front, first, second) = (
        vec![1u32, 2, 3],
        vec![4u32, 9, 6, 15, 11],
        vec![7u32, 5, 13, 8],
    );
    let base = fired("the fire", fire(&front, &first, &second));
    let row = |token: u32| &table[token as usize * width..][..width];
    let last = |tokens: &[u32]| row(*tokens.last().expect("a lane has rows"));
    let attended = |tokens: &[u32]| -> Vec<f32> {
        let q = last(tokens);
        let scores: Vec<f32> = tokens
            .iter()
            .map(|&j| q.iter().zip(row(j)).map(|(a, b)| a * b).sum::<f32>() * SCALE)
            .collect();
        let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = scores.iter().map(|s| (s - peak).exp()).collect();
        let mass: f32 = weights.iter().sum();
        (0..width)
            .map(|c| {
                tokens
                    .iter()
                    .zip(&weights)
                    .map(|(&j, w)| w / mass * row(j)[c])
                    .sum()
            })
            .collect()
    };
    assert_eq!(base.len(), 3, "a readout a lane");
    let doubled: Vec<f32> = last(&front).iter().map(|x| 2.0 * x).collect();
    for (have, want, what) in [
        (&base[0], &doubled, "the image lane"),
        (&base[1], &attended(&first), "the first text lane"),
        (&base[2], &attended(&second), "the second text lane"),
    ] {
        assert_eq!(have.len(), want.len(), "{what}: width");
        for (c, (h, w)) in have.iter().zip(want).enumerate() {
            assert!(
                (h - w).abs() <= 2e-2 * w.abs().max(1.0),
                "{what}, column {c}: {h}, where its own rows' attention makes {w}"
            );
        }
    }
    // Another lane in front: the text lanes' bits stand.
    let other_front = fired("another front", fire(&[12, 14, 10], &first, &second));
    // Another lane behind: the first text lane's bits stand.
    let other_behind = fired("another behind", fire(&front, &first, &[3, 3, 0, 1]));
    // Another fire before: the text lanes' bits stand.
    let _ = fired(
        "the fire before",
        fire(&[5, 5, 5], &[2, 3, 4, 5, 6], &[9, 9, 9, 9]),
    );
    let after = fired("after another fire", fire(&front, &first, &second));
    for (have, want, what) in [
        (
            &other_front[1],
            &base[1],
            "the first text lane beside another front lane",
        ),
        (
            &other_front[2],
            &base[2],
            "the second text lane beside another front lane",
        ),
        (
            &other_behind[1],
            &base[1],
            "the first text lane before another lane",
        ),
        (
            &after[1],
            &base[1],
            "the first text lane after another fire",
        ),
        (
            &after[2],
            &base[2],
            "the second text lane after another fire",
        ),
    ] {
        let same = have
            .iter()
            .zip(want)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same && have.len() == want.len(), "{what} moved");
    }
    drop(fire);
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
