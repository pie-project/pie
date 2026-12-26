#![cfg(target_vendor = "apple")]

//! A lane's stated mask narrows the rows its attention reads, where the
//! model states a mask on one attention of two: an image lane's rows attend
//! their own, then two text lanes, one group, attend what each one's mask
//! admits of the group's rows, in a fire of fewer groups than lanes. Each lane's last row against
//! the host, with the masks and without them.

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Mask, Masking, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use poem::{
    Dtype, ForwardHybrid, Input, Platform, RaggedMask, Request, StateRows, Value, Weight, fact, ops,
};

use crate::a_refused_lane_is_refused_alone::{VOCAB, WIDTH, contract_for, table, write};

const NAME: &str = "stated-mask-mini";

const SCALE: f32 = 0.25;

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
        let attend = |x: &Value, rows: &Input, mask| {
            let (perm, bounds) = (rows.row_permutation(), rows.group_indptr());
            let x = ops::gather::pack_rows(x, &perm);
            let o = ops::attn::ragged(&x, &x, &x, &bounds, &bounds, WIDTH, SCALE, mask)
                .expect("one head of the rows' width");
            ops::elemwise::cast(&ops::gather::unpack_rows(&o, &perm), Dtype::F32)
        };
        let img = inputs.on(!text.clone());
        let out = Value::merge(vec![
            attend(&x_txt, &txt, RaggedMask::Stated),
            attend(&x.on(!text), &img, RaggedMask::GroupBlockDiagonal),
        ]);
        let out = ops::gather::gather_rows(&out, &inputs.readout_rows());
        poem::output("logits", &out, None);
    }
}

#[test]
fn a_stated_group_mask_hides_its_own_lane_s_rows() {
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
                max_lanes: 5,
                max_tokens: tokens,
                buckets: vec![tokens],
                max_adapters: 0,
                page_size: 16,
                max_context: 64,
                context_from: Default::default(),
                slots: 5,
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
    // Text lane `slot`'s row attends row `j` of its group.
    let admits = |slot: u32, i: usize, j: usize| !(i + 2 * j + slot as usize).is_multiple_of(3);
    let mask = |slot: u32, i: usize, rows: usize| {
        let (mut runs, mut admitted, mut run) = (Vec::new(), false, 0u32);
        for j in 0..rows {
            if admits(slot, i, j) == admitted {
                run += 1;
            } else {
                runs.push(run);
                admitted = !admitted;
                run = 1;
            }
        }
        runs.push(run);
        Mask::new(runs, rows as u64)
    };
    let lanes = [
        ("image", vec![1u32, 2, 3]),
        ("text", vec![4, 9, 6, 15, 11]),
        ("text", vec![7, 5, 13, 8]),
    ];
    let texts = [&lanes[1].1[..], &lanes[2].1].concat();
    let row = |token: u32| &table[token as usize * width..][..width];
    for masked in [true, false] {
        let states = |stream: &str| masked && stream == "text";
        let step = Step {
            lanes: (0u32..)
                .zip(&lanes)
                .map(|(slot, (stream, tokens))| Lane {
                    slot,
                    word: trace
                        .facts
                        .word(&Request::new(tokens.len() as u32, false).switched("stream", stream)),
                    tokens: tokens.clone(),
                    readout: Readout::Last,
                    kv_less: true,
                    group: Some(slot.min(1)),
                    mask: states(stream).then(|| {
                        let rows = 0..tokens.len();
                        Masking::Rows(rows.map(|i| mask(slot, i, texts.len())).collect())
                    }),
                    ..Lane::default()
                })
                .collect(),
            attachments: Vec::new(),
            media: Vec::new(),
            voxels: Vec::new(),
            shape: None,
        };
        let mut ticket = engine
            .submit(&FrameSubmission::of(step))
            .unwrap_or_else(|why| panic!("masked {masked}: {why}"));
        engine.settle_frame(&mut ticket).expect("the frame settles");
        let readouts = &ticket.steps[0].readouts;
        assert_eq!(readouts.len(), lanes.len(), "a readout a lane");
        for ((slot, (stream, tokens)), readout) in (0u32..).zip(&lanes).zip(readouts) {
            let last = tokens.len() - 1;
            let group = if *stream == "text" { &texts } else { tokens };
            let seen: Vec<u32> = (0..group.len())
                .filter(|&j| !states(stream) || admits(slot, last, j))
                .map(|j| group[j])
                .collect();
            let q = row(tokens[last]);
            let weights: Vec<f32> = seen
                .iter()
                .map(|&j| (q.iter().zip(row(j)).map(|(a, b)| a * b).sum::<f32>() * SCALE).exp())
                .collect();
            let mass: f32 = weights.iter().sum();
            for (c, have) in readout.values.iter().enumerate() {
                let want: f32 = seen
                    .iter()
                    .zip(&weights)
                    .map(|(&j, w)| w / mass * row(j)[c])
                    .sum();
                assert!(
                    (have - want).abs() <= 2e-2,
                    "masked {masked}, lane {slot}, column {c}: {have}, not {want}"
                );
            }
            assert_eq!(readout.values.len(), width, "lane {slot}'s width");
        }
    }
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
