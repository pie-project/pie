//! A value that is an arm of two merges, the first of them stepped over in
//! place before the second is read, is still its own in the second: a
//! model's audio rows go through its layers beside the text's, and are read
//! out again as they came. Each class alone and both in a fire.

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step};
use poem::ops::{elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows, Value, Weight, fact};

use super::outputs::{Loaded, VOCAB, WIDTH, loaded_flight};

const STREAMS: [&str; 2] = ["text", "audio"];

struct Twice;

impl ForwardHybrid for Twice {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("stream", &STREAMS);
        let table = Weight::sym("embed", [u64::from(VOCAB), u64::from(WIDTH)], Dtype::Bf16);
        let [text, audio] = STREAMS.map(|stream| {
            let own = inputs.on(fact::switch_is("stream", stream));
            gather::embed(&own.tokens(), &table, VOCAB)
        });
        let audio = elemwise::mul_scalar(-1.0, &audio);
        let mut y = Value::merge(vec![text.clone(), audio.clone()]);
        for _ in 0..3 {
            // (added into the second, the plane a residual step lands in)
            y = elemwise::residual_add(&elemwise::mul_scalar(1.0, &y), &y);
        }
        let came = Value::merge(vec![elemwise::mul_scalar(0.0, &text), audio]);
        let rows = inputs.readout_rows();
        let both = [&y, &came].map(|x| gather::gather_rows(x, &rows));
        let both = gather::concat_cols(&[&both[0], &both[1]]);
        poem::output("logits", &elemwise::cast(&both, Dtype::F32), None);
    }
}

#[test]
fn an_arm_of_two_merges_is_its_own_in_the_second() {
    let Some(Loaded {
        mut engine,
        trace,
        planes,
        dir,
        ..
    }) = loaded_flight(
        "merged-twice",
        &Twice,
        4,
        None,
        crate::gpu::device_boot(),
        1,
    )
    else {
        return;
    };
    let table = &planes["embed"].1;
    let mut wrong = Vec::new();
    let fires: [&[(usize, u32)]; 7] = [
        &[(1, 1)],
        &[(1, 5)],
        &[(0, 5)],
        &[(0, 4), (1, 1)],
        &[(1, 1), (0, 4), (1, 3)],
        &[(1, 2), (1, 1)],
        &[(1, 1)],
    ];
    for (at, lanes) in fires.iter().enumerate() {
        let tokens = |lane: usize, rows: u32| -> Vec<u32> {
            (0..rows)
                .map(|r| (3 + 5 * r + 7 * lane as u32 + 11 * at as u32) % VOCAB)
                .collect()
        };
        let step = Step {
            lanes: (lanes.iter().enumerate())
                .map(|(lane, &(s, rows))| Lane {
                    slot: lane as u32,
                    word: (trace.facts)
                        .word(&Request::new(rows, false).switched("stream", STREAMS[s])),
                    tokens: tokens(lane, rows),
                    readout: Readout::Rows((0..rows).collect()),
                    kv_less: true,
                    ..Lane::default()
                })
                .collect(),
            attachments: Vec::new(),
            media: Vec::new(),
            voxels: Vec::new(),
            shape: None,
        };
        let mut ticket = engine
            .submit(&FrameSubmission::of(engine::fire::TOP_RUNG, step))
            .expect("the fire runs");
        engine.settle_frame(&mut ticket).expect("the frame settles");
        let read = &ticket.steps[0].readouts;
        assert_eq!(read.len(), lanes.len(), "{lanes:?}: a readout a lane");
        for (lane, (&(s, rows), got)) in lanes.iter().zip(read).enumerate() {
            let width = WIDTH as usize;
            assert_eq!(
                got.values.len(),
                rows as usize * 2 * width,
                "{lanes:?} lane {lane}: every row it asks"
            );
            for (r, token) in tokens(lane, rows).into_iter().enumerate() {
                let row = &table[token as usize * width..][..width];
                let got = &got.values[r * 2 * width..][..2 * width];
                let stepped = [8.0, -8.0][s];
                let came = [0.0, -1.0][s];
                for (what, got, scale) in [
                    ("stepped over", &got[..width], stepped),
                    ("as it came", &got[width..], came),
                ] {
                    if got.iter().zip(row).any(|(g, x)| *g != scale * x) {
                        let is = [-8.0f32, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0]
                            .into_iter()
                            .find(|scale| got.iter().zip(row).all(|(g, x)| *g == scale * x));
                        wrong.push(format!(
                            "{lanes:?} lane {lane} ({}) row {r} {what}: its row at {is:?}, not \
                             {scale}",
                            STREAMS[s]
                        ));
                    }
                }
            }
        }
    }
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
