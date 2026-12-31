//! Two classes of one fire, each adding a second row to its rows through a
//! gate of its own, one bf16 column wide: behind an odd count of the other
//! class's rows a gate starts mid-word, where a binding of its rows alone
//! named no such window and the fire was refused.

use crate::backend::Seated;
use poem::ops::{elemwise, gather, linear, ssm};
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows, Value, Weight, fact};

use super::outputs::{Loaded, VOCAB, WIDTH, loaded_over, planes};

const STREAMS: [&str; 2] = ["front", "back"];
/// The taps, zero, of a short convolution over each stream's own state: a
/// lane that keeps none is seated in no body.
const TAPS: u32 = 4;
/// Each fire's rows of the front lane and of the back's.
const FIRES: [[u32; 2]; 7] = [[3, 8], [8, 5], [5, 7], [1, 8], [1, 3], [4, 6], [3, 8]];

struct Gated;

impl ForwardHybrid for Gated {
    fn states(&self) -> StateRows {
        let mut states = StateRows::new();
        for stream in STREAMS {
            let slab = [u64::from(TAPS), u64::from(WIDTH)];
            states.state(format!("{stream}.conv"), slab, Dtype::Bf16);
        }
        states
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("stream", &STREAMS);
        let arms = STREAMS.map(|stream| {
            let own = inputs.on(fact::switch_is("stream", stream));
            let weight = |what: &str, rows: u32, width: u32| {
                let shape = [u64::from(rows), u64::from(width)];
                Weight::sym(format!("{stream}.{what}"), shape, Dtype::Bf16)
            };
            let row = |what: &str| gather::embed(&own.tokens(), &weight(what, VOCAB, WIDTH), VOCAB);
            let (routed, shared) = (row("routed"), row("shared"));
            let state = own.state(&format!("{stream}.conv"));
            let taps = weight("taps", WIDTH, TAPS);
            let kept = ssm::causal_conv1d(&routed, &taps, None, state, TAPS);
            let routed = elemwise::add(&routed, &kept);
            let gate = linear::matmul(&routed, &weight("gate", 1, WIDTH));
            let [r, s, g] = [&routed, &shared, &gate].map(|v| elemwise::cast(v, Dtype::F32));
            let gated = elemwise::mul(&elemwise::sigmoid(&g), &s);
            elemwise::cast(&elemwise::add(&r, &gated), Dtype::Bf16)
        });
        let rows = elemwise::cast(&Value::merge(arms.to_vec()), Dtype::F32);
        let read = gather::gather_rows(&rows, &inputs.readout_rows());
        poem::output("logits", &read, None);
    }
}

fn tokens(s: usize, rows: u32) -> Vec<u32> {
    (0..rows)
        .map(|r| (r * 5 + 3 + 7 * s as u32) % VOCAB)
        .collect()
}

#[test]
fn a_one_column_gate_is_read_behind_an_odd_count_of_another_class_s_rows() {
    let mut weights = planes();
    let (_, seed) = weights.remove("embed").expect("the miniature's table");
    for (s, stream) in STREAMS.iter().enumerate() {
        for (at, (name, rows)) in [("routed", VOCAB), ("shared", VOCAB), ("gate", 1)]
            .into_iter()
            .enumerate()
        {
            let turn = 2 * (3 * s + at) + 3;
            let values = (0..(rows * WIDTH) as usize)
                .map(|i| seed[(i * turn + 17 * turn) % seed.len()])
                .collect();
            let shape = vec![u64::from(rows), u64::from(WIDTH)];
            weights.insert(format!("{stream}.{name}"), (shape, values));
        }
        let taps = vec![0.0; (WIDTH * TAPS) as usize];
        let shape = vec![u64::from(WIDTH), u64::from(TAPS)];
        weights.insert(format!("{stream}.taps"), (shape, taps));
    }
    let Some(Loaded {
        mut engine,
        trace,
        planes,
        dir,
        ..
    }) = loaded_over(
        "gated-rows",
        &Gated,
        weights,
        16,
        None,
        crate::gpu::device_boot(),
        1,
    )
    else {
        return;
    };
    // Row `t` of a stream: the routed row and, by the sigmoid of its product
    // with the gate, the shared one.
    let want = |s: usize, t: u32| -> Vec<f64> {
        let row = |what: &str, t: u32| -> Vec<f64> {
            let at = (t * WIDTH) as usize;
            planes[&format!("{}.{what}", STREAMS[s])].1[at..at + WIDTH as usize]
                .iter()
                .map(|&v| f64::from(v))
                .collect()
        };
        let (routed, shared, gate) = (row("routed", t), row("shared", t), row("gate", 0));
        let open: f64 = routed.iter().zip(&gate).map(|(r, g)| r * g).sum();
        let open = 1.0 / (1.0 + (-open).exp());
        routed
            .iter()
            .zip(&shared)
            .map(|(r, s)| r + open * s)
            .collect()
    };
    let shell = engine.shell_mut().expect("loaded");
    let every: Vec<u32> = (0..8).collect();
    for rows in FIRES {
        let streams = [0, 1].map(|s| tokens(s, rows[s]));
        let seats: Vec<Seated<'_>> = (0..2)
            .map(|s| Seated {
                held: Some(0),
                readout: Some(&every[..rows[s] as usize]),
                ..Seated::of(crate::backend::Lane {
                    slot: s as u32,
                    word: (trace.facts)
                        .word(&Request::new(rows[s], false).switched("stream", STREAMS[s])),
                    tokens: &streams[s],
                })
            })
            .collect();
        let got = shell.fire_seated(&seats).expect("the fire runs");
        for (s, got) in got.iter().enumerate() {
            let want: Vec<f64> = streams[s].iter().flat_map(|&t| want(s, t)).collect();
            assert_eq!(got.len(), want.len(), "{rows:?}: every row read");
            for (at, (got, want)) in got.iter().zip(&want).enumerate() {
                let off = (f64::from(*got) - want).abs();
                assert!(
                    off <= want.abs() / 64.0 + 1e-2,
                    "{rows:?}, {} row {}: {got}, not {want}",
                    STREAMS[s],
                    at / WIDTH as usize
                );
            }
        }
    }
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
