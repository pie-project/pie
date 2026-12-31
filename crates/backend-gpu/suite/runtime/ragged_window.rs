//! A ragged attention over one class's rows reads the fire's whole planes,
//! so the rows its launch runs are the fire's: a window that starts past row
//! 0 (rows of another class laid before it) answers every one of its rows
//! as the same lane alone does, its last ones too. A lane of 64 rows (two
//! 32-row tiles, all a tiled launch from row 0 covers), behind 5 rows of
//! another class; at a head of 64 (the tiled kernel) and of 32 (the plain
//! one).

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step, StepVoxels};
use poem::ops::{attn, conv, elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, InputAxis, Request, StateRows, Value, fact};

use super::outputs::{Loaded, loaded_boot};

// (the text stream read first: a fire lays the classes in the order the
// program reads them, so its rows lie before the attention's)
const STREAMS: [&str; 2] = ["text", "attend"];
const ROWS: u32 = 64;
const TEXT: u32 = 5;

struct Attend(u32);

impl ForwardHybrid for Attend {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let d = self.0;
        inputs.recorder().declare_switch("stream", &STREAMS);
        let [text, attend] = STREAMS.map(|stream| {
            let own = inputs.on(fact::switch_is("stream", stream));
            let x = own.input(stream, Dtype::F32, InputAxis::Voxel, 3 * d, None);
            let one = [1, 1, 1];
            let rows = conv::patchify(&x, &own.grid(), one, &own.token_grid(one));
            let (q, k, v) = gather::split_qkv(&elemwise::cast(&rows, Dtype::Bf16), d, d);
            // (the text's rows pass on unattended: an attention of their own
            // would be one with the lane's, over both classes' rows)
            if stream == "text" {
                return q;
            }
            let segments = own.lane_indptr();
            let scale = 1.0 / (d as f32).sqrt();
            let mask = poem_ir::RaggedMask::None;
            let perm = own.row_permutation();
            let [q, k, v] = [q, k, v].map(|rows| gather::pack_rows(&rows, &perm));
            let o = attn::ragged(&q, &k, &v, &segments, &segments, d, scale, mask)
                .expect("the heads group");
            gather::unpack_rows(&o, &perm)
        });
        let rows = Value::merge(vec![text, attend]);
        poem::output(
            "logits",
            &gather::gather_rows(&elemwise::cast(&rows, Dtype::F32), &inputs.readout_rows()),
            None,
        );
    }
}

/// One fire of the attention lane, behind a text lane where `text`: the attention lane's every row, and its first row in the
/// fire as the composition lays it.
fn fire(
    engine: &mut crate::backend::Engine,
    trace: &poem_ir::Trace,
    d: u32,
    text: bool,
) -> (Vec<f32>, u32) {
    let word = |stream: &str, rows: u32| {
        trace
            .facts
            .word(&Request::new(rows, false).switched("stream", stream))
    };
    // Whether each lane attends.
    let order: &[bool] = if text { &[false, true] } else { &[true] };
    let lanes = order
        .iter()
        .enumerate()
        .map(|(slot, &attends)| {
            let rows = if attends { ROWS } else { TEXT };
            Lane {
                slot: slot as u32,
                word: word(STREAMS[usize::from(attends)], rows),
                tokens: vec![0; rows as usize],
                readout: if attends {
                    Readout::Rows((0..ROWS).collect())
                } else {
                    Readout::None
                },
                kv_less: true,
                ..Lane::default()
            }
        })
        .collect();
    let voxels = order
        .iter()
        .enumerate()
        .map(|(lane, &attends)| {
            let rows = if attends { ROWS } else { TEXT };
            StepVoxels {
                lane: lane as u32,
                clips: vec![[1, 1, rows]],
                // (bf16-exact, small, a stream's own)
                payload: (0..rows * 3 * d)
                    .map(|i| ((i * 37 + u32::from(attends) * 101) % 61) as f32 / 64.0 - 0.45)
                    .collect(),
                input: u32::from(attends),
            }
        })
        .collect();
    let laid: Vec<poem_exec::fire::Lane> = order
        .iter()
        .map(|&attends| {
            let rows = if attends { ROWS } else { TEXT };
            poem_exec::fire::Lane {
                clips: 1,
                voxels: rows,
                ..poem_exec::fire::Lane::new(word(STREAMS[usize::from(attends)], rows), rows)
            }
        })
        .collect();
    let shell = engine.shell_mut().expect("loaded");
    let composition = poem_exec::fire::compose_axes(shell.compiled_model(), shell.budgets(), &laid)
        .expect("the lanes compose");
    let lane = order.len() as u32 - 1;
    let offset = (composition.lanes().iter())
        .find(|row| row.source == lane)
        .map_or(u32::MAX, |row| row.row_offset);
    let step = Step {
        lanes,
        attachments: Vec::new(),
        media: Vec::new(),
        voxels,
        shape: None,
    };
    let mut ticket = engine
        .submit(&FrameSubmission::of(engine::fire::TOP_RUNG, step))
        .expect("the fire runs");
    engine.settle_frame(&mut ticket).expect("the frame settles");
    let readouts = &ticket.steps[0].readouts;
    let values = readouts
        .last()
        .map(|r| r.values.clone())
        .unwrap_or_default();
    (values, offset)
}

#[test]
fn a_ragged_attention_past_row_0_answers_its_last_rows() {
    let mut parts = Vec::new();
    for d in [64u32, 32] {
        let Some(Loaded {
            mut engine,
            trace,
            dir,
            ..
        }) = loaded_boot(
            &format!("ragged-window-{d}"),
            &Attend(d),
            40,
            crate::gpu::device_boot(),
        )
        else {
            return;
        };
        let (alone, first) = fire(&mut engine, &trace, d, false);
        let (behind, past) = fire(&mut engine, &trace, d, true);
        drop(engine);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            (first, past),
            (0, TEXT),
            "head {d}: the attention lane's first row, alone and behind the text"
        );
        assert_eq!(
            alone.len(),
            (ROWS * d) as usize,
            "head {d}: every row read back"
        );
        let d = d as usize;
        let parted: Vec<usize> = (0..ROWS as usize)
            .filter(|r| behind.get(r * d..(r + 1) * d) != alone.get(r * d..(r + 1) * d))
            .collect();
        if !parted.is_empty() {
            parts.push(format!(
                "head {d}: behind {TEXT} rows of another class, rows {parted:?} part from the lane alone"
            ));
        }
    }
    assert!(parts.is_empty(), "{}", parts.join("; "));
}
