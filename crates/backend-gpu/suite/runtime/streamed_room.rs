//! A load's voxel ceiling is fitted to what the weights it holds leave of the
//! device: a table it streams takes none of it, but for the rows its fires
//! stage.

use std::collections::BTreeMap;

use poem::ops::{elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, InputAxis, StateRows, Weight, fact};

use super::outputs::{Loaded, loaded_within};
use crate::backend::Api;
use backend_gpu::serve::Serve;

/// The table's rows and columns, 128 MiB of bf16.
const VOCAB: u32 = 1 << 16;
const WIDE: u64 = 1 << 10;
/// What the load may take past what its device holds once open: half the table.
const ALLOWED: u64 = 64 << 20;
/// The samples a lane hears at most.
const HEARD: u32 = 1 << 16;

/// A text read off a table its tokens alone index, of `vocab` rows of `wide`
/// columns, beside a sound of at most `heard` samples.
struct TextAndSound {
    vocab: u32,
    wide: u64,
    heard: u32,
}

impl ForwardHybrid for TextAndSound {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["text", "hear"]);
        let arm = inputs.on(fact::switch_is("reading", "text"));
        let table = Weight::sym("table", [u64::from(self.vocab), self.wide], Dtype::Bf16);
        let x = gather::embed(&arm.tokens(), &table, self.vocab);
        let x = gather::gather_rows(&x, &arm.readout_rows());
        poem::output("logits", &x, None);
        let arm = inputs.on(fact::switch_is("reading", "hear"));
        let rows = Some(poem_ir::RowCount::Most(self.heard));
        let x = arm.input("sound", Dtype::F32, InputAxis::Voxel, 1, rows);
        poem::output("heard", &elemwise::add(&x, &x), Some(&arm.grid()));
    }
}

/// The fire top of a load of `model` at `lanes` lanes, taking `allowed` past
/// what its device holds once open, and the samples each class hears; `None`
/// without a device.
fn heard(tag: &str, model: &TextAndSound, lanes: u32, allowed: u64) -> Option<(u32, Vec<u64>)> {
    let weights: [(&str, &[u64]); 1] = [("table", &[u64::from(model.vocab), model.wide])];
    let plane = |&(name, shape): &(&str, &[u64])| {
        let values = (0..shape.iter().product())
            .map(|at: u64| (at % 251) as f32)
            .collect();
        (name.to_string(), (shape.to_vec(), values))
    };
    let planes: BTreeMap<_, _> = weights.iter().map(plane).collect();
    let boot = crate::gpu::device_boot();
    if crate::gpu::bound(&boot).is_none() {
        eprintln!("not asked: no device");
        return None;
    }
    // (its staging, booked to it: gone of any budget before a load begins)
    let share = crate::gpu::share();
    let (open, _) = <Api as Serve>::open(&boot, share, None).expect("the device opens");
    let taken = open.capacity() - open.left();
    drop(open);
    let budget = Some(taken + allowed);
    let Loaded {
        engine, caps, dir, ..
    } = loaded_within(tag, model, planes, lanes, None, boot, 1, budget)?;
    let heard = (caps.caps.classes.classes.iter())
        .filter_map(|class| class.voxel_rows)
        .collect();
    let top = caps.caps.limits.max_tokens;
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
    Some((top, heard))
}

#[test]
fn a_streamed_table_takes_no_room_of_a_sound() {
    let model = TextAndSound {
        vocab: VOCAB,
        wide: WIDE,
        heard: HEARD,
    };
    let Some((_, heard)) = heard("streamed-room", &model, 4, ALLOWED) else {
        return;
    };
    assert_eq!(heard.len(), 1, "one class hears: {heard:?}");
    assert!(heard[0] >= u64::from(HEARD), "{heard:?} of {HEARD} samples");
}

/// The rows a fire stages of a streamed table, a stage an arm and one more,
/// are no room of a ceiling's where the device's books hold them: a sound
/// fitted past them left the pool too little, and the load was refused.
#[test]
fn the_rows_staged_of_a_table_are_no_room_of_a_sound() {
    // (128 token rows of 64 KiB: 16 MiB of what is allowed; the sound takes
    // all it is let, a ninth of what it states: under a sixteenth no load
    // stands)
    let model = TextAndSound {
        vocab: 1 << 11,
        wide: 1 << 15,
        heard: 1 << 24,
    };
    let Some((top, heard)) = heard("staged-room", &model, 32, ALLOWED + ALLOWED / 2) else {
        return;
    };
    assert!(
        heard.iter().all(|&samples| samples > 0),
        "{heard:?} to {top}"
    );
}
