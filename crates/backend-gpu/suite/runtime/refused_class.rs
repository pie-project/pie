//! A class a request states by a switch stops at an op no kernel here runs,
//! its lanes over a state, so a load's walks on the device would fire it: the
//! load stands and tells of it, a lane of it is refused in those words, and a
//! lane of the other class is served.

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, LaneRecord, Readout, Step};
use poem::ops::{attn, gather};
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows, Weight, fact};

use super::outputs::{Loaded, VOCAB, WIDTH, loaded};

struct Marked;

impl ForwardHybrid for Marked {
    fn states(&self) -> StateRows {
        let mut states = StateRows::new();
        states.state("mark", [1], Dtype::I32);
        states
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["decode", "encode"]);
        let table = Weight::sym("embed", [u64::from(VOCAB), u64::from(WIDTH)], Dtype::Bf16);
        let x = gather::embed(&inputs.tokens(), &table, VOCAB);
        let at = inputs.positions();
        let marked = at.on(fact::switch_is("reading", "encode"));
        let _ = attn::replay_floor(&marked, inputs.state("mark"), true);
        let read = gather::gather_rows(&x, &inputs.readout_rows());
        poem::output("logits", &read, None);
    }
}

#[test]
fn a_refused_class_leaves_the_load_standing() {
    let Some(Loaded {
        mut engine,
        trace,
        dir,
        ..
    }) = loaded("refused-class", &Marked)
    else {
        return;
    };
    let word = |request: Request| trace.facts.word(&request);
    let (plain, asked) = (Request::new(1, false), Request::new(1, false));
    let asked = word(asked.switched("reading", "encode"));
    let plain = word(plain);

    let shell = engine.shell_mut().expect("loaded");
    let classes = shell.classes();
    let class_of = |word: u64| {
        (classes.classes.iter())
            .position(|class| class.words.contains(&(word & classes.mask)))
            .expect("a class of the word")
    };
    let told: Vec<(usize, String)> = (shell.named().unservable.iter())
        .map(|held| (held.class, held.told()))
        .collect();
    assert_eq!(
        told.iter().map(|(class, _)| *class).collect::<Vec<_>>(),
        [class_of(asked)],
        "the refused class is told of: {told:?}"
    );

    let mut fire = |words: &[u64]| {
        let lanes = (0u32..).zip(words).map(|(slot, &word)| Lane {
            slot,
            word,
            tokens: vec![3],
            readout: Readout::Rows(vec![0]),
            kv_less: true,
            record: LaneRecord::Null,
            ..Lane::default()
        });
        let step = Step {
            lanes: lanes.collect(),
            attachments: Vec::new(),
            media: Vec::new(),
            voxels: Vec::new(),
            shape: None,
        };
        let mut ticket = engine.submit(&FrameSubmission::of(step))?;
        engine.settle_frame(&mut ticket)
    };
    // No walk of the load fired it, and no request's fire does: beside a lane
    // that is served too, its lane alone is refused.
    let refused = fire(&[plain, asked]).expect_err("no kernel runs its op");
    let engine::Error::Lanes(lanes) = &refused else {
        panic!("the refusal names its lane, not the frame: {refused}");
    };
    let faults: Vec<(u32, &str)> = (lanes.iter())
        .map(|fault| (fault.lane, fault.reason.as_str()))
        .collect();
    assert_eq!(faults, [(1, told[0].1.as_str())]);
    assert!(told[0].1.contains(engine::UNSERVED), "{told:?}");
    fire(&[plain]).expect("a lane of the other class is served");

    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
