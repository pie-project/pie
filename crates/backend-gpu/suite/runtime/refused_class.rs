//! A class only a backend's own split of a prompt fires (its rows run an
//! encoder alone) and a class a request states by a switch both stop at one op
//! no kernel here runs: the load tells of the switch's alone, and a lane of it
//! is refused in those words. A lane of neither is served.

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, LaneRecord, Readout, Step};
use poem::ops::{attn, gather};
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows, Weight, fact};

use crate::backend::Seated;

use super::outputs::{Loaded, VOCAB, WIDTH, loaded};

struct Marked;

impl ForwardHybrid for Marked {
    fn states(&self) -> StateRows {
        let mut states = StateRows::new();
        // (a floor is an i32: no kernel keeps this one)
        states.state("mark", [1], Dtype::F32);
        states
    }

    fn forward(&self, inputs: Input) {
        // (named as the backend's own fact is: a program's switch is not it)
        inputs
            .recorder()
            .declare_switch("reading", &["decode", "encode"]);
        let table = Weight::sym("embed", [u64::from(VOCAB), u64::from(WIDTH)], Dtype::Bf16);
        let x = gather::embed(&inputs.tokens(), &table, VOCAB);
        let at = inputs.positions();
        for marked in [fact::encode(), fact::switch_is("reading", "encode")] {
            let _ = attn::replay_floor(&at.on(marked), inputs.state("mark"), true);
        }
        let read = gather::gather_rows(&x, &inputs.readout_rows());
        poem::output("logits", &read, None);
    }
}

#[test]
fn a_class_no_request_asks_for_is_not_told_of() {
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
    let split = word(plain.clone().encoding(true));
    let plain = word(plain);

    let shell = engine.shell_mut().expect("loaded");
    let classes = shell.classes();
    let class_of = |word: u64| {
        (classes.classes.iter())
            .position(|class| class.words.contains(&(word & classes.mask)))
            .expect("a class of the word")
    };
    assert!(
        class_of(split) != class_of(plain),
        "the backend's split is a class of its own"
    );
    let told: Vec<(usize, String)> = (shell.named().unservable.iter())
        .map(|held| (held.class, held.told()))
        .collect();
    assert_eq!(
        told.iter().map(|(class, _)| *class).collect::<Vec<_>>(),
        [class_of(asked)],
        "the switch's class alone is told of: {told:?}"
    );

    // Told of to nobody, a fire of the split's is no less refused.
    let unsaid = Seated::of(crate::backend::Lane {
        slot: 0,
        word: split,
        tokens: &[3],
    });
    let unsaid = shell.fire_seated(&[unsaid]).expect_err("no kernel runs it");
    assert!(unsaid.to_string().contains("attn.replay_floor"), "{unsaid}");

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
        let mut ticket = engine.submit(&FrameSubmission::of(engine::fire::TOP_RUNG, step))?;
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
    fire(&[plain]).expect("a lane of neither is served");

    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
