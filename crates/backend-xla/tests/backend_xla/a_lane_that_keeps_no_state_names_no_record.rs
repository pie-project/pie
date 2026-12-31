//! In a load that holds recurrent state, a lane whose reading keeps none
//! names no record, and was refused for it: a video program's text encoder
//! beside its decoder's caches. Two such lanes fire beside one that keeps
//! its state; one that keeps a state and names no record is refused still.
//! Over a dry device.

use std::path::Path;

use backend_xla::serve::InputCell;
use backend_xla::{Boot, DeviceBoot, Lane, Seated, Shell};
use poem::ops::{elemwise, ssm};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight, fact};
use poem_ir::InputAxis;

struct TwoReadings;

impl ForwardHybrid for TwoReadings {
    fn states(&self) -> StateRows {
        let mut states = StateRows::new();
        states.state("taps", [4, 16], Dtype::Bf16);
        states
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["keeps", "plain"]);
        let keeps = inputs.on(fact::switch_is("reading", "keeps"));
        let plain = inputs.on(fact::switch_is("reading", "plain"));
        let table = Weight::sym("embed", [16, 16], Dtype::Bf16);
        let x = poem::ops::gather::embed(&keeps.tokens(), &table, 16);
        let w = Weight::sym("w", [16, 4], Dtype::Bf16);
        let y = ssm::causal_conv1d(&x, &w, None, keeps.state("taps"), 4);
        poem::output("kept", &y, None);
        let x = plain.input("x", Dtype::Bf16, InputAxis::Row, 4, None);
        poem::output("plain", &elemwise::silu(&x), None);
    }
}

#[test]
fn a_lane_that_keeps_no_state_names_no_record() {
    let trace = poem::trace_hybrid("two readings", &TwoReadings, Platform::Xla);
    let word = |reading: &str, rows| {
        let request = Request::new(rows, false).switched("reading", reading);
        trace.facts.word(&request)
    };
    let (keeps, plain) = (word("keeps", 3), word("plain", 1));
    let contract = checkpoint::contract::ModelContract {
        alignment: 1,
        tensors: Vec::new(),
        groups: Vec::new(),
        factors: Default::default(),
    };
    let mut shell = Shell::load_dry(
        Boot {
            trace: trace.clone(),
            contract: &contract,
            checkpoint: Path::new("/dev/null"),
            budget: poem_compiler::Budget::new(8, 64),
            patches: None,
            page_size: 16,
            context: 64,
            slots: 8,
            kv_budget: None,
            allowance: engine::Allowance::WHOLE,
            device: &DeviceBoot::default(),
            steps: None,
        },
        None,
        false,
    )
    .unwrap();
    // What such a lane is staged, the sink's record, lies past every chunk
    // the runtime is told of: no live record is there.
    let pools = shell.pools();
    assert_eq!(pools.facts().total_chunks, pools.sink_chunk());

    let record = pools.scratch(0, 1).fixed;
    let fed = [InputCell {
        id: 0,
        bytes: &[0; 8],
    }];
    let lane = |slot, word, tokens| Seated {
        kv_less: true,
        ..Seated::of(Lane { slot, word, tokens })
    };
    let kept = Seated {
        fixed: &record,
        ..lane(0, keeps, &[1, 2, 3])
    };
    let [second, third] = [1, 2].map(|slot| Seated {
        inputs: &fed,
        ..lane(slot, plain, &[0])
    });
    shell.fire_full_with(&[kept, second, third], &[]).unwrap();
    let why = shell
        .fire_full_with(&[lane(0, keeps, &[1, 2, 3])], &[])
        .unwrap_err()
        .to_string();
    assert!(why.contains("names no piece 0"), "{why}");
}
