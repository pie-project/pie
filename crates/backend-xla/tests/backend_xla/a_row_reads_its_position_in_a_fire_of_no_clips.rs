//! Token rows that read their cells off the token grid read them whether or
//! not a lane of the fire carries a clip: a text lane beside a clip's
//! reading fires alone. A lane whose class reads a clip's own rows, with no
//! clip in its fire, is refused by name. Over a dry device: the fire is
//! traced, and none is run.

use std::path::Path;

use backend_xla::{Boot, DeviceBoot, Lane, Seated, Shell};
use poem::ops::{conv, elemwise};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, fact, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};

/// A voxel plane where it reads `clip`, each token row's cell where it
/// reads `text`.
struct CellsBesideAClip;

impl ForwardHybrid for CellsBesideAClip {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["clip", "text"]);
        let clip = inputs.on(fact::switch_is("reading", "clip"));
        let g = clip.grid();
        let x = clip.input("x", Dtype::F32, poem_ir::InputAxis::Voxel, 1, None);
        poem::output("plane", &elemwise::add(&x, &x), Some(&g));
        let text = inputs.on(fact::switch_is("reading", "text"));
        let cells = conv::cells(&text.token_grid([1, 1, 1]), &text.positions(), 0);
        poem::output("cells", &cells, None);
    }
}

#[test]
fn a_row_reads_its_position_in_a_fire_of_no_clips() {
    let contract = checkpoint::contract::ModelContract {
        alignment: 1,
        tensors: Vec::new(),
        groups: Vec::new(),
        factors: Default::default(),
    };
    let trace = trace_hybrid("cells-beside-a-clip", &CellsBesideAClip, Platform::Xla);
    let word = |reading| (trace.facts).word(&Request::new(5, false).switched("reading", reading));
    let (text, clip) = (word("text"), word("clip"));
    let mut shell = Shell::load_dry(
        Boot {
            trace,
            contract: &contract,
            checkpoint: Path::new("/dev/null"),
            budget: Budget::new(4, 16),
            patches: None,
            page_size: 16,
            context: 64,
            slots: 4,
            kv_budget: None,
            allowance: engine::Allowance::WHOLE,
            device: &DeviceBoot::default(),
            steps: None,
        },
        Some(VoxelLadder::new(64, 4)),
        false,
    )
    .expect("the dry shell loads");
    let mut fire = |word| {
        shell.fire_seated(&[Seated {
            kv_less: true,
            ..Seated::of(Lane {
                slot: 0,
                word,
                tokens: &[0, 1, 2, 3, 4],
            })
        }])
    };
    fire(text).expect("a text lane fires with no clip in its fire");
    let refused = fire(clip)
        .expect_err("a clip's class with no clip")
        .to_string();
    assert!(
        refused.contains("no lane of this fire carries a clip"),
        "{refused}"
    );
}
