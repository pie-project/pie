//! What the load's own bind walk builds (a rebased twin, under its kernel's
//! name) is the load's, never counted as a fire's; what is built outside the
//! walk, before it or after, is counted, once.

use backend_gpu::serve::Serve as _;

use crate::backend::{self, Api, Shell};
use crate::model_logits::{CONTEXT, Fixture, fixture_of, load};
use poem::ops::{gather, linear};
use poem::{Dtype, ForwardHybrid, Input, StateRows, Weight, fact, trace_hybrid};

/// Builds baseline kernel `name`, which no fire of the load asks for, as a
/// fire that reached one no walk named would.
fn build(shell: &Shell, name: &str) -> Vec<&'static str> {
    let key = backend_gpu::kernels_slang::key(name, backend_gpu::kernels_slang::Tier::Baseline)
        .expect("instantiated");
    shell
        .pipelines()
        .get(shell.device(), "elemwise/norm.slang", key)
        .expect("the kernel builds");
    vec![key]
}

/// A text whose one reading joins columns, over rows that start past the other
/// reading's in a fire of both: a kernel that reads its window as it is bound,
/// from past what a binding may start at.
struct Joined;

impl ForwardHybrid for Joined {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["plain", "joined"]);
        for reading in ["plain", "joined"] {
            let arm = inputs.on(fact::switch_is("reading", reading));
            let w = |name: &str, rows, cols| {
                Weight::sym(format!("{reading}.{name}"), [rows, cols], Dtype::Bf16)
            };
            let x = gather::embed(&arm.tokens(), &w("table", 64, 64), 64);
            let x = match reading {
                "joined" => gather::concat_cols(&[&x, &linear::matmul(&x, &w("up", 64, 64))]),
                _ => linear::matmul(&x, &w("up", 128, 64)),
            };
            let x = gather::gather_rows(&x, &arm.readout_rows());
            poem::output("logits", &x, None);
        }
    }
}

fn joined() -> Fixture {
    let trace = trace_hybrid("joined", &Joined, backend::PLATFORM);
    fixture_of(trace, "joined", "")
}

#[test]
fn the_bind_walks_builds_are_the_loads_and_any_other_is_counted() {
    let Some(mut shell) = load(&joined(), CONTEXT) else {
        return;
    };
    shell.built_serving();
    let early = build(&shell, "elemwise_norm_layernorm_bf16");
    let before = Api::compiled(shell.pipelines());
    shell.walk_binds().expect("the bind walk");
    let walked = Api::compiled(shell.pipelines()) - before;
    eprintln!("the bind walk built {walked}");
    assert!(walked > 0, "the walk builds a rebased twin of its own");
    assert_eq!(
        shell.built_serving(),
        early,
        "the walk's builds are the load's, and one made before it stays owed"
    );
    let late = build(&shell, "elemwise_norm_layernorm_unscaled_bf16");
    assert_eq!(
        shell.built_serving(),
        late,
        "a build after the walk is a fire's"
    );
    assert!(shell.built_serving().is_empty(), "each is counted once");
}
