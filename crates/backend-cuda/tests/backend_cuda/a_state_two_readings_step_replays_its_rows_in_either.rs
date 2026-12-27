//! A trunk two readings run, each by ops of its own, steps one recurrent
//! state a layer: the rows a pass of one reading leaves unfolded are the rows
//! a pass of the other replays and folds.

use poem::Dtype;

use crate::common::miniature;

const MICRO: &str = r#"
SIZES["micro"] = struct(
    layers = 4,
    vocab = 1024,
    hidden = 64,
    inter = 128,
    attn_every = 4,
    q_heads = 4,
    kv_heads = 2,
    head_dim = 64,
    rotary_dim = 16,
    k_heads = 2,
    v_heads = 4,
    k_dim = 16,
    v_dim = 16,
    conv_kernel = 4,
    theta = 10000000.0,
    eps = 1e-6,
)

def config("#;
const TOLERANCE: f32 = 0.05;

#[test]
fn a_state_two_readings_step_replays_its_rows_in_either() {
    if !crate::common::require_device() {
        return;
    }
    let trace = miniature::traced(
        "haru.poem",
        "haru(size=micro).poem",
        &[
            ("\ndef config(", MICRO),
            (r#"unless_part("audio", residual_lora(c.hidden))"#, "None"),
            (r#""dense": held, "audio": held"#, r#""dense": held"#),
            (
                "            trunk(s, inputs)\n",
                r#"            switch("reading", ["one", "other"])
            for name in ["one", "other"]:
                trunk(s, inputs.on(fact.switch("reading", name)))
"#,
            ),
        ],
        poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16),
    );
    let (mut shell, _scratch) = miniature::load(&trace, "two-readings", 4);
    miniature::changes_reading(&mut shell, &trace, ["one", "other"], TOLERANCE);
}
