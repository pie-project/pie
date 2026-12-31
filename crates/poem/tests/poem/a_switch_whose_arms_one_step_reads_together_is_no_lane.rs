//! The lane gate leaves unpinned a switch whose arms one step reads
//! together: a decoder's cross-attention reads the memory stream beside its
//! own tokens, and pinned to either value it would cut what the other feeds.
//! Two traces must read the same switches' arms together.

use poem::Platform;
use poem::star::{Knobs, Program, Source, same_lanes};

const JOINT: &str = r#"
def forward(s, inputs):
    switch("stream", ["tokens", "memory"])
    is_mem = fact.switch("stream", "memory")
    mem_arm, tok_arm = inputs.on(is_mem), inputs.on(~is_mem)
    mem = mem_arm.input("memory", "row", 64, dtype.bf16)
    y = s.embed(tok_arm.tokens())
    output("logits", s.head(ops.attention(s.q(y), mem, mem, 64, 0.125)))

def model():
    return program(
    struct(embed = embed(64, 64), q = linear(64, 64), head = linear(64, 64)),
    forward,
)
"#;

const APART: &str = r#"
def forward(s, inputs):
    switch("stream", ["tokens", "memory"])
    is_mem = fact.switch("stream", "memory")
    mem_arm, tok_arm = inputs.on(is_mem), inputs.on(~is_mem)
    output("memory", s.q(mem_arm.input("memory", "row", 64, dtype.bf16)))
    output("logits", s.head(s.embed(tok_arm.tokens())))

def model():
    return program(
    struct(embed = embed(64, 64), q = linear(64, 64), head = linear(64, 64)),
    forward,
)
"#;

fn trace(entry: &str) -> poem::Trace {
    let program = Program::open(&Source::files([("m.poem", entry)]).unwrap(), "m.poem")
        .unwrap_or_else(|e| panic!("{e:#}"));
    program
        .trace("m", Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{e:#}"))
}

#[test]
fn a_switch_read_together_is_left_unpinned() {
    assert!(poem_ir::lane::pinned(&trace(JOINT), &[("stream", "tokens")]).is_err());
    assert_eq!(same_lanes(&trace(JOINT), &trace(JOINT)), Ok(1));
    // A switch the pins separate is still a lane a value.
    assert_eq!(same_lanes(&trace(APART), &trace(APART)), Ok(2));
}

#[test]
fn traces_reading_other_switches_together_are_refused() {
    let why = same_lanes(&trace(JOINT), &trace(APART)).unwrap_err();
    assert!(why.contains("together"), "{why}");
}
