//! A lane stating a token id past the widest table its trace gathers is
//! refused by name, its pass's lanes with it: a device would read another
//! row (an embed kernel's first), a wrong answer with no error. A table the
//! trace gathers by ids of its own working out bounds no token.

use engine::fire::{Attachment, Lane, Step};
use engine::program::{InstanceId, ScratchPlace};
use poem::star::{Knobs, Program, Source};
use poem_ir::Platform;

fn trace() -> poem_ir::Trace {
    let entry = r#"
def forward(s, inputs):
    pair = (inputs.positions().cast(dtype.f32) * 2.0).cast(dtype.i32)
    rows = ops.gather.embed(pair, s.pairs, 64)
    output("y", s.proj(rows + s.table(inputs.tokens())))

def model():
    s = struct(
        table = embed(32, 16),
        pairs = weight([64, 16]),
        proj = linear(16, 4),
    )
    return program(s, forward)
"#;
    let source = Source::files([("tiny.poem", entry.to_string())]).unwrap();
    Program::open(&source, "tiny.poem")
        .and_then(|p| p.trace("tiny", Platform::Cuda, &Knobs::default()))
        .unwrap_or_else(|e| panic!("{e:#}"))
}

fn lane(tokens: &[u32]) -> Lane {
    Lane {
        tokens: tokens.to_vec(),
        ..Lane::default()
    }
}

#[test]
fn a_token_past_the_vocabulary_is_refused_by_name() {
    let vocab = engine::ports::token_rows(&trace()).expect("it gathers");
    assert_eq!(vocab, 32, "the token table, not the wider one of pairs");

    let fits = Step {
        lanes: vec![lane(&[0, 31]), lane(&[9])],
        ..Step::default()
    };
    fits.refuse_out_of_range_tokens(vocab)
        .expect("every id has a row");

    // Lane 1's pass spans lanes 1 and 2; lane 3 is attached to none.
    let step = Step {
        lanes: vec![lane(&[1]), lane(&[2]), lane(&[32]), lane(&[5, u32::MAX])],
        attachments: vec![Attachment {
            lane: 1,
            lanes: 2,
            instance: InstanceId(7),
            adapter_only: false,
            scratch: ScratchPlace::default(),
        }],
        ..Step::default()
    };
    let Err(engine::Error::Lanes(faults)) = step.refuse_out_of_range_tokens(vocab) else {
        panic!("an id past the vocabulary is refused by lane");
    };
    let named: Vec<(u32, Option<InstanceId>, &str)> = faults
        .iter()
        .map(|fault| (fault.lane, fault.instance, fault.reason.as_str()))
        .collect();
    let past = "instance 7: [invalid_request] token 32, out of range for a vocabulary of 32";
    let skip = "a skip row (token -1), which this engine does not carry yet";
    assert_eq!(
        named,
        [
            (1, Some(InstanceId(7)), past),
            (2, Some(InstanceId(7)), past),
            (3, None, skip),
        ]
    );
}
