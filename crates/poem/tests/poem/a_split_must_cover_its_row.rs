//! A column split's pieces cover its row exactly: one cutting a one-column
//! `fill_like` into a pose's 9 columns and the rest of a 64-wide row is
//! refused when it traces, not served reading past its source.

use poem::Platform;
use poem::star::{Knobs, Program, Source};

fn traced(split: &str) -> anyhow::Result<()> {
    let entry = format!(
        r#"
def forward(s, inputs):
    x = s.embed(inputs.tokens()).cast(dtype.f32)
    pose, _ = ops.gather.split_cols({split}, [9, 55])
    output("pose", ops.gather.rows(pose, inputs.readout_rows()))

def model():
    return program(struct(embed = embed(32, 64)), forward)
"#
    );
    Program::open(&Source::files([("split.poem", entry)])?, "split.poem")?
        .trace("split", Platform::Cuda, &Knobs::default())
        .map(|_| ())
}

#[test]
fn a_split_must_cover_its_row() {
    traced("x * 0.0").expect("a 64-wide row splits into 9 and 55");
    let why = format!(
        "{:#}",
        traced("fill_like(x, 0.0)").expect_err("a one-column row does not")
    );
    assert!(why.contains("1-wide row into [9, 55]"), "{why}");
}
