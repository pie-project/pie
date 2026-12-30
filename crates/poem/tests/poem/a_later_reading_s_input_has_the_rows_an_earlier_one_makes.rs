//! An input its author says nothing of has the most rows the reading that
//! makes it makes of the clip its own input states: through a convolution's
//! strides, from one reading to the next, and where an input is read again.
//! A count is no clip, and hands nothing on.

use poem::Platform;
use poem::star::{Knobs, Program, Source};
use poem_ir::RowCount;

const ENTRY: &str = r#"
def forward(s, inputs):
    switch("reading", ["conv", "encode", "decode", "again"])
    switch("stream", ["heard", "beside"])
    on = lambda name: inputs.on(fact.switch("reading", name))
    # a stride of 2 over 7 frames of 4 bands, padded one before and after
    arm = on("conv")
    grid = arm.grid()
    x = arm.input("mel", "voxel", 1, rows = MEL)
    y, half = ops.conv.conv3d(x, grid, s.conv, None, conv([1, 3, 3], [1, 2, 2], [0, 1, 1]))
    y, half = ops.conv.pixel_unshuffle(y, half, [1, 2, 1])
    output("features", y, grid = half)
    arm = on("encode")
    output("memory", s.enc(arm.input("features", "voxel", 4)), grid = arm.grid())
    arm = on("decode")
    heard = arm.on(fact.switch("stream", "heard"))
    beside = arm.on(~fact.switch("stream", "heard"))
    rows = merge([heard.input("memory", "row", 8), s.tall(beside.input("mel", "row", 1))])
    output("logits", s.dec(rows).read())
    arm = on("again")
    output("late", s.one(arm.input("mel", "voxel", 1)), grid = arm.grid())

def model():
    return program(struct(
        conv = weight([2, 9]),
        enc = linear(4, 8),
        dec = linear(8, 16),
        tall = linear(1, 8),
        one = linear(1, 2),
    ), forward)
"#;

fn rows(mel: &str) -> Vec<(String, Option<RowCount>)> {
    let source = Source::files([("m.poem", ENTRY.replace("MEL", mel))]).unwrap();
    let trace = Program::open(&source, "m.poem")
        .and_then(|p| p.trace("m", Platform::Cuda, &Knobs::default()))
        .unwrap_or_else(|e| panic!("{e:#}"));
    (trace.inputs.iter())
        .map(|input| (input.name.clone(), input.rows))
        .collect()
}

#[test]
fn a_later_reading_s_input_has_the_rows_an_earlier_one_makes() {
    let of = |all: &[(String, Option<RowCount>)], name: &str| {
        (all.iter().filter(|(held, _)| held == name))
            .map(|(_, rows)| *rows)
            .collect::<Vec<_>>()
    };
    let clip = rows("most([1, 4, 7])");
    // 4 bands and 7 frames to 2 and 4, the bands then one row
    assert_eq!(of(&clip, "features"), [Some(RowCount::Most(4))]);
    assert_eq!(of(&clip, "memory"), [Some(RowCount::Most(4))]);
    assert!(
        (of(&clip, "mel").iter()).all(|rows| *rows == Some(RowCount::Most(28))),
        "{clip:?}"
    );
    let count = rows("most(28)");
    assert_eq!(of(&count, "features"), [Some(RowCount::Unbounded)]);
    assert_eq!(of(&count, "memory"), [None]);
}
