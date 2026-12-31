//! A dilated conv's taps are spaced along time: a kernel of one tap there,
//! as every kernel of two axes is, has none to space, and is refused with
//! its kernel and dilation named, not convolved as though none were stated.

use poem::Platform;
use poem::star::{Knobs, Program, Source};

fn traced(conv: &str) -> Result<(), String> {
    let entry = format!(
        r#"
def forward(s, inputs):
    grid = inputs.grid()
    x = inputs.input("x", "voxel", 1)
    y, out = ops.conv.conv3d(x, grid, s.w, None, {conv})
    output("y", y, grid = out)

def model():
    return program(struct(w = weight([1, 3])), forward)
"#
    );
    let source = Source::files([("m.poem", entry)]).unwrap();
    Program::open(&source, "m.poem")
        .and_then(|p| p.trace("m", Platform::Cuda, &Knobs::default()))
        .map(|_| ())
        .map_err(|e| format!("{e:#}"))
}

#[test]
fn a_dilation_a_kernel_has_no_taps_for_is_refused() {
    traced("conv([3, 1, 1], [1, 1, 1], [2, 0, 0], dilation = 2)").expect("taps along time");
    let why = traced("conv([1, 3], [1, 1], [0, 2], dilation = 2)").unwrap_err();
    assert!(
        why.contains("[1, 1, 3]") && why.contains("`dilation = 2`"),
        "{why}"
    );
}
