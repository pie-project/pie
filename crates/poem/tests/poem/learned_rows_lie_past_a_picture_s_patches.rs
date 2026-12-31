//! `y.append([...])` lays a picture's registers and class token past its
//! patches, and its input states a row for each: what a lane of it brings.

use poem::Platform;
use poem::star::{Knobs, Program, Source};
use poem_ir::RowCount;

fn traced(grid: &str, rows: &str) -> anyhow::Result<poem::Trace> {
    let entry = format!(
        r#"
def forward(s, inputs):
    x = inputs.input("pixels", "voxel", 3, dtype.f32{grid})
    y = ops.conv.patchify(x, inputs.grid(), [1, 4, 4], inputs.token_grid([1, 4, 4]))
    output("y", s.proj(y.append({rows})).pool("last"))

def model():
    return program(struct(proj = linear(48, 8), cls = weight([48]), regs = weight([5, 48])), forward)
"#
    );
    Program::open(&Source::files([("m.poem", entry)])?, "m.poem")
        .and_then(|p| p.trace("m", Platform::Cuda, &Knobs::default()))
}

#[test]
fn learned_rows_lie_past_a_picture_s_patches() {
    let rows = |grid: &str, rows: &str| {
        traced(grid, rows)
            .unwrap_or_else(|e| panic!("{rows}: {e:#}"))
            .inputs[0]
            .rows
    };
    let past = |rows, patches| Some(RowCount::PatchesPlus { rows, patches });
    assert_eq!(rows(", grid = [8, 8]", "[s.cls]"), past(1, Some(4)));
    assert_eq!(rows("", "[s.regs, s.cls]"), past(6, None));
    assert_eq!(rows("", "[(s.regs, 1, 4), (s.regs, 0, 1)]"), past(5, None));
    for (grid, rows, why) in [
        ("", "[(s.regs, 3, 4)]", "holds 5 rows"),
        (", rows = most(64)", "[s.cls]", "stated otherwise"),
        ("", "[]", "no row"),
    ] {
        let refused = format!("{:#}", traced(grid, rows).expect_err(rows));
        assert!(refused.contains(why), "{rows}: {refused}");
    }
}
