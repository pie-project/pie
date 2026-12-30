//! A voxel input's `most(n)` bounds every lane of it at `n`; an input a lane
//! may read none of states it as any other. No `optional` most is seated
//! past the stated needs, as nothing would hold a lane of it at `n`.

use poem::Platform;
use poem::star::{Knobs, Program, Source};
use poem_ir::RowCount;

fn traced(rows: &str) -> anyhow::Result<poem::Trace> {
    let entry = format!(
        r#"
def forward(s, inputs):
    tgrid = inputs.token_grid([1, 4, 4])
    x = inputs.input("pixels", "voxel", 3, dtype.f32, rows = {rows})
    output("y", s.proj(x))

def model():
    return program(struct(proj = linear(3, 8)), forward)
"#
    );
    Program::open(&Source::files([("m.poem", entry)])?, "m.poem")
        .and_then(|p| p.trace("m", Platform::Cuda, &Knobs::default()))
}

#[test]
fn a_voxel_input_s_most_is_one_bound() {
    let rows = |rows: &str| {
        let trace = traced(rows).unwrap_or_else(|e| panic!("{rows}: {e:#}"));
        trace
            .inputs
            .iter()
            .find(|i| i.name == "pixels")
            .and_then(|i| i.rows)
    };
    assert_eq!(rows("most(64)"), Some(RowCount::Most(64)));
    // (one stating none has none)
    assert_eq!(rows("None"), Some(RowCount::Unbounded));
    let refused = format!(
        "{:#}",
        traced("most(64, optional = True)").expect_err("`most` takes no `optional`")
    );
    assert!(refused.contains("optional"), "{refused}");
}
