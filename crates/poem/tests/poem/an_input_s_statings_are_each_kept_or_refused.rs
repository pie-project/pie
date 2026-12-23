//! What a guest input states is kept, or the program is refused by the
//! input's name: a tile on an input that reads no clip (only a voxel
//! input's clips are read in tiles) is refused, never served as a plain
//! most, and the lanes of a pass whose rows a grid states are kept, as
//! where `rows` states them.

use poem::Platform;
use poem::star::{Knobs, Program, Source};
use poem_ir::RowCount;

fn traced(axis: &str, stated: &str) -> anyhow::Result<poem::Trace> {
    let entry = format!(
        r#"
def forward(s, inputs):
    tgrid = inputs.token_grid([1, 4, 4])
    x = inputs.input("pixels", dtype.f32, "{axis}", 3{stated})
    output("y", s.proj(x))

def model():
    return program(struct(proj = linear(3, 8)), forward)
"#
    );
    Program::open(&Source::files([("m.poem", entry)])?, "m.poem")
        .and_then(|p| p.trace("m", Platform::Cuda, &Knobs::default()))
}

#[test]
fn an_input_s_statings_are_each_kept_or_refused() {
    let refused = format!(
        "{:#}",
        traced("row", ", rows = most(64, tile = 16)").expect_err("a row input reads no tile")
    );
    assert!(
        refused.contains("`pixels`") && refused.contains("tiles"),
        "{refused}"
    );
    let trace = traced("voxel", ", lanes = 2, grid = [8, 8]").unwrap_or_else(|e| panic!("{e:#}"));
    let input = (trace.inputs.iter())
        .find(|input| input.name == "pixels")
        .expect("the program reads `pixels`");
    assert_eq!(
        (input.rows, input.lanes),
        (Some(RowCount::Most(64)), Some(2))
    );
}
