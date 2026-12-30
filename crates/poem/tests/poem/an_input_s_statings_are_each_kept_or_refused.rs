//! What a guest input states is kept, or the program is refused.

use poem::Platform;
use poem::star::{Knobs, Program, Source};

fn traced(axis: &str, stated: &str) -> anyhow::Result<poem::Trace> {
    let entry = format!(
        r#"
def forward(s, inputs):
    tgrid = inputs.token_grid([1, 4, 4])
    x = inputs.input("pixels", "{axis}", 3, dtype.f32{stated})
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
    // (a voxel input's default is a clip, never a count)
    let default = |stated: &str| {
        traced("voxel", stated).map(|trace| {
            (trace.inputs.iter())
                .find(|input| input.name == "pixels")
                .and_then(|input| input.default)
        })
    };
    assert_eq!(default(", default = [2, 4, 8]").ok(), Some(Some(64)));
    let refused = default(", default = 64").expect_err("a count is no clip");
    assert!(
        format!("{refused:#}").contains("[frames, height, width]"),
        "{refused:#}"
    );
}
