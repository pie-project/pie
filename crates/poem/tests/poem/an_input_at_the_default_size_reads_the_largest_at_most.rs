//! A voxel input stating the clip a lane reads at the default size, and no
//! most, has it of the largest size its program's meta publishes: refused
//! past where the release refuses, else what a load is sized at. A clip's
//! frames are its largest clip's, and its default is no floor of the input.

use poem::Platform;
use poem::star::{Knobs, Program, Source};
use poem_ir::RowCount;

fn stated(rows: &str, default: &str, meta: &str) -> anyhow::Result<poem_ir::GuestInput> {
    let entry = format!(
        r#"
def forward(s, inputs):
    tgrid = inputs.token_grid([1, 1, 1])
    x = inputs.input("latents", "voxel", 3, dtype.f32, {rows}default = {default})
    output("y", s.proj(x))

def model():
    return program(struct(proj = linear(3, 8)), forward, meta = {meta})
"#
    );
    Program::open(&Source::files([("m.poem", entry)])?, "m.poem")
        .and_then(|p| p.trace("m", Platform::Cuda, &Knobs::default()))
        .map(|trace| trace.inputs[0].clone())
}

#[test]
fn an_input_at_the_default_size_reads_the_largest_at_most() {
    // 64x32 pixels at 8 a side drawn, twice as many each side at the largest
    let still = |enforced: &str| {
        format!(
            r#"{{"latent": {{"temporal_compression": 1}}, "sampling": {{"size": {{"width": 64, "height": 32}}}}, "largest": {{"pixels": 128 * 64, "enforced": {enforced}}}}}"#
        )
    };
    let read = |rows: &str, default: &str, meta: &str| {
        let input = stated(rows, default, meta).unwrap_or_else(|e| panic!("{e:#}"));
        (input.rows, input.default)
    };
    let sized = |most| RowCount::Sized { most, of: None };
    assert_eq!(
        read("", "[1, 4, 8]", &still("False")),
        (Some(sized(128)), Some(32))
    );
    assert_eq!(
        read("", "[1, 4, 8]", &still("True")),
        (Some(RowCount::Most(128)), Some(32))
    );
    let padded = RowCount::MultipleUpTo {
        multiple: 32,
        most: 128,
        sized: true,
    };
    assert_eq!(
        read("rows = multiple_of(32), ", "[1, 4, 8]", &still("False")),
        (Some(padded), Some(32))
    );
    // (what an input states itself stands)
    assert_eq!(
        read("rows = most(40), ", "[1, 4, 8]", &still("False")),
        (Some(RowCount::Most(40)), Some(32))
    );
    // 9 frames drawn, 17 at the largest: 3 and 5 latent frames
    let clip = r#"{"latent": {"temporal_compression": 4}, "sampling": {"size": {"width": 64, "height": 32}, "frames": 9}, "largest": {"pixels": 64 * 32, "frames": 17}}"#;
    assert_eq!(read("", "[3, 4, 8]", clip), (Some(sized(160)), None));
    let refused = stated("", "[1, 4, 8]", clip).expect_err("the frames are not the meta's");
    assert!(
        format!("{refused:#}").contains("sampling.frames"),
        "{refused:#}"
    );
}
