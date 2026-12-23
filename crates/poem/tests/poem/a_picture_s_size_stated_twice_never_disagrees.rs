//! A voxel input may state the `[h, w]` every picture it reads is (`grid`),
//! where a program reads one size alone. Stated with no `rows`, the grid
//! implies them: at most its picture's voxels. Stated beside them, the two
//! agree or the program is refused at trace, by the input's name: a
//! release bounding it by none, a most below the picture's voxels, or a
//! count of patches no token grid of the program cuts the picture into. A
//! grid on an input that reads no clip, or an empty one, is refused too.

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

fn stated(trace: &poem::Trace) -> (Option<RowCount>, Option<[u32; 2]>) {
    let input = trace
        .inputs
        .iter()
        .find(|input| input.name == "pixels")
        .expect("the program reads `pixels`");
    (input.rows, input.grid)
}

#[test]
fn a_picture_s_size_stated_twice_never_disagrees() {
    let grid = |stated: &str| traced("voxel", stated).unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(
        stated(&grid(", grid = [8, 8]")),
        (Some(RowCount::Most(64)), Some([8, 8])),
        "a grid with no rows implies at most its picture's voxels"
    );
    assert_eq!(
        stated(&grid(", rows = 4, grid = [8, 8]")),
        (Some(RowCount::Exact(4)), Some([8, 8]))
    );
    assert_eq!(
        stated(&grid(
            ", rows = patches_plus(1, patches = 4), grid = [8, 8]"
        )),
        (
            Some(RowCount::PatchesPlus {
                rows: 1,
                patches: Some(4)
            }),
            Some([8, 8])
        )
    );
    assert_eq!(
        stated(&grid(", rows = most(64), grid = [8, 8]")),
        (Some(RowCount::Most(64)), Some([8, 8]))
    );

    for (axis, stated, why) in [
        ("voxel", ", rows = 8, grid = [8, 8]", "exactly 8 patches"),
        (
            "voxel",
            ", rows = patches_plus(1, patches = 16), grid = [8, 8]",
            "exactly 16 patches",
        ),
        ("voxel", ", rows = most(32), grid = [8, 8]", "at most 32"),
        (
            "voxel",
            ", rows = unbounded(), grid = [8, 8]",
            "bounds it by none",
        ),
        ("voxel", ", grid = [0, 8]", "an empty grid"),
        ("row", ", grid = [8, 8]", "reads no clip"),
        ("lane", ", grid = [8, 8]", "reads no clip"),
    ] {
        let refused = format!(
            "{:#}",
            traced(axis, stated).expect_err("a grid its input denies is refused")
        );
        assert!(
            refused.contains("`pixels`") && refused.contains(why),
            "{axis} {stated}: {refused}"
        );
    }
}
