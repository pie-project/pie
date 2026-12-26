//! A voxel class reading more than one voxel input (a picture and its
//! references) holds a lane of each at once: its need is all they state
//! together, never the first one's alone.

use poem::Platform;
use poem::star::{Knobs, Program, Source};
use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
use poem_exec::feeds::{VoxelNeed, voxel_needs};

fn needs(second: &str) -> Vec<(Vec<u32>, Option<VoxelNeed>)> {
    let entry = format!(
        r#"
def forward(s, inputs):
    a = inputs.input("picture", dtype.f32, "voxel", 3, rows = most(64))
    b = inputs.input("references", dtype.f32, "voxel", 3, rows = {second})
    output("ya", s.proj(a))
    output("yb", s.proj(b))

def model():
    return program(struct(proj = linear(3, 8)), forward)
"#
    );
    let trace = Program::open(&Source::files([("m.poem", entry)]).unwrap(), "m.poem")
        .and_then(|p| p.trace("m", Platform::Cuda, &Knobs::default()))
        .unwrap_or_else(|e| panic!("{e:#}"));
    let budgets = Budgets::of(Budget::new(4, 2048)).with_voxels(VoxelLadder::new(65536, 4));
    let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    (voxel_needs(&trace, &compiled).into_iter())
        .map(|class| (class.read, class.need))
        .collect()
}

#[test]
fn a_class_reading_two_voxel_inputs_needs_both() {
    let both = |second: &str| {
        let needs = needs(second);
        (needs.iter().find(|(read, ..)| read.len() == 2))
            .unwrap_or_else(|| panic!("one class reads both inputs: {needs:?}"))
            .clone()
    };
    assert_eq!(both("most(32)").1, Some(VoxelNeed::PerLane(64 + 32, None)));
    assert_eq!(
        both("most(32, tile = 8)").1,
        Some(VoxelNeed::Tiled {
            most: 64 + 32,
            tile: 64 + 8
        })
    );
    // one run of a clip read in runs: both runs, of the clip beside the
    // other's whole
    assert_eq!(
        both("made_for(32, of = 1000)").1,
        Some(VoxelNeed::PerLane(64 + 32, Some(64 + 1000)))
    );
    // one stating no most leaves the class none stated: the room seats it
    assert_eq!(both("unbounded()").1, None);
}
