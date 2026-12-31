//! A voxel class reading more than one voxel input lays each over the same
//! clips of its lane: its need is the most any of them states, counted once.

use poem::Platform;
use poem::star::{Knobs, Program, Source};
use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
use poem_exec::feeds::{VoxelNeed, voxel_needs};
use poem_ir::RowCount;

fn needs(second: RowCount) -> Vec<(Vec<u32>, Option<VoxelNeed>)> {
    let entry = r#"
def forward(s, inputs):
    a = inputs.input("picture", "voxel", 3, dtype.f32, rows = most(64))
    b = inputs.input("references", "voxel", 3, dtype.f32, rows = most(32))
    output("ya", s.proj(a))
    output("yb", s.proj(b))

def model():
    return program(struct(proj = linear(3, 8)), forward)
"#;
    let mut trace = Program::open(
        &Source::files([("m.poem", entry.to_string())]).unwrap(),
        "m.poem",
    )
    .and_then(|p| p.trace("m", Platform::Cuda, &Knobs::default()))
    .unwrap_or_else(|e| panic!("{e:#}"));
    // (as a load restates it, by what its driver asks)
    for input in &mut trace.inputs {
        if input.name == "references" {
            input.rows = Some(second);
        }
    }
    let budgets = Budgets::of(Budget::new(4, 2048)).with_voxels(VoxelLadder::new(65536, 4));
    let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    (voxel_needs(&trace, &compiled).into_iter())
        .map(|class| (class.read, class.need))
        .collect()
}

#[test]
fn a_class_reading_two_voxel_inputs_needs_the_most_of_them() {
    let both = |second: RowCount| {
        let needs = needs(second);
        (needs.iter().find(|(read, ..)| read.len() == 2))
            .unwrap_or_else(|| panic!("one class reads both inputs: {needs:?}"))
            .clone()
    };
    assert_eq!(
        both(RowCount::Most(32)).1,
        Some(VoxelNeed::PerLane(64, None))
    );
    assert_eq!(
        both(RowCount::Tiled { most: 32, tile: 8 }).1,
        Some(VoxelNeed::Tiled { most: 64, tile: 64 })
    );
    // one run of a clip read in runs: the longer run, of the longer clip
    assert_eq!(
        both(RowCount::Sized {
            most: 32,
            of: Some(1000)
        })
        .1,
        Some(VoxelNeed::PerLane(64, Some(1000)))
    );
    // one stating no most leaves the class none stated: the room seats it
    assert_eq!(both(RowCount::Unbounded).1, None);
}
