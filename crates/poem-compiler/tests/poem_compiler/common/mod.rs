use poem::Platform;
use poem_compiler::{
    Budget, Budgets, CompiledModel, DeviceProfile, Error, PATCH_LATTICE_FLOOR, PatchLadder,
    VoxelLadder, compile_axes,
};
use poem_ir::{RowAxis, Trace, Ty};

pub const PLATFORMS: [Platform; 4] = [
    Platform::Cuda,
    Platform::Metal,
    Platform::Wgpu,
    Platform::Vulkan,
];

pub fn budgets_for(trace: &Trace) -> Budget {
    let max_adapters = if trace
        .banks
        .iter()
        .any(|b| b.kind == poem_ir::BankKind::Adapter)
    {
        8
    } else {
        0
    };
    Budget {
        max_lanes: 256,
        max_tokens: 8192,
        buckets: vec![
            1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
        ],
        max_adapters,
        readouts_per_lane: poem_compiler::arena::READOUTS_PER_LANE,
    }
}

pub fn states(trace: &Trace, axis: RowAxis) -> bool {
    trace.values.iter().any(|decl| {
        matches!(&decl.ty, Ty::Tensor { shape, .. }
            if shape.first().and_then(|dim| dim.axis()) == Some(axis))
    })
}

pub fn patch_ladder_for(budget: &Budget) -> PatchLadder {
    const DERIVED_PATCH_CEILING: u32 = 4096;

    let max_patches = budget
        .max_tokens
        .clamp(PATCH_LATTICE_FLOOR, DERIVED_PATCH_CEILING);
    let mut buckets = Vec::new();
    let mut rung = PATCH_LATTICE_FLOOR;
    while rung < max_patches {
        buckets.push(rung);
        rung = rung.saturating_mul(2);
    }
    buckets.push(max_patches);
    PatchLadder {
        max_images: (max_patches / PATCH_LATTICE_FLOOR).max(1),
        max_patches,
        buckets,
    }
}

/// The budgets a row's own axes need: a patch ladder for a tower, a voxel
/// ladder for a VAE, as a serving shell derives them.
pub fn budgets_of(trace: &Trace) -> Budgets {
    let budget = budgets_for(trace);
    let mut budgets = Budgets::of(budget.clone());
    if states(trace, RowAxis::Patches) {
        budgets = budgets.with_patches(patch_ladder_for(&budget));
    }
    if states(trace, RowAxis::Voxels) {
        budgets = budgets.with_voxels(VoxelLadder::new(4096, 4));
    }
    budgets
}

pub fn bake(trace: &Trace) -> Result<CompiledModel, Error> {
    bake_with(trace, &DeviceProfile::default())
}

pub fn bake_with(trace: &Trace, profile: &DeviceProfile) -> Result<CompiledModel, Error> {
    compile_axes(trace, &budgets_of(trace), profile)
}

/// `f` of each of `rows` traced on `platform`, on the catalog's sweep
/// threads, in `rows`' order. A row that does not trace panics by name, as
/// [`poem_compiler::catalog::Deployment::trace`] does.
pub fn sweep_each<T: Send>(
    rows: &[&'static poem_compiler::catalog::Deployment],
    platform: Platform,
    f: impl Fn(&poem_compiler::catalog::Deployment, Trace) -> T + Sync,
) -> Vec<T> {
    let found = poem_compiler::catalog::sweep_over(rows.iter().copied(), platform, |row, trace| {
        (row.name.clone(), f(row, trace))
    });
    if found.len() < rows.len() {
        for row in rows {
            if !found.iter().any(|(name, _)| *name == row.name) {
                drop(row.trace(platform));
            }
        }
    }
    found.into_iter().map(|(_, each)| each).collect()
}
