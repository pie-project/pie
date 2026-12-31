//! The clips a load's fires carry at most, by the room their rows take beside
//! the arena: the slab they are staged in and the rings an output a row a
//! voxel lands in, both laid at the load.
//!
//! The arena alone bounded them, by a device's memory: sixty-four lanes of a
//! program's largest clip, whose inputs alone took gigabytes. Each class
//! carries what [`SHARE`] holds, and never fewer voxels than one pass of its
//! default clip. It is stated as the class's voxel rows
//! (`poem_ir::LaneClass::voxel_rows`): the runtime fires what does not fit
//! together one after another, and refuses by name a clip no fire holds.

use poem_compiler::{CompiledModel, VoxelLadder};
use poem_exec::feeds::{ClassOutput, Feeds};
use poem_ir::{Dim, InputAxis, RowCount, Trace, Ty};

/// The bytes a load lays for its fires' clips, where one pass of a default
/// clip takes no more.
pub(crate) const SHARE: u64 = 256 << 20;

/// The rows of `output` a row of its fire's voxels is, `(n, d)`: `None`
/// where its rows are not its voxels'.
fn scale(trace: &Trace, output: &ClassOutput) -> Option<(u32, u32)> {
    match &trace.values[output.values.first()?.0 as usize].ty {
        Ty::Tensor { shape, .. } => shape.first()?.voxel_scale(),
        Ty::Struct(_) => None,
    }
}

/// The most rows output `output` lands of one fire: its classes' voxels
/// (`voxels`, by class) as it scales them, or the fire's `tokens`, as many
/// times over as it lays a token.
pub(super) fn landed(
    trace: &Trace,
    output: &ClassOutput,
    voxels: &[Option<u64>],
    tokens: u32,
) -> u32 {
    let rows = if let Some((n, d)) = scale(trace, output) {
        let most = output.classes.iter().filter_map(|c| voxels[c]).max();
        (most.unwrap_or(0) * u64::from(n)).div_ceil(u64::from(d))
    } else {
        let times =
            output
                .values
                .first()
                .and_then(|value| match &trace.values[value.0 as usize].ty {
                    Ty::Tensor { shape, .. } => match shape.first() {
                        Some(Dim::TokensTimes(k)) => Some(*k),
                        _ => None,
                    },
                    Ty::Struct(_) => None,
                });
        u64::from(tokens) * u64::from(times.unwrap_or(1))
    };
    u32::try_from(rows).unwrap_or(u32::MAX)
}

/// The voxels of a clip of input `at` its program fixes: a picture of one
/// size, or as many token rows as it states, each a `patch` of them.
fn fixed(trace: &Trace, at: usize, patch: Option<[u32; 3]>) -> Option<u64> {
    let input = &trace.inputs[at];
    if let Some([h, w]) = input.grid {
        return Some(u64::from(h) * u64::from(w));
    }
    match input.rows {
        Some(
            RowCount::Exact(rows)
            | RowCount::PatchesPlus {
                patches: Some(rows),
                ..
            },
        ) => {
            let volume: u64 = patch.unwrap_or([1; 3]).into_iter().map(u64::from).product();
            Some(u64::from(rows) * volume)
        }
        _ => None,
    }
}

/// The voxels of input `at` one pass reads at the program's default size.
fn default_pass(trace: &Trace, at: usize, patch: Option<[u32; 3]>) -> u64 {
    let input = &trace.inputs[at];
    let lane = (input.default.map(u64::from)).or_else(|| fixed(trace, at, patch));
    // (a denoiser of a row a voxel reads its guided pair together)
    let pair = (trace.facts.default_fire)
        .filter(|_| input.default.is_some() && patch == Some([1; 3]))
        .map_or(1, |fire| fire.lanes);
    lane.unwrap_or(0) * u64::from(pair)
}

/// The voxels of input `at` one pass brings: its default clip's, or the most of
/// one its program states where it is given its clips and draws none.
fn pass_of(trace: &Trace, at: usize, patch: Option<[u32; 3]>) -> u64 {
    let given = poem_exec::feeds::clip_most(&trace.inputs[at])
        .filter(|_| !trace.facts.draws)
        .map_or(0, u64::from);
    default_pass(trace, at, patch).max(given)
}

/// The most voxels of input `at` a lane carries, as its program states them:
/// `None` where it states none.
fn lane_most(trace: &Trace, at: usize, patch: Option<[u32; 3]>) -> Option<u64> {
    let stated = || trace.inputs[at].rows.and_then(RowCount::most);
    fixed(trace, at, patch).or_else(|| stated().map(u64::from))
}

/// `ladder` at no more voxels a class than [`SHARE`] lays the inputs and the
/// output rings of, `depth` planes a ring, or one pass of its default clip or
/// of the largest it is given ([`pass_of`]), and no more than its clips come to
/// at the largest its program states.
/// The clips of a fire share its rows: every voxel input is counted, whichever
/// classes ride together.
pub(super) fn held(
    trace: &Trace,
    compiled: &CompiledModel,
    feeds: &Feeds,
    outputs: &[ClassOutput],
    depth: usize,
    ladder: VoxelLadder,
) -> VoxelLadder {
    let lanes = poem_exec::feeds::lane_classes(trace, compiled, outputs);
    let voxel: Vec<usize> = (0..trace.inputs.len())
        .filter(|&at| (feeds.seat(at as u32)).is_some_and(|seat| seat.axis == InputAxis::Voxel))
        .collect();
    let staged: u64 = (voxel.iter())
        .filter_map(|&at| feeds.seat(at as u32))
        .map(|seat| {
            u64::from(seat.width) * poem_compiler::arena::elem_bytes(seat.dtype).unwrap_or(0)
        })
        .sum();
    let landed: u64 = (outputs.iter())
        .filter(|output| output.grid.is_none())
        .filter_map(|output| Some((scale(trace, output)?, output)))
        .map(|((n, d), output)| {
            let row = 4 * u64::from(output.decl.width) * depth as u64;
            (row * u64::from(n)).div_ceil(u64::from(d))
        })
        .sum();
    let shared = SHARE / (staged + landed).max(1);
    let growth = poem_compiler::arena::voxel_growth(trace, &compiled.classes);
    let rows = (lanes.classes.iter().zip(growth).enumerate())
        .map(|(class, (lane, (n, d)))| {
            let Some(arena) = lane.voxel_rows else {
                return 0;
            };
            let reads = |at: &&usize| {
                (feeds.readers(**at as u32)).is_some_and(|classes| classes.contains(class))
            };
            let pass = (voxel.iter().filter(reads))
                .map(|&at| pass_of(trace, at, lane.patch))
                .max()
                .unwrap_or(0);
            let clips = (voxel.iter().filter(reads))
                .filter_map(|&at| lane_most(trace, at, lane.patch))
                .min()
                .map_or(u64::MAX, |most| most * u64::from(ladder.max_clips));
            let voxels = arena.min(shared.min(clips).max(pass).max(1));
            let widest = (voxels * u64::from(n)).div_ceil(u64::from(d.max(1)));
            u32::try_from(widest)
                .unwrap_or(u32::MAX)
                .min(ladder.max_voxels)
        })
        .collect();
    ladder.with_class_rows(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem_compiler::{Budget, Budgets, DeviceProfile, catalog, compile_axes};

    const DEPTH: usize = 5;

    /// `name`'s plan on a device that bounds no clip, as it is held.
    fn plan(name: &str) -> Option<(&'static Trace, CompiledModel, Vec<ClassOutput>)> {
        let deploy = catalog::one_rank(poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16);
        let target = catalog::target(name, deploy).ok()?;
        let trace: &Trace = Box::leak(Box::new(target.try_trace(poem::Platform::Xla).ok()?));
        let ladder = VoxelLadder::of(trace, None, None, 64)?;
        let compiled = |ladder: VoxelLadder| {
            let budgets = Budgets::of(Budget::new(64, 2608)).with_voxels(ladder);
            compile_axes(trace, &budgets, &DeviceProfile::default()).unwrap()
        };
        let ladder = ladder.at(1 << 30);
        let open = compiled(ladder.clone());
        let outputs = poem_exec::feeds::class_outputs(trace, &open, 2048, 16).unwrap();
        let feeds = Feeds::of(trace, &open);
        let held = held(trace, &open, &feeds, &outputs, DEPTH, ladder);
        Some((trace, compiled(held), outputs))
    }

    /// The classes of `name` that read clips, each held to what it must read
    /// and may lay.
    fn holds(name: &str, plan: &(&'static Trace, CompiledModel, Vec<ClassOutput>)) -> usize {
        let (trace, compiled, outputs) = plan;
        let mut read = 0;
        let feeds = Feeds::of(trace, compiled);
        let lanes = poem_exec::feeds::lane_classes(trace, compiled, outputs);
        let voxels: Vec<_> = (lanes.classes.iter())
            .map(|class| class.voxel_rows)
            .collect();
        let (mut least, mut default) = (0, 0);
        for at in 0..trace.inputs.len() {
            let Some(readers) = feeds.readers(at as u32) else {
                continue;
            };
            let seat = feeds.seat(at as u32).unwrap();
            if seat.axis != InputAxis::Voxel {
                continue;
            }
            let mut pass = 0;
            for class in readers.iter() {
                let holds = voxels[class].unwrap();
                let one = pass_of(trace, at, lanes.classes[class].patch);
                let input = &trace.inputs[at];
                assert!(
                    holds >= one,
                    "{name}: {} holds {holds} of {one}",
                    input.name
                );
                // (a picture of one size, whatever else its input states)
                if let Some([h, w]) = input.grid {
                    assert!(holds >= u64::from(h) * u64::from(w), "{name}: {holds}");
                }
                pass = pass.max(one);
                read += 1;
            }
            least = least.max(pass);
            default += pass
                * u64::from(seat.width)
                * poem_compiler::arena::elem_bytes(seat.dtype).unwrap();
        }
        let (clips, pieces) = (64, trace.caches.len());
        let staged = super::super::size::media_rows(&super::super::size::Media {
            patches: None,
            inputs: &feeds.decls(trace, compiled),
            classes: &lanes,
            clips,
            pieces,
        });
        let staged = u64::from(staged) * crate::store::layout::ROW_BYTES;
        let tables =
            u64::from(clips) * (8 + pieces as u64) * 4 + 2 * crate::store::layout::TILE_BYTES;
        assert!(
            staged <= SHARE.max(default) + tables,
            "{name}: stages {staged} of {default}"
        );
        for output in outputs.iter().filter(|output| output.grid.is_none()) {
            let Some((n, d)) = scale(trace, output) else {
                continue;
            };
            let row = u64::from(output.decl.width) * 4 * DEPTH as u64;
            let bytes = u64::from(landed(trace, output, &voxels, 0)) * row;
            let pass = (least * u64::from(n)).div_ceil(u64::from(d)) * row;
            assert!(
                bytes <= SHARE.max(pass),
                "{name}: {} lays {bytes}",
                output.decl.name
            );
        }
        read
    }

    /// Every program reads its default clip in one pass, whatever it weighs,
    /// and lays a slab and rings of no more than the share, or than that pass
    /// stages and lands.
    #[test]
    fn every_program_s_default_clip_is_held() {
        let names = catalog::entries();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let read: usize = std::thread::scope(|scope| {
            let workers = [(); 4].map(|()| {
                scope.spawn(|| {
                    let mut read = 0;
                    while let Some(name) =
                        names.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                    {
                        read += plan(name).map_or(0, |plan| holds(name, &plan));
                    }
                    read
                })
            });
            workers.into_iter().map(|w| w.join().unwrap()).sum()
        });
        assert!(read > 100, "{read} classes read clips");
    }
}
