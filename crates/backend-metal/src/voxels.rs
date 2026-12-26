//! What a load's voxel classes are seated at, where the deployment states no
//! ceiling: the rows each class's program says a fire of it reads, within a
//! room that counts all the ladder lays, the arena and every frame's staged
//! clips.

use poem_compiler::arena::voxel_ceilings;
use poem_compiler::{Budgets, CompiledModel, DeviceProfile, VoxelLadder};
use poem_exec::feeds::VoxelNeed;
use poem_ir::{Def, RuntimeInput, Trace, ValueId};

use crate::error::Result;
use crate::inputs::ClipRows;

/// The rows of the pass its program states is never cut: each input stating
/// the lanes that pass carries of it (`lanes = k`: a guided pair, a clip's
/// audio rows), the most rows it states a lane that many times over, all
/// together; 0 where none states it.
pub fn uncut_pass(inputs: &[poem_ir::GuestInput]) -> u64 {
    (inputs.iter())
        .filter_map(|input| {
            let lanes = u64::from(input.lanes?);
            let rows = match input.rows? {
                poem_ir::RowCount::Exact(n) => n,
                rows => rows.most()?,
            };
            Some(u64::from(rows).saturating_mul(lanes))
        })
        .fold(0, u64::saturating_add)
}

/// The tokens of one lane whose every voxel input states its picture's one
/// size (`grid = [h, w]`): the patches of those pictures, together. A fire
/// that holds fewer serves none of them; 0 where no such lane attends its
/// patches.
pub fn whole_pictures(trace: &Trace) -> u64 {
    use poem_ir::Operands as _;
    let mut sized = Vec::new();
    let mut cut = Vec::new();
    for (at, decl) in trace.values.iter().enumerate() {
        let voxels = match decl.def {
            Def::Input(RuntimeInput::Guest { id, .. }) => {
                let grid = trace.inputs.get(id as usize).and_then(|input| input.grid);
                grid.map(|[h, w]| (&mut sized, u64::from(h) * u64::from(w)))
            }
            Def::Input(RuntimeInput::TokenGrid { p }) => {
                Some((&mut cut, p.iter().copied().map(u64::from).product()))
            }
            _ => None,
        };
        if let Some((held, voxels)) = voxels {
            held.push((ValueId(at as u32), voxels));
        }
    }
    if sized.is_empty() || cut.is_empty() {
        return 0;
    }
    let mut reads = Vec::new();
    let readers: Vec<(&poem_ir::Node, Vec<ValueId>)> = (trace.nodes.iter())
        .map(|node| {
            reads.clear();
            node.op.inputs(&mut reads);
            (node, reads.clone())
        })
        .collect();
    // A trace whose readings do not resolve is refused by the compiler.
    let classes = poem_ir::resolve_classes(trace).map_or(Vec::new(), |table| table.classes);
    (classes.iter().flat_map(|class| &class.words))
        .filter_map(|&word| {
            let read = |id: ValueId| {
                (readers.iter()).any(|(node, reads)| node.guard.holds(word) && reads.contains(&id))
            };
            let patch = cut.iter().find(|(id, _)| read(*id))?.1;
            let voxels: u64 = (sized.iter().filter(|(id, _)| read(*id)))
                .map(|(_, voxels)| voxels)
                .sum();
            Some(voxels.div_ceil(patch.max(1)))
        })
        .max()
        .unwrap_or(0)
}

/// The rows a fire of each class reading voxel input `id` carries at most.
fn reader_rows(trace: &Trace, plan: &CompiledModel, id: u32) -> impl Iterator<Item = u64> {
    (trace.values.iter().enumerate())
        .filter(move |(_, decl)| {
            matches!(decl.def, Def::Input(RuntimeInput::Guest { id: of, .. }) if of == id)
        })
        .flat_map(|(at, _)| {
            let readers = poem_exec::feeds::reader_classes(trace, plan, ValueId(at as u32));
            voxel_ceilings(&plan.voxel_growth, &readers, plan.max_voxels)
        })
        .flatten()
}

/// Each voxel input's rectangle, in the order of their ids: the most rows a
/// fire of any class reading it carries, at its own row.
pub fn clip_rows(trace: &Trace, plan: &CompiledModel) -> Vec<ClipRows> {
    (poem_exec::feeds::voxel_inputs(trace).iter())
        .map(|input| ClipRows {
            rows: reader_rows(trace, plan, input.id).max().unwrap_or(1),
            row_bytes: input.row_bytes(),
        })
        .collect()
}

/// A tiling its op lays a fire's clips out by, the rules its grid is derived
/// by, and the classes whose rows it computes over.
pub struct Tiled {
    rules: Vec<poem_ir::GridRule>,
    tiling: poem_ir::Tiling,
    classes: Vec<bool>,
}

impl Tiled {
    /// Whether a clip of `extent` in a request of `class` pads within the
    /// share this tiling's rows are carved at; one an earlier rule refuses,
    /// or of a class it computes no row of, meets no window here.
    #[must_use]
    pub fn admits(&self, class: usize, extent: [u32; 3]) -> bool {
        let runs = self.classes.get(class).copied().unwrap_or(true);
        let boxed = (self.rules.iter()).try_fold(extent, |extent, rule| rule.out_extent(extent));
        !runs || boxed.is_none_or(|extent| self.tiling.admits(extent))
    }
}

/// Every tiling of `trace` whose grid derives from the fire's, as
/// `grid_chain` walks it.
pub fn tilings(
    trace: &Trace,
    plan: &CompiledModel,
    grid_chain: &dyn Fn(ValueId) -> Option<Vec<poem_ir::GridRule>>,
) -> Vec<Tiled> {
    use poem_ir::{Conv, Operation};
    (trace.nodes.iter())
        .filter_map(|node| match &node.op {
            Operation::Conv(
                Conv::Windows { grid, tiling, .. } | Conv::Unwindows { grid, tiling, .. },
            ) => Some(Tiled {
                rules: grid_chain(*grid)?,
                tiling: *tiling,
                classes: (plan.classes.classes.iter())
                    .map(|class| class.words.iter().any(|&word| node.guard.holds(word)))
                    .collect(),
            }),
            _ => None,
        })
        .collect()
}

/// Each voxel input's id and the rows every class reading it serves: the
/// fewest of theirs, for a clip one reads another reads too.
pub fn seats(trace: &Trace, plan: &CompiledModel) -> Vec<(u32, u64)> {
    (poem_exec::feeds::voxel_inputs(trace).iter())
        .filter_map(|input| Some((input.id, reader_rows(trace, plan, input.id).min()?)))
        .collect()
}

/// States in `inputs` what `seats` ([`seats`]) serves of each: where a fire
/// carries fewer rows than a lane of the program's most reads (times the
/// lanes a pass never cut carries), the most a lane has here, so a guest
/// reads it and a larger clip is refused by the input's name. An input of no
/// bound is told its seat.
pub fn state_seats(inputs: &mut [poem_ir::GuestInput], seats: &[(u32, u64)]) {
    use poem_ir::RowCount;
    for &(id, rows) in seats {
        let Some(input) = inputs.get_mut(id as usize) else {
            continue;
        };
        let lanes = u64::from(input.lanes.unwrap_or(1).max(1));
        let lane = u32::try_from(rows / lanes).unwrap_or(u32::MAX).max(1);
        let seated = match input.rows {
            Some(RowCount::Most(most)) => RowCount::Most(most.min(lane)),
            // What refuses nothing by its statement serves what is seated.
            Some(RowCount::Sized { of: None, .. } | RowCount::Unbounded) => RowCount::Most(lane),
            // (one run of a clip read in runs: a run a pass, of what is
            // seated)
            Some(RowCount::Sized { most, of }) => RowCount::Sized {
                most: most.min(lane),
                of,
            },
            Some(RowCount::Tiled { most, tile }) => RowCount::Tiled {
                most: most.min(lane),
                tile,
            },
            Some(RowCount::MultipleUpTo {
                multiple,
                most,
                sized,
            }) => RowCount::MultipleUpTo {
                multiple,
                most: if sized { lane } else { most.min(lane) } / multiple.max(1) * multiple,
                sized: false,
            },
            _ => continue,
        };
        if input.rows != Some(seated) {
            tracing::info!(
                input = input.name,
                stated = ?input.rows,
                ?seated,
                "a voxel input is seated below what its program states a lane"
            );
            input.rows = Some(seated);
        }
    }
}

/// The fewest lanes a clip's load narrows its fires to.
const FEWEST_CLIP_LANES: u32 = 32;

/// What the program that reads a fire's widest voxel output back holds of the
/// pool beside the fire: a readout row's addresses, a set of them each of two,
/// and four f32 cells (its value, its pair's place, its channel's two).
fn read_back(trace: &Trace, plan: &CompiledModel) -> u64 {
    use poem_compiler::RowExpr;
    let rows = poem_compiler::arena::value_rows(trace, &plan.classes, &plan.voxel_growth);
    (trace.outputs.iter())
        .filter_map(|output| {
            let Some(RowExpr::Voxels(n, d)) = rows[output.value.0 as usize] else {
                return None;
            };
            let width = trace.values[output.value.0 as usize].ty.static_width()?;
            let rows = u64::from(plan.max_voxels) * u64::from(n) / u64::from(d.max(1));
            Some(rows.saturating_mul(2 * 8 + 4 * 4 * width))
        })
        .max()
        .unwrap_or(0)
}

/// `budgets` with its unstated voxel ceiling fitted to `room`: a class whose
/// tokens are patches of its voxels at the patches a fire of the token top
/// covers, one whose input states a lane's rows at one lane whole (more
/// lanes are more fires). Where they pass the room the token top halves, no
/// further than `least`, then they shrink together, at the top that keeps
/// the most. With the bytes the fitted rows take, 0 where none were fitted. A class that states
/// nothing is sized to half the room: nothing says what it needs, and the
/// rest is the cache's. One its program lets be read in tiles takes `tiled`
/// bytes at most, and never less than a tile. `beside` is what a fire of a
/// top lays in the room beside its arena, whatever its voxel rows.
#[allow(clippy::too_many_arguments)]
pub fn fit(
    trace: &Trace,
    mut budgets: Budgets,
    profile: &DeviceProfile,
    room: u64,
    tiled: u64,
    frames: u64,
    least: u32,
    beside: impl Fn(&poem_compiler::Budget) -> u64,
) -> Result<(Budgets, u64)> {
    let Some(ladder) = budgets.voxels.clone().filter(|l| l.max_voxels == 0) else {
        return Ok((budgets, 0));
    };
    let carves = poem_compiler::arena::Carves::default();
    let floor = ladder.max_clips.max(1);
    let plan = poem_compiler::compile_axes(
        trace,
        &Budgets {
            voxels: Some(ladder.clone().at(floor)),
            ..budgets.clone()
        },
        profile,
    )?;
    let needs = poem_exec::feeds::voxel_needs(trace, &plan);
    let silent = needs.iter().any(|class| class.need.is_none());
    let grown = |class: usize, rows: u64| {
        let (n, d) = plan.voxel_growth.get(class).copied().unwrap_or((1, 1));
        let grown = (rows * u64::from(n)).div_ceil(u64::from(d.max(1)));
        u32::try_from(grown).unwrap_or(u32::MAX).max(1)
    };
    let lanes = std::cell::Cell::new(budgets.tokens.max_lanes);
    let bytes = |tokens: u32, at: VoxelLadder| {
        let mut tokens = crate::top::bounded(&budgets.tokens, tokens);
        tokens.max_lanes = tokens.max_lanes.min(lanes.get());
        let at = Budgets {
            tokens,
            voxels: Some(at),
            ..budgets.clone()
        };
        let plan = poem_compiler::compile_axes_remembering(trace, &at, profile, &carves);
        plan.map_or(u64::MAX, |plan| {
            let staged: u64 = (clip_rows(trace, &plan).iter())
                .map(|clip| clip.bytes().next_multiple_of(256))
                .sum();
            (plan.arena.bytes)
                .saturating_add(staged * frames)
                .saturating_add(read_back(trace, &plan))
                .saturating_add(beside(&at.tokens))
        })
    };
    // The rows each class read in tiles is held between: a tile, and what
    // `tiled` bytes hold.
    let tiles: Vec<Option<(u32, u32)>> = (needs.iter())
        .map(|class| {
            let Some(VoxelNeed::Tiled { most, tile }) = class.need else {
                return None;
            };
            let (most, tile) = (grown(class.class, most), grown(class.class, tile));
            let alone = |rows: u32| {
                let mut at = vec![1u32; plan.classes.classes.len()];
                at[class.class] = rows;
                bytes(least, ladder.clone().with_class_rows(at))
            };
            let tile = tile.min(most);
            let cap = if alone(most) <= tiled {
                most
            } else {
                poem_compiler::voxels_within(tiled, tile, alone).min(most)
            };
            Some((tile, cap))
        })
        .collect();
    // The need of the class whose tokens are patches of what each class that
    // states a clip's rows reads: a decode seats no more of a clip than one
    // fire denoises.
    let denoised: Vec<Option<VoxelNeed>> = (needs.iter())
        .map(|class| {
            matches!(class.need, Some(VoxelNeed::PerLane(..))).then_some(())?;
            (needs.iter())
                .filter(|other| other.input == class.input)
                .find_map(|other| other.need.filter(|n| matches!(n, VoxelNeed::PerToken(..))))
        })
        .collect();
    // Each class's widest voxel value rows: its need of a fire of `tokens`,
    // `scale` of it, grown; `unstated` for a class that states none.
    let rows = |tokens: u32, scale: f64, unstated: u32| {
        let mut rows = vec![0u32; plan.classes.classes.len()];
        for ((class, tiles), denoised) in needs.iter().zip(&tiles).zip(&denoised) {
            let scaled = |rows: u32| ((f64::from(rows) * scale) as u32).max(1);
            rows[class.class] = match (class.need, tiles) {
                (_, &Some((tile, cap))) => scaled(cap).max(tile),
                (Some(need), None) => {
                    let most = denoised.map_or(u64::MAX, |need| need.voxels(tokens, 1));
                    scaled(grown(class.class, need.voxels(tokens, 1).min(most)))
                }
                (None, None) => unstated,
            };
        }
        ladder.clone().with_class_rows(rows)
    };
    // (the room is no less than the tiles take: the rest share it)
    let room = room.max(bytes(least, rows(least, 0.0, floor)));
    // Where the widest fire does not lie in the room with the rows it needs,
    // its lanes halve first, if they are what takes it (a windowed text
    // encoder's own pages): a clip's fire holds few.
    let widest = budgets.tokens.max_tokens;
    let narrowed = poem_compiler::Budget {
        max_lanes: lanes.get().min(FEWEST_CLIP_LANES),
        ..budgets.tokens.clone()
    };
    if beside(&narrowed) < beside(&budgets.tokens) {
        while lanes.get() > narrowed.max_lanes && bytes(widest, rows(widest, 1.0, floor)) > room {
            lanes.set((lanes.get() / 2).max(narrowed.max_lanes));
        }
    }
    let mut rungs = vec![widest];
    while let Some(next) = rungs
        .last()
        .map(|top| top / 2)
        .filter(|&next| next >= least)
    {
        rungs.push(next);
    }
    rungs.reverse();
    let mut top = poem_compiler::split_tokens_and_voxels(&rungs, |tokens| {
        bytes(tokens, rows(tokens, 1.0, floor)) <= room
    })
    .unwrap_or(budgets.tokens.max_tokens);
    let scale_at =
        |tokens| poem_compiler::scale_within(room, |s| bytes(tokens, rows(tokens, s, floor)));
    let mut scale = scale_at(top);
    // A wider top whose cut rows hold more of its tokens' patches: a
    // narrower one saves a wide decoder's rows next to nothing.
    let held = |top: u32, scale: f64| f64::from(top) * scale;
    let narrowest = top;
    for &wider in rungs.iter().filter(|&&rung| rung > narrowest) {
        let at = scale_at(wider);
        if held(wider, at) > held(top, scale) {
            (top, scale) = (wider, at);
        }
    }
    // Rows held whole with room left: as wide a top between this rung and the
    // next as still holds its own.
    if scale >= 1.0 && top < widest {
        let mut step = top / 2;
        for _ in 0..3 {
            let wider = (top + step).min(widest);
            if bytes(wider, rows(wider, 1.0, floor)) <= room {
                top = wider;
            }
            step /= 2;
        }
    }
    let unstated = if silent {
        poem_compiler::voxels_within(room / 2, floor, |n| bytes(top, rows(top, scale, n)))
    } else {
        floor
    };
    let fitted = rows(top, scale, unstated);
    let taken = bytes(top, fitted.clone());
    tracing::info!(
        tokens = top,
        rows = ?fitted.class_rows,
        scale,
        room,
        "the voxel rows each class is seated at"
    );
    let lanes = lanes.get();
    if top < budgets.tokens.max_tokens {
        budgets.tokens = crate::top::bounded(&budgets.tokens, top);
    }
    budgets.tokens.max_lanes = budgets.tokens.max_lanes.min(lanes);
    budgets.voxels = Some(fitted);
    Ok((budgets, taken))
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem_ir::RowCount;

    /// A guest reads what the load seats: a lane's share of the fire, never
    /// past what the program states.
    #[test]
    fn a_seat_under_the_stated_most_is_what_a_guest_reads() {
        let stated = |rows, lanes| poem_ir::GuestInput {
            rows: Some(rows),
            lanes,
            name: String::new(),
            default: None,
            grid: None,
        };
        let tiled = |most| RowCount::Tiled { most, tile: 300 };
        let run = |most| RowCount::Sized {
            most,
            of: Some(9000),
        };
        let mut inputs = [
            stated(RowCount::Most(100), None),
            stated(RowCount::Most(5000), Some(2)),
            stated(tiled(5000), None),
            stated(RowCount::Unbounded, None),
            stated(
                RowCount::Sized {
                    most: 100,
                    of: None,
                },
                None,
            ),
            stated(RowCount::Exact(7), None),
            stated(run(2000), None),
        ];
        // The pass no fire cuts: two lanes of the one input stating them.
        assert_eq!(uncut_pass(&inputs), 10_000);
        inputs[4].lanes = Some(2);
        assert_eq!(uncut_pass(&inputs), 10_200);
        inputs[4].lanes = None;
        state_seats(&mut inputs, &[0, 1, 2, 3, 4, 5, 6].map(|id| (id, 1000)));
        assert_eq!(
            inputs.map(|input| input.rows.unwrap()),
            [
                RowCount::Most(100),
                RowCount::Most(500),
                tiled(1000),
                RowCount::Most(1000),
                RowCount::Most(1000),
                RowCount::Exact(7),
                run(1000),
            ]
        );
    }

    /// A decode its program reads in tiles is seated between a tile and what
    /// its share holds, and leaves the denoiser, which no tile cuts, whole.
    #[test]
    fn a_class_read_in_tiles_is_held_to_its_share_and_no_other_is() {
        const GB: u64 = 1 << 30;
        let trace = poem_compiler::catalog::parse("z_image-bf16-kv-bf16")
            .expect("the catalog holds it")
            .trace(poem_ir::Platform::Metal);
        let seated = |tiled: u64| {
            let budgets = Budgets {
                voxels: VoxelLadder::of(&trace, None, None, 1),
                ..Budgets::of(poem_compiler::Budget::new(1, 4096))
            };
            let profile = DeviceProfile::default();
            let (fitted, _) =
                fit(&trace, budgets, &profile, 100 * GB, tiled, 1, 512, |_| 0).unwrap();
            fitted.voxels.unwrap().class_rows
        };
        let (whole, cut, least) = (seated(100 * GB), seated(4 * GB), seated(0));
        assert!(least <= cut && cut < whole, "{whole:?} {cut:?} {least:?}");
        for ((&whole, &cut), &least) in whole.iter().zip(&cut).zip(&least) {
            assert!(least <= cut && cut <= whole);
            // a tile is a quarter of its largest picture
            assert!(least == whole || least == whole / 4, "{least} of {whole}");
        }
    }
}
