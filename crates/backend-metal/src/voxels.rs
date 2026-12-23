//! What a load's voxel classes are seated at, where the deployment states no
//! ceiling: the rows each class's program says a fire of it reads, within a
//! room that counts all the ladder lays, the arena and every frame's staged
//! clips.

use poem_compiler::arena::voxel_ceilings;
use poem_compiler::{Budgets, CompiledModel, DeviceProfile, VoxelLadder};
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
                poem_ir::RowCount::Most(n)
                | poem_ir::RowCount::Tiled { most: n, .. }
                | poem_ir::RowCount::Exact(n) => n,
                _ => return None,
            };
            Some(u64::from(rows).saturating_mul(lanes))
        })
        .fold(0, u64::saturating_add)
}

/// Each voxel input's rectangle, in the order of their ids: the most rows a
/// fire of any class reading it carries, at its own row.
pub fn clip_rows(trace: &Trace, plan: &CompiledModel) -> Vec<ClipRows> {
    (poem_exec::feeds::voxel_inputs(trace).iter())
        .map(|input| {
            let rows = (trace.values.iter().enumerate())
                .filter(|(_, decl)| {
                    matches!(decl.def, Def::Input(RuntimeInput::Guest { id, .. }) if id == input.id)
                })
                .flat_map(|(at, _)| {
                    let readers = poem_exec::feeds::reader_classes(trace, plan, ValueId(at as u32));
                    voxel_ceilings(&plan.voxel_growth, &readers, plan.max_voxels)
                })
                .flatten()
                .max();
            ClipRows {
                rows: rows.unwrap_or(1),
                row_bytes: input.row_bytes(),
            }
        })
        .collect()
}

/// `budgets` with its unstated voxel ceiling fitted to `room`: a class whose
/// tokens are patches of its voxels at the patches a fire of the token top
/// covers, one whose input states a lane's rows at one lane whole (more
/// lanes are more fires). Where they pass the room the token top halves, no
/// further than `least`, then they shrink together. A class that states
/// nothing is sized to half the room: nothing says what it needs, and the
/// rest is the cache's.
pub fn fit(
    trace: &Trace,
    mut budgets: Budgets,
    profile: &DeviceProfile,
    room: u64,
    frames: u64,
    least: u32,
) -> Result<Budgets> {
    let Some(ladder) = budgets.voxels.clone().filter(|l| l.max_voxels == 0) else {
        return Ok(budgets);
    };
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
    // Each class's widest voxel value rows: its need of a fire of `tokens`,
    // `scale` of it, grown; `unstated` for a class that states none.
    let rows = |tokens: u32, scale: f64, unstated: u32| {
        let mut rows = vec![0u32; plan.classes.classes.len()];
        for class in &needs {
            let (n, d) = plan
                .voxel_growth
                .get(class.class)
                .copied()
                .unwrap_or((1, 1));
            rows[class.class] = class.need.map_or(unstated, |need| {
                let grown = (need.voxels(tokens, 1) * u64::from(n)).div_ceil(u64::from(d.max(1)));
                u32::try_from((grown as f64 * scale) as u64)
                    .unwrap_or(u32::MAX)
                    .max(1)
            });
        }
        ladder.clone().with_class_rows(rows)
    };
    let bytes = |tokens: u32, at: VoxelLadder| {
        let at = Budgets {
            tokens: crate::top::bounded(&budgets.tokens, tokens),
            voxels: Some(at),
            ..budgets.clone()
        };
        poem_compiler::compile_axes(trace, &at, profile).map_or(u64::MAX, |plan| {
            let staged: u64 = (clip_rows(trace, &plan).iter())
                .map(|clip| clip.bytes().next_multiple_of(256))
                .sum();
            plan.arena.bytes.saturating_add(staged * frames)
        })
    };
    let mut rungs = vec![budgets.tokens.max_tokens];
    while let Some(next) = rungs
        .last()
        .map(|top| top / 2)
        .filter(|&next| next >= least)
    {
        rungs.push(next);
    }
    rungs.reverse();
    let top = poem_compiler::split_tokens_and_voxels(&rungs, |tokens| {
        bytes(tokens, rows(tokens, 1.0, floor)) <= room
    })
    .unwrap_or(budgets.tokens.max_tokens);
    let scale = poem_compiler::scale_within(room, |s| bytes(top, rows(top, s, floor)));
    let unstated = if silent {
        poem_compiler::voxels_within(room / 2, floor, |n| bytes(top, rows(top, scale, n)))
    } else {
        floor
    };
    let fitted = rows(top, scale, unstated);
    tracing::info!(
        tokens = top,
        rows = ?fitted.class_rows,
        scale,
        room,
        "the voxel rows each class is seated at"
    );
    if top < budgets.tokens.max_tokens {
        budgets.tokens = crate::top::bounded(&budgets.tokens, top);
    }
    budgets.voxels = Some(fitted);
    Ok(budgets)
}
