//! The rungs past the row ladder: a pass the model's guests cannot cut (a
//! picture with its text, every row reading every other) runs in one fire or
//! not at all, and the ladder ends at the rows a text fire takes best.
//!
//! Each such pass has a rung of its own and none between: the one at the
//! program's default sizes always, or the load warns by name; the widest it
//! states where the load's room holds it. What a rung takes is what the
//! stage-only pass of the same load lays with it (`Shell::staging_of`): its
//! arena and its staged inputs. A program that states no such pass, or none
//! past the ladder, keeps its rungs.

use poem_ir::Facts;

use super::{Boot, Shell};
use crate::error::Result;
use crate::store::Staging;
use crate::store::layout::ROW_BYTES;

/// Rows a rung is whole multiples of, as the ladder's wide ones are.
const STEP: u32 = 128;

/// A rung past the ladder: its rows, and whether the program's default pass
/// runs there, which a load must hold (else its widest alone does).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rung {
    rows: u32,
    must: bool,
}

/// The rungs of the passes `facts` states past a ladder that ends at `top`:
/// its default pass, then its widest, `room` rows apart at least (a full
/// fire's padding lanes run at the rung's own past it).
fn rungs(facts: &Facts, top: u32, room: u32) -> Vec<Rung> {
    let mut rungs: Vec<Rung> = Vec::new();
    for (pass, must) in [(facts.default_pass(), true), (facts.fire_rows, false)] {
        let Some(rows) = pass.filter(|&rows| rows > top) else {
            continue;
        };
        let rows = rows.next_multiple_of(STEP);
        match rungs.last_mut() {
            Some(last) if rows <= last.rows.saturating_add(room) => {
                last.rows = rows.max(last.rows);
            }
            _ => rungs.push(Rung { rows, must }),
        }
    }
    rungs
}

/// The rungs past its ladder a load of `boot` lays, and what its fires stage
/// with them. `room`: the bytes its fires may work in, where a limit is
/// stated or a device states one; with none, the widest pass is not laid,
/// whose size nothing holds to.
pub(super) fn laid(
    boot: &Boot<'_>,
    voxels: Option<&poem_compiler::VoxelLadder>,
    pad: u32,
    room: Option<u64>,
) -> Result<(Staging, Vec<u32>)> {
    let wide = rungs(&boot.trace.facts, boot.budget.max_tokens, pad);
    let musts = wide.iter().filter(|rung| rung.must).count();
    let most = if room.is_some() { wide.len() } else { musts };
    for held in (1..=most).rev().map(|n| &wide[..n]) {
        let rungs: Vec<u32> = held.iter().map(|rung| rung.rows).collect();
        let (staging, arena) = Shell::staging_of(boot, voxels.cloned(), &rungs)?;
        let takes = arena.saturating_add(u64::from(staging.rows) * ROW_BYTES);
        let last = held[held.len() - 1];
        match room.filter(|&room| takes > room) {
            None => return Ok((staging, rungs)),
            Some(room) if !last.must => tracing::info!(
                rows = last.rows,
                takes_mib = takes >> 20,
                room_mib = room >> 20,
                "the model's widest pass its guests cannot cut has no room"
            ),
            Some(room) => tracing::warn!(
                "the model's pass of {} rows at its default sizes, which its guests cannot \
                 cut, takes {} MiB and this load has {} for a fire: it serves at {} rows, and \
                 refuses that pass by name",
                last.rows,
                takes >> 20,
                room >> 20,
                boot.budget.max_tokens
            ),
        }
    }
    Ok((Shell::staging_of(boot, voxels.cloned(), &[])?.0, Vec::new()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stated(default_rows: Option<u32>, fire_rows: Option<u32>) -> Facts {
        Facts {
            default_rows,
            fire_rows,
            ..Facts::default()
        }
    }

    #[test]
    fn a_pass_no_guest_cuts_has_a_rung_of_its_own() {
        let of = |default, most| -> Vec<(u32, bool)> {
            (rungs(&stated(default, most), 2608, 128).iter())
                .map(|rung| (rung.rows, rung.must))
                .collect()
        };
        assert!(of(None, None).is_empty());
        assert!(of(None, Some(2608)).is_empty());
        // Its one size is its default.
        assert_eq!(of(None, Some(3600)), [(3712, true)]);
        assert_eq!(
            of(Some(4608), Some(16_896)),
            [(4608, true), (16_896, false)]
        );
        // A default the ladder holds needs none: the widest is no default.
        assert_eq!(of(Some(1024), Some(16_896)), [(16_896, false)]);
        // Two that share their padding room are one.
        assert_eq!(of(Some(4500), Some(4608)), [(4608, true)]);
        assert_eq!(of(Some(4608), Some(4700)), [(4736, true)]);
    }

    /// FLUX.1 states two such passes: a load lays the rungs its room holds,
    /// its default's before its widest's, and neither where it holds neither.
    /// Where its default lies in the ladder, its widest is laid only where a
    /// stated room holds it.
    #[test]
    fn a_load_lays_the_rungs_its_room_holds() {
        let deploy = poem_compiler::catalog::one_rank(poem::Dtype::Bf16, poem::Dtype::Bf16);
        let target = poem_compiler::catalog::target("flux(size=schnell)", deploy).unwrap();
        let trace = target.try_trace(poem::Platform::Xla).unwrap();
        let voxels = poem_compiler::VoxelLadder::of(&trace, None, None, 8);
        let contract = checkpoint::contract::ModelContract {
            alignment: 1,
            tensors: Vec::new(),
            groups: Vec::new(),
            factors: Default::default(),
        };
        let device = crate::DeviceBoot::default();
        let steps = engine::StepRules::runtime();
        let mut boot = Boot {
            trace,
            contract: &contract,
            checkpoint: std::path::Path::new("/dev/null"),
            budget: poem_compiler::Budget::new(8, 2608),
            patches: None,
            page_size: 16,
            context: 2048,
            slots: 8,
            kv_budget: None,
            allowance: engine::Allowance::WHOLE,
            device: &device,
            steps: Some(&steps),
        };
        let both: Vec<u32> = (rungs(&boot.trace.facts, 2608, 128).iter())
            .map(|rung| rung.rows)
            .collect();
        assert_eq!(both.len(), 2);
        let laid = |boot: &Boot<'_>, room| laid(boot, voxels.as_ref(), 128, room).unwrap();
        assert_eq!(laid(&boot, Some(u64::MAX)).1, both);
        // With no limit stated, the default's alone.
        let (staging, held) = laid(&boot, None);
        assert_eq!(held, both[..1]);
        let (_, arena) = Shell::staging_of(&boot, voxels.clone(), &both[..1]).unwrap();
        let takes = arena + u64::from(staging.rows) * ROW_BYTES;
        assert_eq!(laid(&boot, Some(takes)).1, both[..1]);
        assert!(laid(&boot, Some(takes - 1)).1.is_empty());

        boot.trace.facts.default_rows = Some(1024);
        assert_eq!(laid(&boot, Some(u64::MAX)).1, both[1..]);
        assert!(laid(&boot, Some(takes)).1.is_empty());
        assert!(laid(&boot, None).1.is_empty());
    }
}
