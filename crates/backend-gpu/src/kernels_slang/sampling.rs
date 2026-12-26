use crate::kernels_slang::encode::Grid;

pub mod argmax;
pub mod markov_walk;
pub mod selector_walk;
pub mod topk;

/// Workgroups an x axis carries before they ride y (`FOLD` in the shaders),
/// under the 65535 a dimension may launch.
const FOLD: u32 = 32_768;

/// `groups` workgroups of `group` invocations: along x where they fit one
/// dimension, else rows of [`FOLD`] over y, those past the last idle.
fn fold(groups: u32, group: u32) -> Grid {
    let along = if groups <= 65_535 { groups } else { FOLD };
    Grid::of([along * group, groups.div_ceil(along), 1], [group, 1, 1])
}
