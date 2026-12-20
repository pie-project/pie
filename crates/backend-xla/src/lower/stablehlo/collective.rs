//! Collectives over the replicas of one SPMD XLA/TPU program.
//!
//! When `world <= 1`, collectives degenerate to zero-overhead local identity
//! passes. When `world > 1`, they emit canonical `stablehlo.all_reduce`,
//! `stablehlo.all_gather`, `stablehlo.reduce_scatter`, and
//! `stablehlo.collective_permute` ops over `replica_groups = [[0, 1, ..., world-1]]`
//! (with optional cross-replica `channel_handle` for SPMD/ICI).

use crate::lower::stablehlo::error::{Error, refuse};
use crate::lower::stablehlo::hlo::{Fold, Func, Val};
use crate::lower::stablehlo::tensor::{Landing, Operand, Stored};

fn world_of(
    op: &'static str,
    narrow: impl Stored,
    wide: impl Stored,
    expected_world: u32,
) -> Result<u32, Error> {
    if narrow.dtype() != wide.dtype() {
        return Err(refuse(
            op,
            format!(
                "the shard is {:?} and the whole {:?}; a collective does not convert",
                narrow.dtype(),
                wide.dtype()
            ),
        ));
    }
    if narrow.rows() != wide.rows()
        || narrow.width() == 0
        || !wide.width().is_multiple_of(narrow.width())
    {
        return Err(refuse(
            op,
            format!(
                "a {}x{} shard is not a column band of the {}x{} whole",
                narrow.rows(),
                narrow.width(),
                wide.rows(),
                wide.width()
            ),
        ));
    }
    let world = wide.width() / narrow.width();
    let expected = expected_world.max(1);
    if world != expected {
        return Err(refuse(
            op,
            format!("the shapes span {world} ranks, and this program compiles for {expected}"),
        ));
    }
    Ok(world)
}

fn replica_group(world: u32) -> Vec<i64> {
    (0..i64::from(world)).collect()
}

/// Sums `x` over `world` replicas. For `world <= 1`, returns `x.val` directly.
pub fn all_reduce(
    f: &mut Func,
    x: Operand,
    world: u32,
    channel_id: Option<i64>,
) -> Result<Val, Error> {
    if world <= 1 {
        return Ok(x.val);
    }
    let group = replica_group(world);
    Ok(f.all_reduce(x.val, &[&group], channel_id, Fold::Sum)?)
}

/// `y = x_0 ‖ x_1 ‖ …` along axis 1 (`width`); for `world == 1`, returns `x.val`.
pub fn all_gather(
    f: &mut Func,
    x: Operand,
    y: Landing,
    world: u32,
    channel_id: Option<i64>,
) -> Result<Val, Error> {
    const OP: &str = "collective.all_gather";
    let w = world_of(OP, x, y, world)?;
    if w <= 1 {
        return Ok(x.val);
    }
    let group = replica_group(w);
    Ok(f.all_gather(x.val, 1, &[&group], channel_id)?)
}

/// `y` = this rank's column band of `Σ_r x_r` along axis 1; for `world == 1`, returns `x.val`.
pub fn reduce_scatter(
    f: &mut Func,
    x: Operand,
    y: Landing,
    world: u32,
    channel_id: Option<i64>,
) -> Result<Val, Error> {
    const OP: &str = "collective.reduce_scatter";
    let w = world_of(OP, y, x, world)?;
    if w <= 1 {
        return Ok(x.val);
    }
    let group = replica_group(w);
    Ok(f.reduce_scatter(x.val, 1, &[&group], channel_id, Fold::Sum)?)
}

/// Permutes `x` across SPMD replicas along `source_target_pairs` (ICI ring / pipeline P2P).
pub fn collective_permute(
    f: &mut Func,
    x: Operand,
    source_target_pairs: &[(i64, i64)],
    channel_id: Option<i64>,
) -> Result<Val, Error> {
    if source_target_pairs.is_empty() {
        return Ok(x.val);
    }
    Ok(f.collective_permute(x.val, source_target_pairs, channel_id)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::stablehlo::hlo::{Elem, Ty};
    use dtype::Dtype;

    #[test]
    fn single_replica_collectives_are_identity_and_refuse_shape_mismatch() {
        let mut f = Func::new("main");
        let p = f.param(Ty::new(Elem::F32, &[4, 32]), None);
        let op = Operand {
            val: p,
            rows: 4,
            width: 32,
            dtype: Dtype::F32,
        };
        assert_eq!(all_reduce(&mut f, op, 1, None).unwrap(), p);
        assert_eq!(
            all_gather(
                &mut f,
                op,
                Landing {
                    rows: 4,
                    width: 32,
                    dtype: Dtype::F32,
                },
                1,
                None
            )
            .unwrap(),
            p
        );
        // World=1 must refuse a 2-rank shape expansion.
        assert!(
            all_gather(
                &mut f,
                op,
                Landing {
                    rows: 4,
                    width: 64,
                    dtype: Dtype::F32,
                },
                1,
                None
            )
            .is_err()
        );
    }
}
