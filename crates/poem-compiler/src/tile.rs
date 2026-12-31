//! Physical layout: a package states the precision a weight is stored at,
//! and the backend picks its arrangement. An affine u4 projection
//! (`u4g64`) that only products read is stored in the matrix core's tiled
//! order on a platform that reads it (`u4g64tiled`): a row-major u4 plane
//! decodes through a scalar arm whose rate follows the SM clock, the tiled
//! one through the matrix core. A weight gathered by rows (an embedding), or
//! multiplied by f16 rows, which no tiled kernel reads, stays row-major. [`tiled`] is what an import stores tiled, so the trace
//! and the artifact agree.

use poem_ir::{
    Def, Dtype, Linear, Operands, Operation, TILED_BAND, TILED_STEP, Trace, Ty, ValueId,
};

/// The params of `trace` [`tile`] lays out tiled, by name.
#[must_use]
pub fn tiled(trace: &Trace) -> Vec<String> {
    tiles(trace)
        .into_iter()
        .map(|p| trace.params[p as usize].name.clone())
        .collect()
}

/// `trace` with each u4 projection its platform reads tiled stored so.
#[must_use]
pub fn tile(mut trace: Trace) -> Trace {
    for p in tiles(&trace) {
        trace.params[p as usize].dtype = Dtype::U4g64tiled;
    }
    trace
}

fn tiles(trace: &Trace) -> Vec<u32> {
    if !trace.platform.reads_placement(Dtype::U4g64tiled) {
        return Vec::new();
    }
    let is_f16 = |v: ValueId| {
        matches!(
            trace.values[v.0 as usize].ty,
            Ty::Tensor {
                dtype: Dtype::F16,
                ..
            }
        )
    };
    // How each param is read: by products alone, or by anything else.
    let mut by_products = vec![true; trace.params.len()];
    let mut read = vec![false; trace.params.len()];
    let mut ins = Vec::new();
    for node in &trace.nodes {
        ins.clear();
        node.op.inputs(&mut ins);
        let product_w = match &node.op {
            Operation::Linear(Linear::Matmul {
                act,
                w,
                quant: None,
                ..
            }) if !is_f16(*act) => Some(*w),
            _ => None,
        };
        for v in &ins {
            if let Def::Weight(p) = trace.values[v.0 as usize].def {
                read[p as usize] = true;
                if product_w != Some(*v) {
                    by_products[p as usize] = false;
                }
            }
        }
    }
    let band = u64::from(TILED_BAND);
    let step = u64::from(TILED_STEP);
    (0..trace.params.len() as u32)
        .filter(|&p| {
            let param = &trace.params[p as usize];
            param.dtype == Dtype::U4g64
                && read[p as usize]
                && by_products[p as usize]
                && param.experts.is_none()
                && matches!(param.shape[..], [n, k] if n % band == 0 && k % step == 0)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{Build, act};
    use poem_ir::{Dim, Guard, Param, Split};

    fn u4_matmul_trace(n: u64, k: u64, shard: Split) -> Trace {
        let mut b = Build::new();
        let x = b.input(k);
        b.trace.params.push(Param {
            name: "w".into(),
            dtype: Dtype::U4g64,
            shape: vec![n, k],
            shard,
            layout: Default::default(),
            placement: Default::default(),
            experts: None,
            format: None,
        });
        let w = b.value(
            Def::Weight(0),
            Ty::Tensor {
                shape: vec![Dim::Const(n), Dim::Const(k)],
                dtype: Dtype::U4g64,
            },
        );
        let node = b.trace.nodes.len() as u32;
        let y = b.value(Def::Op(node), act(n));
        b.trace.nodes.push(poem_ir::Node {
            op: Operation::Linear(Linear::Matmul {
                act: x,
                w,
                y,
                input_scales: None,
                scales: None,
                quant: None,
                logits: false,
            }),
            guard: Guard::Always,
        });
        b.out(y);
        b.trace
    }

    /// M7: Tiling runs orthogonally AFTER sharding (`shard -> tile`), so:
    /// - an aligned TP=2 cut (`[64, 128]` -> `[32, 128]`) tiles to `U4g64tiled`;
    /// - an unaligned TP=2 cut (`[48, 128]` -> `[24, 128]`, 24 % 16 != 0) stays
    ///   `U4g64` rather than illegally inheriting a pre-shard `U4g64tiled` tag.
    #[test]
    fn tile_runs_orthogonally_after_shard_and_handles_unaligned_tp() {
        let cut = |n: u64| Split::Cut {
            axis: 0,
            segments: vec![n],
            heads: vec![],
        };
        let aligned = u4_matmul_trace(64, 128, cut(64));
        let sharded_aligned = crate::shard::shard(aligned, 2).expect("shard aligned");
        let tiled_aligned = tile(sharded_aligned);
        assert_eq!(tiled_aligned.params[0].shape, vec![32, 128]);
        assert_eq!(tiled_aligned.params[0].dtype, Dtype::U4g64tiled);

        let unaligned = u4_matmul_trace(48, 128, cut(48));
        let sharded_unaligned = crate::shard::shard(unaligned, 2).expect("shard unaligned");
        let tiled_unaligned = tile(sharded_unaligned);
        assert_eq!(tiled_unaligned.params[0].shape, vec![24, 128]);
        assert_eq!(
            tiled_unaligned.params[0].dtype,
            Dtype::U4g64,
            "unaligned post-shard rows=24 must not be forced into U4g64tiled"
        );
    }

    #[test]
    fn a_weight_multiplied_by_f16_rows_stays_row_major() {
        let whole = Split::Cut {
            axis: 0,
            segments: vec![64],
            heads: vec![],
        };
        let mut trace = u4_matmul_trace(64, 128, whole);
        assert_eq!(tile(trace.clone()).params[0].dtype, Dtype::U4g64tiled);
        for value in &mut trace.values {
            if let Ty::Tensor { dtype, .. } = &mut value.ty
                && *dtype == Dtype::Bf16
            {
                *dtype = Dtype::F16;
            }
        }
        assert_eq!(tile(trace).params[0].dtype, Dtype::U4g64);
    }
}
