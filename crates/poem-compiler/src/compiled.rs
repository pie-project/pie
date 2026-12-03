use std::ops::Range;

use poem_ir::{ClassSet, ClassTable, RowAxis, ValueId};

use crate::arena::{ArenaMap, Concurrency};
use crate::pq::PqTree;
use crate::stream::StreamPlan;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EventId(pub u32);

#[derive(Debug, Clone, PartialEq)]
pub struct CompiledModel {
    pub classes: ClassTable,
    pub regions: Vec<Region>,
    pub order: ClassOrder,
    pub fallback: FallbackTable,
    pub arena: ArenaMap,
    /// The arena for fires of up to `streams.forked_until` rows (the ones that
    /// fork), carved under stream concurrency at those widths so side-stream
    /// buffers cost a decode's widths; `arena` still serves the widest fire.
    pub arena_forked: Option<ArenaMap>,
    pub concurrency: Concurrency,
    pub streams: StreamPlan,
    pub units: Vec<RowAxis>,
    pub units_of: Vec<u32>,
    pub patches: Option<AxisPlan>,
    pub voxels: Option<AxisPlan>,
    /// [`crate::arena::voxel_growth`], by class.
    pub voxel_growth: Vec<(u32, u32)>,
    pub fold_refused: bool,
    /// [`crate::expert::held`]: the values an expert region makes, by id,
    /// empty where nothing dispatches.
    pub expert: Vec<bool>,
    /// Structured diagnostics produced during compilation (including any
    /// `Gather::Slice`/`Gather::Transpose` materialized outside an unconditional Cover).
    pub report: CompileReport,
}

/// Structured compile-time diagnostics (v3.5 Pillar 3).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompileReport {
    /// Every `Gather::Slice` or `Gather::Transpose` node not claimed by an
    /// unconditional fused `Cover`, which will materialize a copy per row.
    pub materialized_views: Vec<MaterializedView>,
}

/// One unfused view op (`gather.slice` / `gather.transpose`) that materializes
/// a physical copy instead of folding into a fused `Region`/`Anchored` Cover.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaterializedView {
    pub node: u32,
    pub op: &'static str,
    pub bytes_per_row: u64,
}

impl CompileReport {
    /// Collects compile-time view materialization diagnostics for `trace`.
    #[must_use]
    pub fn analyze(trace: &poem_ir::Trace) -> Self {
        let mut materialized_views = Vec::new();
        for (idx, node) in trace.nodes.iter().enumerate() {
            let (op, out) = match &node.op {
                poem_ir::Operation::Gather(poem_ir::Gather::Slice { y, .. }) => {
                    ("gather.slice", *y)
                }
                poem_ir::Operation::Gather(poem_ir::Gather::Transpose { y, .. }) => {
                    ("gather.transpose", *y)
                }
                _ => continue,
            };
            let n = idx as u32;
            let folded = trace.covers.iter().any(|c| {
                n >= c.span.start
                    && n < c.span.end
                    && c.candidates
                        .iter()
                        .any(|cand| matches!(cand.guard, poem_ir::RealizeGuard::Unconditional))
            });
            if folded {
                continue;
            }
            let bytes_per_row = trace
                .values
                .get(out.0 as usize)
                .and_then(|decl| match &decl.ty {
                    poem_ir::Ty::Tensor { dtype, .. } => {
                        let w = decl.ty.static_width()?;
                        let elem = crate::arena::elem_bytes(*dtype)?;
                        w.checked_mul(elem)
                    }
                    poem_ir::Ty::Struct(_) => None,
                })
                .unwrap_or(0);
            materialized_views.push(MaterializedView {
                node: n,
                op,
                bytes_per_row,
            });
        }
        Self { materialized_views }
    }

    /// Rejects compilation when `--deny-unfused-views` is enabled and any
    /// `Gather::Slice`/`Gather::Transpose` materialized outside an unconditional Cover.
    pub fn deny_unfused_views(&self) -> Result<(), crate::Error> {
        if let Some(first) = self.materialized_views.first() {
            return Err(crate::Error::MaterializedView {
                node: first.node,
                op: first.op,
                bytes_per_row: first.bytes_per_row,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod n1_tests {
    use poem::{ForwardHybrid, Input, StateRows, Weight, ops, trace_hybrid};
    use poem_ir::{Dim, Dtype, Linear, Operation, Platform};

    struct RankNAndEinsumModel;

    impl ForwardHybrid for RankNAndEinsumModel {
        fn states(&self) -> StateRows {
            StateRows::new()
        }

        fn forward(&self, inputs: Input) {
            let x = inputs.input("x", Dtype::Bf16, poem_ir::InputAxis::Row, 64, None);
            // Column-parallel projection so `Rule::Heads` splits `heads` across TP ranks.
            let mut w_in = Weight::sym("w_in", [64, 64], Dtype::Bf16);
            w_in.shard = poem_ir::Split::Cut {
                axis: 0,
                segments: vec![64],
                heads: Vec::new(),
            };
            let proj = ops::linear::matmul(&x, &w_in);
            // Zero-copy reshape `[T, 64] -> [T, 4, 16]`
            let r = ops::gather::reshape(&proj, &[4, 16]);
            assert_eq!(
                r.id(),
                proj.id(),
                "reshape must be zero-copy (same ValueId)"
            );
            assert_eq!(r.shape(), &[Dim::Tokens, Dim::Const(4), Dim::Const(16)]);
            // Form 2 BatchedMatmul (`thk,hnk->thn`)
            let mut w_batched = Weight::sym("w_batched", [4, 8, 16], Dtype::Bf16);
            w_batched.shard = poem_ir::Split::Cut {
                axis: 0,
                segments: vec![4],
                heads: Vec::new(),
            };
            let b = ops::linear::einsum("thk,hnk->thn", &r, &w_batched);
            assert_eq!(b.shape(), &[Dim::Tokens, Dim::Const(4), Dim::Const(8)]);
            // Form 1 Dense Matmul (`tk,nk->tn`) after zero-copy reshape back to 2D
            let flat = ops::gather::reshape(&b, &[32]);
            let mut w_dense = Weight::sym("w_dense", [32, 32], Dtype::Bf16);
            w_dense.shard = poem_ir::Split::Cut {
                axis: 1,
                segments: vec![32],
                heads: Vec::new(),
            };
            let d = ops::linear::einsum("tk,nk->tn", &flat, &w_dense);
            // Slice + silu chain (folds into SynthRegion -> 0 MaterializedView!)
            let sliced = ops::gather::slice(&d, 8, 16);
            let act = ops::elemwise::silu(&sliced);
            // Unfused transpose `[T, 2, 8] -> [T, 8, 2]` (reports MaterializedView!)
            let reshaped = ops::gather::reshape(&act, &[2, 8]);
            let tr = ops::gather::transpose(&reshaped, &[1, 0]);
            poem::output("out", &tr, None);

            // Rejection checks on unsupported einsum patterns
            assert!(ops::linear::try_einsum("tii->t", &r, &w_batched).is_err());
            assert!(ops::linear::try_einsum("tk,kn->tn", &flat, &w_dense).is_err());
            assert!(ops::linear::try_einsum("a,b,c->d", &r, &w_batched).is_err());
            assert!(ops::linear::try_einsum("thk,jkn->thn", &r, &w_batched).is_err());
        }
    }

    #[test]
    fn rank_n_reshape_einsum_slice_folding_and_materialized_view_report() {
        let trace = trace_hybrid("n1_rank_n", &RankNAndEinsumModel, Platform::Cuda);
        assert!(trace.nodes.iter().any(|n| matches!(
            n.op,
            Operation::Linear(Linear::BatchedMatmul {
                heads: 4,
                k: 16,
                n: 8,
                w_transposed: true,
                ..
            })
        )));
        assert!(
            trace
                .nodes
                .iter()
                .any(|n| matches!(n.op, Operation::Linear(Linear::Matmul { .. })))
        );

        // 1. Before chain folding: both `gather.slice` and `gather.transpose` are materialized views.
        let unchained = crate::compile(
            &trace,
            &crate::Budget::new(4, 16),
            &crate::DeviceProfile::default(),
        )
        .expect("compiles cleanly");
        assert_eq!(unchained.report.materialized_views.len(), 2);
        assert!(unchained.report.deny_unfused_views().is_err());

        // 2. After `annotate_chains`: `gather.slice + silu` folds into a `SynthRegion` Cover,
        //    leaving ONLY `gather.transpose` in `report.materialized_views`.
        let (chained, regions) =
            crate::fuse::cover::annotate_chains(trace.clone(), &|_region, _ins, _outs| true);
        assert!(
            !regions.is_empty(),
            "slice + silu must fold into SynthRegion"
        );
        let compiled = crate::compile(
            &chained,
            &crate::Budget::new(4, 16),
            &crate::DeviceProfile::default(),
        )
        .expect("compiles after chain folding");
        assert_eq!(compiled.report.materialized_views.len(), 1);
        assert_eq!(compiled.report.materialized_views[0].op, "gather.transpose");

        // 3. `Linear::BatchedMatmul` shards cleanly across TP=2 via `Rule::Heads`.
        let sharded = crate::shard::shard(trace, 2).expect("BatchedMatmul shards on TP=2");
        assert!(sharded.nodes.iter().any(|n| matches!(
            n.op,
            Operation::Linear(Linear::BatchedMatmul { heads: 2, .. })
        )));
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AxisPlan {
    pub axis: RowAxis,
    pub order: ClassOrder,
    pub fallback: FallbackTable,
}

impl CompiledModel {
    /// The activation arena a load backs for this compile: the larger of the
    /// carve every fire lays and the one the forking fires lay under stream
    /// concurrency. The one estimate the load's fits (the fire top, the
    /// voxel rung) and its reservation all read.
    #[must_use]
    pub fn arena_bytes(&self) -> u64 {
        self.arena_forked
            .as_ref()
            .map_or(self.arena.bytes, |forked| {
                self.arena.bytes.max(forked.bytes)
            })
    }

    #[must_use]
    pub fn template(&self) -> &[Region] {
        &self.regions
    }

    #[must_use]
    pub fn unit_of(&self, region: usize) -> u32 {
        self.units_of[region]
    }

    #[must_use]
    pub fn axis_of(&self, region: usize) -> RowAxis {
        self.units[self.unit_of(region) as usize]
    }

    #[must_use]
    pub fn order_for(&self, axis: RowAxis) -> Option<&ClassOrder> {
        match axis {
            RowAxis::Tokens => Some(&self.order),
            RowAxis::Patches => self.patches.as_ref().map(|plan| &plan.order),
            RowAxis::Voxels => self.voxels.as_ref().map(|plan| &plan.order),
        }
    }

    #[must_use]
    pub fn fallback_for(&self, axis: RowAxis) -> Option<&FallbackTable> {
        match axis {
            RowAxis::Tokens => Some(&self.fallback),
            RowAxis::Patches => self.patches.as_ref().map(|plan| &plan.fallback),
            RowAxis::Voxels => self.voxels.as_ref().map(|plan| &plan.fallback),
        }
    }

    #[must_use]
    pub fn unit_script(&self, unit: u32) -> Option<core::ops::Range<u32>> {
        let mut span: Option<core::ops::Range<u32>> = None;
        for (r, region) in self.regions.iter().enumerate() {
            if region.phase != Phase::Capture || self.unit_of(r) != unit {
                continue;
            }
            let r = r as u32;
            span = Some(match span {
                None => r..r + 1,
                Some(held) => held.start..r + 1,
            });
        }
        span
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Phase {
    Prepare,
    Capture,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lowering {
    AlwaysLaunch,
    Switch { merge: ValueId, arm: u8, arms: u8 },
    If,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Region {
    pub nodes: Range<u32>,
    pub mask: ClassSet,
    pub phase: Phase,
    pub axis: Option<RowAxis>,
    pub lowering: Lowering,
    pub stream: u32,
    pub wait: Vec<EventId>,
    pub open: Option<EventId>,
    pub close: Option<EventId>,
    pub collective: bool,
    /// True when this region contains an expert exchange
    /// ([`poem_ir::Collective::is_expert_exchange`]: `Dispatch`/`Combine`), which must NEVER be placed under a batch-class
    /// `If`/`Switch` guard because EP ranks run independent batches.
    pub ep_collective: bool,
    /// True when this region contains a cover whose realization unconditionally
    /// requires [`poem_ir::ExecCapability::EagerOnly`] with no `CaptureSafe`
    /// fallback (Axiom 4.1): graph capture must treat this region as an eager island.
    pub eager_only: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ClassOrder {
    #[default]
    Identity,
    Seriated(PqTree),
}

impl ClassOrder {
    #[must_use]
    pub fn class_order(&self, present: &ClassSet) -> Vec<u8> {
        match self {
            ClassOrder::Identity => present.iter().map(|class| class as u8).collect(),
            ClassOrder::Seriated(tree) => tree
                .frontier()
                .iter()
                .copied()
                .filter(|&class| present.contains(class as usize))
                .collect(),
        }
    }

    #[must_use]
    pub fn tree(&self) -> Option<&PqTree> {
        match self {
            ClassOrder::Identity => None,
            ClassOrder::Seriated(tree) => Some(tree),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FallbackTable {
    pub rows: Vec<FallbackRow>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FallbackRow {
    pub node: u32,
    pub buckets: Range<u32>,
    pub fallback: Fallback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fallback {
    View,
    Split { r: u32 },
    Grouped,
    Copy,
}

impl Region {
    #[must_use]
    pub fn launches(&self) -> bool {
        self.phase == Phase::Capture
            && !self.collective
            && !self.ep_collective
            && !self.mask.is_empty()
    }

    #[must_use]
    pub fn windowed(&self, all: usize) -> bool {
        self.launches() && self.mask.len() < all
    }
}
