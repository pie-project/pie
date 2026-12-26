//! How a value's token rows lie: as the fire has them, or packed by the
//! request they are of. A fire holds the rows of many requests, one behind
//! another only where a class has them alone, and an attention reads its rows
//! packed, between bounds that count them so. Rows that lie apart meet in no
//! row of an op, so one reading both is refused.

use std::collections::HashMap;

use poem_ir::{
    Attn, Collective, Conv, Def, Dim, Elemwise, Gather, GeomKind, Linear, Operands as _, Operation,
    RaggedMask, RuntimeInput, Sampling, Selection, Ssm, Trace, Ty, ValueId,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Order {
    /// One number in every row: it lies as what it is beside.
    Alike,
    Fire,
    Packed(Selection),
}

impl std::fmt::Display for Order {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Order::Alike => "one number in every row",
            Order::Fire => "rows where they lie in the fire",
            Order::Packed(_) => "packed rows",
        })
    }
}

/// How each value lies that was computed so far, but for the fire's own.
#[derive(Default)]
pub(crate) struct Orders(HashMap<ValueId, Order>);

impl Orders {
    /// How `id`'s rows lie; none, where it has no row a token.
    fn of(&self, trace: &Trace, id: ValueId, op: &str) -> Option<Order> {
        let decl = &trace.values[id.0 as usize];
        let Ty::Tensor { shape, .. } = &decl.ty else {
            return None;
        };
        // (the rows read out lie as the fire has the rows they are of)
        if !matches!(
            shape.first(),
            Some(Dim::Tokens | Dim::TokensTimes(_) | Dim::Readouts)
        ) {
            return None;
        }
        Some(match &decl.def {
            Def::Input(RuntimeInput::RowPermutation { select }) => Order::Packed(*select),
            Def::Merge(arms) => self.together(trace, arms.iter().map(|(arm, _)| *arm), op),
            _ => self.0.get(&id).copied().unwrap_or(Order::Fire),
        })
    }

    /// How the rows `ids` have between them lie, refused where they lie apart.
    fn together(&self, trace: &Trace, ids: impl Iterator<Item = ValueId>, op: &str) -> Order {
        let mut all = Order::Alike;
        for order in ids.filter_map(|id| self.of(trace, id, op)) {
            match (all, order) {
                (Order::Alike, order) => all = order,
                (_, Order::Alike) => {}
                (a, b) => assert!(
                    a == b,
                    "`{op}` reads {a} beside {b}{}: pack both, or unpack the one",
                    if a.to_string() == b.to_string() {
                        " of another arm"
                    } else {
                        ""
                    }
                ),
            }
        }
        all
    }

    /// Refuses `ids` read by `op` as the fire has its rows, where one lies
    /// packed: it finds each row's lane, page or neighbour by the row's place.
    pub(crate) fn in_place(&self, trace: &Trace, ids: &[ValueId], op: &str) {
        for &id in ids {
            assert!(
                !matches!(self.of(trace, id, op), Some(Order::Packed(_))),
                "`{op}` finds a row by its place in the fire, and reads packed rows: \
                 `ops.gather.unpack_rows` lays them back"
            );
        }
    }

    /// How `x` lies, read by `op` between `bounds`: refused where it does not
    /// lie as they count it, or where they are no bounds known to count it.
    fn within(&self, trace: &Trace, x: ValueId, bounds: ValueId, op: &str) -> Option<Order> {
        let order = self.of(trace, x, op);
        let counts = match &trace.values[bounds.0 as usize].def {
            Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::GroupIndptr { select } | GeomKind::LaneIndptr { select },
            }) => Some(*select),
            // A clip's rows, a picture's, or the windows an op cut a clip
            // into: no token's row lies between them.
            Def::Input(
                RuntimeInput::Geometry {
                    kind: GeomKind::GroupIndptrAt { .. },
                }
                | RuntimeInput::PatchSegments
                | RuntimeInput::RunSegments,
            )
            | Def::Op(_) => None,
            _ => panic!("`{op}` reads rows by bounds joined of others, which count no one order"),
        };
        match (order, counts) {
            (None, None) | (Some(Order::Alike), Some(_)) => {}
            (Some(order), Some(select)) => assert!(
                order == Order::Packed(select),
                "`{op}` reads {order} by bounds that count them packed: \
                 `ops.gather.pack_rows` packs them, or `ops.attention` and `pool`, which pack \
                 what they read"
            ),
            (Some(_), None) | (None, Some(_)) => {
                panic!("`{op}` reads rows by the bounds of another axis's")
            }
        }
        order
    }

    /// Notes how what `op` lands lies, or refuses what it reads: `op` is the
    /// trace's next node, its outputs `outs`. Every op is named: one that
    /// takes each row by itself lands it where it lay, and one that finds rows
    /// by where they are reads them as the fire has them.
    pub(crate) fn land(&mut self, trace: &Trace, op: &Operation, outs: &[ValueId]) {
        let name = op.name();
        let packed_by = |perm: ValueId| match trace.values[perm.0 as usize].def {
            Def::Input(RuntimeInput::RowPermutation { select }) => Order::Packed(select),
            _ => panic!("`{name}` packs by a permutation computed, not a request's own"),
        };
        let mut ins = Vec::new();
        op.inputs(&mut ins);
        let row_by_row = || {
            let has = ins.iter().any(|&id| self.of(trace, id, name).is_some());
            // (made of no token's row: a lane's one, or a weight)
            if has {
                self.together(trace, ins.iter().copied(), name)
            } else {
                Order::Fire
            }
        };
        let in_place = || {
            self.in_place(trace, &ins, name);
            Order::Fire
        };
        let within = |x: ValueId, bounds: ValueId| self.within(trace, x, bounds, name);
        let lands = match op {
            Operation::Elemwise(op) => match op {
                Elemwise::Fill { .. } | Elemwise::Iota { .. } => Order::Alike,
                Elemwise::Rope { .. }
                | Elemwise::RelativeBucketBias { .. }
                | Elemwise::Binary { .. }
                | Elemwise::RopeAxes { .. }
                | Elemwise::Unary { .. }
                | Elemwise::Select { .. }
                | Elemwise::Cast { .. }
                | Elemwise::Reduce { .. }
                | Elemwise::Peer { .. }
                | Elemwise::BitUnpack { .. } => row_by_row(),
            },
            Operation::Linear(op) => match op {
                // One route a group, the same in every row.
                Linear::GroupRoutes { .. } => Order::Alike,
                Linear::Matmul { .. }
                | Linear::RelBias { .. }
                | Linear::MoeRoute { .. }
                | Linear::MatmulGrouped { .. }
                | Linear::IndexedMatmul { .. }
                | Linear::WeightedSum { .. }
                | Linear::BatchedMatmul { .. }
                | Linear::MixHeads { .. } => row_by_row(),
            },
            Operation::Gather(op) => match op {
                Gather::PackRows { x, perm, .. } => {
                    self.in_place(trace, &[*x], name);
                    packed_by(*perm)
                }
                Gather::UnpackRows { x, perm, .. } => {
                    let order = self.of(trace, *x, name);
                    assert!(
                        order == Some(Order::Alike) || order == Some(packed_by(*perm)),
                        "`{name}` unpacks rows it does not find packed so"
                    );
                    Order::Fire
                }
                // Rows picked by their place in the fire, landing as the
                // picks lie.
                Gather::Rows { x, rows, .. } => {
                    self.in_place(trace, &[*x], name);
                    let picks = self.of(trace, *rows, name).unwrap_or(Order::Fire);
                    // (a permutation picks each request's rows together: a
                    // number computed of one picks any)
                    if let Order::Packed(_) = picks {
                        packed_by(*rows);
                    }
                    picks
                }
                Gather::GroupFirst { x, csr, lanes, .. } => {
                    within(*x, *csr);
                    self.of(trace, *lanes, name).unwrap_or(Order::Fire)
                }
                Gather::SegmentPool { x, csr, .. } => {
                    within(*x, *csr);
                    return;
                }
                Gather::Embed { .. }
                | Gather::SplitHeads { .. }
                | Gather::SplitQkvPadded { .. }
                | Gather::SplitCols { .. }
                | Gather::ConcatCols { .. }
                | Gather::Slice { .. }
                | Gather::Transpose { .. }
                | Gather::GroupRows { .. }
                | Gather::CodebookLut { .. } => row_by_row(),
                Gather::ScatterLiveRows { .. }
                | Gather::PoolRows { .. }
                | Gather::MergeRows { .. }
                | Gather::Pixels { .. }
                | Gather::GridTaps { .. }
                | Gather::NgramIds { .. } => in_place(),
            },
            Operation::Attn(op) => match op {
                Attn::Dense {
                    q, k, v, segments, ..
                } => {
                    within(*k, *segments);
                    within(*v, *segments);
                    within(*q, *segments).unwrap_or(Order::Fire)
                }
                Attn::Ragged {
                    q,
                    k,
                    v,
                    q_indptr,
                    kv_indptr,
                    mask,
                    ..
                } => {
                    within(*k, *kv_indptr);
                    within(*v, *kv_indptr);
                    if let RaggedMask::RelativeBias {
                        gate: Some(gate), ..
                    } = mask
                    {
                        within(*gate, *q_indptr);
                    }
                    within(*q, *q_indptr).unwrap_or(Order::Fire)
                }
                Attn::MlaAbsorbQ { .. } | Attn::MlaAbsorbOut { .. } => row_by_row(),
                Attn::Plan { .. }
                | Attn::Paged { .. }
                | Attn::Voxel { .. }
                | Attn::Channel { .. }
                | Attn::RelPos { .. }
                | Attn::ScoreCapture { .. }
                | Attn::ScorePages { .. }
                | Attn::KvAppend { .. }
                | Attn::MlaPlan { .. }
                | Attn::MlaKvAppend { .. }
                | Attn::MlaPaged { .. }
                | Attn::IndexTopk { .. }
                | Attn::IndexBlockMean { .. }
                | Attn::PoolBoundary { .. }
                | Attn::PoolStateWrite { .. }
                | Attn::PoolGather { .. }
                | Attn::PoolKvAppend { .. }
                | Attn::PoolLse { .. }
                | Attn::ReplayFloor { .. }
                | Attn::KvEnds { .. }
                | Attn::WindowSink { .. } => in_place(),
            },
            Operation::Conv(op) => match op {
                Conv::Grid { .. }
                | Conv::Conv3d { .. }
                | Conv::GroupNorm { .. }
                | Conv::Upsample { .. }
                | Conv::ResizeBilinear { .. }
                | Conv::PixelShuffle { .. }
                | Conv::PixelUnshuffle { .. }
                | Conv::AvgDown { .. }
                | Conv::MaxDown { .. }
                | Conv::Windows { .. }
                | Conv::Unwindows { .. }
                | Conv::CacheStore { .. }
                | Conv::Patchify { .. }
                | Conv::Unpatchify { .. }
                | Conv::Cells { .. } => in_place(),
            },
            Operation::Ssm(op) => match op {
                Ssm::CausalConv1d { .. }
                | Ssm::DynConv { .. }
                | Ssm::GatedDelta { .. }
                | Ssm::Kda { .. }
                | Ssm::Mamba2 { .. } => in_place(),
            },
            Operation::Sampling(op) => match op {
                Sampling::Argmax { .. } | Sampling::TopK { .. } => row_by_row(),
                Sampling::MarkovWalk { .. } | Sampling::SelectorWalk { .. } => in_place(),
            },
            Operation::Collective(op) => match op {
                Collective::AllReduce { .. }
                | Collective::AllGather { .. }
                | Collective::ReduceScatter { .. } => row_by_row(),
                Collective::Send { .. }
                | Collective::Recv { .. }
                | Collective::Dispatch { .. }
                | Collective::Combine { .. } => in_place(),
            },
        };
        if lands != Order::Fire {
            self.0.extend(outs.iter().map(|&out| (out, lands)));
        }
    }
}
