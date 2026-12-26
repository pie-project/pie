//! How a program's lanes read their rows, worked out of its trace: which
//! readings need a lane's rows all in one fire, and the most rows such a
//! lane has, where something the reading reads bounds it.

use crate::check::classes::ClassTable;
use crate::operands::Operands;
use crate::ops::{
    Attn, Collective, Conv, Elemwise, Gather, Linear, Operation, Pooling, RaggedMask, Sampling, Ssm,
};
use crate::trace::{RowCount, Trace};
use crate::value::{Def, Dim, GeomKind, InputAxis, RowAxis, RuntimeInput, Ty, ValueId};

/// What a class of lanes needs together in one fire.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Whole {
    /// Nothing: a fire may end after any row, what it read kept in the
    /// lane's state.
    Cut,
    /// A lane's rows: a row reads rows after it.
    Lane,
    /// The rows of every lane of its group: a row reads another lane's.
    Group,
}

/// What bounds the rows a lane of a class has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    /// A learned table read at each row's position.
    Positions(u32),
    /// A table read at the distance between two rows, which its end cuts
    /// short of the last distance told apart.
    Distances(u32),
    /// The most rows, or the exact count, its row input states.
    Input(u32),
    /// The patches of the largest picture or clip its input states, and the
    /// rows the input states past them.
    Patches(u32),
}

impl Bound {
    #[must_use]
    pub fn rows(self) -> u32 {
        match self {
            Bound::Positions(n) | Bound::Distances(n) | Bound::Input(n) | Bound::Patches(n) => n,
        }
    }
}

/// One class's reading of its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reading {
    pub whole: Whole,
    /// The least of what bounds a lane's rows; `None` where nothing it
    /// reads does.
    pub bound: Option<Bound>,
}

impl Trace {
    /// Each class's reading of its token rows, by `classes`' order; `None`
    /// for a class that runs no op over token rows.
    #[must_use]
    pub fn readings(&self, classes: &ClassTable) -> Vec<Option<Reading>> {
        (0..classes.classes.len())
            .map(|class| self.reading(classes, class))
            .collect()
    }

    fn reading(&self, classes: &ClassTable, class: usize) -> Option<Reading> {
        let runs = |at: usize| (classes.node_mask.get(at)).is_some_and(|mask| mask.contains(class));
        let nodes = || (self.nodes.iter().enumerate()).filter(|&(at, _)| runs(at));
        let mut lands = Vec::new();
        let on_tokens = nodes().any(|(_, node)| {
            lands.clear();
            node.op.outputs(&mut lands);
            lands.iter().any(|&id| self.on_tokens(id))
        });
        if !on_tokens {
            return None;
        }
        let whole = (nodes().map(|(_, node)| self.needs(&node.op)))
            .max()
            .unwrap_or(Whole::Cut);
        let tables = (self.position_tables().into_iter())
            .filter(|&(at, _)| runs(at) && self.position_read_less(at).is_none())
            .map(|(_, held)| Bound::Positions(held));
        let distances = nodes().filter_map(|(_, node)| match &node.op {
            // (its last bucket holds every distance from `max_distance` on)
            Operation::Elemwise(Elemwise::RelativeBucketBias {
                max_len,
                max_distance,
                ..
            }) if f64::from(*max_distance) >= f64::from(*max_len) => {
                Some(Bound::Distances(*max_len))
            }
            Operation::Attn(Attn::Ragged {
                mask: RaggedMask::RelativeBias { table, max_len, .. },
                ..
            }) if !self.bucketed(*table) => Some(Bound::Distances(*max_len)),
            _ => None,
        });
        let bound = (tables.chain(distances))
            .chain(self.input_bounds(&nodes().map(|(at, _)| at).collect::<Vec<_>>()))
            .min_by_key(|bound| bound.rows());
        Some(Reading { whole, bound })
    }

    /// Whether the trunk of this trace may take one picture's rows across
    /// several fires: it reads pictures, and no row of them reads a row
    /// after it.
    #[must_use]
    pub fn cuts_pictures(&self, classes: &ClassTable) -> bool {
        let mut read = Vec::new();
        let mut lands = (0..classes.classes.len()).filter(|&class| {
            (self.nodes.iter().zip(&classes.node_mask))
                .filter(|(_, mask)| mask.contains(class))
                .any(|(node, _)| {
                    read.clear();
                    node.op.inputs(&mut read);
                    (read.iter()).any(|&id| self.input(id) == Some(RuntimeInput::PatchRoutes))
                })
        });
        let mut any = false;
        let readings = self.readings(classes);
        let cut = lands.all(|class| {
            any = true;
            readings[class].is_some_and(|reading| reading.whole == Whole::Cut)
        });
        any && cut
    }

    /// What `op` needs of a lane's rows beside the one it computes. Every op
    /// is named, so a new one is answered on purpose: a wrong `Lane` refuses
    /// a lane too long for a fire, a wrong `Cut` answers it wrongly.
    fn needs(&self, op: &Operation) -> Whole {
        let mut touched = Vec::new();
        op.inputs(&mut touched);
        op.outputs(&mut touched);
        // (its rows are a clip's cells, or read one another)
        let together = |over: &[ValueId]| {
            if over.iter().any(|&id| self.on_rows(id)) {
                Whole::Lane
            } else {
                Whole::Cut
            }
        };
        // (rows by ids or as a matrix, another lane's as well as its own)
        let anywhere = |over: &[ValueId]| {
            if over.iter().any(|&id| self.on_token_axis(id)) {
                Whole::Group
            } else {
                Whole::Cut
            }
        };
        // (among a lane's rows where the lane's bounds part them, else
        // among its group's)
        let between = |over: &[ValueId], indptr: ValueId| {
            if self.parts_lanes(indptr) {
                together(over)
            } else {
                anywhere(over)
            }
        };
        match op {
            Operation::Attn(op) => match op {
                // A causal row reads its cache's keys up to its own, or to
                // a slot stated to lie behind it (an encoder's memory's
                // last); any other ceiling may lie past it.
                Attn::Paged {
                    causal, ceiling, ..
                } => {
                    if *causal && ceiling.is_none_or(|to| self.stated_behind(to)) {
                        Whole::Cut
                    } else {
                        Whole::Lane
                    }
                }
                Attn::Dense {
                    q, k, v, segments, ..
                } => between(&[*q, *k, *v], *segments),
                Attn::Ragged {
                    q,
                    k,
                    v,
                    q_indptr,
                    kv_indptr,
                    ..
                } => between(&[*q, *k, *v], *q_indptr).max(between(&[*q, *k, *v], *kv_indptr)),
                Attn::Voxel { .. } | Attn::Channel { .. } | Attn::RelPos { .. } => {
                    together(&touched)
                }
                // A row's last key is its lane's, one a row after it brings;
                // the positions a sunk window ends at need not be its row's.
                Attn::KvEnds { .. } | Attn::WindowSink { .. } => Whole::Lane,
                // Tables of the cache, and rows written to it.
                Attn::Plan { .. }
                | Attn::MlaPlan { .. }
                | Attn::KvAppend { .. }
                | Attn::MlaKvAppend { .. }
                // A row's own.
                | Attn::MlaAbsorbQ { .. }
                | Attn::MlaAbsorbOut { .. }
                // The cache's rows behind a row's own.
                | Attn::MlaPaged { .. }
                | Attn::IndexTopk { .. }
                | Attn::ReplayFloor { .. }
                // A pool's entry closes on the row whose position ends it,
                // its rows before that one kept in the pool's state.
                | Attn::IndexBlockMean { .. }
                | Attn::PoolBoundary { .. }
                | Attn::PoolStateWrite { .. }
                | Attn::PoolGather { .. }
                | Attn::PoolKvAppend { .. }
                | Attn::PoolLse { .. }
                // The mass of a lane's last rows, which a cut pass's last
                // piece holds (`OutputDecl::tail`).
                | Attn::ScoreCapture { .. }
                | Attn::ScorePages { .. } => Whole::Cut,
            },
            Operation::Gather(op) => match op {
                // (a lane's last row is each piece's own last, but where the
                // lane's rows read it)
                Gather::SegmentPool {
                    x, csr, pooling, y, ..
                } => {
                    let last = *pooling == Pooling::Last && self.parts_lanes(*csr);
                    if last && !self.spreads(*y) {
                        Whole::Cut
                    } else {
                        between(&[*x], *csr)
                    }
                }
                // A group's rows counted, or its first one, for each row.
                Gather::GroupRows { csr, y, .. } | Gather::GroupFirst { csr, y, .. } => {
                    between(&[*y], *csr)
                }
                // The rows read out are each piece's own, as is a lane's one
                // row at its own rows; any other id may name a row of
                // another piece, or of another lane.
                Gather::Rows { x, rows, .. } => {
                    let own = |of: RuntimeInput| match of {
                        RuntimeInput::ReadoutRows => true,
                        RuntimeInput::Geometry { kind } => {
                            kind == GeomKind::RequestOfToken && !self.on_rows(*x)
                        }
                        _ => false,
                    };
                    if self.stated(*rows, &own) {
                        Whole::Cut
                    } else {
                        anywhere(&[*x])
                    }
                }
                // A packing the fire states moves the rows it holds.
                Gather::PackRows { x, perm, .. } | Gather::UnpackRows { x, perm, .. } => {
                    if self.stated(*perm, &|of| matches!(of, RuntimeInput::RowPermutation { .. })) {
                        Whole::Cut
                    } else {
                        anywhere(&[*x])
                    }
                }
                Gather::ScatterLiveRows { src, .. } => anywhere(&[*src]),
                // Rows of a grid folded together, or placed in it.
                Gather::PoolRows { .. } | Gather::MergeRows { .. } | Gather::GridTaps { .. } => {
                    together(&touched)
                }
                Gather::Embed { table, .. } | Gather::CodebookLut { table, .. } => {
                    anywhere(&[*table])
                }
                // Within a row.
                Gather::SplitHeads { .. }
                | Gather::SplitQkvPadded { .. }
                | Gather::SplitCols { .. }
                | Gather::ConcatCols { .. }
                | Gather::Slice { .. }
                | Gather::Transpose { .. }
                | Gather::Pixels { .. }
                // The ids behind a row, in its lane's state.
                | Gather::NgramIds { .. } => Whole::Cut,
            },
            Operation::Ssm(op) => match op {
                // Each hands its lane's state on.
                Ssm::CausalConv1d { .. }
                | Ssm::GatedDelta { .. }
                | Ssm::Kda { .. }
                | Ssm::Mamba2 { .. } => Whole::Cut,
                // It keeps none.
                Ssm::DynConv { .. } => together(&touched),
            },
            // Token rows here are the cells of a clip.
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
                | Conv::Cells { .. } => together(&touched),
            },
            Operation::Sampling(op) => match op {
                Sampling::Argmax { .. } | Sampling::TopK { .. } => Whole::Cut,
                // A pick hangs on the one before it, which no state keeps.
                Sampling::MarkovWalk { .. } | Sampling::SelectorWalk { .. } => Whole::Lane,
            },
            // A row's own columns, against a matrix no token row is of.
            Operation::Linear(op) => match op {
                Linear::Matmul { w, .. }
                | Linear::RelBias { w, .. }
                | Linear::MatmulGrouped { w, .. }
                | Linear::IndexedMatmul { bank: w, .. }
                | Linear::BatchedMatmul { w, .. }
                | Linear::MixHeads { w, .. } => anywhere(&[*w]),
                Linear::MoeRoute { .. }
                | Linear::GroupRoutes { .. }
                | Linear::WeightedSum { .. } => Whole::Cut,
            },
            Operation::Elemwise(op) => match op {
                Elemwise::Rope { .. }
                | Elemwise::RelativeBucketBias { .. }
                | Elemwise::Binary { .. }
                | Elemwise::RopeAxes { .. }
                | Elemwise::Unary { .. }
                | Elemwise::Select { .. }
                | Elemwise::Fill { .. }
                | Elemwise::Cast { .. }
                | Elemwise::Reduce { .. }
                | Elemwise::Iota { .. }
                | Elemwise::Peer { .. }
                | Elemwise::BitUnpack { .. } => Whole::Cut,
            },
            // Every rank runs the same rows, or serves a row on its own.
            Operation::Collective(op) => match op {
                Collective::AllReduce { .. }
                | Collective::AllGather { .. }
                | Collective::ReduceScatter { .. }
                | Collective::Send { .. }
                | Collective::Recv { .. }
                | Collective::Dispatch { .. }
                | Collective::Combine { .. } => Whole::Cut,
            },
        }
    }

    /// Whether `value` is an input stated to lie behind each row
    /// ([`crate::GuestInput::behind`]), or a merge of such: what is made of
    /// them may lie past it.
    fn stated_behind(&self, value: ValueId) -> bool {
        self.stated(value, &|of| match of {
            RuntimeInput::Guest { id, .. } => {
                (self.inputs.get(id as usize)).is_some_and(|input| input.behind)
            }
            _ => false,
        })
    }

    /// Whether `indptr` bounds one lane's rows at a time.
    fn parts_lanes(&self, indptr: ValueId) -> bool {
        self.stated(indptr, &|of| {
            matches!(
                of,
                RuntimeInput::Geometry {
                    kind: GeomKind::Indptr | GeomKind::LaneIndptr { .. }
                }
            )
        })
    }

    /// Whether `value` is an input `which` takes, or a merge of such.
    fn stated(&self, value: ValueId, which: &dyn Fn(RuntimeInput) -> bool) -> bool {
        match self.values.get(value.0 as usize).map(|decl| &decl.def) {
            Some(Def::Input(input)) => which(*input),
            Some(Def::Merge(arms)) => arms.iter().all(|(arm, _)| self.stated(*arm, which)),
            _ => false,
        }
    }

    /// Whether a token or readout row is made from `value`, a row a lane.
    fn spreads(&self, value: ValueId) -> bool {
        let mut made = std::collections::BTreeSet::from([value.0]);
        let (mut read, mut lands) = (Vec::new(), Vec::new());
        self.nodes.iter().any(|node| {
            read.clear();
            lands.clear();
            node.op.inputs(&mut read);
            if !read.iter().any(|&id| self.holds(id, &made)) {
                return false;
            }
            node.op.outputs(&mut lands);
            made.extend(lands.iter().map(|id| id.0));
            lands.iter().any(|&id| self.on_rows(id))
        })
    }

    /// Whether `id` is one of `made`, or a merge of one.
    fn holds(&self, id: ValueId, made: &std::collections::BTreeSet<u32>) -> bool {
        made.contains(&id.0)
            || match self.values.get(id.0 as usize).map(|decl| &decl.def) {
                Some(Def::Merge(arms)) => arms.iter().any(|(arm, _)| self.holds(*arm, made)),
                _ => false,
            }
    }

    /// The bounds the inputs `nodes` read state on a lane's token rows.
    fn input_bounds(&self, nodes: &[usize]) -> Vec<Bound> {
        let (mut read, mut seen) = (Vec::new(), std::collections::BTreeSet::new());
        for &at in nodes {
            read.clear();
            self.nodes[at].op.inputs(&mut read);
            seen.extend(read.iter().map(|id| id.0));
        }
        let inputs: Vec<RuntimeInput> = seen
            .into_iter()
            .filter_map(|id| self.input(ValueId(id)))
            .collect();
        let patch = inputs.iter().find_map(|input| match input {
            RuntimeInput::TokenGrid { p } => Some(p.iter().map(|&n| u64::from(n)).product::<u64>()),
            _ => None,
        });
        (inputs.iter())
            .filter_map(|input| {
                let RuntimeInput::Guest { id, axis, .. } = input else {
                    return None;
                };
                let stated = self.inputs.get(*id as usize)?;
                match axis {
                    InputAxis::Lane => None,
                    InputAxis::Row => match stated.rows? {
                        RowCount::Exact(n) => Some(Bound::Input(n)),
                        rows => rows.most().map(Bound::Input),
                    },
                    InputAxis::Voxel => {
                        let voxels = (stated.grid)
                            .map(|[h, w]| u64::from(h) * u64::from(w))
                            .or_else(|| Some(u64::from(stated.rows?.most()?)))?;
                        let past = match stated.rows {
                            Some(RowCount::PatchesPlus { rows, .. }) => rows,
                            _ => 0,
                        };
                        let patches = u32::try_from(voxels.div_ceil(patch?.max(1))).ok()?;
                        Some(Bound::Patches(patches.saturating_add(past)))
                    }
                }
            })
            .collect()
    }

    /// Whether `table` is one of buckets, whose own node says what it holds.
    fn bucketed(&self, table: ValueId) -> bool {
        match self.values.get(table.0 as usize).map(|decl| &decl.def) {
            Some(Def::Op(node)) => matches!(
                self.nodes[*node as usize].op,
                Operation::Elemwise(Elemwise::RelativeBucketBias { .. })
            ),
            Some(Def::Merge(arms)) => arms.iter().all(|(arm, _)| self.bucketed(*arm)),
            _ => false,
        }
    }

    fn input(&self, id: ValueId) -> Option<RuntimeInput> {
        match self.values.get(id.0 as usize)?.def {
            Def::Input(input) => Some(input),
            _ => None,
        }
    }

    fn rows_of(&self, id: ValueId) -> Option<Dim> {
        match self.values.get(id.0 as usize).map(|decl| &decl.ty) {
            Some(Ty::Tensor { shape, .. }) => shape.first().copied(),
            _ => None,
        }
    }

    fn on_tokens(&self, id: ValueId) -> bool {
        matches!(self.rows_of(id), Some(Dim::Tokens | Dim::TokensTimes(_)))
    }

    /// Whether `id` has a lane's rows, or some of them: more than one a lane.
    fn on_rows(&self, id: ValueId) -> bool {
        self.on_token_axis(id)
            && !matches!(
                self.rows_of(id),
                Some(Dim::Lanes | Dim::LanesPlus(_) | Dim::Capturing)
            )
    }

    /// Whether `id` has rows of the fire's lanes, a row a lane too.
    fn on_token_axis(&self, id: ValueId) -> bool {
        self.rows_of(id).and_then(Dim::axis) == Some(RowAxis::Tokens)
    }
}
