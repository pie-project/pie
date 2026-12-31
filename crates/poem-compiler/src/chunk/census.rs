//! What a trace remembers, read off today's IR: each cache row's bytes, its
//! retention, the layer that reads it and the axis its readers let a piece
//! cut, and the rs buffer the deferred-commit recurrences and the n-gram id
//! windows carry: a per-token row each, laid in the rs list.

use std::collections::{BTreeMap, HashMap};

use poem_ir::{
    Attn, CacheRow, Conv, Def, Dim, Dtype, Gather, KvRows, Operands, Operation, Split, Ssm, Trace,
    Ty, ValueId,
};

use super::{ChunkError, RowId};
use crate::arena::elem_bytes;

/// The element the rs buffer's rows are counted in: a bf16 one, a wider
/// value several (token ids in their own i32).
const RS_ELEMENT: u64 = 2;

/// The most ranks a deployment is cut across ([`crate::catalog::RANKS`]): a
/// row the ranks cut on its atom axis is cut by a piece only at multiples of
/// this many atoms, so each rank's share of a piece is whole atoms.
pub const MOST_RANKS: u64 = 8;

/// Which axis of a state row a piece may cut, by the op kinds that read it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Contract {
    /// A recurrent state (GDN, KDA, Mamba-2): heads, axis 0.
    Heads,
    /// A conv's carried taps: the channel axis.
    Channels,
    /// A conv3d frame cache: frame positions, axis 0.
    Frames,
    /// Attention rows: tokens, axis 0.
    Tokens,
    /// Read whole (n-gram id windows, the replay floor, anything unknown).
    Whole,
}

/// A row's cuttable axis: `extent` atoms of `bytes` each along `axis`; a piece
/// cuts it only at multiples of `grain` atoms. `extent == 1`: uncuttable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Atom {
    pub contract: Contract,
    pub axis: u32,
    pub extent: u64,
    pub bytes: u64,
    pub grain: u64,
}

impl Atom {
    fn whole(bytes: u64) -> Atom {
        Atom {
            contract: Contract::Whole,
            axis: 0,
            extent: 1,
            bytes,
            grain: 1,
        }
    }
}

/// A per-token row (a kv row): its bytes a token, plane by plane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenRow {
    pub id: RowId,
    pub layer: Option<u32>,
    pub planes: Vec<u64>,
    pub window: Option<u32>,
    /// The positions a compressed pool folds into one entry (1: none).
    pub ratio: u32,
    pub shard: Split,
}

impl TokenRow {
    #[must_use]
    pub fn per_token(&self) -> u64 {
        self.planes.iter().sum()
    }
}

/// A fixed row of a working set's record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixedRow {
    pub id: RowId,
    pub layer: Option<u32>,
    pub bytes: u64,
    pub atom: Atom,
    pub shard: Split,
    /// The group whose rows lie where the other groups' do
    /// ([`crate::frames::groups`]).
    pub group: Option<u32>,
}

/// What one rs row buffers, as an engine lays it in an rs-list slot of
/// `tokens` tokens: `planes` one after another, plane `i` at
/// `tokens x (the bytes a token of planes 0..i)` past the row's offset, token
/// `t` of a plane `t x` its bytes a token past the plane's start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RsRow {
    /// The state cache row the buffered tokens commit into: the recurrence's
    /// own state, or the n-gram id window.
    pub state: Option<u32>,
    pub planes: Vec<RsPlane>,
}

impl RsRow {
    /// The bytes a token takes across every plane.
    #[must_use]
    pub fn per_token(&self) -> u64 {
        self.planes.iter().map(|p| p.bytes).sum()
    }

    /// Where plane `i` starts past the row's offset, in a slot of `tokens`.
    #[must_use]
    pub fn plane_at(&self, i: usize, tokens: u64) -> u64 {
        tokens * self.planes[..i].iter().map(|p| p.bytes).sum::<u64>()
    }
}

/// A plane of an rs row: the trace value whose token rows it buffers, and
/// their bytes a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RsPlane {
    pub value: ValueId,
    pub bytes: u64,
}

#[derive(Debug, Clone, Default)]
pub struct Census {
    pub tokens: Vec<TokenRow>,
    pub fixed: Vec<FixedRow>,
    /// The rs buffer's rows: per-token rows of the rs list, a token's bytes
    /// every plane's.
    pub rs_rows: Vec<TokenRow>,
    /// What each of `rs_rows` buffers.
    pub rs: BTreeMap<RowId, RsRow>,
}

/// Reads every row `trace` remembers; with `state_f32`, a state row as the
/// backend widens it ([`crate::budget::f32_states`]). With `rs_corrected`,
/// a gated-delta layer's rows keep its corrected values and keys besides
/// ([`super::ChunkProfile::rs_corrected`]).
pub fn census(
    trace: &Trace,
    state_f32: bool,
    rs_corrected: bool,
    rs_scalars: bool,
) -> Result<Census, ChunkError> {
    let readers = readers(trace);
    let groups = crate::frames::groups(trace);
    let widened = state_f32.then(|| crate::budget::f32_states(trace));
    let mut out = Census::default();
    for (at, row) in trace.caches.iter().enumerate() {
        let id = RowId::Cache(u32::try_from(at).unwrap_or(u32::MAX));
        let read = &readers[at];
        match row {
            CacheRow::Kv {
                name,
                planes,
                dtype,
                window,
                shard,
                head_dim,
                rows,
                ..
            } => {
                let planes = planes
                    .iter()
                    .map(|&width| stored(name, width, *dtype, *rows, *head_dim))
                    .collect::<Result<Vec<_>, _>>()?;
                out.tokens.push(TokenRow {
                    id,
                    layer: read.layer,
                    planes,
                    window: *window,
                    ratio: read.ratio.max(1),
                    shard: shard.clone(),
                });
            }
            CacheRow::State {
                name,
                slab,
                dtype,
                shard,
            } => {
                let element = element(name, widened.as_ref().map_or(*dtype, |held| held[at]))?;
                let bytes = slab.iter().product::<u64>() * element;
                let atom = atom(slab, bytes, read, shard);
                if let (Contract::Channels, Some(taps)) = (atom.contract, read.taps) {
                    let rows = bytes / element / atom.extent;
                    if rows < taps {
                        return Err(ChunkError::ConvRows {
                            row: name.clone(),
                            rows,
                            taps,
                        });
                    }
                }
                out.fixed.push(FixedRow {
                    id,
                    layer: read.layer,
                    bytes,
                    atom,
                    shard: shard.clone(),
                    group: groups[at],
                });
            }
        }
    }
    for (row, rs) in rs_rows(trace, &readers, rs_corrected, rs_scalars)? {
        out.rs.insert(row.id, rs);
        out.rs_rows.push(row);
    }
    // A compressor keeps a token's projection and score beside the kv row
    // its gather keys by its pages, in the same pages.
    for (row, width, held) in pooled(trace) {
        let Some(keyed) = out
            .tokens
            .iter()
            .find(|r| r.id == RowId::Cache(row))
            .cloned()
        else {
            continue;
        };
        out.tokens.push(TokenRow {
            id: RowId::Pool(row),
            planes: vec![width * element("a compressor's state", held)?; 2],
            ratio: 1,
            ..keyed
        });
    }
    Ok(out)
}

/// The bytes a token of a kv plane `width` wide takes as the engines store
/// it: `width` elements of `dtype`; a block-scaled row's own bytes (the
/// plane is declared in them); a `KvU4` head of `head_dim` packed to
/// `head_dim / 2 + 2` bytes (the codec's 256-wide anchor where the trace
/// states no head_dim); another packed format by its blocks.
fn stored(
    name: &str,
    width: u64,
    dtype: Dtype,
    rows: Option<KvRows>,
    head_dim: u32,
) -> Result<u64, ChunkError> {
    if rows.is_some() {
        return Ok(width);
    }
    if let Some(element) = elem_bytes(dtype) {
        return Ok(width * element);
    }
    let block = u64::from(head_dim);
    if dtype == Dtype::KvU4 && block != 0 && width.is_multiple_of(block) {
        return Ok(width / block * (block / 2 + 2));
    }
    u32::try_from(width)
        .ok()
        .and_then(|k| dtype.row_bytes(k))
        .ok_or_else(|| ChunkError::Unsized {
            row: name.to_string(),
            dtype,
        })
}

fn element(name: &str, dtype: Dtype) -> Result<u64, ChunkError> {
    elem_bytes(dtype).ok_or_else(|| ChunkError::Unsized {
        row: name.to_string(),
        dtype,
    })
}

/// Each cache row a pool gather keys its compressor state by, the state's
/// width a token (the gather's head width, twice it where a ratio-4
/// compressor overlaps two groups), and its element: that of the entry the
/// gather lands.
#[must_use]
pub fn pooled(trace: &Trace) -> Vec<(u32, u64, Dtype)> {
    let mut rows: Vec<(u32, u64, Dtype)> = Vec::new();
    for node in &trace.nodes {
        let Operation::Attn(gather) = &node.op else {
            continue;
        };
        let Attn::PoolGather {
            pages,
            head_dim,
            ratio,
            entries,
            ..
        } = gather
        else {
            continue;
        };
        let Some(Def::Cache(row)) = trace.values.get(pages.0 as usize).map(|v| &v.def) else {
            continue;
        };
        let width = if *ratio == 4 { 2 } else { 1 } * u64::from(*head_dim);
        if width == 0 {
            continue;
        }
        let element = match trace.values.get(entries.0 as usize).map(|v| &v.ty) {
            Some(Ty::Tensor { dtype, .. }) => *dtype,
            _ => Dtype::Bf16,
        };
        match rows.iter_mut().find(|(held, ..)| *held == *row) {
            Some((_, held, _)) => *held = (*held).max(width),
            None => rows.push((*row, width, element)),
        }
    }
    rows
}

/// What the ops reading one row say of it.
#[derive(Debug, Clone, Default)]
struct Read {
    layer: Option<u32>,
    contracts: Vec<Contract>,
    /// The channels a conv reading the row convolves.
    channels: Option<u64>,
    /// The rows that conv rolls: those its taps reach back over, and its own.
    taps: Option<u64>,
    ratio: u32,
}

fn readers(trace: &Trace) -> Vec<Read> {
    let mut out = vec![Read::default(); trace.caches.len()];
    let mut first_node: Vec<Option<u32>> = vec![None; trace.caches.len()];
    let mut inputs = Vec::new();
    for (at, node) in trace.nodes.iter().enumerate() {
        let at = u32::try_from(at).unwrap_or(u32::MAX);
        inputs.clear();
        node.op.inputs(&mut inputs);
        for value in &inputs {
            let Some(Def::Cache(row)) = trace.values.get(value.0 as usize).map(|d| &d.def) else {
                continue;
            };
            let Some(read) = out.get_mut(*row as usize) else {
                continue;
            };
            if first_node[*row as usize].is_none() {
                first_node[*row as usize] = Some(at);
            }
            if let Some(ratio) = ratio_of(&node.op) {
                read.ratio = lcm(read.ratio.max(1), ratio.max(1));
            }
            // A fused op restates its parts' reads; the trace this pass
            // reads is unfused, and a fused one keeps its parts' contracts.
            let Some(contract) = contract_of(&node.op) else {
                continue;
            };
            if !read.contracts.contains(&contract) {
                read.contracts.push(contract);
            }
            if let Operation::Ssm(Ssm::CausalConv1d {
                x,
                conv_width,
                dilation,
                ..
            }) = &node.op
            {
                read.channels = width_of(trace, *x);
                read.taps =
                    Some(u64::from(conv_width.saturating_sub(1)) * u64::from(*dilation) + 1);
            }
        }
    }
    // Assign each referenced cache row a dense, strictly monotonic topological
    // group index ordered by its first-use node in `trace.nodes`.
    let mut order: Vec<u32> = first_node.iter().copied().flatten().collect();
    order.sort_unstable();
    order.dedup();
    for (read, first) in out.iter_mut().zip(first_node) {
        if let Some(at) = first
            && let Ok(rank) = order.binary_search(&at)
        {
            read.layer = u32::try_from(rank).ok();
        }
    }
    out
}

/// The atom contract of an op kind over the state rows it reads.
fn contract_of(op: &Operation) -> Option<Contract> {
    Some(match op {
        Operation::Ssm(Ssm::GatedDelta { .. } | Ssm::Kda { .. } | Ssm::Mamba2 { .. }) => {
            Contract::Heads
        }
        Operation::Ssm(Ssm::CausalConv1d { .. }) => Contract::Channels,
        Operation::Conv(Conv::Conv3d { .. } | Conv::CacheStore { .. }) => Contract::Frames,
        Operation::Gather(Gather::NgramIds { .. }) => Contract::Whole,
        Operation::Attn(Attn::ReplayFloor { .. }) => Contract::Whole,
        Operation::Attn(_) => Contract::Tokens,
        _ => Contract::Whole,
    })
}

/// The positions a compressed pool's reader folds into one entry.
fn ratio_of(op: &Operation) -> Option<u32> {
    match op {
        Operation::Attn(attn) => attn_ratio(attn),
        _ => None,
    }
}

fn attn_ratio(attn: &Attn) -> Option<u32> {
    match attn {
        Attn::PoolLse { ratio, .. }
        | Attn::IndexTopk { ratio, .. }
        | Attn::IndexBlockMean { ratio, .. } => Some(*ratio),
        _ => None,
    }
}

/// The cuttable axis of a state row, if every reader agrees on one.
fn atom(slab: &[u64], bytes: u64, read: &Read, shard: &Split) -> Atom {
    let [contract] = read.contracts.as_slice() else {
        return Atom::whole(bytes);
    };
    let axis = match contract {
        Contract::Heads | Contract::Frames | Contract::Tokens => Some(0),
        // The axis as wide as the conv's input, the last such.
        Contract::Channels => read
            .channels
            .and_then(|c| slab.iter().rposition(|&e| e == c))
            .or_else(|| slab.len().checked_sub(1)),
        Contract::Whole => None,
    };
    let Some(axis) = axis.filter(|_| slab.len() > 1) else {
        return Atom::whole(bytes);
    };
    let extent = slab[axis].max(1);
    let grain = match shard {
        Split::Cut { axis: cut, .. } if *cut as usize == axis => gcd(extent, MOST_RANKS),
        _ => 1,
    };
    Atom {
        contract: *contract,
        axis: u32::try_from(axis).unwrap_or(0),
        extent,
        bytes: bytes / extent,
        grain,
    }
}

/// The rs buffer: a per-token row of `width` a chunked recurrence whose
/// commit is deferred, `width` the planes it replays (as the engines'
/// `store::rs::read` lay them): the conv's input, then the gate prep's
/// `[b | a]` (gated delta) or the forget and beta projections (KDA); a
/// buffered conv no recurrence reads (`rs::Feeds::Alone`, Qwen4's PLE
/// conv), its input alone; then a row an n-gram id window, its unfolded
/// token ids (as Metal's rs layout buffers them, in their own dtype).
/// `RowId::Rs(n)`: the recurrences and lone convs in node order, then the
/// windows in the order their first reader stands. A state several
/// recurrences step (a trunk run by several readings) has the first's row,
/// which every reading of it lands in and replays. Which convs are buffered
/// is [`crate::rs::buffered_convs`], the rule every backend reads.
fn rs_rows(
    trace: &Trace,
    readers: &[Read],
    rs_corrected: bool,
    rs_scalars: bool,
) -> Result<Vec<(TokenRow, RsRow)>, ChunkError> {
    let mut defined: HashMap<u32, usize> = HashMap::new();
    let mut outs = Vec::new();
    for (at, node) in trace.nodes.iter().enumerate() {
        outs.clear();
        node.op.outputs(&mut outs);
        for out in &outs {
            defined.insert(out.0, at);
        }
    }
    // The prompt convs the rs buffer covers (`crate::rs::buffered_convs`,
    // the rule every backend's rs layout reads), by their output: a
    // recurrence's planes start with its conv's input, and a conv no
    // recurrence reads is a row of its own.
    let buffered: Vec<crate::rs::BufferedConv> = crate::rs::buffered_convs(trace)
        .filter(|conv| conv.chunked)
        .collect();
    let by_y: HashMap<u32, crate::rs::BufferedConv> =
        buffered.iter().map(|conv| (conv.y.0, *conv)).collect();
    // (a recurrence both of whose readings one conv each feeds reads a merge)
    let conv_x = |id: ValueId| {
        let landed = |id: ValueId| by_y.get(&id.0).map(|conv| conv.x);
        landed(id).or_else(|| match &trace.values.get(id.0 as usize)?.def {
            Def::Merge(arms) => arms.iter().find_map(|(arm, _)| landed(*arm)),
            _ => None,
        })
    };
    let cache = |id: ValueId| match trace.values.get(id.0 as usize).map(|d| &d.def) {
        Some(Def::Cache(row)) => Some(*row),
        _ => None,
    };
    // The bytes an element of a buffered row takes, as the trace holds it.
    let held = |id: ValueId| match trace.values.get(id.0 as usize).map(|d| &d.ty) {
        Some(Ty::Tensor { dtype, .. }) => elem_bytes(*dtype).unwrap_or(RS_ELEMENT),
        _ => RS_ELEMENT,
    };
    let mut recurrences = Vec::new();
    let mut windows: Vec<(u32, ValueId)> = Vec::new();
    for (at, node) in trace.nodes.iter().enumerate() {
        let fallback_group = u32::try_from(at).ok();
        if let Some(conv) = buffered
            .iter()
            .find(|conv| conv.node == at && conv.feeds == crate::rs::Feeds::Alone)
        {
            recurrences.push((vec![(conv.x, None)], conv.state, fallback_group));
            continue;
        }
        match &node.op {
            // With `rs_corrected` a row keeps its keys (the conv output's
            // key heads, bf16) and its corrected values (`u`, the value
            // its delta rule writes, f32): a decode step reads the buffered
            // rows as a linear attention over them and never re-steps one.
            // Then, with `rs_scalars`, its per-head scalars
            // (`crate::rs::gdn_scalars_bytes`), keyed by the gate prep's
            // output: the `[b | a]` plane stays for a reader that recomputes
            // them.
            Operation::Ssm(Ssm::GatedDelta {
                qkv,
                gates,
                state,
                y,
                k_heads,
                k_dim,
                v_heads,
                v_dim,
                householder: 1,
                ..
            }) if !crate::regime::is_step_arm(trace, node) => {
                let ba = poem_ir::gdn_gates_of(trace, *gates).map(|(_, m)| m.ba);
                if let Some((x, ba)) = conv_x(*qkv).zip(ba) {
                    let mut planes = vec![(x, None), (ba, None)];
                    if rs_corrected {
                        planes.push((*qkv, Some(u64::from(k_heads * k_dim) * held(*qkv))));
                        planes.push((*y, Some(u64::from(v_heads * v_dim) * 4)));
                        if rs_scalars {
                            planes.push((*gates, Some(crate::rs::gdn_scalars_bytes(*v_heads))));
                        }
                    }
                    recurrences.push((planes, *state, fallback_group));
                }
            }
            // A rule of several updates a row (Gated DeltaProduct) reads no
            // gate prep: a row keeps its gates themselves (f32, each value
            // head's log-decay then its `householder` betas), and with
            // `rs_corrected` its keys (`householder` a key head) and
            // corrected values (`householder` a value head). No scalars: a
            // reader recomputes its keys' norms.
            Operation::Ssm(Ssm::GatedDelta {
                qkv,
                gates,
                state,
                y,
                k_heads,
                k_dim,
                v_heads,
                v_dim,
                householder,
                ..
            }) if !crate::regime::is_step_arm(trace, node) => {
                if let Some(x) = conv_x(*qkv) {
                    let n = u64::from(*householder);
                    let mut planes =
                        vec![(x, None), (*gates, Some(u64::from(*v_heads) * (1 + n) * 4))];
                    if rs_corrected {
                        planes.push((*qkv, Some(u64::from(k_heads * k_dim) * n * held(*qkv))));
                        planes.push((*y, Some(u64::from(v_heads * v_dim) * n * 4)));
                    }
                    recurrences.push((planes, *state, fallback_group));
                }
            }
            // With `rs_corrected` a KDA row keeps its keys (the conv
            // output's key plane, bf16) and its corrected values (f32), as
            // a gated-delta row does.
            Operation::Ssm(Ssm::Kda {
                mixed,
                f,
                b,
                state,
                y,
                heads,
                head_dim,
                ..
            }) if !crate::regime::is_step_arm(trace, node) => {
                if let Some(x) = conv_x(*mixed) {
                    let mut planes = vec![(x, None), (*f, None), (*b, None)];
                    if rs_corrected {
                        let width = u64::from(heads * head_dim);
                        planes.push((*mixed, Some(width * held(*mixed))));
                        planes.push((*y, Some(width * 4)));
                    }
                    recurrences.push((planes, *state, fallback_group));
                }
            }
            // A Mamba-2 layer replays its conv's input and its step sizes;
            // its gate `z` reads only the rows a fire lands. With
            // `rs_corrected` a row keeps its convolved `x | B` (the conv
            // output but its `C`), which its decode step reads it by.
            Operation::Ssm(Ssm::Mamba2 {
                xbc,
                dt,
                state,
                groups,
                state_dim,
                ..
            }) if !crate::regime::is_step_arm(trace, node) => {
                if let Some(x) = conv_x(*xbc) {
                    let mut planes = vec![(x, None), (*dt, None)];
                    if rs_corrected {
                        let xbc_width = width_of(trace, *xbc).ok_or(ChunkError::UnsizedRs)?;
                        let xb = xbc_width.saturating_sub(u64::from(groups * state_dim));
                        planes.push((*xbc, Some(xb * held(*xbc))));
                    }
                    recurrences.push((planes, *state, fallback_group));
                }
            }
            Operation::Gather(Gather::NgramIds { ids, state, .. }) => {
                if let Some(row) = cache(*state)
                    && !windows.iter().any(|(seen, ..)| *seen == row)
                {
                    windows.push((row, *ids));
                }
            }
            _ => {}
        }
    }
    // A fold replays every state a fire advances or none: one that commits as
    // it runs would stand past the rows a partial fold leaves out.
    if !(recurrences.is_empty() && windows.is_empty()) {
        let replayed = crate::rs::replayed(trace);
        for (at, node) in trace.nodes.iter().enumerate() {
            let scans = matches!(
                &node.op,
                Operation::Ssm(Ssm::GatedDelta { .. } | Ssm::Kda { .. })
            );
            let own_taps = matches!(
                &node.op,
                Operation::Ssm(Ssm::CausalConv1d { coeff: Some(_), .. })
            );
            if own_taps || scans && !replayed.contains(&at) {
                return Err(ChunkError::Unreplayed { node: at });
            }
        }
    }
    let mut rows = Vec::new();
    let mut push = |planes: Vec<RsPlane>, state: Option<u32>, layer: Option<u32>, shard| {
        let id = RowId::Rs(u32::try_from(rows.len()).unwrap_or(u32::MAX));
        rows.push((
            TokenRow {
                id,
                layer,
                planes: planes.iter().map(|p| p.bytes).collect(),
                window: None,
                ratio: 1,
                shard,
            },
            RsRow { state, planes },
        ));
    };
    let mut max_recurrence_layer: Option<u32> = None;
    let mut stepped: HashMap<u32, u64> = HashMap::new();
    for (values, state, fallback_layer) in recurrences {
        let mut planes = Vec::with_capacity(values.len());
        let mut width = 0u64;
        for (value, bytes) in values {
            let bytes = match bytes {
                Some(bytes) => bytes,
                None => width_of(trace, value).ok_or(ChunkError::UnsizedRs)? * held(value),
            };
            width += bytes / RS_ELEMENT;
            planes.push(RsPlane { value, bytes });
        }
        let row = cache(state);
        if row.is_some_and(|row| stepped.insert(row, width) == Some(width)) {
            continue;
        }
        let layer = row
            .and_then(|row| readers.get(row as usize))
            .and_then(|r| r.layer)
            .or(fallback_layer);
        if let Some(l) = layer {
            max_recurrence_layer = Some(max_recurrence_layer.map_or(l, |cur| cur.max(l)));
        }
        // The rs planes are cut as the recurrence's own state is: as many
        // parts as its heads let the ranks cut.
        let shard = match row.and_then(|row| trace.caches.get(row as usize)) {
            Some(CacheRow::State { shard, .. }) if *shard != Split::Replicated => Split::Cut {
                axis: 1,
                segments: vec![width],
                heads: match shard {
                    Split::Cut { heads, .. } => heads.clone(),
                    _ => Vec::new(),
                },
            },
            _ => Split::Replicated,
        };
        push(planes, row, layer, shard);
    }
    // N-gram id windows sort after every buffered recurrence row in the rs list
    // while keeping `Option<u32>` layer order strictly non-decreasing (matching
    // both `store::rs::Buffers::reserve` and layer-major rs-list invariants).
    let mut next_window_layer = max_recurrence_layer.map_or(0, |l| l.saturating_add(1));
    for (row, ids) in windows {
        let element = match trace.values.get(ids.0 as usize).map(|d| &d.ty) {
            Some(Ty::Tensor { dtype, .. }) => elem_bytes(*dtype),
            _ => None,
        };
        let bytes = width_of(trace, ids)
            .zip(element)
            .map(|(w, e)| w * e)
            .ok_or(ChunkError::UnsizedRs)?;
        let layer = Some(next_window_layer);
        next_window_layer = next_window_layer.saturating_add(1);
        push(
            vec![RsPlane { value: ids, bytes }],
            Some(row),
            layer,
            Split::Replicated,
        );
    }
    Ok(rows)
}

/// The elements a row of `value` holds (its dims past the first).
fn width_of(trace: &Trace, value: ValueId) -> Option<u64> {
    let Ty::Tensor { shape, .. } = &trace.values.get(value.0 as usize)?.ty else {
        return None;
    };
    shape.iter().skip(1).try_fold(1u64, |width, dim| match dim {
        Dim::Const(n) => Some(width * n),
        _ => None,
    })
}

#[must_use]
pub fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[must_use]
pub fn lcm(a: u32, b: u32) -> u32 {
    let g = gcd(u64::from(a), u64::from(b)).max(1);
    u32::try_from(u64::from(a) / g * u64::from(b)).unwrap_or(u32::MAX)
}
