//! Anchored regions: a matmul and the pointwise ops over its product tile,
//! lowered to one poem-loop [`Anchored`] (a contraction with an epilogue)
//! that a backend's contraction skeletons fill their hooks with. The peer of
//! the row chains ([`super::chain`]): the same forming, lowering and
//! folding, anchored on a product instead of a row.
//!
//! **Forming.** An anchor is a `Matmul` over bf16 rows and a bf16 weight
//! stored as it is (no quantized codes, no activation scales), landing bf16
//! rows; its epilogue the run of ops after it, each reading what the run
//! computes, under the matmul's guard and over the product's rows, as a
//! chain's run is. The ops a region lowers ([`super::chain`]'s) and a
//! product's activations: a GLU of the packed `[gate | up]` product (the
//! contraction then lands two parts, [`Layout::Packed`]) and the ungated
//! ones. And a split of the product into pieces (a packed qkv row's q, k
//! and v, a row's two halves) and the ops over each piece's heads (a head's
//! norm, q's and k's turn): each piece computed over the whole tile and
//! landed in its window. Of the run, the longest leading part whose
//! anchored region poem-loop verifies (pointwise over the product tile, or
//! combining columns only within a head's span: no sum across the row, no
//! gather past a head) and the backend serves (`serves`) is the anchor's; a
//! run of no op is no anchor, and the matmul keeps its own kernel.
//!
//! **Lowering.** The product's parts are the epilogue's first parameters;
//! each value it reads and does not compute is an input, by how it is laid
//! out: a tile of the product's rows ([`Input::Tile`], a residual), a
//! vector a column ([`Input::Column`], a bias), a head's vector every head
//! reads ([`Input::Head`], a head's norm weight), one element a row
//! ([`Input::Row`], a position) or one value ([`Input::One`]). The product
//! is no value (nothing past the run reads it, or the run is no anchor). A
//! linear's output is bf16 and only its bias sits inside the sum, as
//! `nn.Linear` (addmm) and every reference keep them: the product keeps its
//! accumulator, f32, where every op reading it adds a bias to it, and any
//! other epilogue reads it rounded to bf16 (`Contraction::acc`), as the
//! program lands it. Each value the epilogue's ops compute rounds to
//! its dtype where it is defined, as a chain's do; one anything past the
//! run may read is a result.
//!
//! **Folding** ([`fold`]) replaces each anchor's ops with one
//! `fused.anchored` op, landed where its last op was, as a chain's region
//! lands, and hands back each anchored region by key. Anchors fold before
//! the row chains do, so a product's epilogue is the contraction's, and the
//! chains form over what is left.
//!
//! Anchors are formed and folded only under `compiler.synth_anchors`.

use std::collections::BTreeMap;

use poem_loop::{
    Anchored, Binary, CacheDtype, CachePlane, Contraction, Input, Layout, Op, Paged, Pointwise,
    Quant, Region, Shape, Window,
};
use poem_ir::{
    Attn, CacheRow, Def, Dim, Dtype, Elemwise, Gather, Linear, Operands, Operation, Trace, Ty,
    ValueId,
};

use super::chain::{self, Builder, Escapes, Form, In, Out};

/// An anchor: a matmul and its epilogue's ops, lowered to one anchored
/// region.
#[derive(Debug, Clone, PartialEq)]
pub struct Anchor {
    /// The matmul and the epilogue's ops, in trace order.
    pub nodes: Vec<u32>,
    pub act: ValueId,
    pub w: ValueId,
    /// `ins[k]` is the epilogue's input `k`.
    pub ins: Vec<ValueId>,
    /// `outs[k]` is the epilogue's result `k`.
    pub outs: Vec<ValueId>,
    pub anchored: Anchored,
    /// Where it lands results in a paged cache (a KV append's k and v):
    /// that cache. Its paged results name no value of `outs`.
    pub cache: Option<ValueId>,
    /// Its product landed apart by the first of `nodes`, which stays: the
    /// anchor is that product's epilogue (`fused.epilogue`), `act` and `w`
    /// the product op's.
    pub landed: bool,
}

/// Whether a backend serves an anchored region at every count of rows a
/// fire may hand it, its inputs and results stored in the dtypes given (an
/// anchored region states no storage).
pub type Serves<'a> = &'a dyn Fn(&Anchored, &[Dtype], &[Dtype]) -> bool;

/// Every anchor of `trace` that `serves` takes, in trace order; the ops
/// outside them run as they are.
#[must_use]
pub fn anchors(trace: &Trace, serves: Serves<'_>) -> Vec<Anchor> {
    let escapes = Escapes::of(trace);
    let count = u32::try_from(trace.nodes.len()).unwrap_or(u32::MAX);
    let mut taken = vec![false; trace.nodes.len()];
    // Never walk into nodes already claimed by an earlier Cover.
    for c in &trace.covers {
        for j in c.span.start..c.span.end {
            if let Some(slot) = taken.get_mut(j as usize) {
                *slot = true;
            }
        }
    }
    let mut out = Vec::new();
    for at in 0..count {
        if taken[at as usize] {
            continue;
        }
        let Some(product) = product_of(trace, at).or_else(|| landed_of(trace, at)) else {
            continue;
        };
        // The run from the matmul: each op that joins it, up to the first
        // op that reads what it computes and does not join it.
        let mut run = vec![at];
        let mut next = at + 1;
        while next < count && next <= at + chain::REACH && run.len() <= chain::MAX_CHAIN {
            if run.len() == 1
                && !taken[next as usize]
                && trace.nodes[next as usize].guard == trace.nodes[at as usize].guard
                && let Some((len, _)) = glu_of(trace, next, &product)
                && run.len() + len <= chain::MAX_CHAIN + 1
                && (next..next + len as u32).all(|k| {
                    !taken[k as usize]
                        && trace.nodes[k as usize].guard == trace.nodes[at as usize].guard
                })
            {
                run.extend(next..next + len as u32);
                next += len as u32;
                continue;
            }
            if !taken[next as usize] && joins(trace, &run, next, &product) {
                let mut ins = Vec::new();
                trace.nodes[next as usize].op.inputs(&mut ins);
                let first_guard = &trace.nodes[run[0] as usize].guard;
                for v in ins {
                    if let Def::Op(src) = trace.values[v.0 as usize].def
                        && src > at
                        && src < next
                        && !taken[src as usize]
                        && !run.contains(&src)
                        && run.len() < chain::MAX_CHAIN
                        && trace.nodes[src as usize].guard == *first_guard
                        && chain::row_of(trace, src)
                            == Some(chain::Rows {
                                dim: product.dim,
                                width: u64::from(product.rows),
                            })
                    {
                        run.push(src);
                    }
                }
                run.push(next);
                run.sort_unstable();
            } else if chain::reads_from(trace, &run, next) {
                break;
            }
            next += 1;
        }
        // The longest leading part that is an anchor the backend serves.
        let found = (2..=run.len()).rev().find_map(|len| {
            let part = &run[..len];
            if !chain::keeps_order(trace, part) {
                return None;
            }
            let anchor = lower(trace, part, &product, &escapes)?;
            let stored = |vs: &[ValueId]| -> Vec<Dtype> {
                vs.iter().map(|v| chain::dtype_of(trace, *v)).collect()
            };
            let held = |anchor: &Anchor| {
                anchor.anchored.verify().is_ok()
                    && serves(
                        &anchor.anchored,
                        &stored(&anchor.ins),
                        &stored(&anchor.outs),
                    )
            };
            // A product landed apart is anchored only where its epilogue lands
            // a KV append: the rest is the row chains'.
            if product.landed && anchor.cache.is_none() {
                return None;
            }
            // A sum across the whole row (a row one head wide, its norm) runs
            // on the row skeleton alone: an anchor takes one only where it
            // lands a KV append (a shared-kv latent's k row), and keeps its
            // contraction skeletons elsewhere.
            let reduces = anchor
                .anchored
                .epilogue
                .as_ref()
                .is_some_and(|e| e.region.ops.iter().any(|op| matches!(op, Op::Reduce(..))));
            if reduces && anchor.cache.is_none() {
                return None;
            }
            held(&anchor).then_some(anchor)
        });
        if let Some(anchor) = found {
            for &n in &anchor.nodes {
                taken[n as usize] = true;
            }
            out.push(anchor);
        }
    }
    out
}

/// The product a matmul lands, as an anchor reads it.
#[derive(Debug, Clone, Copy)]
struct Product {
    act: ValueId,
    w: ValueId,
    y: ValueId,
    dim: Dim,
    /// The weight's rows: every part's columns.
    rows: u32,
    k: u32,
    /// Landed apart by its own op (a quantized bank's, a projection's half):
    /// its anchor is that op's epilogue alone (`fused.epilogue`).
    landed: bool,
}

/// The product node `at` lands, if it is a matmul an anchor holds: bf16
/// rows of `k` against a bf16 weight of `rows x k` stored as it is, into
/// bf16 rows of `rows`.
fn product_of(trace: &Trace, at: u32) -> Option<Product> {
    let Operation::Linear(Linear::Matmul {
        act,
        w,
        input_scales: None,
        scales: None,
        quant: None,
        y,
        ..
    }) = trace.nodes[at as usize].op
    else {
        return None;
    };
    let rows_of = |v: ValueId| match &trace.values[v.0 as usize].ty {
        ty @ Ty::Tensor {
            dtype: Dtype::Bf16, ..
        } => ty.row_shape(),
        _ => None,
    };
    let (dim, k) = rows_of(act)?;
    let (out_dim, rows) = rows_of(y)?;
    let Def::Weight(param) = trace.values[w.0 as usize].def else {
        return None;
    };
    let weight = &trace.values[w.0 as usize].ty;
    let stored = trace.params[param as usize].dtype;
    let laid = matches!(weight, Ty::Tensor { shape, .. }
        if shape.as_slice() == [Dim::Const(rows), Dim::Const(k)]);
    if out_dim != dim || stored != Dtype::Bf16 || !laid {
        return None;
    }
    Some(Product {
        act,
        w,
        y,
        dim,
        rows: u32::try_from(rows).ok()?,
        k: u32::try_from(k).ok()?,
        landed: false,
    })
}

/// The product node `at` lands where no contraction skeleton holds it but
/// an epilogue may read it as stored: bf16 rows of a matmul of any bank (a
/// quantized one's), or the left half `matmul_split_rows` lands (Muse
/// Spark's `qkv` of its `qkv | gate`).
fn landed_of(trace: &Trace, at: u32) -> Option<Product> {
    let (act, w, y) = match trace.nodes[at as usize].op {
        Operation::Linear(Linear::Matmul {
            act,
            w,
            y,
            logits: false,
            ..
        }) => (act, w, y),
        Operation::Gather(Gather::SplitRows { x, left, .. }) => {
            let Def::Op(def_node) = trace.values.get(x.0 as usize)?.def else {
                return None;
            };
            let Operation::Linear(Linear::Matmul {
                act,
                w,
                logits: false,
                ..
            }) = trace.nodes.get(def_node as usize)?.op
            else {
                return None;
            };
            (act, w, left)
        }
        _ => return None,
    };
    let rows_of = |v: ValueId| match &trace.values[v.0 as usize].ty {
        ty @ Ty::Tensor { dtype, .. } => ty.row_shape().map(|(dim, width)| (dim, width, *dtype)),
        Ty::Struct(_) => None,
    };
    let (dim, k, _) = rows_of(act)?;
    let (out_dim, rows, dtype) = rows_of(y)?;
    (out_dim == dim && dtype == Dtype::Bf16).then_some(Product {
        act,
        w,
        y,
        dim,
        rows: u32::try_from(rows).ok()?,
        k: u32::try_from(k).ok()?,
        landed: true,
    })
}

/// The node count and half-width of the packed product `node`'s GLU, where
/// `node` starts a packed pure-math GLU reading `product.y` as `[gate | up]`.
fn glu_of(trace: &Trace, node: u32, product: &Product) -> Option<(usize, u32)> {
    let (len, m) = poem_ir::decode_glu_prefix(&trace.nodes[node as usize..], &trace.values)?;
    (m.packed == Some(product.y)
        && m.weights.is_none()
        && m.limit.is_none()
        && m.intermediate.checked_mul(2) == Some(product.rows)
        && matches!(
            m.act,
            poem_ir::GluAct::Swiglu
                | poem_ir::GluAct::GegluTanh
                | poem_ir::GluAct::Situ { .. }
        ))
    .then_some((len, m.intermediate))
}

/// The epilogue's width over `run` (a matmul then its ops) and its layout:
/// the product's own, or a packed GLU's halves where the run's first op
/// reads it so.
fn layout_of(trace: &Trace, run: &[u32], product: &Product) -> (u32, Layout) {
    match run.get(1).and_then(|&n| glu_of(trace, n, product)) {
        Some((_, half)) => (half, Layout::Packed(2)),
        None => (product.rows, Layout::Dense),
    }
}

/// The pieces `node` cuts a value of `windows` (the product itself, its
/// whole tile, where `windows` holds nothing) into, where it is a split:
/// a packed qkv row's q, k and v ([`Gather::SplitQkv`]), or a row's two
/// halves ([`Gather::SplitRows`], Muse Spark's `qkv | gate`), each a
/// window of the product's tile.
fn split_of(
    trace: &Trace,
    node: u32,
    product: &Product,
    full: &[ValueId],
    windows: &BTreeMap<ValueId, Window>,
) -> Option<Vec<(ValueId, Window)>> {
    let whole = |v: ValueId| {
        if full.contains(&v) {
            Some(Window::of(0, product.rows))
        } else {
            windows.get(&v).copied()
        }
    };
    match trace.nodes[node as usize].op {
        Operation::Gather(Gather::SplitQkv {
            packed,
            q_width,
            kv_width,
            q,
            k,
            v,
        }) => {
            let at = whole(packed)?;
            if !at.whole() || q_width.checked_add(kv_width.checked_mul(2)?)? != at.width {
                return None;
            }
            let piece = |from: u32, width: u32| Window::of(at.from + from, width);
            Some(vec![
                (q, piece(0, q_width)),
                (k, piece(q_width, kv_width)),
                (v, piece(q_width + kv_width, kv_width)),
            ])
        }
        // q and its gate interleaved a head (Qwen 3.5's): each a head of every
        // two, head-major windows of the piece
        Operation::Gather(Gather::SplitQGate {
            packed,
            head_dim,
            q,
            gate,
        }) => {
            let at = whole(packed)?;
            let d = head_dim;
            if !at.whole() || d == 0 || !at.width.is_multiple_of(2 * d) {
                return None;
            }
            let width = at.width / 2;
            Some(vec![
                (q, Window::strided(at.from, width, d, 2 * d)),
                (gate, Window::strided(at.from + d, width, d, 2 * d)),
            ])
        }
        Operation::Gather(Gather::SplitRows {
            x,
            width,
            left,
            right,
        }) => {
            let at = whole(x)?;
            if !at.whole() || width == 0 || width >= at.width {
                return None;
            }
            Some(vec![
                (left, Window::of(at.from, width)),
                (right, Window::of(at.from + width, at.width - width)),
            ])
        }
        _ => None,
    }
}

/// The window of the product each value `run` computes covers, where the
/// run's first op splits it ([`split_of`]): a split's pieces (and a split
/// of a piece's), and what each op over one piece computes (a pair's
/// rotation, each of its two).
fn windows_of(trace: &Trace, run: &[u32], product: &Product) -> BTreeMap<ValueId, Window> {
    let mut windows = BTreeMap::new();
    let mut full = vec![product.y];
    let (mut ins, mut outs) = (Vec::new(), Vec::new());
    for &node in &run[1..] {
        if let Some(pieces) = split_of(trace, node, product, &full, &windows) {
            windows.extend(pieces);
            continue;
        }
        let op = &trace.nodes[node as usize].op;
        // Before the first split, the run's values are the whole tile's (a
        // bias over the product, the split then cutting its sum).
        if windows.is_empty() {
            outs.clear();
            op.outputs(&mut outs);
            full.extend(outs.iter().copied().filter(|&v| is_full(trace, v, product)));
            continue;
        }
        if let Operation::Elemwise(Elemwise::Rope {
            q,
            k: Some(k),
            q_out,
            k_out: Some(k_out),
            ..
        }) = *op
        {
            for (from, to) in [(q, q_out), (k, k_out)] {
                if let Some(&w) = windows.get(&from) {
                    windows.insert(to, w);
                }
            }
            continue;
        }
        ins.clear();
        outs.clear();
        op.inputs(&mut ins);
        op.outputs(&mut outs);
        if let Some(&w) = ins.iter().find_map(|v| windows.get(v)) {
            for v in &outs {
                windows.insert(*v, w);
            }
        }
    }
    windows
}

/// Whether `v` is a row of the whole product tile: as wide as every column
/// of a dense product.
fn is_full(trace: &Trace, v: ValueId, product: &Product) -> bool {
    matches!(chain::form(trace, v), Some(Form::Rows { dim, width })
        if dim == product.dim && width == u64::from(product.rows))
}

/// The values of the whole product tile `run` computes before any split:
/// the product, and what each op of it lands as wide.
fn full_of(trace: &Trace, run: &[u32], product: &Product) -> Vec<ValueId> {
    let mut full = vec![product.y];
    let mut outs = Vec::new();
    for &node in &run[1..] {
        outs.clear();
        trace.nodes[node as usize].op.outputs(&mut outs);
        full.extend(outs.iter().copied().filter(|&v| is_full(trace, v, product)));
    }
    full
}

/// Whether a rotation's stated frequencies (`freqs`, none: `theta`'s) are
/// one a pair it turns, where no ramp stretches them too.
fn table_fits(turn: &poem_loop::build::Turn, freqs: Option<&poem_ir::RopeFreqs>) -> bool {
    let Some(freqs) = freqs else {
        return true;
    };
    let pairs = match turn.pairs {
        poem_loop::build::Pairs::Halves { rotary, .. }
        | poem_loop::build::Pairs::Tail { rotary, .. } => rotary / 2,
    };
    turn.ramp.is_none()
        && turn.mscale.is_none()
        && freqs.inv_freq.len() == pairs as usize
        && freqs.mscale.is_finite()
}

/// Whether `node`, an op over the windows `windows`, reads them as one op
/// over each head of its own piece: every piece it reads one (the pair a
/// rotation turns, q's and k's, each its own), of whole heads where it
/// names one, and the op pointwise or a head's alone (a head's norm, a
/// rotation), so that the epilogue computes it over the whole tile and
/// lands its piece.
fn over_pieces(
    trace: &Trace,
    node: u32,
    product: &Product,
    windows: &BTreeMap<ValueId, Window>,
) -> bool {
    let op = &trace.nodes[node as usize].op;
    let mut ins = Vec::new();
    op.inputs(&mut ins);
    let pieces: Vec<Window> = ins.iter().filter_map(|v| windows.get(v).copied()).collect();
    let Some(&piece) = pieces.first() else {
        return false;
    };
    let whole = |head: u32, w: &Window| {
        head > 0 && w.from.is_multiple_of(head) && w.width.is_multiple_of(head)
    };
    let rows = |w: Window| {
        chain::Rows {
            dim: match trace.values[ins[0].0 as usize].ty {
                Ty::Tensor { ref shape, .. } => shape[0],
                Ty::Struct(_) => return None,
            },
            width: u64::from(w.width),
        }
        .into()
    };
    match *op {
        Operation::Elemwise(Elemwise::Rope {
            q,
            k: Some(k),
            positions,
            head_dim,
            ref freqs,
            turn,
            theta,
            ..
        }) => {
            let (Some(qw), Some(kw)) = (windows.get(&q), windows.get(&k)) else {
                return false;
            };
            let pos_ok = match turn {
                poem_ir::Turn::Mrope {
                    form: poem_ir::MropeForm::Interleaved,
                    ..
                } => chain::axes_of(trace, positions) == Some(3),
                _ => matches!(chain::form(trace, positions), Some(chain::Form::Each)),
            };
            whole(head_dim, qw)
                && whole(head_dim, kw)
                && pos_ok
                && chain::rotation(head_dim, head_dim, theta, &turn)
                    .is_some_and(|t| table_fits(&t, freqs.as_ref()))
        }
        Operation::Elemwise(Elemwise::Reduce {
            axis: poem_ir::ReduceAxis::Head(head),
            ..
        }) => {
            pieces.iter().all(|w| *w == piece && whole(head, w))
                && (chain::row_of(trace, node) == rows(piece)
                    || rows(piece).is_some_and(|r| chain::joins_narrow(trace, node, r)))
        }
        Operation::Elemwise(
            Elemwise::Act { .. }
            | Elemwise::Binary { .. }
            | Elemwise::Cast { .. }
            | Elemwise::Unary { .. }
            | Elemwise::Fill { .. },
        ) => {
            pieces.iter().all(|w| *w == piece)
                && (chain::row_of(trace, node) == rows(piece)
                    || rows(piece).is_some_and(|r| chain::joins_narrow(trace, node, r)))
        }
        Operation::Attn(Attn::KvAppend { .. }) => {
            append_of(trace, node, product, windows).is_some()
        }
        _ => false,
    }
}

/// Whether `node` extends `run`: under the matmul's guard, reading what the
/// run computes, and an op over the epilogue's rows (or the packed
/// product's GLU, read straight off it; or a split of it into a packed
/// qkv row's pieces, and an op over each of its pieces' heads).
fn joins(trace: &Trace, run: &[u32], node: u32, product: &Product) -> bool {
    let first = &trace.nodes[run[0] as usize];
    if trace.nodes[node as usize].guard != first.guard || !chain::reads_from(trace, run, node) {
        return false;
    }
    if run.len() == 1 && glu_of(trace, node, product).is_some() {
        return true;
    }
    let windows = windows_of(trace, run, product);
    if windows.is_empty() {
        // a split of the product, or of what the run lands of its whole tile
        if layout_of(trace, run, product).1 == Layout::Dense
            && split_of(
                trace,
                node,
                product,
                &full_of(trace, run, product),
                &windows,
            )
            .is_some()
        {
            return true;
        }
        // a KV append of the whole tile (a shared-kv latent's k row)
        if layout_of(trace, run, product).1 == Layout::Dense
            && append_of(trace, node, product, &windows).is_some()
        {
            return true;
        }
    } else {
        return split_of(trace, node, product, &[], &windows).is_some()
            || over_pieces(trace, node, product, &windows);
    }
    let (width, _) = layout_of(trace, run, product);
    let rows = chain::Rows {
        dim: product.dim,
        width: u64::from(width),
    };
    chain::row_of(trace, node) == Some(rows)
}

/// The anchor `run` (the matmul, then its epilogue's ops) lowers to, or
/// `None` where an op of it does not lower, an input is not one of the
/// product tile's, or the product is read past the run.
fn lower(trace: &Trace, run: &[u32], product: &Product, escapes: &Escapes) -> Option<Anchor> {
    if escapes.leaves(product.y, run) {
        return None;
    }
    let (width, layout) = layout_of(trace, run, product);
    let parts = layout.parts();
    let epilogue = &run[1..];
    // A split's pieces: each value over one computed over the whole tile,
    // landing its piece.
    let windows = if parts == 1 {
        windows_of(trace, run, product)
    } else {
        BTreeMap::new()
    };
    // A KV append the run ends in: its k and v paged into the cache.
    let append = epilogue
        .iter()
        .find_map(|&node| append_of(trace, node, product, &windows));

    // The inputs: what the epilogue reads and does not compute, in
    // first-read order, each a value of the product tile's (or, read by an
    // op over a piece, one every row or every head reads alike).
    let mut computed: Vec<ValueId> = vec![product.y];
    let mut ins: Vec<(ValueId, Input)> = Vec::new();
    let mut ids = Vec::new();
    // Head widths reduced inside the epilogue (a head's norm weight is one head wide).
    let heads: Vec<u32> = epilogue
        .iter()
        .filter_map(|&node| match trace.nodes[node as usize].op {
            Operation::Elemwise(Elemwise::Reduce {
                axis: poem_ir::ReduceAxis::Head(head),
                ..
            }) => Some(head),
            _ => None,
        })
        .collect();
    for &node in epilogue {
        let op = &trace.nodes[node as usize].op;
        let mut read_ids = Vec::new();
        op.inputs(&mut read_ids);
        let pieced = read_ids.iter().any(|v| windows.contains_key(v));
        for read in chain::reads_of(op, width) {
            let v = read.value;
            if computed.contains(&v) {
                continue;
            }
            // the cache a paged store lands in, no value the epilogue reads
            if append.is_some_and(|a| a.cache == v) {
                continue;
            }
            if read.by.is_some() || read.half {
                return None;
            }
            let input = if read.elem {
                let stride = chain::axes_of(trace, v)?;
                if read.from >= stride {
                    return None;
                }
                Input::RowAxis {
                    stride,
                    axis: read.from,
                }
            } else {
                if read.from > 0 {
                    return None;
                }
                match chain::form(trace, v)? {
                    Form::Shared { width: w }
                        if heads.iter().any(|&size| u64::from(size) == w)
                            && w < u64::from(width) =>
                    {
                        Input::Head(u32::try_from(w).ok()?)
                    }
                    Form::Rows { dim, width: w }
                        if !pieced && dim == product.dim && w == u64::from(width) =>
                    {
                        Input::Tile
                    }
                    Form::Shared { width: w } if !pieced && w == u64::from(width) => Input::Column,
                    Form::One => Input::One,
                    Form::Each => Input::Row,
                    _ => return None,
                }
            };
            if ins.iter().any(|(held, kind)| *held == v && *kind == input) {
                continue;
            }
            ins.push((v, input));
        }
        ids.clear();
        op.outputs(&mut ids);
        computed.extend_from_slice(&ids);
    }

    let mut b = Builder::new(parts + u32::try_from(ins.len()).ok()?, width);
    if parts == 1 {
        b.of.insert(product.y, 0);
    } else {
        for p in 0..parts {
            b.parts.insert((product.y, p * width), p);
        }
    }
    for (k, (v, kind)) in (parts..).zip(&ins) {
        if let Input::RowAxis { axis, .. } = *kind {
            b.parts.insert((*v, axis), k);
        } else {
            b.of.insert(*v, k);
        }
    }
    for &node in epilogue {
        let op = &trace.nodes[node as usize].op;
        match *op {
            // Each piece is what it is cut from, over the whole tile.
            Operation::Gather(Gather::SplitQkv {
                packed, q, k, v, ..
            }) => {
                let whole = b.get(packed)?;
                for piece in [q, k, v] {
                    b.of.insert(piece, whole);
                }
            }
            Operation::Gather(Gather::SplitRows { x, left, right, .. }) => {
                if parts == 2 && x == product.y {
                    b.of.insert(left, b.part(x, 0)?);
                    b.of.insert(right, b.part(x, width)?);
                } else {
                    let whole = b.get(x)?;
                    for piece in [left, right] {
                        b.of.insert(piece, whole);
                    }
                }
            }
            Operation::Gather(Gather::SplitQGate {
                packed, q, gate, ..
            }) => {
                let whole = b.get(packed)?;
                for piece in [q, gate] {
                    b.of.insert(piece, whole);
                }
            }
            // q's and k's heads turned as one row: each column its own
            // piece's value, one rotation over both.
            Operation::Elemwise(Elemwise::Rope {
                q,
                k: Some(k),
                positions,
                head_dim,
                theta,
                ref turn,
                ref freqs,
                q_out,
                k_out: Some(k_out),
            }) => {
                let mut turn_loop = chain::rotation(width, head_dim, theta, turn)?;
                // frequencies stated outright: each pair's, cos and sin
                // carrying their scale
                if !table_fits(&turn_loop, freqs.as_ref()) {
                    return None;
                }
                let table = freqs.as_ref().map(|f| f.inv_freq.as_slice());
                if let Some(f) = freqs
                    && f.mscale != 1.0
                {
                    turn_loop.mscale = Some(turn_loop.mscale.unwrap_or(1.0) * f.mscale);
                }
                let (xq, xk) = (b.get(q)?, b.get(k)?);
                let x = if xq == xk {
                    xq
                } else {
                    let col = b.b.push(Op::Column);
                    let edge = b.b.u32(windows.get(&k)?.from);
                    let in_q = b.b.push(Op::Binary(Binary::Lt, col, edge));
                    b.b.push(Op::Select(in_q, xq, xk))
                };
                let turned = match *turn {
                    poem_ir::Turn::Mrope {
                        sections,
                        form: poem_ir::MropeForm::Interleaved,
                        ..
                    } => b.b.rotate_mrope_interleaved(
                        x,
                        [
                            b.part(positions, 0)?,
                            b.part(positions, 1)?,
                            b.part(positions, 2)?,
                        ],
                        sections,
                        &turn_loop,
                        table,
                    ),
                    _ => b.b.rotate_with(x, b.get(positions)?, &turn_loop, table),
                };
                b.of.insert(q_out, turned);
                b.of.insert(k_out, turned);
            }
            // its k and v land as paged results, below
            Operation::Attn(Attn::KvAppend { .. }) if append.is_some() => {}
            _ => b.node(trace, op)?,
        }
    }

    let outs: Vec<ValueId> = computed[1..]
        .iter()
        .copied()
        .filter(|&v| escapes.leaves(v, run))
        .collect();
    // Do not split mid-way through an f32 math chain (such as the leading
    // `Cast(F32) + Mul(xf, xf)` of a row norm whose `Reduce(Row)` cannot join),
    // spilling f32 intermediates instead of stopping at the last bf16 boundary.
    if outs
        .iter()
        .any(|&v| chain::dtype_of(trace, v) == Dtype::F32)
    {
        return None;
    }
    // The paged results past them: the append's k into the cache's keys,
    // its v into its values.
    let input_of = |v: ValueId| {
        ins.iter()
            .position(|(held, _)| *held == v)
            .and_then(|at| u32::try_from(at).ok())
    };
    let mut paged: Vec<(ValueId, Paged)> = Vec::new();
    if let Some(a) = append {
        let (page, slot) = (input_of(a.page)?, input_of(a.slot)?);
        let land = |plane| Paged {
            plane,
            dtype: a.dtype,
            page,
            slot,
        };
        paged.push((a.k, land(CachePlane::Keys)));
        if let Some(v) = a.v {
            paged.push((v, land(CachePlane::Values)));
        }
    }
    let results = outs
        .iter()
        .chain(paged.iter().map(|(v, _)| v))
        .map(|v| b.get(*v))
        .collect::<Option<Vec<u32>>>()?;
    let mut rounds: Vec<(u32, Dtype)> = Vec::new();
    for &v in &computed[1..] {
        let narrow = chain::dtype_of(trace, v);
        if !matches!(narrow, Dtype::Bf16 | Dtype::F16) {
            continue;
        }
        let id = b.get(v)?;
        if id >= b.b.params && !rounds.iter().any(|(held, _)| *held == id) {
            rounds.push((id, narrow));
        }
    }
    let params = (0..parts)
        .map(|_| Shape::Row)
        .chain(ins.iter().map(|(_, input)| input.shape()))
        .collect();
    let region = Region {
        width,
        params,
        ops: b.b.ops,
        results,
        rounds,
    };
    // A linear's output is bf16 and only its bias sits inside the sum: the
    // product keeps its accumulator where every op reading it adds a bias (a
    // vector a column) to it, and any other reads it rounded, as the
    // program lands it.
    let column = |v: u32| {
        v >= parts
            && ins
                .get((v - parts) as usize)
                .is_some_and(|(_, input)| *input == Input::Column)
    };
    let biased = region.results.iter().all(|&r| r >= parts)
        && region.ops.iter().all(|op| match *op {
            Op::Binary(Binary::Add, x, y) if x < parts || y < parts => {
                (x < parts && column(y)) || (y < parts && column(x))
            }
            ref op => op.args().iter().all(|&a| a >= parts),
        });
    // The op lands each result on a plane apart from every one it reads.
    let held = |v: ValueId| In {
        value: v,
        dtype: chain::dtype_of(trace, v),
        shared: false,
        one: false,
        each: false,
        by: None,
        from: 0,
    };
    let reads: Vec<In> = [product.act]
        .into_iter()
        .chain(ins.iter().map(|(v, _)| *v))
        .map(held)
        .collect();
    let lands: Vec<Out> = outs
        .iter()
        .map(|&v| Out {
            value: v,
            dtype: chain::dtype_of(trace, v),
        })
        .collect();
    if !chain::lands_apart_of(trace, run, &reads, &lands) {
        return None;
    }
    // Each result's piece: a split's, or (beside one) the whole tile.
    let cut = if windows.is_empty() {
        Vec::new()
    } else {
        outs.iter()
            .chain(paged.iter().map(|(v, _)| v))
            .map(|v| windows.get(v).copied().unwrap_or(Window::of(0, width)))
            .collect()
    };
    let paged: Vec<Option<Paged>> = if paged.is_empty() {
        Vec::new()
    } else {
        outs.iter()
            .map(|_| None)
            .chain(paged.iter().map(|(_, p)| Some(*p)))
            .collect()
    };
    let anchored = Anchored {
        paged,
        windows: cut,
        contraction: Contraction {
            n: width,
            k: product.k,
            layout,
            quant: Quant::Plain(Dtype::Bf16),
            // The product keeps its accumulator through a bias alone; one
            // landed apart is read as its op stored it.
            acc: (product.landed || !biased).then_some(Dtype::Bf16),
        },
        prologue: None,
        epilogue: Some(Pointwise {
            region,
            inputs: ins.iter().map(|(_, input)| *input).collect(),
        }),
    };
    Some(Anchor {
        nodes: run.to_vec(),
        act: product.act,
        w: product.w,
        ins: ins.into_iter().map(|(v, _)| v).collect(),
        outs,
        anchored,
        cache: append.map(|a| a.cache),
        landed: product.landed,
    })
}

/// A KV append a windowed run ends in, as its anchor lands it: k (and v)
/// paged into `cache`'s planes at the rows `page` and `slot` name.
#[derive(Debug, Clone, Copy)]
struct Append {
    k: ValueId,
    v: Option<ValueId>,
    cache: ValueId,
    page: ValueId,
    slot: ValueId,
    dtype: CacheDtype,
}

/// The KV append node `node` is, where an anchor's paged store lands it: k
/// and v pieces of the product (`windows`) as wide as the cache's planes, a
/// cache of bf16 or e4m3 (a unit scale, vLLM's `fp8`) holding whole heads,
/// and the slot mapping one i32 a row.
fn append_of(
    trace: &Trace,
    node: u32,
    product: &Product,
    windows: &BTreeMap<ValueId, Window>,
) -> Option<Append> {
    let Operation::Attn(Attn::KvAppend {
        k,
        v,
        cache,
        write_page,
        write_offset,
    }) = trace.nodes[node as usize].op
    else {
        return None;
    };
    let Def::Cache(row) = trace.values[cache.0 as usize].def else {
        return None;
    };
    let Some(CacheRow::Kv {
        planes,
        dtype,
        live: None,
        ..
    }) = trace.caches.get(row as usize)
    else {
        return None;
    };
    let dtype = match dtype {
        Dtype::Bf16 => CacheDtype::Bf16,
        Dtype::E4m3 => CacheDtype::E4m3 { scale: 1.0 },
        _ => return None,
    };
    // a piece of the product, or (no split) its whole tile
    let piece = |x: ValueId| {
        windows.get(&x).copied().filter(|w| w.whole()).or_else(|| {
            (windows.is_empty() && is_full(trace, x, product))
                .then_some(Window::of(0, product.rows))
        })
    };
    let kw = piece(k)?;
    let wide = |w: Window, plane: usize| planes.get(plane) == Some(&u64::from(w.width));
    let laid = match v {
        Some(v) => wide(kw, 0) && piece(v).is_some_and(|vw| wide(vw, 1)),
        None => planes.len() == 1 && wide(kw, 0),
    };
    let each = |x: ValueId| matches!(chain::form(trace, x), Some(Form::Each));
    (laid && each(write_page) && each(write_offset)).then_some(Append {
        k,
        v,
        cache,
        page: write_page,
        slot: write_offset,
        dtype,
    })
}
