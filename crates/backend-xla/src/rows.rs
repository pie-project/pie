//! Values the model text rows by `Tokens` on a readout-rowed path.
//!
//! A few plan builders state their outputs' rows as `Tokens` (or
//! `TokensTimes(k)`) whatever their inputs' rows are (poem's MoE
//! routers and routed matmuls), so an MTP head that runs over `Readouts`
//! rows feeds token-rowed routing tables, expert rows and sums into its
//! readout-rowed residual. A GPU engine never notices: its buffers are sized
//! at the axis ceiling and every kernel counts rows off its leading operand.
//! Here a handle's rows are its axis' rows in this fire, so the shapes
//! disagree. Such a value is found at load (an output rowed by `Tokens` of a
//! node whose row-carrying inputs are all readout-rowed, in node order, so a
//! chain carries through) and its handle is cut to the fire's readout rows
//! (`Run::cut`): `k` of them for `TokensTimes(k)`.

use poem_ir::{Def, Dim, Operands, Trace, Ty, ValueId};

fn lead(trace: &Trace, v: ValueId) -> Option<Dim> {
    match &trace.values.get(v.0 as usize)?.ty {
        Ty::Tensor { shape, .. } => shape.first().copied(),
        Ty::Struct(_) => None,
    }
}

/// Per value: whether it is token-declared and readout-rowed.
#[must_use]
pub fn readout_rowed(trace: &Trace) -> Vec<bool> {
    let mut derived = vec![false; trace.values.len()];
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    for node in &trace.nodes {
        inputs.clear();
        outputs.clear();
        node.op.inputs(&mut inputs);
        node.op.outputs(&mut outputs);
        let mut readouts = false;
        let mut tokens = false;
        for &v in &inputs {
            if matches!(trace.values[v.0 as usize].def, Def::Weight(_)) {
                continue;
            }
            match lead(trace, v) {
                Some(Dim::Readouts) => readouts = true,
                Some(Dim::Tokens | Dim::TokensTimes(_)) if derived[v.0 as usize] => {
                    readouts = true;
                }
                Some(Dim::Const(_)) | None => {}
                Some(_) => tokens = true,
            }
        }
        if !readouts || tokens {
            continue;
        }
        for &v in &outputs {
            if !inputs.contains(&v)
                && matches!(lead(trace, v), Some(Dim::Tokens | Dim::TokensTimes(_)))
            {
                derived[v.0 as usize] = true;
            }
        }
    }
    derived
}

/// A value rowed by `Readouts` that the arena seats, whose handle tells a
/// fire's readout rows.
#[must_use]
pub fn readout_probe(trace: &Trace) -> Option<ValueId> {
    trace
        .values
        .iter()
        .enumerate()
        .find(|(_, decl)| {
            matches!(decl.def, Def::Op(_))
                && matches!(&decl.ty, Ty::Tensor { shape, .. } if shape.first() == Some(&Dim::Readouts))
        })
        .map(|(at, _)| ValueId(at as u32))
}

/// How many rows a readout program seats a value at ([`readout_seats`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeatRows {
    /// The program's readout rows.
    Readouts,
    Fixed(u32),
}

/// A value a readout program seats itself: `(value, rows, width, dtype)`.
pub type Seat = (ValueId, SeatRows, u32, poem_ir::Dtype);

/// The values a readout program seats itself to walk `slice` (its nodes, as
/// [`readout_slice`] gives them): each value the arena seats nowhere
/// (`Placement::Elided`, inside a cover) that a node of the slice running
/// alone reads or writes. A node runs alone where no cover around it is
/// held whole by the slice: the walk does not offer a cover the slice cuts
/// (its kernel would compute nodes past the slice), so its nodes in the
/// slice run one by one, and the values passing between them inside the
/// cover need rows of their own: the slice's own readout rows, or fixed
/// rows (a weight cast inside the cover), each of a fixed width.
///
/// # Errors
///
/// Why the slice cannot so run: a value it reads alone that no node it runs
/// alone makes (only a cover's kernel holds it), or one neither readout
/// rows nor fixed rows of a fixed width.
pub fn readout_seats(
    trace: &Trace,
    placements: &[poem_compiler::arena::Placement],
    slice: &[usize],
) -> Result<Vec<Seat>, String> {
    let mut alone = vec![false; trace.nodes.len()];
    for &at in slice {
        alone[at] = true;
    }
    let marked = alone.clone();
    for cover in &trace.covers {
        let span = cover.span.start as usize..cover.span.end as usize;
        if span.clone().all(|j| marked[j]) {
            alone[span].fill(false);
        }
    }
    let elided = |v: ValueId| {
        matches!(
            placements.get(v.0 as usize),
            Some(poem_compiler::arena::Placement::Elided)
        )
    };
    let mut seats = Vec::new();
    let (mut ins, mut outs) = (Vec::new(), Vec::new());
    for &j in slice.iter().filter(|&&j| alone[j]) {
        ins.clear();
        trace.nodes[j].op.inputs(&mut ins);
        if let Some(v) = ins.iter().find(|&&v| {
            elided(v)
                && !matches!(trace.values[v.0 as usize].def, Def::Op(made) if alone[made as usize])
        }) {
            return Err(format!(
                "node {j} of its readout slice reads value {}, which the arena seats nowhere \
                 and no node the slice runs alone makes: only the kernel of a cover it cuts \
                 holds it",
                v.0
            ));
        }
        outs.clear();
        trace.nodes[j].op.outputs(&mut outs);
        for &v in outs.iter().filter(|&&v| elided(v)) {
            let decl = &trace.values[v.0 as usize];
            let width = |rest: &[Dim]| {
                rest.iter()
                    .try_fold(1u64, |w, d| match d {
                        Dim::Const(n) => w.checked_mul(*n),
                        _ => None,
                    })
                    .and_then(|w| u32::try_from(w).ok())
            };
            // As the compiler's arena lays it: a vector as one row of its
            // width, else rows by its leading axis.
            let seat = match &decl.ty {
                Ty::Tensor { shape, dtype } => match shape.as_slice() {
                    [Dim::Const(n)] => u32::try_from(*n)
                        .ok()
                        .map(|n| (v, SeatRows::Fixed(1), n, *dtype)),
                    [Dim::Readouts, rest @ ..] => {
                        width(rest).map(|w| (v, SeatRows::Readouts, w, *dtype))
                    }
                    [Dim::Const(r), rest @ ..] => u32::try_from(*r)
                        .ok()
                        .zip(width(rest))
                        .map(|(r, w)| (v, SeatRows::Fixed(r), w, *dtype)),
                    _ => None,
                },
                Ty::Struct(_) => None,
            };
            seats.push(seat.ok_or_else(|| {
                format!(
                    "node {j} of its readout slice writes value {}, which the arena seats \
                     nowhere and which is neither readout rows nor fixed rows of a fixed width \
                     ({:?}): the readout program cannot seat it",
                    v.0, decl.ty
                )
            })?);
        }
    }
    Ok(seats)
}

/// The values a readout program reads to land readout output `name` at any
/// rows of a fire: the token-rowed values the output's backward slice over
/// readout-rowed nodes reads (the final hidden rows, for a plain model's
/// logits), with the slice's nodes in order; or why it cannot, when the
/// slice writes a cache (an MTP head's draft, whose attention appends kv).
pub fn readout_slice(trace: &Trace, name: &str) -> Result<(Vec<ValueId>, Vec<usize>), String> {
    let out = (trace.outputs.iter())
        .find(|o| o.name == name)
        .ok_or_else(|| format!("the trace states no output `{name}`"))?;
    let rowed = |v: ValueId| matches!(lead(trace, v), Some(Dim::Readouts));
    let mut wanted: Vec<ValueId> = vec![out.value];
    let mut slice: Vec<usize> = Vec::new();
    let mut entries: Vec<ValueId> = Vec::new();
    for (at, node) in trace.nodes.iter().enumerate().rev() {
        let mut outs = Vec::new();
        node.op.outputs(&mut outs);
        if !outs.iter().any(|v| wanted.contains(v)) {
            continue;
        }
        if matches!(node.op, poem_ir::Operation::Attn(_)) {
            return Err(format!(
                "output `{name}` is computed by attention over readout rows (node {at}), which \
                 writes the kv cache"
            ));
        }
        slice.push(at);
        let mut ins = Vec::new();
        node.op.inputs(&mut ins);
        for v in ins {
            let def = &trace.values[v.0 as usize].def;
            // A value of fixed rows (a weight cast to f32, a table of
            // weights) the forward made: the readout program makes it again,
            // as it runs no forward to hold it.
            let fixed = matches!(
                &trace.values[v.0 as usize].ty,
                Ty::Tensor { shape, .. } if matches!(shape.first(), None | Some(Dim::Const(_)))
            );
            if rowed(v) || (fixed && matches!(def, Def::Op(_))) {
                if !wanted.contains(&v) {
                    wanted.push(v);
                }
            } else if fixed && matches!(def, Def::Merge(_)) {
                return Err(format!(
                    "output `{name}` reads value {}, of fixed rows, which the forward merges \
                     from its arms and no node of a readout program makes",
                    v.0
                ));
            } else if matches!(def, Def::Op(_) | Def::Merge(_))
                && matches!(lead(trace, v), Some(Dim::Tokens | Dim::TokensTimes(_)))
                && !entries.contains(&v)
            {
                entries.push(v);
            }
        }
    }
    slice.reverse();
    Ok((entries, slice))
}
