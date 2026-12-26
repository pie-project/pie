//! What a value's rows are read by, found from the value alone: its row axis
//! and the rows it is on ([`Value::cond`]). A `.poem` is written for one
//! request; which rows of a fire are that request's, in what order they lie
//! and where each is kept are asked for here, and nowhere by the author.

use super::*;
use crate::forward::Input;
use crate::ops::attn::PagedOpts;

/// The rows of a request an attention over them reads together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Within {
    /// All of the request's on the arm the value is on.
    Request,
    /// A stream's own alone (one picture of several a request brings).
    Stream,
    /// A picture's whole run of stills, its tiles together.
    Run,
}

/// Rows a state keeps, as an attention reads them: the cache and how wide a
/// row of it is. No op but an attention takes them: they are not the rows a
/// fire computes.
#[derive(Clone, Copy, Debug)]
pub struct Kept {
    pub cache: ValueId,
    pub width: u64,
}

/// The rows `of` is on, as the tables are asked for them.
fn rows_of(of: &Value, what: &str) -> Input {
    assert!(
        of.rows() == Dim::Tokens,
        "`{what}` reads the rows of a request, not {:?}",
        of.rows()
    );
    Input::of(of)
}

/// `t`, one row a lane, at each row `to` is of that lane.
pub fn expand(t: &Value, to: &Input) -> Value {
    assert!(
        t.rows() == Dim::Lanes,
        "`expand_as` gives each row its lane's one value, and this has {:?}",
        t.rows()
    );
    gather::gather_rows(t, &to.request_of_token())
}

/// `t` at `x`'s rows: itself where it has them already, its lane's one row
/// at each where it has one a lane.
pub fn expand_as(t: &Value, x: &Value) -> Value {
    if t.rows() == x.rows() {
        return t.clone();
    }
    expand(t, &rows_of(x, "expand_as"))
}

/// `x` and `y` as an op reads them beside each other: one of a row a lane at
/// the other's rows.
pub(crate) fn beside(x: &Value, y: &Value) -> (Value, Value) {
    let first = |v: &Value| match v.ty() {
        Ty::Tensor { shape, .. } => shape.first().copied(),
        Ty::Struct(_) => None,
    };
    match (first(x), first(y)) {
        (Some(Dim::Lanes), Some(Dim::Tokens)) => (expand_as(x, y), y.clone()),
        (Some(Dim::Tokens), Some(Dim::Lanes)) => (x.clone(), expand_as(y, x)),
        _ => (x.clone(), y.clone()),
    }
}

/// `x` beside a row `n` times as wide, each column of it beside `n` in turn:
/// a head's own number beside the head's channels (`a a b b`).
pub fn spread(x: &Value, n: u32) -> Value {
    assert!(
        x.rec().is_pattern() || !matches!(x.rows(), Dim::Const(_)),
        "`spread` reads a row's columns each beside {n} of another's; a weight's row is `tiled`"
    );
    x.widened(n)
}

/// `x`, a weight's row, beside a row `n` times as wide, over and over: a
/// head's channels beside each head (`a b a b`).
pub fn tiled(x: &Value, n: u32) -> Value {
    assert!(
        x.rec().is_pattern()
            || matches!(x.shape(), [Dim::Const(_)] | [Dim::Const(1), Dim::Const(_)]),
        "`tiled` reads a weight's row over and over, not {:?}: a value's columns are `spread`",
        x.ty()
    );
    x.widened(n)
}

/// Whether every row of `x`'s and `y`'s lanes is read out, so that a lane's
/// token rows and the rows read out are the same ones: a lane that drafts
/// reads out each row it brings, the row the head drafts after.
pub(crate) fn read_whole(x: &Value, y: &Value) -> bool {
    let drafts = x.rec().guard_of(&crate::fact::drafts());
    x.cond().implies(&drafts) || y.cond().implies(&drafts)
}

/// The rows of `x` its request asks to be read out.
pub fn read(x: &Value) -> Value {
    let rows = rows_of(x, "read").readout_rows();
    gather::gather_rows(x, &rows)
}

/// One row a lane of `x`'s, pooled over the lane's.
pub fn pool(x: &Value, pooling: Pooling) -> Value {
    let rows = rows_of(x, "pool");
    let packed = gather::pack_rows(x, &rows.row_permutation());
    gather::segment_pool(&packed, &rows.lane_indptr(), pooling)
}

/// `x` with the pictures' rows of `src` where their request placed them.
pub fn place(x: &Value, src: &Value) -> Value {
    assert!(
        src.rows().axis() == Some(poem_ir::RowAxis::Patches),
        "`place` lands a picture's rows, not {:?}",
        src.rows()
    );
    gather::scatter_live_rows(src, &rows_of(x, "place").patch_routes(), x)
}

/// At each row of `to`, how many rows of `of` its request has.
pub fn count(of: &Input, to: &Input) -> Value {
    gather::group_rows(
        &of.group_indptr(),
        &to.group_of_lane(),
        &to.request_of_token(),
    )
}

/// At each row of `to`, the first of `x`'s rows its request has; zeros where
/// it has none.
pub fn first(x: &Value, to: &Input) -> Value {
    let rows = rows_of(x, "first");
    let packed = gather::pack_rows(x, &rows.row_permutation());
    gather::group_first(
        &packed,
        &rows.group_indptr(),
        &to.group_of_lane(),
        &to.request_of_token(),
    )
}

/// How an attention's rows of one side lie: as they are, or packed by
/// request, and each request's (or stream's) bounds.
struct Side {
    perm: Option<Value>,
    bounds: Value,
}

impl Side {
    fn of(x: &Value, within: Within, grid: Option<&Value>) -> Side {
        let rows = Input::of(x);
        match (x.rows(), grid) {
            (Dim::Tokens, _) => Side {
                perm: Some(rows.row_permutation()),
                bounds: match within {
                    Within::Stream => rows.lane_indptr(),
                    Within::Request | Within::Run => rows.group_indptr(),
                },
            },
            (axis, Some(grid)) if axis.axis() == Some(poem_ir::RowAxis::Voxels) => Side {
                perm: None,
                bounds: rows.group_indptr_at(grid),
            },
            (axis, _) => panic!(
                "an attention reads a request's rows, a picture's patches, or a clip's voxels at \
                 their `grid`, not {axis:?}"
            ),
        }
    }

    fn packed(&self, x: &Value) -> Value {
        match &self.perm {
            Some(perm) => gather::pack_rows(x, perm),
            None => x.clone(),
        }
    }
}

/// Each row of `q` over the rows of `k` and `v` its request holds (or, by
/// `within`, its stream's or its picture's run's), as `mask` narrows them.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    q: &Value,
    k: &Value,
    v: &Value,
    head_dim: u32,
    sm_scale: f32,
    within: Within,
    mask: Option<RaggedMask>,
    grid: Option<&Value>,
) -> anyhow::Result<Value> {
    anyhow::ensure!(
        k.rows() == v.rows() && k.cond().equivalent(&v.cond()),
        "the keys are on other rows than the values: {:?} and {:?}",
        k.cond(),
        v.cond()
    );
    if q.rows() == Dim::Patches {
        anyhow::ensure!(
            k.rows() == Dim::Patches && mask.is_none() && within != Within::Stream,
            "a picture's patches read one another, unmasked"
        );
        let rows = Input::of(q);
        let bounds = match within {
            Within::Run => rows.run_segments(),
            _ => rows.patch_segments(),
        };
        return Ok(attn::dense(q, k, v, &bounds, head_dim, sm_scale));
    }
    anyhow::ensure!(
        within != Within::Run,
        "only a picture's patches lie in a run"
    );
    let own = Side::of(q, within, grid);
    let kept = Side::of(k, within, grid);
    let (pq, pk, pv) = (own.packed(q), kept.packed(k), kept.packed(v));
    let mask = mask.unwrap_or(match within {
        Within::Stream => RaggedMask::None,
        _ => RaggedMask::GroupBlockDiagonal,
    });
    let o = attn::ragged(
        &pq,
        &pk,
        &pv,
        &own.bounds,
        &kept.bounds,
        head_dim,
        sm_scale,
        mask,
    )?;
    Ok(match &own.perm {
        Some(perm) => gather::unpack_rows(&o, perm),
        None => o,
    })
}

/// What an attention over kept rows reads of its request beside them.
#[derive(Clone, Copy, Debug, Default)]
pub struct Reads {
    /// The mask the request states.
    pub masked: bool,
    /// Where each row's picture ends: a row reads on to it.
    pub pictures: bool,
}

/// The heads of a row `width` wide.
fn heads(of: &str, width: u64, head_dim: u32) -> anyhow::Result<u32> {
    anyhow::ensure!(
        head_dim > 0 && width > 0 && width.is_multiple_of(u64::from(head_dim)),
        "{of} is {width} wide, not a whole number of {head_dim}-wide heads"
    );
    Ok((width / u64::from(head_dim)) as u32)
}

/// Each row of `q` over the rows `keys` keeps of its sequence.
pub fn attention_kept(
    q: &Value,
    keys: Kept,
    head_dim: u32,
    sm_scale: f32,
    reads: Reads,
    opts: PagedOpts<'_>,
) -> anyhow::Result<(Value, Option<Value>)> {
    let q_heads = heads("q", q.width(), head_dim)?;
    let kv_heads = heads("a kept row", keys.width, head_dim)?;
    let rows = rows_of(q, "attention");
    let mask = reads.masked.then(|| rows.whole_mask());
    let ends = reads.pictures.then(|| rows.picture_ends());
    let plan = attn::plan(&rows, q_heads, kv_heads, head_dim, opts.window);
    let opts = PagedOpts {
        mask: mask.as_ref(),
        ceiling: opts.ceiling.or(ends.as_ref()),
        ..opts
    };
    attn::paged(q, &plan, keys.cache, head_dim, kv_heads, sm_scale, opts)
}

/// Adds the mass `q`'s rows put on the keys `keys` keeps to the lane's
/// scores ([`attn::capture_scores`]).
pub fn capture(q: &Value, keys: Kept, head_dim: u32, sm_scale: f32, observe: u32) {
    let count = |of, width| heads(of, width, head_dim).unwrap_or_else(|why| panic!("{why}"));
    attn::capture_scores(
        q,
        &rows_of(q, "capture"),
        keys.cache,
        count("q", q.width()),
        count("a kept row", keys.width),
        head_dim,
        sm_scale,
        observe,
    );
}
