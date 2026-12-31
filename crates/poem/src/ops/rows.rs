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
    // (a row routed to one expert is its token's still)
    assert!(
        matches!(of.rows(), Dim::Tokens | Dim::TokensTimes(1)),
        "`{what}` reads the rows of a request, not {:?}",
        of.rows()
    );
    Input::of(of)
}

/// The rows the queries `q` attend as: `q`'s own, or, where it holds the rows
/// read out, the tokens those are. Only a backend that seats a row read out as
/// its token takes them, or a lane that reads out every row it brings.
fn asking(q: &Value, what: &str) -> Input {
    if q.rows() != Dim::Readouts {
        return rows_of(q, what);
    }
    let rows = Input::of(q);
    assert!(
        rows.readout_attention() || read_whole(q, q),
        "`{what}`'s queries are the rows read out, on a backend that attends every row"
    );
    rows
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

/// Learned rows laid past a picture's patches ([`append`]).
pub enum Learned {
    /// `count` rows of a table, from its row `first` on; one row where the
    /// weight is a row.
    Table {
        table: Weight,
        first: u32,
        count: u32,
    },
    /// One row, as the program makes it at any.
    Row(Value),
}

impl Learned {
    fn count(&self) -> u32 {
        match self {
            Learned::Table { count, .. } => *count,
            Learned::Row(_) => 1,
        }
    }

    /// Its row at each of `at`, a row's count past the patches (none: the
    /// first), `before` of them laid ahead of it.
    fn at(&self, at: Option<&Value>, before: u32, y: &Value) -> Value {
        let (table, first, count) = match self {
            Learned::Row(row) => return elemwise::cast(row, Dtype::F32),
            Learned::Table { table, .. } if table.shape.len() == 1 => {
                let row = elemwise::weight_val(y, table);
                return elemwise::add(&elemwise::fill_width(y, y.width() as u32, 0.0), &row);
            }
            Learned::Table {
                table,
                first,
                count,
            } => (table, *first, *count),
        };
        // (its rows in turn past those before it; one alone at every row)
        let at = match at.filter(|_| count > 1) {
            None => elemwise::fill(y, first as f32),
            Some(at) => {
                let number = |n: f32| elemwise::scalar_beside(at, n);
                let own = elemwise::sub(at, &number(before as f32 - first as f32));
                let own = elemwise::max(&own, &number(first as f32));
                elemwise::min(&own, &number((first + count - 1) as f32))
            }
        };
        let ids = elemwise::cast(&at, Dtype::I32);
        let rows = gather::embed(&ids, table, table.shape[0] as u32);
        elemwise::cast(&rows, Dtype::F32)
    }
}

/// `y`, a picture's patches, with `learned` rows past them in order: a
/// vision transformer's registers and class token. Its picture's input then
/// states them, so that a lane of it brings a row for each. The class token
/// laid last is the lane's `pool("last")`.
pub fn append(y: &Value, learned: &[Learned]) -> anyhow::Result<Value> {
    let rows = rows_of(y, "append");
    let r = y.rec();
    let past: u32 = learned.iter().map(Learned::count).sum();
    anyhow::ensure!(past > 0, "`append` is given no row");
    let (patch, patches) = r.picture_past(y.id(), past)?;
    // Which rows are patches, and how many past them each other row stands
    // (the first where there is but one).
    let (at, is_patch) = if let Some(n) = patches {
        let at = elemwise::cast(&rows.positions(), Dtype::F32);
        let at = gather::reshape(&elemwise::add(&at, &elemwise::fill(&at, 0.0)), &[1]);
        let n = elemwise::scalar_beside(&at, n as f32);
        let is_patch = elemwise::lt(&at, &n);
        ((past > 1).then(|| elemwise::sub(&at, &n)), is_patch)
    } else {
        let cells = conv::cells(&rows.token_grid(patch), &rows.positions(), 0);
        let of = gather::split_cols(&cells, &[1; 6]);
        let is_patch = elemwise::ge(&of[4], &elemwise::scalar_beside(&of[4], 1.0));
        let at = (past > 1).then(|| {
            let each = elemwise::mul(&elemwise::mul(&of[3], &of[4]), &of[5]);
            elemwise::sub(&of[0], &expand(&pool(&each, Pooling::First), &rows))
        });
        (at, is_patch)
    };
    let mut lead: Option<Value> = None;
    let mut before = 0;
    for rows in learned {
        let own = rows.at(at.as_ref(), before, y);
        lead = Some(match (lead, &at) {
            (Some(lead), Some(at)) => {
                let from = elemwise::scalar_beside(at, before as f32);
                elemwise::select(&elemwise::ge(at, &from), &own, &lead)
            }
            _ => own,
        });
        before += rows.count();
    }
    let lead = lead.expect("a row is given");
    let y32 = elemwise::cast(y, Dtype::F32);
    Ok(elemwise::cast(
        &elemwise::select(&is_patch, &y32, &lead),
        y.dtype(),
    ))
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

/// Each row of `q` over the rows of `k` and `v` its request (or, by `within`,
/// its stream) holds, by the attention of a tower's: `segments`, bounds
/// another op gives, for rows that lie between them already.
pub fn dense(
    q: &Value,
    k: &Value,
    v: &Value,
    head_dim: u32,
    sm_scale: f32,
    within: Within,
    segments: Option<&Value>,
) -> anyhow::Result<Value> {
    if let Some(bounds) = segments {
        return Ok(attn::dense(q, k, v, bounds, head_dim, sm_scale));
    }
    if q.rows() != Dim::Tokens {
        return attention(q, k, v, head_dim, sm_scale, within, None, None);
    }
    let side = Side::of(q, within, None);
    let (q, k, v) = (side.packed(q), side.packed(k), side.packed(v));
    let o = attn::dense(&q, &k, &v, &side.bounds, head_dim, sm_scale);
    Ok(match &side.perm {
        Some(perm) => gather::unpack_rows(&o, perm),
        None => o,
    })
}

/// Each row of `q` over the latent rows `pages` keeps of its sequence.
#[allow(clippy::too_many_arguments)]
pub fn latent_attention(
    q: &Value,
    q_pe: &Value,
    pages: ValueId,
    heads: u32,
    kv_lora_rank: u32,
    sm_scale: f32,
    window: Option<u32>,
    lse: bool,
    selection: Option<&Value>,
) -> (Value, Option<Value>) {
    let plan = attn::mla_plan(&asking(q, "latent_attention"), heads, kv_lora_rank);
    attn::mla_paged(
        q,
        &plan,
        q_pe,
        pages,
        heads,
        kv_lora_rank,
        sm_scale,
        window,
        lse,
        selection,
    )
}

/// The rows of each lane of `of`, last to first: at each row, the row it
/// changes places with (`ops.gather.rows`), whatever positions the lane
/// states.
pub fn reversed(of: &Input) -> Value {
    let (perm, bounds) = (of.row_permutation(), of.lane_indptr());
    let at = |v: &Value| elemwise::cast(v, Dtype::F32);
    // Each row's own number, a column, packed; a lane's rows count on from its
    // first to its last.
    let packed = elemwise::add(&at(&perm), &elemwise::fill(&perm, 0.0));
    let end = |pooling| expand(&gather::segment_pool(&packed, &bounds, pooling), of);
    let ends = elemwise::add(&end(Pooling::First), &end(Pooling::Last));
    let own = gather::unpack_rows(&packed, &perm);
    elemwise::cast(&elemwise::sub(&ends, &own), Dtype::I32)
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
    let rows = asking(q, "attention");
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
