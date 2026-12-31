//! Row movement (`gather.rows`, `scatter_rows`, `scatter_live_rows`,
//! `pack_rows`, `unpack_rows`, `pool_rows`, `segment_pool`, `merge_rows`, `select`,
//! `split_rows`, `split_qkv`, `split_q_gate`, `rs_copy`) from
//! `kernels/gather/rows.slang`. The movers copy 32-bit words: a bf16 row is
//! half as many words as values (so an even width), an f32 or i32 row one
//! word a value.

use dtype::Dtype;

use crate::kernels_slang::encode::{
    Arg, ArgValue, Ctx, Fire, Grid, dtype_dispatch, elementwise_rows, head_grid, nonzero, refuse,
    stated,
};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::ssm::RowSpan;
use crate::kernels_slang::tensor::{Placed, Tensor};

const ROWS: &str = "gather/rows.slang";

/// The workgroup width every instantiation is built at.
const GROUP: u32 = 256;

/// The words a `width`-wide row of `dtype` spans.
/// `width` elements of `dtype` as the 4-byte words a row move moves: their
/// bits, whatever they mean. A packed element (under a byte, or a block's)
/// is refused, and so is a run of whole elements that is not whole words.
fn words(op: &'static str, what: &str, dtype: Dtype, width: u32) -> Result<u32, Error> {
    let bits = match dtype.elem().map(|_| dtype.bits()) {
        Some(bits @ (8 | 16 | 32 | 64)) => bits,
        _ => return Err(Error::DtypeUnsupported { op, dtype }),
    };
    let bytes = u64::from(width) * bits / 8;
    if !bytes.is_multiple_of(4) {
        return Err(refuse(
            op,
            format!("the {what} is {width} wide, and a {dtype} row moves as whole words"),
        ));
    }
    u32::try_from(bytes / 4).map_err(|_| refuse(op, format!("the {what} is past a u32 of words")))
}

fn grid(op: &'static str, words: u32, rows: u32) -> Result<Grid, Error> {
    Ok(Grid::of(elementwise_rows(op, words, rows)?, [GROUP, 1, 1]))
}

/// `bytes` copied from word `src_at` of `src` to word `dst_at` of `dst`,
/// whole words. Both are bound whole, so a copy binds one group a pair of
/// buffers wherever its run lies; a run past either is refused.
pub fn copy_words(
    ctx: &Ctx<'_>,
    src: Tensor,
    src_at: u32,
    dst: Tensor,
    dst_at: u32,
    bytes: u64,
) -> Result<(), Error> {
    const OP: &str = "gather.rs_copy";
    if bytes == 0 {
        return Ok(());
    }
    if !bytes.is_multiple_of(4) {
        return Err(refuse(
            OP,
            format!("{bytes} bytes is not a whole number of 32-bit words"),
        ));
    }
    let words = u32::try_from(bytes / 4).map_err(|_| {
        refuse(
            OP,
            format!("{bytes} bytes is more than one launch addresses"),
        )
    })?;
    for (what, t, at) in [("source", src, src_at), ("destination", dst, dst_at)] {
        let held = u64::from(t.rows) * u64::from(t.width);
        if u64::from(at) + u64::from(words) > held {
            return Err(refuse(
                OP,
                format!(
                    "the run's words {at}..{} pass the {held} words of its {what}",
                    u64::from(at) + u64::from(words)
                ),
            ));
        }
    }
    ctx.fire(
        Fire::at(ROWS, "gather_rows_copy_words").threads([words, 1, 1], [GROUP, 1, 1]),
        &[
            src.arg(),
            dst.arg_mut(),
            stated(OP, words)?.arg(),
            src_at.arg(),
            dst_at.arg(),
        ],
    )
}

/// The tables of runs a [`copy_runs`] dispatch takes, by their runs
/// (`PIE_RUNS`, `kernels/gather/rows.slang`), each its own kernel: a fire
/// lays the smallest that holds what its rung can move, so a decode's copy
/// stages a few hundred bytes, not a prompt's table. The second of a table is
/// for rows of an odd count of 16-bit values.
pub const COPY_RUNS: [(usize, [&str; 2]); 3] = [
    (
        16,
        [
            "gather_rows_copy_runs_16_words",
            "gather_rows_copy_runs_16_halves",
        ],
    ),
    (
        128,
        [
            "gather_rows_copy_runs_128_words",
            "gather_rows_copy_runs_128_halves",
        ],
    ),
    (
        1024,
        [
            "gather_rows_copy_runs_1024_words",
            "gather_rows_copy_runs_1024_halves",
        ],
    ),
];

/// The table (its runs and its kernels) and the dispatches a copy of at most
/// `most` runs takes: the smallest table that holds them, else the largest
/// as many times as they take.
#[must_use]
pub fn copy_runs_plan(most: usize) -> (usize, [&'static str; 2], usize) {
    let (runs, entries) = COPY_RUNS
        .iter()
        .copied()
        .find(|&(runs, _)| runs >= most)
        .unwrap_or(COPY_RUNS[COPY_RUNS.len() - 1]);
    (runs, entries, most.div_ceil(runs).max(1))
}

/// The runs a copy's dispatches are laid for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Laid {
    /// The most a fire of its rung may move, whatever this one does: a fire
    /// replays the commands another recorded.
    Most(usize),
    /// The fire's own, of the most its rung may move: no fire replays it.
    Own(usize),
}

impl Laid {
    /// The tables a fire may take: its own runs past the second's take it as
    /// many times as they fill it, not the largest, for a table lies whole in
    /// a fire's uniforms, however few of its rows are runs.
    fn tables(self) -> &'static [(usize, [&'static str; 2])] {
        match self {
            Laid::Most(_) => &COPY_RUNS,
            Laid::Own(_) => &COPY_RUNS[..2],
        }
    }

    /// The table and the dispatches a copy of `runs` runs takes.
    fn plan(self, runs: usize) -> (usize, [&'static str; 2], usize) {
        match self {
            Laid::Most(most) => copy_runs_plan(most),
            Laid::Own(_) => {
                let widest = self.tables()[self.tables().len() - 1].0;
                let (table, entries, _) = copy_runs_plan(runs.min(widest));
                (table, entries, runs.div_ceil(table))
            }
        }
    }

    fn most(self) -> usize {
        let (Laid::Most(most) | Laid::Own(most)) = self;
        most
    }
}

/// Where a run of [`copy_runs`] reads or writes: a segment of the state
/// pool, or one of the two arena buffers the dispatch binds whole.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Space {
    Segment(u32),
    ArenaA,
    ArenaB,
}

impl Space {
    fn code(self) -> u32 {
        match self {
            Space::Segment(segment) => segment,
            Space::ArenaA => 4,
            Space::ArenaB => 5,
        }
    }
}

/// One run of [`copy_runs`]: `halves` 16-bit values from value `from` of one
/// space to value `to` of another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyRun {
    pub from: (Space, u64),
    pub to: (Space, u64),
    pub halves: u64,
}

impl CopyRun {
    /// The run as a grid row of the table reads it: in words, or in 16-bit
    /// values where `halves`.
    fn row(&self, op: &'static str, halves: bool) -> Result<[ArgValue; 4], Error> {
        let whole = [self.from.1, self.to.1, self.halves];
        let word = |at: u64| u32::try_from(at / 2).ok();
        let (Some(from), Some(to), Ok(count), true) = (
            word(self.from.1),
            word(self.to.1),
            u32::try_from(self.halves),
            halves || whole.iter().all(|at| at.is_multiple_of(2)),
        ) else {
            return Err(refuse(
                op,
                format!("{self:?} lies past what a run counts, or in no whole words"),
            ));
        };
        let space = |(space, at): (Space, u64)| space.code() | u32::from(at % 2 == 1) << 8;
        Ok([
            (space(self.from) << 16 | space(self.to)).arg(),
            from.arg(),
            to.arg(),
            (if halves { count } else { count / 2 }).arg(),
        ])
    }

    /// The words it lands in.
    fn words(&self) -> u32 {
        u32::try_from((self.halves + self.to.1 % 2).div_ceil(2)).unwrap_or(u32::MAX)
    }
}

/// The 16-bit values of a run one grid row moves, a word an invocation: what
/// an axis launches ([`crate::run::GROUPS_AN_AXIS`]), but the word more of a
/// run that starts inside one.
const LONGEST_RUN: u64 = 2 * (crate::run::GROUPS_AN_AXIS as u64 * GROUP as u64 - 1);

/// `runs`, each past [`LONGEST_RUN`] as several.
fn cut(runs: &[CopyRun]) -> Vec<CopyRun> {
    let mut cut = Vec::with_capacity(runs.len());
    for run in runs {
        let mut at = 0;
        loop {
            let halves = (run.halves - at).min(LONGEST_RUN);
            cut.push(CopyRun {
                from: (run.from.0, run.from.1 + at),
                to: (run.to.0, run.to.1 + at),
                halves,
            });
            at += halves;
            if at >= run.halves {
                break;
            }
        }
    }
    cut
}

/// `runs` moved between the state pool's segments (`pool`) and two arena
/// buffers bound whole (`arena_a`, `arena_b`), in the dispatches `laid` takes
/// ([`Laid`]). Laid for the most a rung moves, a dispatch past the runs moves
/// none: the runs and their count are the dispatches' fired scalars, so the
/// commands are the same however many runs a fire moves and wherever they
/// lie. `halves` where the rows moved are of an odd count of 16-bit values,
/// whose runs start and end inside words. More runs than the most of `laid`
/// is refused by name.
pub fn copy_runs(
    ctx: &Ctx<'_>,
    arena_a: Tensor,
    arena_b: Tensor,
    pool: crate::kernels_slang::Segments,
    runs: &[CopyRun],
    laid: Laid,
    halves: bool,
) -> Result<(), Error> {
    const OP: &str = "gather.rs_copy_runs";
    let form = |entries: [&'static str; 2]| entries[usize::from(halves)];
    // A naming walk names every table width a fire's plan may take, so the
    // load builds them all: a fire of another rung or lane count picks
    // another, after ready.
    let (rung_table, _, rung_dispatches) = copy_runs_plan(laid.most());
    if let Some(names) = ctx.naming() {
        let widths: Vec<Fire> = (laid.tables().iter())
            .map(|&(_, entries)| Fire::at(ROWS, form(entries)))
            .collect();
        for _ in 0..rung_dispatches {
            names.either(&widths, &[arena_a.arg_mut(), arena_b.arg_mut()])?;
        }
        return Ok(());
    }
    let fire = |table: usize, entry: &'static str, chunk: &[CopyRun]| -> Result<(), Error> {
        let longest = chunk.iter().map(CopyRun::words).max().unwrap_or(0).max(1);
        let count = u32::try_from(chunk.len()).unwrap_or(u32::MAX);
        let mut args = vec![arena_a.arg_mut(), arena_b.arg_mut()];
        args.extend(pool.args(true));
        args.extend([count.arg(), 0u32.arg(), 0u32.arg(), 0u32.arg()]);
        for run in chunk {
            args.extend(run.row(OP, halves)?);
        }
        // The table's rows past the fire's runs, zero, as one argument.
        let unused = u32::try_from((table - chunk.len()) * 4).unwrap_or(u32::MAX);
        if unused > 0 {
            args.push(ArgValue::Zeros(unused));
        }
        ctx.fire(
            Fire::at(ROWS, entry).threads([longest, count.max(1), 1], [GROUP, 1, 1]),
            &args,
        )
        .map_err(|why| match why {
            Error::Backend { detail, .. } => Error::Backend { op: OP, detail },
            other => other,
        })
    };
    // A bind walk binds each of them too: the next fire's runs take another.
    if ctx.binds_only() {
        for &(table, entries) in laid.tables() {
            fire(table, form(entries), &[])?;
        }
        return Ok(());
    }
    let runs = &cut(runs)[..];
    if runs.len() > rung_dispatches.saturating_mul(rung_table) {
        return Err(refuse(
            OP,
            format!(
                "{} runs, past the {} the fire's rung states for its recurrent copy",
                runs.len(),
                laid.most()
            ),
        ));
    }
    let (table, entries, dispatches) = laid.plan(runs.len());
    for at in 0..dispatches {
        let chunk = runs
            .get(at * table..)
            .map_or(&[][..], |rest| &rest[..rest.len().min(table)]);
        fire(table, form(entries), chunk)?;
    }
    Ok(())
}

/// Rows a mover binds from `lead` elements before their first value: their
/// value bound whole ([`crate::run::Run::led`]), or a half of another window in
/// the word the binding starts at ([`crate::run::Run::halves`]). `rows` counts
/// the rows moved alone.
#[derive(Clone, Copy, Debug)]
pub struct Led {
    pub rows: Tensor,
    pub lead: u32,
}

impl From<Tensor> for Led {
    fn from(rows: Tensor) -> Led {
        Led { rows, lead: 0 }
    }
}

impl From<(Tensor, u32)> for Led {
    fn from((rows, lead): (Tensor, u32)) -> Led {
        Led { rows, lead }
    }
}

/// The row of what `of` binds its first is, for a move of whole words.
fn first_row(op: &'static str, of: Led) -> Result<u32, Error> {
    let width = of.rows.width.max(1);
    if !of.lead.is_multiple_of(width) {
        return Err(refuse(
            op,
            format!(
                "{} values before {width}-wide rows that move by whole words",
                of.lead
            ),
        ));
    }
    Ok(of.lead / width)
}

/// [`first_row`] of every one of `parts`, which a launch steps to as one.
fn one_first_row(op: &'static str, parts: &[Led]) -> Result<u32, Error> {
    // (rows of no width lie at any)
    let mut first = None;
    for part in parts.iter().filter(|part| part.rows.width > 0) {
        let own = first_row(op, *part)?;
        if *first.get_or_insert(own) != own {
            return Err(refuse(
                op,
                "its rows start at different rows of their values",
            ));
        }
    }
    Ok(first.unwrap_or(0))
}

/// The launch of a kernel that lands `values` 16-bit values a word an
/// invocation: a word more where they start inside one, on every launch, as a
/// recording serves rows that start either way.
fn by_halves(op: &'static str, values: u64) -> Result<Grid, Error> {
    let lanes = u32::try_from(values / 2 + 1).map_err(|_| {
        refuse(
            op,
            format!("{values} values is more than one launch addresses"),
        )
    })?;
    Ok(crate::kernels_slang::encode::flat_grid(lanes))
}

/// Rows moved between the fire-wide rectangle and a compacted one by an i32
/// row map: `read` and `written` are those two, one way or the other.
fn move_rows(
    ctx: &Ctx<'_>,
    op: &'static str,
    entry: &'static str,
    wide: Tensor,
    tight: Led,
    index: Led,
    (read, written): (Tensor, Tensor),
) -> Result<(), Error> {
    let (from, first) = (tight, first_row(op, index)?);
    let (tight, index) = (tight.rows, index.rows);
    if index.dtype != Dtype::I32 {
        return Err(refuse(
            op,
            format!(
                "the fire rows this copy is handed are {:?}, and it reads an i32 row map",
                index.dtype
            ),
        ));
    }
    if index.rows != tight.rows {
        return Err(refuse(
            op,
            format!("{} rows to move and {} rows named", tight.rows, index.rows),
        ));
    }
    if wide.dtype != tight.dtype || wide.width != tight.width {
        return Err(refuse(
            op,
            format!(
                "the fire-wide rectangle is {} x {:?} and the compacted one {} x {:?}; a row copy \
                 does not reshape",
                wide.width, wide.dtype, tight.width, tight.dtype
            ),
        ));
    }
    let rows = nonzero(op, "rows to move", tight.rows)?;
    let width = nonzero(op, "the width of a row this copy moves", tight.width)?;
    // A gather lands rows of an odd count of 16-bit values flat; a scatter's
    // would share words between its rows.
    if halves(tight.dtype) && width % 2 == 1 && entry == "gather_rows_words" {
        let total = u64::from(rows) * u64::from(width);
        return ctx.fire(
            Fire::at(ROWS, "gather_rows_halves").apply(by_halves(op, total)?),
            &[
                read.arg(),
                written.arg_mut(),
                index.arg(),
                width.arg(),
                rows.arg(),
                from.lead.arg(),
                first.arg(),
            ],
        );
    }
    if first_row(op, from)? != first {
        return Err(refuse(
            op,
            "the rows it moves and those it names start apart",
        ));
    }
    let pitch = words(op, "row this copy moves", tight.dtype, width)?;
    ctx.fire(
        Fire::at(ROWS, entry).apply(grid(op, pitch, rows)?),
        &[
            read.arg(),
            written.arg_mut(),
            index.arg(),
            pitch.arg(),
            rows.arg(),
            first.arg(),
        ],
    )
}

/// `tight[i] = wide[index[i]]`.
pub fn gather_rows(
    ctx: &Ctx<'_>,
    wide: Tensor,
    index: impl Into<Led>,
    tight: impl Into<Led>,
) -> Result<(), Error> {
    let tight = tight.into();
    move_rows(
        ctx,
        "gather.rows",
        "gather_rows_words",
        wide,
        tight,
        index.into(),
        (wide, tight.rows),
    )
}

/// `wide[index[i]] = tight[i]`.
pub fn scatter_rows(
    ctx: &Ctx<'_>,
    tight: impl Into<Led>,
    index: impl Into<Led>,
    wide: Tensor,
) -> Result<(), Error> {
    let tight = tight.into();
    move_rows(
        ctx,
        "gather.scatter_rows",
        "gather_rows_scatter_words",
        wide,
        tight,
        index.into(),
        (tight.rows, wide),
    )
}

/// `y[routes[i]] = src[i]`, a negative route dropping its row.
pub fn scatter_live_rows(
    ctx: &Ctx<'_>,
    src: impl Into<Led>,
    routes: impl Into<Led>,
    y: Tensor,
) -> Result<(), Error> {
    let src = src.into();
    move_rows(
        ctx,
        "gather.scatter_live_rows",
        "gather_rows_scatter_live_words",
        y,
        src,
        routes.into(),
        (src.rows, y),
    )
}

fn permutation(op: &'static str, perm: Led, rows: u32) -> Result<Led, Error> {
    let Led { rows: perm, lead } = perm;
    if u64::from(perm.rows) * u64::from(perm.width) < u64::from(rows) {
        return Err(refuse(
            op,
            format!(
                "a {} x {} permutation for {rows} rows",
                perm.rows, perm.width
            ),
        ));
    }
    Ok((Tensor::new(perm.buf, rows, 1, perm.dtype), lead).into())
}

/// `o[i] = x[perm[i]]`.
pub fn pack_rows(
    ctx: &Ctx<'_>,
    x: Tensor,
    perm: impl Into<Led>,
    o: impl Into<Led>,
) -> Result<(), Error> {
    let o = o.into();
    let index = permutation("gather.pack_rows", perm.into(), o.rows.rows)?;
    gather_rows(ctx, x, index, o)
}

/// `o[perm[i]] = x[i]`.
pub fn unpack_rows(
    ctx: &Ctx<'_>,
    x: impl Into<Led>,
    perm: impl Into<Led>,
    o: Tensor,
) -> Result<(), Error> {
    let x = x.into();
    let index = permutation("gather.unpack_rows", perm.into(), x.rows.rows)?;
    scatter_rows(ctx, x, index, o)
}

fn fold_extent(op: &'static str, x: Tensor, side: u32) -> Result<(u32, u32), Error> {
    nonzero(op, "the folding square's side", side)?;
    nonzero(op, "the folded row's width", x.width)?;
    let block = side.checked_mul(side).ok_or_else(|| {
        refuse(
            op,
            format!("a {side}-wide folding square has no row count that fits a u32"),
        )
    })?;
    if x.rows < block {
        return Err(refuse(
            op,
            format!(
                "{} rows do not fill one {side}x{side} fold, and a fold with no whole block would \
                 leave the destination unwritten",
                x.rows
            ),
        ));
    }
    Ok((block, x.rows / block))
}

/// Each `side * side` block of rows averaged into one.
pub fn pool_rows(ctx: &Ctx<'_>, x: Placed, side: u32, y: Placed) -> Result<(), Error> {
    const OP: &str = "gather.pool_rows";
    dtype_dispatch!(OP, x.dtype, { Bf16 => () });
    debug_assert_eq!(y.dtype, x.dtype, "`{OP}` pools into the element it reads");
    let (block, out) = fold_extent(OP, *x, side)?;
    if y.width != x.width {
        return Err(refuse(
            OP,
            format!(
                "the source rows are {} wide and the destination's are {}; a pool folds rows and \
                 never a row",
                x.width, y.width
            ),
        ));
    }
    if y.rows < out {
        return Err(refuse(
            OP,
            format!(
                "{} source rows fold into {out} pooled rows and the destination holds {}",
                x.rows, y.rows
            ),
        ));
    }
    let pitch = words(OP, "folded row", x.dtype, x.width)?;
    ctx.fire(
        Fire::at(ROWS, "gather_rows_pool_bf16").apply(grid(OP, pitch, out)?),
        &[
            x.arg(),
            y.arg_mut(),
            pitch.arg(),
            block.arg(),
            out.arg(),
            x.at.arg(),
            y.at.arg(),
        ],
    )
}

/// One f32 row a lane of `x`'s rows, those the i32 `bounds` (`[lanes, 2]`)
/// states for its seat, `[first, end)`: the first (`pooling` 0), the last (1)
/// or their mean (2); zeros for a lane of none. `window` is `y`'s rows, the
/// first of them the first bounds'.
pub fn segment_pool(
    ctx: &Ctx<'_>,
    x: Tensor,
    bounds: Tensor,
    pooling: u32,
    y: Tensor,
    window: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "gather.segment_pool";
    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => "gather_rows_segment_pool_bf16",
        F32 => "gather_rows_segment_pool_f32",
    });
    if bounds.dtype != Dtype::I32
        || bounds.width != 2
        || y.dtype != Dtype::F32
        || y.width != x.width
    {
        return Err(refuse(
            OP,
            format!(
                "a pair of i32 bounds a lane pools {} columns to as many f32 ones, and these are \
                 {} of {:?} and {} columns of {:?}",
                x.width, bounds.width, bounds.dtype, y.width, y.dtype
            ),
        ));
    }
    let lanes = bounds.rows.min(window.rows);
    nonzero(OP, "lanes", lanes)?;
    ctx.fire(
        Fire::at(ROWS, entry).apply(grid(OP, x.width, lanes)?),
        &[
            x.arg(),
            bounds.arg(),
            y.arg_mut(),
            stated(OP, x.width)?.arg(),
            stated(OP, x.rows)?.arg(),
            lanes.arg(),
            stated(OP, pooling)?.arg(),
            window.row0.arg(),
        ],
    )
}

/// Each `side * side` block of rows concatenated into one: in memory, the
/// rows as they lie, so a flat copy of the whole blocks.
pub fn merge_rows(ctx: &Ctx<'_>, x: Tensor, side: u32, y: Tensor) -> Result<(), Error> {
    const OP: &str = "gather.merge_rows";
    dtype_dispatch!(OP, x.dtype, { Bf16 => () });
    debug_assert_eq!(y.dtype, x.dtype, "`{OP}` merges into the element it reads");
    let (block, out) = fold_extent(OP, x, side)?;
    let merged = block.checked_mul(x.width).ok_or_else(|| {
        refuse(
            OP,
            format!(
                "{block} rows of {} do not concatenate into a row that fits a u32",
                x.width
            ),
        )
    })?;
    if y.width != merged {
        return Err(refuse(
            OP,
            format!(
                "{block} rows of {} concatenate into {merged}, and the destination's rows are {} wide",
                x.width, y.width
            ),
        ));
    }
    if y.rows < out {
        return Err(refuse(
            OP,
            format!(
                "{} source rows fold into {out} merged rows and the destination holds {}",
                x.rows, y.rows
            ),
        ));
    }
    let pitch = words(OP, "merged row", x.dtype, merged)?;
    let total = pitch
        .checked_mul(out)
        .ok_or_else(|| refuse(OP, format!("{out} rows of {pitch} words will not launch")))?;
    ctx.fire(
        Fire::at(ROWS, "gather_rows_copy_words")
            .apply(crate::kernels_slang::encode::flat_grid(total)),
        &[
            x.arg(),
            y.arg_mut(),
            stated(OP, total)?.arg(),
            0u32.arg(),
            0u32.arg(),
        ],
    )
}

/// Contiguous per-row sub-slice `y[row, 0..width] = x[row, offset..offset + width]`.
pub fn slice(
    ctx: &Ctx<'_>,
    x: impl Into<Led>,
    offset: u32,
    width: u32,
    y: impl Into<Led>,
) -> Result<(), Error> {
    const OP: &str = "gather.slice";
    let (from, to) = (x.into(), y.into());
    let (x, y) = (from.rows, to.rows);
    nonzero(OP, "slice width", width)?;
    debug_assert_eq!(
        y.width, width,
        "the sliced output is the width the statement states"
    );
    if offset.checked_add(width).is_none_or(|end| end > x.width) {
        return Err(refuse(
            OP,
            format!(
                "slice {offset}..{} exceeds row width {}",
                u64::from(offset) + u64::from(width),
                x.width
            ),
        ));
    }
    if halves(x.dtype) && (offset % 2 == 1 || width % 2 == 1 || x.width % 2 == 1) {
        return take_halves(ctx, OP, from, offset, to);
    }
    let first = one_first_row(OP, &[from, to])?;
    let slice = words(OP, "slice", x.dtype, width)?;
    let start = words(OP, "slice offset", x.dtype, offset)?;
    let stride = words(OP, "row", x.dtype, x.width)?;
    ctx.fire(
        Fire::at(ROWS, "gather_rows_select_words").apply(grid(OP, slice, y.rows)?),
        &[
            x.arg(),
            y.arg_mut(),
            stride.arg(),
            start.arg(),
            slice.arg(),
            first.arg(),
        ],
    )
}

/// Whether an element of `dtype` is half a word.
fn halves(dtype: Dtype) -> bool {
    dtype.elem().is_some() && dtype.bits() == 16
}

/// The columns of each row of `x` from `offset` on that `y` holds, 16-bit
/// values: what no move of whole words cuts.
fn take_halves(ctx: &Ctx<'_>, op: &'static str, x: Led, offset: u32, y: Led) -> Result<(), Error> {
    let (
        Led {
            rows: x,
            lead: from,
        },
        Led { rows: y, lead },
    ) = (x, y);
    if y.dtype != x.dtype || x.rows < y.rows {
        return Err(refuse(
            op,
            "a cut of a row shares its element and holds no more rows",
        ));
    }
    let total = u64::from(y.rows) * u64::from(y.width);
    if total == 0 {
        return Ok(());
    }
    ctx.fire(
        Fire::at(ROWS, "gather_rows_take_halves").apply(by_halves(op, total)?),
        &[
            x.arg(),
            y.arg_mut(),
            y.rows.arg(),
            y.width.arg(),
            (from + offset).arg(),
            x.width.arg(),
            lead.arg(),
        ],
    )
}

pub fn concat_cols<X: Into<Led> + Copy>(
    ctx: &Ctx<'_>,
    xs: &[X],
    y: impl Into<Led>,
) -> Result<(), Error> {
    const OP: &str = "gather.concat_cols";
    let parts: Vec<Led> = xs.iter().map(|&x| x.into()).collect();
    let xs: Vec<Tensor> = parts.iter().map(|x| x.rows).collect();
    let to = y.into();
    let y = to.rows;
    let total: u32 = xs.iter().map(|x| x.width).sum();
    if total != y.width || xs.iter().any(|x| x.dtype != y.dtype || x.rows < y.rows) {
        return Err(refuse(
            OP,
            "the inputs share the output's element and rows, and their widths sum to its",
        ));
    }
    if y.rows == 0 {
        return Ok(());
    }
    // A 16-bit row of odd width, or a part of one at an odd column, starts
    // or ends mid-word: each part lands value by value, a word of the output
    // (of one row or of two) an invocation, keeping the other part's half.
    let mut odd = y.width % 2 == 1;
    let mut at = 0u32;
    for x in &xs {
        odd |= x.width % 2 == 1 || at % 2 == 1;
        at += x.width;
    }
    if halves(y.dtype) && odd {
        let total = u64::from(y.rows) * u64::from(y.width);
        let mut at = 0u32;
        for Led { rows: x, lead } in parts {
            if x.width > 0 {
                ctx.fire(
                    Fire::at(ROWS, "gather_rows_place_halves").apply(by_halves(OP, total)?),
                    &[
                        x.arg(),
                        y.arg_mut(),
                        y.rows.arg(),
                        y.width.arg(),
                        at.arg(),
                        x.width.arg(),
                        lead.arg(),
                        to.lead.arg(),
                    ],
                )?;
            }
            at += x.width;
        }
        return Ok(());
    }
    let landed = first_row(OP, to)?;
    let stride = words(OP, "output row", y.dtype, y.width)?;
    let mut at = 0u32;
    for part in parts {
        let x = part.rows;
        let width = words(OP, "input row", x.dtype, x.width)?;
        let offset = words(OP, "column offset", y.dtype, at)?;
        if width > 0 {
            ctx.fire(
                Fire::at(ROWS, "gather_rows_place_words").apply(grid(OP, width, y.rows)?),
                &[
                    x.arg(),
                    y.arg_mut(),
                    stride.arg(),
                    offset.arg(),
                    width.arg(),
                    first_row(OP, part)?.arg(),
                    landed.arg(),
                ],
            )?;
        }
        at += x.width;
    }
    Ok(())
}

/// Each row of `x` cut into its first `width` columns and the rest.
pub fn split_rows(
    ctx: &Ctx<'_>,
    x: impl Into<Led>,
    width: u32,
    left: impl Into<Led>,
    right: impl Into<Led>,
) -> Result<(), Error> {
    const OP: &str = "gather.split_rows";
    let (from, near, far) = (x.into(), left.into(), right.into());
    let (x, left, right) = (from.rows, near.rows, far.rows);
    // Either half may be empty, the row it cuts not.
    nonzero(OP, "the row this cut halves", x.width)?;
    debug_assert_eq!(
        left.width, width,
        "the left half is the width this cut states"
    );
    if left.width.saturating_add(right.width) != x.width {
        return Err(refuse(
            OP,
            format!(
                "the halves {} + {} do not cover the {}-wide packed row",
                left.width, right.width, x.width
            ),
        ));
    }
    if halves(x.dtype) && (left.width % 2 == 1 || right.width % 2 == 1) {
        take_halves(ctx, OP, from, 0, near)?;
        return take_halves(ctx, OP, from, width, far);
    }
    let first = one_first_row(OP, &[from, near, far])?;
    let lw = words(OP, "left half", x.dtype, left.width)?;
    let rw = words(OP, "right half", x.dtype, right.width)?;
    ctx.fire(
        Fire::at(ROWS, "gather_rows_split_words").apply(grid(OP, lw + rw, x.rows)?),
        &[
            x.arg(),
            left.arg_mut(),
            right.arg_mut(),
            lw.arg(),
            rw.arg(),
            first.arg(),
        ],
    )
}

/// A packed `q | k | v` row cut into its three parts.
pub fn split_qkv(
    ctx: &Ctx<'_>,
    packed: impl Into<Led>,
    q_width: u32,
    kv_width: u32,
    q: impl Into<Led>,
    k: impl Into<Led>,
    v: impl Into<Led>,
) -> Result<(), Error> {
    const OP: &str = "gather.split_qkv";
    let parts = [packed.into(), q.into(), k.into(), v.into()];
    let first = one_first_row(OP, &parts)?;
    let [packed, q, k, v] = parts.map(|part| part.rows);
    dtype_dispatch!(OP, packed.dtype, { Bf16 => () });
    if q_width.saturating_add(kv_width.saturating_mul(2)) != packed.width {
        return Err(refuse(
            OP,
            format!(
                "the {}-wide packed row is not q {q_width} + 2 x kv {kv_width}",
                packed.width
            ),
        ));
    }
    let qw = words(OP, "q part", packed.dtype, q_width)?;
    let kvw = words(OP, "kv part", packed.dtype, kv_width)?;
    ctx.fire(
        Fire::at(ROWS, "gather_rows_split_qkv_words").apply(grid(OP, qw + 2 * kvw, packed.rows)?),
        &[
            packed.arg(),
            q.arg_mut(),
            k.arg_mut(),
            v.arg_mut(),
            qw.arg(),
            kvw.arg(),
            first.arg(),
        ],
    )
}

/// Each `2 * head_dim`-wide head of a packed row cut into its query half and
/// its gate half.
pub fn split_q_gate(
    ctx: &Ctx<'_>,
    packed: impl Into<Led>,
    head_dim: u32,
    q: impl Into<Led>,
    gate: impl Into<Led>,
) -> Result<(), Error> {
    const OP: &str = "gather.split_q_gate";
    let parts = [packed.into(), q.into(), gate.into()];
    let first = one_first_row(OP, &parts)?;
    let [packed, q, gate] = parts.map(|part| part.rows);
    dtype_dispatch!(OP, packed.dtype, { Bf16 => () });
    nonzero(OP, "the head width this cut walks", head_dim)?;
    if q.width == 0 || !q.width.is_multiple_of(head_dim) {
        return Err(refuse(
            OP,
            format!(
                "the {}-wide query half does not divide by the stated head width {head_dim}",
                q.width
            ),
        ));
    }
    let head = words(OP, "head", packed.dtype, head_dim)?;
    let packed_words = words(OP, "packed row", packed.dtype, packed.width)?;
    let q_words = words(OP, "query half", packed.dtype, q.width)?;
    let lanes = head_grid(OP, head, q.width / head_dim, packed.rows)?;
    ctx.fire(
        Fire::at(ROWS, "gather_rows_split_q_gate_words").apply(Grid::of(lanes, [GROUP, 1, 1])),
        &[
            packed.arg(),
            q.arg_mut(),
            gate.arg_mut(),
            head.arg(),
            packed_words.arg(),
            q_words.arg(),
            first.arg(),
        ],
    )
}

const TRANSPOSE: &str = "gather/transpose.slang";

/// Each row of `x` (its axes `dims`) with its axes permuted by `perm`, the
/// rows kept, into `y`: up to four axes, by an input stride an output axis,
/// as CUDA lays them; bits unchanged, 16- or 32-bit elements.
pub fn transpose(
    ctx: &Ctx<'_>,
    x: impl Into<Led>,
    dims: &[u32],
    perm: &[u8],
    y: impl Into<Led>,
) -> Result<(), Error> {
    const OP: &str = "gather.transpose";
    let (from, to) = (x.into(), y.into());
    let (x, y) = (from.rows, to.rows);
    let rank = dims.len();
    if rank > 4 || perm.len() != rank {
        return Err(refuse(
            OP,
            format!("{rank} axes, permuted by {perm:?}: up to four, each named once"),
        ));
    }
    let mut named = [false; 4];
    for &p in perm {
        let p = usize::from(p);
        if p >= rank || std::mem::replace(&mut named[p], true) {
            return Err(refuse(
                OP,
                format!("the permutation {perm:?} names an axis twice or one a row has not"),
            ));
        }
    }
    let width: u64 = dims.iter().map(|&d| u64::from(d)).product();
    if width != u64::from(x.width) || x.width != y.width || x.dtype != y.dtype {
        return Err(refuse(
            OP,
            format!(
                "rows of {} and {} elements, axes {dims:?}: one width, one element",
                x.width, y.width
            ),
        ));
    }
    let entry = match x.dtype.elem().map(|_| x.dtype.bits()) {
        Some(16) => "gather_transpose_halves",
        Some(32) => "gather_transpose_words",
        _ => {
            return Err(Error::DtypeUnsupported {
                op: OP,
                dtype: x.dtype,
            });
        }
    };
    if y.rows == 0 {
        return Ok(());
    }
    // The input's strides, row-major; the output's axes and the input
    // stride each takes, the leading ones padded to 1 and 0.
    let mut strides = vec![1u32; rank];
    for a in (0..rank.saturating_sub(1)).rev() {
        strides[a] = strides[a + 1] * dims[a + 1];
    }
    let (mut out_dims, mut out_strides) = ([1u32; 4], [0u32; 4]);
    for (a, &p) in perm.iter().enumerate() {
        out_dims[4 - rank + a] = dims[usize::from(p)];
        out_strides[4 - rank + a] = strides[usize::from(p)];
    }
    let total = u64::from(y.rows) * u64::from(y.width);
    let grid = if entry == "gather_transpose_halves" {
        by_halves(OP, total)?
    } else {
        let lanes = u32::try_from(total).map_err(|_| {
            refuse(
                OP,
                format!("{total} elements is more than one launch addresses"),
            )
        })?;
        crate::kernels_slang::encode::flat_grid(lanes)
    };
    ctx.fire(
        Fire::at(TRANSPOSE, entry).apply(grid),
        &[
            x.arg(),
            y.arg_mut(),
            y.rows.arg(),
            y.width.arg(),
            out_dims[0].arg(),
            out_dims[1].arg(),
            out_dims[2].arg(),
            out_dims[3].arg(),
            out_strides[0].arg(),
            out_strides[1].arg(),
            out_strides[2].arg(),
            out_strides[3].arg(),
            from.lead.arg(),
            to.lead.arg(),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A run longer than an axis launches moves as several, end to end.
    #[test]
    fn a_run_past_one_axis_is_cut() {
        let run = |from, to, halves| CopyRun {
            from: (Space::ArenaA, from),
            to: (Space::Segment(0), to),
            halves,
        };
        let past = LONGEST_RUN + 7;
        assert_eq!(
            cut(&[run(1, 2, 0), run(3, 4, LONGEST_RUN), run(5, 6, past)]),
            [
                run(1, 2, 0),
                run(3, 4, LONGEST_RUN),
                run(5, 6, LONGEST_RUN),
                run(5 + LONGEST_RUN, 6 + LONGEST_RUN, 7),
            ]
        );
    }
}
