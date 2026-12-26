use crate::kernels_metal::error::Error;

use crate::kernels_metal::encode::{Arg, Ctx, Fire, Grid, refuse, stated};
use crate::kernels_metal::ssm::{Committed, Paged};
use crate::kernels_metal::tensor::Tensor;

pub fn copy_words(ctx: &Ctx<'_>, src: Tensor, dst: Tensor, bytes: u64) -> Result<(), Error> {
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
    ctx.fire(
        Fire::at("runtime/blit.metal", "rs_copy_words")
            .apply(Grid::of([words, 1, 1], [words.min(256), 1, 1])),
        &[src.arg(), dst.arg_mut(), stated(OP, words)?.arg()],
    )
}

/// The word copies' pipelines: [`copy_words`]'s, [`copy_words_batch`]'s and
/// the page table's ([`extend_paged`], [`scatter_paged`]).
/// Which one a recurrent op launches is its lanes' count of row runs (one
/// copy, or two to four side by side), which no walked fire states in full;
/// they are fixed pipelines ([`super::fixed_pipelines`]).
#[must_use]
pub fn pipelines() -> [Fire; 4] {
    [
        Fire::at("runtime/blit.metal", "rs_copy_words"),
        Fire::at("runtime/blit.metal", "rs_copy_words4"),
        Fire::at("runtime/blit.metal", "rs_extend_paged"),
        Fire::at("runtime/blit.metal", "rs_scatter_paged"),
    ]
}

/// Up to four word copies in one launch, `(src, dst, bytes)` each; the
/// copies must not overlap one another, since they run side by side.
pub fn copy_words_batch(ctx: &Ctx<'_>, copies: &[(Tensor, Tensor, u64)]) -> Result<(), Error> {
    const OP: &str = "gather.rs_copy";
    let copies: Vec<&(Tensor, Tensor, u64)> = copies.iter().filter(|c| c.2 > 0).collect();
    match copies.as_slice() {
        [] => return Ok(()),
        [(src, dst, bytes)] => return copy_words(ctx, *src, *dst, *bytes),
        _ => {}
    }
    if copies.len() > 4 {
        return Err(refuse(
            OP,
            format!("{} copies is more than one launch takes", copies.len()),
        ));
    }
    let mut words = [0u32; 4];
    let mut args = Vec::with_capacity(12);
    for (at, word) in words.iter_mut().enumerate() {
        match copies.get(at) {
            Some((src, dst, bytes)) => {
                if !bytes.is_multiple_of(4) {
                    return Err(refuse(
                        OP,
                        format!("{bytes} bytes is not a whole number of 32-bit words"),
                    ));
                }
                *word = u32::try_from(bytes / 4).map_err(|_| {
                    refuse(
                        OP,
                        format!("{bytes} bytes is more than one launch addresses"),
                    )
                })?;
                args.push(src.arg());
                args.push(dst.arg_mut());
            }
            None => {
                args.push(ctx.absent()?);
                args.push(ctx.absent()?);
            }
        }
    }
    let widest = words.iter().copied().max().unwrap_or(1).max(1);
    args.extend(words.iter().map(|w| w.arg()));
    ctx.fire(
        Fire::at("runtime/blit.metal", "rs_copy_words4").apply(Grid::of(
            [widest, copies.len() as u32, 1],
            [widest.min(256), 1, 1],
        )),
        &args,
    )
}

/// The words of a buffered plane's row, and the launch of `rows` such rows
/// over `lanes` lanes.
fn paged_grid(
    op: &'static str,
    plane: &Paged,
    rows: u32,
    lanes: u32,
) -> Result<(u32, Grid), Error> {
    if !plane.row_bytes.is_multiple_of(4) {
        return Err(refuse(
            op,
            format!(
                "a buffered row of {} bytes is not a whole number of 32-bit words",
                plane.row_bytes
            ),
        ));
    }
    let words = plane.row_bytes / 4;
    Ok((
        words,
        Grid::of([words, rows, lanes], [words.clamp(1, 256), 1, 1]),
    ))
}

/// Lays a plane's extended rows in `ext`: each lane's carried rows from its
/// buffer through the page table, then its own rows of `own`, landed in the
/// buffer too. `rows` is the most extended rows a lane of the window lays.
pub fn extend_paged(
    ctx: &Ctx<'_>,
    own: Tensor,
    ext: Tensor,
    plane: Paged,
    indptr: Tensor,
    committed: &Committed,
    rows: u32,
) -> Result<(), Error> {
    const OP: &str = "rs.extend";
    let lanes = indptr.rows.saturating_sub(1);
    if rows == 0 || lanes == 0 {
        return Ok(());
    }
    let (words, grid) = paged_grid(OP, &plane, rows, lanes)?;
    ctx.fire(
        Fire::at("runtime/blit.metal", "rs_extend_paged").apply(grid),
        &[
            own.arg(),
            ext.arg_mut(),
            plane.slab.arg_mut(),
            plane.pages.arg(),
            plane.page_tokens.arg(),
            plane.page_bytes.arg(),
            words.arg(),
            plane.page_ints.arg(),
            indptr.arg(),
            committed.replay.arg(),
            committed.ext_replay.arg(),
            committed.lane0.arg(),
        ],
    )
}

/// Lands each lane's own rows of `own` in its buffer through the page
/// table. `rows` is the most own rows a lane of the window has.
pub fn scatter_paged(
    ctx: &Ctx<'_>,
    own: Tensor,
    plane: Paged,
    indptr: Tensor,
    committed: &Committed,
    rows: u32,
) -> Result<(), Error> {
    const OP: &str = "rs.scatter";
    let lanes = indptr.rows.saturating_sub(1);
    if rows == 0 || lanes == 0 {
        return Ok(());
    }
    let (words, grid) = paged_grid(OP, &plane, rows, lanes)?;
    ctx.fire(
        Fire::at("runtime/blit.metal", "rs_scatter_paged").apply(grid),
        &[
            own.arg(),
            plane.slab.arg_mut(),
            plane.pages.arg(),
            plane.page_tokens.arg(),
            plane.page_bytes.arg(),
            words.arg(),
            plane.page_ints.arg(),
            indptr.arg(),
            committed.replay.arg(),
            committed.lane0.arg(),
        ],
    )
}
