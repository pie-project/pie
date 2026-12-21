//! The host's cores over a value's elements or rows. A forward computes a
//! value an element (a product, a tap's sum) or a row (a query's attention)
//! at a time, each on its own: run in contiguous runs over the cores, every
//! element is what one thread computes alone, so the split changes no bit.

use rayon::prelude::*;

/// The multiply-adds a run is worth handing another core: below, the hand-off
/// costs more than the work.
const RUN_WORK: usize = 1 << 15;

/// Elements (or rows) a run takes, each `work` multiply-adds.
fn run_of(work: usize) -> usize {
    (RUN_WORK / work.max(1)).max(1)
}

/// Fills each element of `out` by `fill(at, element)`, `work` multiply-adds
/// an element.
pub(super) fn each<T: Send>(out: &mut [T], work: usize, fill: impl Fn(usize, &mut T) + Sync) {
    let run = run_of(work);
    if out.len() <= run {
        out.iter_mut().enumerate().for_each(|(at, o)| fill(at, o));
        return;
    }
    out.par_iter_mut()
        .enumerate()
        .with_min_len(run)
        .for_each(|(at, o)| fill(at, o));
}

/// Fills each `width`-wide row of `out` by `fill(scratch, r, row)`, `work`
/// multiply-adds a row, each thread's runs over a `scratch` of its own.
pub(super) fn rows<T: Send, S>(
    out: &mut [T],
    width: usize,
    work: usize,
    scratch: impl Fn() -> S + Sync + Send,
    fill: impl Fn(&mut S, usize, &mut [T]) + Sync + Send,
) {
    let width = width.max(1);
    let run = run_of(work);
    if out.len() / width <= run {
        let mut s = scratch();
        (out.chunks_mut(width).enumerate()).for_each(|(r, row)| fill(&mut s, r, row));
        return;
    }
    out.par_chunks_mut(width)
        .enumerate()
        .with_min_len(run)
        .for_each_init(scratch, |s, (r, row)| fill(s, r, row));
}

/// Fills each row of `a` (`a_width` wide) beside its row of `b` (`b_width`
/// wide) by `fill(r, a_row, b_row)`, `work` multiply-adds a row; the first
/// row refused (by its index) refuses the whole.
pub(super) fn try_rows2(
    a: &mut [f32],
    a_width: usize,
    b: &mut [f32],
    b_width: usize,
    work: usize,
    fill: impl Fn(usize, &mut [f32], &mut [f32]) -> Result<(), String> + Sync,
) -> Result<(), String> {
    let (a_width, b_width) = (a_width.max(1), b_width.max(1));
    let run = run_of(work);
    if a.len() / a_width <= run {
        return (a.chunks_mut(a_width).zip(b.chunks_mut(b_width)))
            .enumerate()
            .try_for_each(|(r, (a, b))| fill(r, a, b));
    }
    let refused: Vec<(usize, String)> = (a.par_chunks_mut(a_width))
        .zip(b.par_chunks_mut(b_width))
        .enumerate()
        .with_min_len(run)
        .filter_map(|(r, (a, b))| fill(r, a, b).err().map(|why| (r, why)))
        .collect();
    match refused.into_iter().min_by_key(|(r, _)| *r) {
        Some((_, why)) => Err(why),
        None => Ok(()),
    }
}
