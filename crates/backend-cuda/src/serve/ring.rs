//! A windowed lane's pages as this card's kernels name and copy them. Which
//! page each of its rows lies on, and what is copied around its fire, is
//! [`poem_exec::fire::rings`]'s.

use poem_exec::fire::rings::{Composed, Page, Run};

use crate::error::{Fault, Result};

/// A lane's pages, each its page id and its address.
pub struct Pages<'a> {
    /// The ring pages of the record the lane writes, [`UNMAPPED`] those of a
    /// piece it does not hold.
    pub ring: &'a [(i32, u64)],
    /// The lane's window-buffer slots.
    pub slots: &'a [(i32, u64)],
    /// The own-row pages it takes.
    pub own: &'a [(i32, u64)],
    /// The null page's id.
    pub null: i32,
}

/// A ring page whose piece the record does not hold: its rows have not
/// reached it, and the piece named in its place is the record's first.
pub const UNMAPPED: (i32, u64) = (-1, 0);

/// Ring page `at` of `rings`: refused where its piece is not mapped, for the
/// first piece's rows lie where it would be read and written.
fn ring_page(rings: &[(i32, u64)], at: u32) -> Result<(i32, u64)> {
    match rings.get(at as usize) {
        Some(&page) if page != UNMAPPED => Ok(page),
        _ => Err(Fault::program(
            "serve::ring",
            format!(
                "a windowed lane's rows lie on ring page {at} of {}, in a piece its record does \
                 not hold",
                rings.len()
            ),
        )),
    }
}

impl Pages<'_> {
    fn at(&self, page: Page) -> Result<(i32, u64)> {
        let past = || Fault::program("serve::ring", format!("a lane holds no {page:?}"));
        match page {
            Page::Null => Ok((self.null, 0)),
            Page::Ring(at) => ring_page(self.ring, at),
            Page::Slot(at) => self.slots.get(at as usize).copied().ok_or_else(past),
            Page::Own(at) => self.own.get(at as usize).copied().ok_or_else(past),
        }
    }

    /// The page ids of `made`'s table.
    pub fn table(&self, made: &Composed) -> Result<Vec<u32>> {
        (made.table.iter())
            .map(|&page| Ok(self.at(page)?.0 as u32))
            .collect()
    }

    /// `runs` as copies of bytes `(to, from, bytes)`, one a plane of a page:
    /// `planes` each a plane's offset into a page and its bytes a row. A ring
    /// page they land on is one of `onto`'s, where given.
    fn copies(
        &self,
        runs: &[Run],
        onto: Option<&[(i32, u64)]>,
        planes: &[(u64, u64)],
        out: &mut Vec<(u64, u64, u64)>,
    ) -> Result<()> {
        for run in runs {
            let (_, from) = self.at(run.from)?;
            let (_, to) = match (run.to, onto) {
                (Page::Ring(at), Some(rings)) => ring_page(rings, at)?,
                (page, _) => self.at(page)?,
            };
            out.extend(planes.iter().map(|&(offset, row_bytes)| {
                let at = offset + u64::from(run.first) * row_bytes;
                (to + at, from + at, u64::from(run.rows) * row_bytes)
            }));
        }
        Ok(())
    }
}

/// A fire's ring work: runs of bytes `(to, from, bytes)`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Work {
    /// Before the fire.
    pub fills: Vec<(u64, u64, u64)>,
    /// The snapshots', landed after the forward and before the fold (which
    /// may write the ring pages they read).
    pub snaps: Vec<(u64, u64, u64)>,
    pub folds: Vec<(u64, u64, u64)>,
}

impl Work {
    /// Adds what `made` copies before the fire.
    pub fn fill(
        &mut self,
        made: &Composed,
        pages: &Pages<'_>,
        planes: &[(u64, u64)],
    ) -> Result<()> {
        pages.copies(&made.fills, None, planes, &mut self.fills)
    }

    /// Adds what `made` copies after it: its snapshots, each onto the ring
    /// pages of its record in `snapshots`, and its fold.
    pub fn fold(
        &mut self,
        made: &Composed,
        pages: &Pages<'_>,
        snapshots: &[Vec<(i32, u64)>],
        planes: &[(u64, u64)],
    ) -> Result<()> {
        for (runs, rings) in made.snapshots.iter().zip(snapshots) {
            pages.copies(runs, Some(rings), planes, &mut self.snaps)?;
        }
        pages.copies(&made.folds, None, planes, &mut self.folds)
    }
}

/// Two lanes that read one pool of rows as separate hypotheses: lanes of
/// one working set (or one record) each telling its own rows apart by a
/// mask of its own (a beam group laid in one shared pool). A window cuts
/// such a pool by its slots, not by each hypothesis's own positions, so its
/// lanes would read too few of their own rows: refused by name until
/// windowed beams lie in a page list a lane. `lanes` is each lane's
/// (working set, record, whether it states a mask).
#[must_use]
pub fn shared_pool(lanes: &[(u64, u32, bool)]) -> Option<(usize, usize)> {
    for (at, &(set, record, masked)) in lanes.iter().enumerate() {
        if !masked {
            continue;
        }
        if let Some(other) = lanes[..at]
            .iter()
            .position(|&(held, named, its)| its && (held == set || named == record))
        {
            return Some((other, at));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hypotheses_sharing_one_pool_of_window_rows_are_found() {
        // A beam group laid in one pool: one working set, a mask a lane.
        assert_eq!(shared_pool(&[(5, 1, true), (5, 2, true)]), Some((0, 1)));
        // Or one record.
        assert_eq!(shared_pool(&[(5, 1, true), (6, 1, true)]), Some((0, 1)));
        // Unmasked lanes of one set (a plain fork), masked lanes of their
        // own sets and records, share no pool.
        assert_eq!(shared_pool(&[(5, 1, false), (5, 1, false)]), None);
        assert_eq!(shared_pool(&[(5, 1, true), (6, 2, true)]), None);
        assert_eq!(shared_pool(&[(5, 1, true), (5, 1, false)]), None);
    }

    #[test]
    fn a_page_on_a_ring_piece_not_held_is_refused() {
        let pages = Pages {
            ring: &[(100, 1000), UNMAPPED],
            slots: &[],
            own: &[(500, 5000)],
            null: 0,
        };
        let made = |page| Composed {
            table: vec![Page::Null, page, Page::Own(0)],
            ..Composed::default()
        };
        assert_eq!(
            pages.table(&made(Page::Ring(0))).expect("ids"),
            [0, 100, 500]
        );
        let why = pages.table(&made(Page::Ring(1))).unwrap_err();
        assert!(why.to_string().contains("ring page 1 of 2"), "{why}");
    }
}
