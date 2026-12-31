//! What each row of a fire is to its lane's memory, worked out once for
//! every engine: which cell it takes there and how the release counts it,
//! the pages its lane reads, the cell its keys are written to, and the rows
//! the fire reads out. Pages are numbers of the pool's, never addresses;
//! what an engine stages of them, and where, is its own.

use std::collections::{HashMap, HashSet};

use super::{Composition, LaneRow};
use crate::store::kv::Geometry;
use crate::store::{Fault, Result};

/// A row's place in its lane's memory, counted from the first row the lane
/// ever kept: what every attention bound reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CacheIndex(pub u32);

/// How the release counts a row: what the rotary ops turn it by, and nothing
/// bounds a read with. A lane states it, or it is its cache index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Position(pub u32);

/// How the release counts a row beside pictures, along time, height and
/// width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Triple(pub [i32; 3]);

/// Where a row's keys are written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Cell {
    /// Nowhere: a padding row, or a lane that keeps nothing.
    Nowhere,
    At {
        page: u32,
        offset: u32,
    },
    /// Its offset known, its page the device's to say once an earlier pass has
    /// run there.
    Device {
        offset: u32,
    },
}

/// Where a lane's rows are written.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Writes<'a> {
    /// Behind the rows it keeps.
    #[default]
    Behind,
    /// The page and offset each row states, among the lane's pages `of`, of
    /// `page_size` rows: a row lands at the same row of the lane's in every
    /// table.
    Stated {
        pages: &'a [u32],
        offsets: &'a [u32],
        of: &'a [u32],
        page_size: u32,
    },
    /// Behind the rows it keeps, in pages the device resolves: those of its
    /// table from entry `from` on, which name `stand_in` until it has, a page
    /// that holds no lane's rows; the lane's own where the pool has none.
    Device { from: u32, stand_in: Option<u32> },
    /// Behind the rows it keeps, in the tables that hold pages of its own:
    /// none in one that names `null` for them all, whose rows it reads none
    /// of (a pageless lane's kv list, beside its windows). It reads no
    /// row before `from`: whole pages of them are left out of every table and
    /// of its rows' count, so a lane longer than any context names its
    /// windows' pages alone.
    Windowed { null: u32, from: u32 },
    /// Nowhere: it reads as a lane that keeps them, and leaves nothing.
    Nowhere,
}

/// The rows of its own a lane reads out through the fire's table.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Reads<'a> {
    #[default]
    Last,
    /// Those named, its last where none is.
    Named(&'a [u32]),
    /// Those named, read where they lie: its last stands for them all.
    InPlace(&'a [u32]),
    Every,
    Nothing,
}

/// What a lane keeps from fire to fire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Memory<'a> {
    /// A lane laid to fill the fire's shape: it reads `sinks`, a page of
    /// each of the load's tables no lane keeps, and writes nowhere.
    Padding { sinks: &'a [u32] },
    /// No keys and values.
    Nothing,
    /// `have` rows, in `pages` of each of the load's tables but those
    /// `without` marks, where it keeps none (a window's, of a lane no windowed
    /// layer reads); an empty `without` marks none.
    Kept {
        have: u32,
        pages: &'a [&'a [u32]],
        without: &'a [bool],
        writes: Writes<'a>,
    },
}

/// Why a fire's rows are not laid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refused {
    /// A lane states other than a position a row.
    Positions { lane: u32, stated: u64, rows: u64 },
    /// What a lane states of its rows does not hang together.
    Misstated(String),
    /// More than the load keeps, or than a lane holds.
    Held(Fault),
}

impl From<Fault> for Refused {
    fn from(fault: Fault) -> Refused {
        Refused::Held(fault)
    }
}

/// A lane as its fire states it.
#[derive(Debug, Clone, Copy)]
pub struct Stated<'a> {
    pub memory: Memory<'a>,
    /// The working set whose rows it keeps, 0 where it names none, and how
    /// far that is frozen (`KvDelta::folded`).
    pub set: (u64, u32),
    /// Each row's position; empty where it is the row's cache index.
    pub positions: &'a [u32],
    /// Each row's triple, three numbers a row; empty where it is the row's
    /// position three times.
    pub triples: &'a [i32],
    /// The runs of its rows that read each other whole (a picture's), each
    /// row's own beside the last it reads.
    pub ends: &'a [[i32; 2]],
    pub reads: Reads<'a>,
}

/// The pages the fire's lanes read of one of the load's tables, and where
/// its rows are written there.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PageTable {
    /// The rows a page holds.
    pub page_size: u32,
    /// Each lane's first entry of `pages`, and the end of the last's.
    pub bounds: Vec<u32>,
    pub pages: Vec<u32>,
    /// The rows of each lane's last page, and of all its pages.
    pub last_page: Vec<u32>,
    pub kept: Vec<u32>,
    pub writes: Vec<Cell>,
}

/// The rows a fire reads out: each lane's, one lane's after another's.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReadOut {
    pub rows: Vec<u32>,
    /// Each lane's first of them, and the end of the last's.
    pub bounds: Vec<u32>,
}

impl ReadOut {
    /// What the lanes of `fire` read out, as `reads` states each.
    ///
    /// # Errors
    ///
    /// A row past a lane's own.
    pub fn of<'a>(fire: &Composition, reads: impl Fn(&LaneRow) -> Reads<'a>) -> Result<ReadOut> {
        let mut out = ReadOut {
            rows: Vec::new(),
            bounds: vec![0],
        };
        for row in fire.lanes() {
            out.lane(row, reads(row))?;
        }
        Ok(out)
    }

    fn lane(&mut self, row: &LaneRow, reads: Reads<'_>) -> Result<()> {
        let named = match reads {
            Reads::Named(named) | Reads::InPlace(named) => named,
            Reads::Last | Reads::Every | Reads::Nothing => &[],
        };
        if let Some(&past) = named.iter().find(|&&own| own >= row.rows) {
            return Err(Fault::Ceiling {
                what: "rows in the lane a readout names",
                need: u64::from(past) + 1,
                have: u64::from(row.rows),
            });
        }
        let own = row.row_offset..row.row_offset + row.rows;
        match reads {
            Reads::Nothing => {}
            Reads::Every => self.rows.extend(own),
            Reads::Named(named) if !named.is_empty() => {
                (self.rows).extend(named.iter().map(|own| row.row_offset + own));
            }
            Reads::Last | Reads::Named(_) | Reads::InPlace(_) => self.rows.extend(own.last()),
        }
        self.bounds.push(self.rows.len() as u32);
        Ok(())
    }
}

/// A fire's rows, in the order its composition laid them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RowPlan {
    /// Each row's lane, by its place in the fire.
    pub lanes: Vec<u32>,
    /// Whether each lane states where its rows are written: lanes that do may
    /// share pages, each kept off the other's rows by its mask.
    pub placed: Vec<bool>,
    /// Each lane's working set and how far it is frozen ([`Stated::set`]).
    pub sets: Vec<(u64, u32)>,
    /// None for a padding row.
    pub index: Vec<Option<CacheIndex>>,
    pub position: Vec<Position>,
    pub triple: Vec<Triple>,
    /// The last row each reads within the fire: its own, or its picture's.
    pub last: Vec<Option<CacheIndex>>,
    pub tables: Vec<PageTable>,
    pub read_out: ReadOut,
}

/// Numbers as the kernels' tables hold them.
///
/// # Errors
///
/// One past an int.
pub fn ints(numbers: &[u32], what: &'static str) -> Result<Vec<i32>> {
    (numbers.iter()).map(|&n| int(n, what)).collect()
}

fn lcm(a: u32, b: u32) -> u32 {
    let (mut gcd, mut rest) = (a, b);
    while rest > 0 {
        (gcd, rest) = (rest, gcd % rest);
    }
    a / gcd * b
}

fn int(n: u32, what: &'static str) -> Result<i32> {
    i32::try_from(n).map_err(|_| Fault::Ceiling {
        what,
        need: u64::from(n),
        have: i32::MAX as u64,
    })
}

/// Rows of their lanes' memory as the kernels' tables hold them; a padding
/// row's is the first.
///
/// # Errors
///
/// One past an int.
pub fn indices(held: &[Option<CacheIndex>]) -> Result<Vec<i32>> {
    (held.iter())
        .map(|index| int(index.map_or(0, |index| index.0), "a row's place"))
        .collect()
}

impl Writes<'_> {
    /// A pageless lane's, `have` rows in, of a load whose widest window is
    /// `window`: its next row reads that many, itself among them.
    #[must_use]
    pub fn windowed(null: u32, have: u32, window: Option<u32>) -> Self {
        let from = (have + 1).saturating_sub(window.unwrap_or(1));
        Writes::Windowed { null, from }
    }
}

impl PageTable {
    /// Each row's page and its offset there, as two tables; a row that is
    /// written nowhere, or where the device says, holds `none`'s.
    ///
    /// # Errors
    ///
    /// A page past an int.
    pub fn written(&self, none: impl Fn(usize, Cell) -> [i32; 2]) -> Result<[Vec<i32>; 2]> {
        let (mut pages, mut offsets) = (Vec::new(), Vec::new());
        for (row, &cell) in self.writes.iter().enumerate() {
            let [page, offset] = match cell {
                Cell::At { page, offset } => [int(page, "kv pages")?, int(offset, "kv rows")?],
                cell => none(row, cell),
            };
            pages.push(page);
            offsets.push(offset);
        }
        Ok([pages, offsets])
    }
}

impl RowPlan {
    /// The rows of `fire`, whose lanes `lane` states, each by its place in it, and whose load
    /// keeps a page table for each of `page_sizes`, the rows its pages hold.
    ///
    /// # Errors
    ///
    /// A lane whose pages do not hold its rows, or that states positions,
    /// writes, readouts or a picture its rows do not take.
    pub fn of<'a>(
        fire: &Composition,
        page_sizes: &[u32],
        lane: impl Fn(usize, &LaneRow) -> Stated<'a>,
    ) -> std::result::Result<RowPlan, Refused> {
        RowPlan::over(fire.lanes(), page_sizes, lane)
    }

    fn over<'a>(
        lanes: &[LaneRow],
        page_sizes: &[u32],
        lane: impl Fn(usize, &LaneRow) -> Stated<'a>,
    ) -> std::result::Result<RowPlan, Refused> {
        let mut plan = RowPlan {
            tables: (page_sizes.iter())
                .map(|&page_size| PageTable {
                    page_size: page_size.max(1),
                    bounds: vec![0],
                    ..PageTable::default()
                })
                .collect(),
            ..RowPlan::default()
        };
        plan.read_out.bounds.push(0);
        // (a page's whole rows in every table)
        let step = (page_sizes.iter()).fold(1, |step, &page| lcm(step, page.max(1)));
        for (at, row) in (0u32..).zip(lanes) {
            // The rows left out, and the lane's tables past them.
            let mut left_out = 0;
            let past: Vec<&[u32]>;
            let mut stated = lane(at as usize, row);
            if let Memory::Kept {
                have,
                pages,
                writes: Writes::Windowed { from, .. },
                ..
            } = &mut stated.memory
            {
                left_out = (*from).min(*have) / step * step;
                past = (pages.iter().zip(page_sizes))
                    .map(|(pages, &page)| {
                        let first = (left_out / page.max(1)) as usize;
                        pages.get(first..).unwrap_or(&[])
                    })
                    .collect();
                *have -= left_out;
                *pages = &past;
            }
            let told = |what: String| Refused::Misstated(format!("lane {}'s {what}", row.source));
            let have = match stated.memory {
                Memory::Kept { have, .. } => have,
                Memory::Padding { .. } | Memory::Nothing => 0,
            };
            let padding = matches!(stated.memory, Memory::Padding { .. });
            plan.placed.push(matches!(
                stated.memory,
                Memory::Kept {
                    writes: Writes::Stated { .. } | Writes::Device { .. },
                    ..
                }
            ));
            plan.sets.push(stated.set);
            if ![0, row.rows as usize].contains(&stated.positions.len()) {
                return Err(Refused::Positions {
                    lane: row.source,
                    stated: stated.positions.len() as u64,
                    rows: u64::from(row.rows),
                });
            }
            if ![0, 3 * row.rows as usize].contains(&stated.triples.len()) {
                return Err(told(format!(
                    "position triples are {} numbers for its {} rows",
                    stated.triples.len(),
                    row.rows
                )));
            }
            for own in 0..row.rows {
                let index = CacheIndex(have + own);
                let position = stated.positions.get(own as usize).copied();
                let position = Position(position.unwrap_or(left_out + index.0));
                plan.lanes.push(at);
                plan.index.push((!padding).then_some(index));
                plan.last.push((!padding).then_some(index));
                plan.position.push(position);
                let triple = stated.triples.as_chunks::<3>().0.get(own as usize);
                plan.triple.push(Triple(match triple {
                    Some(&triple) => triple,
                    None => [int(position.0, "a row's position")?; 3],
                }));
            }
            let first = row.row_offset as usize;
            for &[from, to] in stated
                .ends
                .iter()
                .filter(|[from, to]| *from >= 0 && *to >= 0)
            {
                if from > to || to as u32 >= row.rows {
                    return Err(told(format!(
                        "picture reads on to its row {to} from row {from}, past this fire's \
                         {} rows of it: a fire holds a picture whole",
                        row.rows
                    )));
                }
                plan.last[first + from as usize] = plan.index[first + to as usize];
            }
            plan.keep(row, &stated.memory)?;
            plan.read_out.lane(row, stated.reads)?;
        }
        Ok(plan)
    }

    /// Lays `row`'s pages and its rows' cells in every table.
    fn keep(&mut self, row: &LaneRow, memory: &Memory<'_>) -> std::result::Result<(), Refused> {
        for (at, table) in self.tables.iter_mut().enumerate() {
            let page_size = table.page_size;
            let pages_of = |rows: u32| rows.div_ceil(page_size).max(1);
            let none = match *memory {
                Memory::Kept {
                    without,
                    pages,
                    writes,
                    ..
                } => {
                    // (a table naming no page at all is short of them, below)
                    let unread = |null| {
                        let held = pages.get(at).copied().unwrap_or(&[]);
                        !held.is_empty() && held.iter().all(|&page| page == null)
                    };
                    without.get(at).copied().unwrap_or(false)
                        || matches!(writes, Writes::Windowed { null, .. } if unread(null))
                }
                _ => false,
            };
            let kept = match *memory {
                Memory::Nothing => 0,
                Memory::Kept { .. } if none => 0,
                Memory::Padding { sinks } => {
                    let sink = *sinks.get(at).ok_or(Fault::Ceiling {
                        what: "tables a padding lane's sinks are stated for",
                        need: at as u64 + 1,
                        have: sinks.len() as u64,
                    })?;
                    let pages = std::iter::repeat_n(sink, pages_of(row.rows) as usize);
                    table.pages.extend(pages);
                    row.rows
                }
                Memory::Kept {
                    have,
                    pages,
                    writes,
                    ..
                } => {
                    let kept = have + row.rows;
                    if let Writes::Stated { pages, offsets, .. } = writes
                        && [pages.len(), offsets.len()] != [row.rows as usize; 2]
                    {
                        return Err(Refused::Misstated(format!(
                            "lane {}'s write descriptor carries {} page(s) and {} offset(s) for \
                             the {} row(s) this fire placed",
                            row.source,
                            pages.len(),
                            offsets.len(),
                            row.rows
                        )));
                    }
                    let whole = pages.get(at).copied().unwrap_or(&[]);
                    let held = whole.get(..pages_of(kept) as usize).ok_or(Fault::Ceiling {
                        what: "kv pages this lane stated",
                        need: u64::from(pages_of(kept)),
                        have: whole.len() as u64,
                    })?;
                    let from = table.pages.len();
                    table.pages.extend_from_slice(held);
                    if let Writes::Device {
                        from: first,
                        stand_in: Some(stand_in),
                    } = writes
                    {
                        let unsaid = table.pages[from..].iter_mut().skip(first as usize);
                        unsaid.for_each(|page| *page = stand_in);
                    }
                    let cell = |own: u32| match writes {
                        Writes::Behind | Writes::Windowed { .. } => Ok(Cell::At {
                            page: held[((have + own) / page_size) as usize],
                            offset: (have + own) % page_size,
                        }),
                        Writes::Nowhere => Ok(Cell::Nowhere),
                        Writes::Device { .. } => Ok(Cell::Device {
                            offset: (have + own) % page_size,
                        }),
                        Writes::Stated {
                            pages: stated,
                            offsets,
                            of,
                            page_size: of_size,
                        } => {
                            let (page, offset) = (stated[own as usize], offsets[own as usize]);
                            // (behind a window a table holds the null page)
                            let same_row = || {
                                let entry = of.iter().position(|&held| held == page)? as u32;
                                let index = entry * of_size + offset;
                                let page = *whole.get((index / page_size) as usize)?;
                                let offset = index % page_size;
                                (page != 0).then_some(Cell::At { page, offset })
                            };
                            let cell = if whole == of {
                                Some(Cell::At { page, offset })
                            } else {
                                same_row()
                            };
                            cell.ok_or_else(|| {
                                Refused::Misstated(format!(
                                    "lane {} writes page {page}, which its windowed table holds \
                                     no live page for",
                                    row.source
                                ))
                            })
                        }
                    };
                    for own in 0..row.rows {
                        table.writes.push(cell(own)?);
                    }
                    kept
                }
            };
            let held = table.pages.len() as u32 - table.bounds[table.bounds.len() - 1];
            table.bounds.push(table.pages.len() as u32);
            table.kept.push(kept);
            (table.last_page).push(kept - held.saturating_sub(1) * page_size);
            if none || !matches!(memory, Memory::Kept { .. }) {
                let rows = table.writes.len() + row.rows as usize;
                table.writes.resize(rows, Cell::Nowhere);
            }
        }
        Ok(())
    }

    /// What the rotary ops turn each row by: the position its lane states,
    /// else its place in the lane. Its triple rides a table of its own, and a
    /// program that reads one may read the other too: an edit's sequence is
    /// turned by positions beside the text encoder's triples.
    ///
    /// # Errors
    ///
    /// One past an int.
    pub fn turns(&self) -> Result<Vec<i32>> {
        (self.position.iter())
            .map(|position| int(position.0, "a row's position"))
            .collect()
    }

    /// `table`, one of the plan's, as the kernels read it. A row the device
    /// places holds the page its lane's own has there until then; one written
    /// nowhere none, at the row it reads as.
    ///
    /// # Errors
    ///
    /// A number past an int.
    pub fn geometry(&self, table: &PageTable) -> Result<Geometry> {
        let [write_page, write_offset] = table.written(|row, cell| {
            let lane = self.lanes[row] as usize;
            let index = self.index[row].map_or(0, |index| index.0);
            let (page, offset) = (index / table.page_size, index % table.page_size);
            match cell {
                Cell::Device { offset } => {
                    let held = table.pages[(table.bounds[lane] + page) as usize];
                    [held as i32, offset as i32]
                }
                _ if table.kept[lane] == 0 => [-1, -1],
                _ => [-1, offset as i32],
            }
        })?;
        Ok(Geometry {
            indptr: ints(&table.bounds, "kv page bounds")?,
            indices: ints(&table.pages, "kv pages")?,
            last_page_len: ints(&table.last_page, "a page's rows")?,
            kv_len: ints(&table.kept, "kv rows")?,
            write_page,
            write_offset,
        })
    }

    /// Holds the plan to what its lanes keep: each row lies below what its
    /// lane keeps, in a page the lane holds; no two rows are written to one
    /// cell, and none to a cell another lane kept before the fire, unless that
    /// lane places its own rows. Lanes of one working set keep its frozen rows
    /// alone from each other: past them a lane's count holds rows its siblings
    /// write in this very fire, and its mask says which it reads.
    ///
    /// # Errors
    ///
    /// The first row that does not, by its lane.
    pub fn check(&self) -> std::result::Result<(), String> {
        for (at, table) in self.tables.iter().enumerate() {
            let mut written: HashMap<u32, Vec<(u32, usize)>> = HashMap::new();
            let mut cells = HashSet::new();
            for (row, &cell) in table.writes.iter().enumerate() {
                let lane = self.lanes[row] as usize;
                let room = (table.bounds[lane + 1] - table.bounds[lane]) * table.page_size;
                let kept = table.kept[lane];
                if let (Some(index), true) = (self.index[row], room > 0)
                    && (index.0 >= kept || kept > room)
                {
                    return Err(format!(
                        "table {at}: row {row} is row {} of lane {lane}'s memory, which keeps \
                         {kept} in {room}",
                        index.0
                    ));
                }
                if let Cell::At { page, offset } = cell {
                    if offset >= table.page_size || !cells.insert((page, offset)) {
                        return Err(format!(
                            "table {at}: row {row} of lane {lane} is written to row {offset} of \
                             page {page}, which is another's or none"
                        ));
                    }
                    written.entry(page).or_default().push((offset, lane));
                }
            }
            for (lane, bounds) in
                (table.bounds.windows(2).enumerate()).filter(|(lane, _)| !self.placed[*lane])
            {
                let own = self.lanes.iter().filter(|&&of| of as usize == lane).count() as u32;
                let before = table.kept[lane].saturating_sub(own);
                let (set, frozen) = self.sets[lane];
                let kept_from = |by: usize| match set != 0 && self.sets[by].0 == set {
                    true => before.min(frozen),
                    false => before,
                };
                let pages = &table.pages[bounds[0] as usize..bounds[1] as usize];
                for (entry, page) in (0u32..).zip(pages) {
                    let Some(rows) = written.get(page) else {
                        continue;
                    };
                    let over = rows.iter().find(|&&(offset, by)| {
                        by != lane && entry * table.page_size + offset < kept_from(by)
                    });
                    if let Some(&(offset, by)) = over {
                        return Err(format!(
                            "table {at}: lane {by} is written to row {offset} of page {page}, \
                             which lane {lane} keeps from an earlier fire"
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lane<'a>(have: u32, pages: &'a [&'a [u32]]) -> Stated<'a> {
        Stated {
            memory: Memory::Kept {
                have,
                pages,
                without: &[],
                writes: Writes::Behind,
            },
            set: (0, 0),
            positions: &[],
            triples: &[],
            ends: &[],
            reads: Reads::Last,
        }
    }

    /// A plan of lanes of `rows` rows each, in the order given.
    fn plan(
        page_sizes: &[u32],
        lanes: &[(u32, Stated<'_>)],
    ) -> std::result::Result<RowPlan, Refused> {
        let mut at = 0;
        let rows: Vec<LaneRow> = (0u32..)
            .zip(lanes)
            .map(|(source, &(rows, _))| {
                let row = LaneRow {
                    source,
                    row_offset: at,
                    rows,
                    ..LaneRow::default()
                };
                at += rows;
                row
            })
            .collect();
        RowPlan::over(&rows, page_sizes, |at, _| lanes[at].1)
    }

    /// A picture's rows, read over four kept ones, all stand at the position
    /// their lane states, whatever triples ride beside it; a lane stating
    /// none turns by its rows' places.
    #[test]
    fn a_row_turns_by_the_position_its_lane_states() {
        let pages: &[&[u32]] = &[&[0, 1]];
        let picture = Stated {
            positions: &[9, 9, 9],
            triples: &[0, 0, 0, 0, 0, 1, 0, 1, 0],
            ..lane(4, pages)
        };
        let made = plan(&[4], &[(3, picture), (2, lane(4, &[&[2, 3]]))]).unwrap();
        assert_eq!(made.turns().unwrap(), [9, 9, 9, 4, 5]);
        assert_eq!(indices(&made.index).unwrap(), [4, 5, 6, 4, 5]);
    }

    /// A lane past a page, one that keeps nothing at all, and one that kept
    /// nothing before the fire, as the kernels read them.
    #[test]
    fn a_plan_lays_its_lanes_pages_and_cells() {
        let kept: [[&[u32]; 1]; 2] = [[&[7, 9, 3]], [&[5]]];
        let less = Stated {
            memory: Memory::Nothing,
            ..lane(0, &[])
        };
        let new = plan(
            &[4],
            &[(5, lane(6, &kept[0])), (3, less), (2, lane(0, &kept[1]))],
        )
        .expect("a plan");
        let table = new.geometry(&new.tables[0]).expect("the kernels' tables");
        assert_eq!(table.indptr, [0, 3, 3, 4]);
        assert_eq!(table.indices, [7, 9, 3, 5]);
        assert_eq!(table.kv_len, [11, 0, 2]);
        assert_eq!(table.last_page_len, [3, 0, 2]);
        assert_eq!(table.write_page, [9, 9, 3, 3, 3, -1, -1, -1, 5, 5]);
        assert_eq!(table.write_offset, [2, 3, 0, 1, 2, -1, -1, -1, 0, 1]);
        assert_eq!(new.index[4], Some(CacheIndex(10)));
        assert_eq!(new.read_out.rows, [4, 7, 9]);
        assert_eq!(new.check(), Ok(()));
    }

    /// A lane that keeps nothing in the second table lies beside one that
    /// does, its rows written there nowhere; unmarked, its want of pages is
    /// told.
    #[test]
    fn a_lane_keeps_rows_in_the_tables_it_reads() {
        let bare = |without| Stated {
            memory: Memory::Kept {
                have: 3,
                pages: &[&[4, 6], &[]],
                without,
                writes: Writes::Behind,
            },
            ..lane(3, &[])
        };
        let new = plan(
            &[4, 4],
            &[(2, bare(&[false, true])), (1, lane(0, &[&[5], &[8]]))],
        )
        .expect("a plan");
        let table = new.geometry(&new.tables[1]).expect("the kernels' tables");
        assert_eq!(table.indptr, [0, 0, 1]);
        assert_eq!(table.kv_len, [0, 1]);
        assert_eq!(table.write_page, [-1, -1, 8]);
        assert_eq!(new.tables[0].kept, [5, 1]);
        assert_eq!(new.check(), Ok(()));
        assert!(plan(&[4, 4], &[(2, bare(&[]))]).is_err());
    }

    /// A stated position turns a row and moves neither its place in memory
    /// nor what it reads; a picture's rows read to its last.
    #[test]
    fn a_position_is_no_cache_index() {
        let pages: [&[u32]; 1] = [&[2]];
        let stated = Stated {
            positions: &[9, 9, 9],
            ends: &[[0, 1], [1, 1], [-1, 4]],
            reads: Reads::Named(&[0, 2]),
            ..lane(1, &pages)
        };
        let new = plan(&[4], &[(3, stated)]).expect("a plan");
        assert_eq!(new.position, [Position(9); 3]);
        assert_eq!(new.triple[0], Triple([9; 3]));
        assert_eq!(new.index, [1, 2, 3].map(|at| Some(CacheIndex(at))));
        assert_eq!(new.last, [2, 2, 3].map(|at| Some(CacheIndex(at))));
        assert_eq!(new.read_out.rows, [0, 2]);
        let past = Stated {
            ends: &[[0, 3]],
            ..stated
        };
        assert!(plan(&[4], &[(3, past)]).is_err());
    }

    /// A lane that states its cells names pages of its first table; another
    /// table takes the page it holds in the same place.
    #[test]
    fn stated_writes_land_in_every_table() {
        let writes = |pages: &'static [u32]| Stated {
            memory: Memory::Kept {
                have: 4,
                pages: &[&[4, 6], &[0, 0, 0, 8]],
                without: &[],
                writes: Writes::Stated {
                    pages,
                    offsets: &[3],
                    of: &[4, 6],
                    page_size: 4,
                },
            },
            ..lane(4, &[])
        };
        let new = plan(&[4, 2], &[(1, writes(&[6]))]).expect("a plan");
        assert_eq!(new.tables[0].writes, [Cell::At { page: 6, offset: 3 }]);
        assert_eq!(new.tables[1].writes, [Cell::At { page: 8, offset: 1 }]);
        assert!(
            plan(&[4, 2], &[(1, writes(&[4]))]).is_err(),
            "behind the window"
        );
    }

    /// A page the device has yet to say is no lane's, to read and to write.
    #[test]
    fn an_unsaid_page_is_no_lanes() {
        let device = Stated {
            memory: Memory::Kept {
                have: 5,
                pages: &[&[4, 6]],
                without: &[],
                writes: Writes::Device {
                    from: 1,
                    stand_in: Some(9),
                },
            },
            ..lane(5, &[])
        };
        let new = plan(&[4], &[(1, device)]).expect("a plan");
        let table = new.geometry(&new.tables[0]).expect("the kernels' tables");
        assert_eq!(table.indices, [4, 9]);
        assert_eq!((table.write_page, table.write_offset), (vec![9], vec![1]));
    }

    /// A lane without pages of the list, thousands of rows in, names the pages
    /// its window reaches alone, of tables of either page size; each row keeps
    /// its position.
    #[test]
    fn a_pageless_lane_names_its_windows_pages_alone() {
        const HAVE: u32 = 4001;
        let list = vec![0; 501];
        let window: Vec<u32> = (0..251).map(|n| if n < 248 { 0 } else { n }).collect();
        let pages: [&[u32]; 2] = [&list, &window];
        let codec = Stated {
            memory: Memory::Kept {
                have: HAVE,
                pages: &pages,
                without: &[],
                writes: Writes::windowed(0, HAVE, Some(20)),
            },
            ..lane(0, &[])
        };
        let new = plan(&[8, 16], &[(2, codec)]).expect("a plan");
        // Row 4002 reads from 3983 on, in the page of 16 that 3968 starts.
        assert_eq!((new.tables[0].pages.len(), new.tables[0].kept[0]), (0, 0));
        assert_eq!(new.tables[1].pages, [248, 249, 250]);
        assert_eq!(new.tables[1].kept, [HAVE + 2 - 3968]);
        assert_eq!(new.index[0], Some(CacheIndex(HAVE - 3968)));
        assert_eq!(new.position, [Position(HAVE), Position(HAVE + 1)]);
        let at = |offset| Cell::At { page: 250, offset };
        assert_eq!(new.tables[1].writes, [at(1), at(2)]);
        assert_eq!(new.tables[0].writes, [Cell::Nowhere; 2]);
        assert_eq!(new.check(), Ok(()));
        let tables = new.geometry(&new.tables[1]).expect("the kernels' tables");
        assert!(tables.fits(3).is_ok() && tables.fits(2).is_err());
    }

    /// A padding lane reads the sinks and is written nowhere; two lanes
    /// written to one cell, and one written over what another keeps, are
    /// told.
    #[test]
    fn a_cell_is_one_lanes() {
        let sinks = [11];
        let padding = Stated {
            memory: Memory::Padding { sinks: &sinks },
            ..lane(0, &[])
        };
        let (a, b): ([&[u32]; 1], [&[u32]; 1]) = ([&[1]], [&[1]]);
        let padded = plan(&[4], &[(1, lane(0, &a)), (6, padding)]).expect("a plan");
        assert_eq!(padded.tables[0].pages, [1, 11, 11]);
        assert_eq!(padded.tables[0].writes[1], Cell::Nowhere);
        assert_eq!(padded.index[1], None);
        assert_eq!(padded.check(), Ok(()));
        let twice = plan(&[4], &[(1, lane(0, &a)), (1, lane(0, &b))]).expect("a plan");
        assert!(twice.check().is_err());
        let over = plan(&[4], &[(1, lane(0, &a)), (1, lane(2, &b))]).expect("a plan");
        assert!(over.check().is_err());
        let apart = plan(&[4], &[(1, lane(2, &a)), (1, lane(1, &b))]).expect("a plan");
        assert!(apart.check().is_err(), "row 1 is kept by the first");
        // (beams of one set, each past the rows its elders write now)
        let beam = |have, set| Stated {
            set,
            ..lane(have, &a)
        };
        let beams = |of: [(u64, u32); 2]| {
            let beams = [(1, beam(2, of[0])), (1, beam(3, of[1]))];
            plan(&[4], &beams).expect("a plan").check()
        };
        assert_eq!(beams([(7, 2), (7, 2)]), Ok(()));
        assert!(beams([(7, 3), (7, 3)]).is_err(), "row 2 is frozen");
        assert!(beams([(7, 2), (8, 2)]).is_err(), "another set's");
        // (one pool of rows, each lane kept off the other's by its mask)
        let pooled = |have: u32, offsets: &'static [u32]| Stated {
            memory: Memory::Kept {
                have,
                pages: &[&[1]],
                without: &[],
                writes: Writes::Stated {
                    pages: &[1],
                    offsets,
                    of: &[1],
                    page_size: 4,
                },
            },
            ..lane(0, &[])
        };
        let pooled = plan(&[4], &[(1, pooled(1, &[1])), (1, pooled(2, &[2]))]).expect("a plan");
        assert_eq!(pooled.check(), Ok(()));
    }
}
