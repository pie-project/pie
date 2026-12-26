use poem_ir::{Attn, CacheRow, Def, Dim, GeomKind, Operation, Trace, Ty, ValueId};

use crate::store::{Fault, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpaceFacts {
    pub head_dim: u32,
    pub kv_heads: u32,
    pub q_heads: u32,
    pub window: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reader {
    pub q: ValueId,
    pub plan: ValueId,
    pub cache: ValueId,
    pub head_dim: u32,
    pub kv_heads: Option<u32>,
    pub window: Option<u32>,
}

#[must_use]
pub fn reads(op: &Operation) -> Option<Reader> {
    let Operation::Attn(op) = op else {
        return None;
    };
    match op {
        // A lane's mask is per-lane data, read in the arm its rows land in
        // whether it states one or not: it never shapes the reading. A bias
        // (a relative one, Inkling 2's) and a log-sum-exp beside the output
        // do not either: the attention reads its row's heads as a plain one.
        Attn::Paged {
            q,
            plan,
            cache,
            window,
            head_dim,
            kv_heads,
            selection: None,
            ..
        }
        | Attn::Paged {
            q,
            plan,
            cache,
            window,
            head_dim,
            kv_heads,
            selection: Some(_),
            bias: None,
            lse: None,
            ..
        } => Some(Reader {
            q: *q,
            plan: *plan,
            cache: *cache,
            head_dim: *head_dim,
            kv_heads: Some(*kv_heads),
            window: *window,
        }),
        _ => None,
    }
}

#[must_use]
pub fn row_of(trace: &Trace, cache: ValueId) -> Option<usize> {
    let Def::Cache(row) = trace.values.get(cache.0 as usize)?.def else {
        return None;
    };
    match trace.caches.get(row as usize)? {
        CacheRow::Kv { .. } => Some(row as usize),
        CacheRow::State { .. } => None,
    }
}

/// The window of the list a fire's geometry input `kind` pages: a write
/// descriptor's own row's; `None`, the All axis, for every other kind.
#[must_use]
pub fn geometry_window(kind: GeomKind) -> Option<u32> {
    match kind {
        GeomKind::WritePage { window } | GeomKind::WriteOffset { window } => window,
        _ => None,
    }
}

pub fn width_of(trace: &Trace, value: ValueId) -> Result<u64> {
    let decl = trace
        .values
        .get(value.0 as usize)
        .ok_or_else(|| Fault::Unbound {
            what: format!("value {}, which its own plan does not declare", value.0),
        })?;
    let Ty::Tensor { shape, .. } = &decl.ty else {
        return Err(Fault::Unbound {
            what: format!(
                "value {}, which declares a host struct, as a rectangle",
                value.0
            ),
        });
    };
    let mut width = 1u64;
    for dim in shape.iter().skip(1) {
        match dim {
            Dim::Const(n) => width = width.saturating_mul(*n),
            other => {
                return Err(Fault::Unbound {
                    what: format!(
                        "value {}, whose width carries the symbolic dim {other:?}",
                        value.0
                    ),
                });
            }
        }
    }
    Ok(width)
}

/// What a key an attention attends costs a row, all layers together: `(the
/// flops, the kv bytes read)`. Four flops a query element (the scores'
/// product and the values'), the widest query a kv row is read by (a row
/// read by a prefill and a decode attention alike counts once), and every
/// plane of each kv row read at its element's size.
pub fn attention_counts(trace: &Trace) -> Result<(u64, u64)> {
    let mut query = std::collections::BTreeMap::new();
    for node in &trace.nodes {
        // A key costs the same whatever a paged attention carries beside
        // its scores (a bias, a log-sum-exp, a selection).
        let Operation::Attn(Attn::Paged { q, cache, .. }) = &node.op else {
            continue;
        };
        let Some(row) = row_of(trace, *cache) else {
            continue;
        };
        let width = width_of(trace, *q)?;
        let seat = query.entry(row).or_insert(0u64);
        *seat = (*seat).max(width);
    }
    let kv_bytes_per_key = query
        .keys()
        .filter_map(|&row| match trace.caches.get(row) {
            Some(CacheRow::Kv { planes, dtype, .. }) => Some(
                planes.iter().sum::<u64>() * poem_compiler::arena::elem_bytes(*dtype).unwrap_or(2),
            ),
            _ => None,
        })
        .sum();
    Ok((
        query.values().sum::<u64>().saturating_mul(4),
        kv_bytes_per_key,
    ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Paging {
    pub page_size: u32,
    pub pages_per_slot: u32,
    pub slots: u32,
    pub pages: u64,
    pub window: Option<Windowed>,
}

/// The window list's paging: `tokens` is the widest window a
/// windowed row is read through, `fire_pages` the most one fire's rows add
/// past the windows of the lanes they land in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Windowed {
    pub tokens: u32,
    pub fire_pages: u32,
    /// The lanes the pool seats at once; 0 when unstated.
    pub lanes: u32,
    /// Windowed pages past a short pool's kv pages, one a lane where asked.
    pub spare: u32,
}

/// The widest window a kv row of `trace` is declared with: the model's
/// bounded half is then a window, whether or not the engine keeps a
/// windowed pool for it.
#[must_use]
pub fn declared_window(trace: &poem_ir::Trace) -> Option<u32> {
    trace
        .caches
        .iter()
        .filter_map(|row| match row {
            poem_ir::CacheRow::Kv { window, .. } => *window,
            poem_ir::CacheRow::State { .. } => None,
        })
        .max()
}

impl Paging {
    pub fn of(page_size: u32, context: u32, slots: u32, pages: u64) -> Result<Paging> {
        if page_size == 0 {
            return Err(Fault::Ceiling {
                what: "tokens per page",
                need: 1,
                have: 0,
            });
        }
        Ok(Paging {
            page_size,
            pages_per_slot: context.div_ceil(page_size).max(1),
            slots,
            pages: pages.max(1),
            window: None,
        })
    }

    /// The paging with windowed rows read through `tokens` and fires of
    /// at most `max_tokens` rows. A window that spans the context holds
    /// every page, so it is no window at all.
    #[must_use]
    pub fn windowed(mut self, tokens: Option<u32>, max_tokens: u32) -> Paging {
        self.window = tokens
            .filter(|&tokens| tokens < self.context())
            .map(|tokens| Windowed {
                tokens,
                fire_pages: max_tokens.div_ceil(self.page_size) + 1,
                lanes: 0,
                spare: 0,
            });
        self
    }

    /// The paging as a sequence holds it between fires: windowed rows read
    /// through `tokens`, each holding its window alone
    /// ([`Paging::window_held`]), no fire's rows past it. What a sequence
    /// moved or seated between steps takes; a fire's rows past the window
    /// are the fire's ([`Paging::windowed`]).
    #[must_use]
    pub fn held(self, tokens: Option<u32>) -> Paging {
        let mut paging = self.windowed(tokens, 0);
        if let Some(window) = paging.window.as_mut() {
            window.fire_pages = 0;
        }
        paging
    }

    /// The paging with its windowed pool sized for `lanes` seated at once.
    #[must_use]
    pub fn seated(mut self, lanes: u32) -> Paging {
        if let Some(window) = self.window.as_mut() {
            window.lanes = lanes;
        }
        self
    }

    /// The paging with a windowed page a lane past a short pool's kv pages:
    /// a lane's ring can hold one more than its kv pages, and a pool cut
    /// 1:1 runs dry while kv pages are still free.
    #[must_use]
    pub fn spare(mut self, on: bool) -> Paging {
        if let Some(window) = self.window.as_mut() {
            window.spare = if on { window.lanes } else { 0 };
        }
        self
    }

    /// The windowed pages one sequence holds between fires: its window,
    /// which may straddle one more page than it fills.
    #[must_use]
    pub fn window_held(&self) -> u32 {
        self.window.map_or(self.pages_per_slot, |w| {
            (w.tokens.div_ceil(self.page_size) + 1).min(self.pages_per_slot)
        })
    }

    /// The windowed pages a slot-seated lane cycles through: its window
    /// and the most one fire's rows add past it.
    #[must_use]
    pub fn window_ring(&self) -> u32 {
        self.window.map_or(self.pages_per_slot, |w| {
            (self.window_held() + w.fire_pages).min(self.pages_per_slot)
        })
    }

    /// The windowed pool beside `pages` kv pages: page 0, the null page
    /// every page behind a window reads, one sequence's window and fire
    /// rows, then a page for every two kv pages past that sequence's. A
    /// short sequence holds as many windowed pages as kv pages, so a pool
    /// split by long sequences alone would seat far fewer short ones than
    /// the kv pages do; the half keeps them within a few percent while a
    /// long one still costs its window.
    #[must_use]
    pub fn window_pages_at(&self, pages: u64) -> u64 {
        match self.window {
            None => pages,
            Some(window) => {
                let past = pages.saturating_sub(u64::from(self.pages_per_slot));
                // Lanes that share the pages never past their windows hold a
                // windowed page for each kv page.
                let short = window.lanes > 0
                    && pages / u64::from(window.lanes) <= u64::from(self.window_held());
                1 + pages.min(u64::from(self.window_ring()) + if short { past } else { past / 2 })
                    + if short { u64::from(window.spare) } else { 0 }
            }
        }
    }

    #[must_use]
    pub fn window_pages(&self) -> u64 {
        self.window_pages_at(self.pages)
    }

    #[must_use]
    pub fn pages(&self) -> u64 {
        self.pages
    }

    #[must_use]
    pub fn context(&self) -> u32 {
        self.pages_per_slot.saturating_mul(self.page_size)
    }

    /// The tokens a sequence is admitted for: the context `asked`, or what
    /// its pages hold where they were cut below it. A context that is no
    /// multiple of the page leaves its last page part empty.
    #[must_use]
    pub fn admits(&self, asked: u32) -> u32 {
        self.context().min(asked)
    }

    /// The pages a lane seated by `slot` keeps `rows` rows in: the slot's
    /// own run of them.
    ///
    /// # Errors
    ///
    /// A slot the load does not have, or more rows than one holds.
    pub fn run(&self, slot: u32, rows: u32) -> Result<Vec<u32>> {
        if slot >= self.slots {
            return Err(Fault::Ceiling {
                what: "kv slots",
                need: u64::from(slot) + 1,
                have: u64::from(self.slots),
            });
        }
        if rows > self.context() {
            return Err(Fault::Ceiling {
                what: "kv tokens in one slot",
                need: u64::from(rows),
                have: u64::from(self.context()),
            });
        }
        let pages = u64::from(rows.div_ceil(self.page_size).max(1));
        let first = self.base(slot);
        (first..first + pages)
            .map(|page| narrow(page, "page indices").map(|page| page as u32))
            .collect()
    }

    #[must_use]
    pub fn base(&self, slot: u32) -> u64 {
        u64::from(slot) * u64::from(self.pages_per_slot)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Seat {
    pub slot: u32,
    pub have: u32,
    pub rows: u32,
    /// The lane's classes read no kv cache and no recurrent state
    /// (`engine::Lane::kv_less`): its rows land in no slot, so it lays no
    /// pages, reads none, and no slot's context bounds it.
    pub kv_less: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Geometry {
    pub indptr: Vec<i32>,
    pub indices: Vec<i32>,
    pub last_page_len: Vec<i32>,
    pub kv_len: Vec<i32>,
    pub write_page: Vec<i32>,
    pub write_offset: Vec<i32>,
}

impl Geometry {
    pub fn pad_to(&mut self, lanes: usize) {
        pad_indptr(&mut self.indptr, lanes);
        self.last_page_len
            .resize(self.last_page_len.len().max(lanes), 0);
        self.kv_len.resize(self.kv_len.len().max(lanes), 0);
    }
}

pub fn pad_indptr(indptr: &mut Vec<i32>, lanes: usize) {
    let Some(&last) = indptr.last() else {
        return;
    };
    indptr.resize(indptr.len().max(lanes + 1), last);
}

pub fn geometry(paging: &Paging, seats: &[Seat]) -> Result<Geometry> {
    geometry_with(paging, seats, &[])
}

pub fn geometry_with(paging: &Paging, seats: &[Seat], tables: &[&[u32]]) -> Result<Geometry> {
    let rows: u64 = seats.iter().map(|s| u64::from(s.rows)).sum();
    let mut out = Geometry {
        indptr: Vec::with_capacity(seats.len() + 1),
        indices: Vec::new(),
        last_page_len: Vec::with_capacity(seats.len()),
        kv_len: Vec::with_capacity(seats.len()),
        write_page: Vec::with_capacity(rows as usize),
        write_offset: Vec::with_capacity(rows as usize),
    };
    out.indptr.push(0);

    for (lane, seat) in seats.iter().enumerate() {
        if seat.kv_less {
            // No page, a length of none, and its rows written nowhere: page
            // and offset -1, as a fire's padding rows, which every append
            // skips.
            out.indptr
                .push(narrow(out.indices.len() as u64, "kv indptr")?);
            out.last_page_len.push(0);
            out.kv_len.push(0);
            out.write_page
                .extend(std::iter::repeat_n(-1, seat.rows as usize));
            out.write_offset
                .extend(std::iter::repeat_n(-1, seat.rows as usize));
            continue;
        }
        let table = tables.get(lane).copied().unwrap_or(&[]);
        let after = u64::from(seat.have) + u64::from(seat.rows);
        let pages = after.div_ceil(u64::from(paging.page_size)).max(1);

        if table.is_empty() {
            if seat.slot >= paging.slots {
                return Err(Fault::Ceiling {
                    what: "kv slots",
                    need: u64::from(seat.slot) + 1,
                    have: u64::from(paging.slots),
                });
            }
            if after > u64::from(paging.context()) {
                return Err(Fault::Ceiling {
                    what: "kv tokens in one slot",
                    need: after,
                    have: u64::from(paging.context()),
                });
            }
            let base = paging.base(seat.slot);
            for page in 0..pages {
                out.indices.push(narrow(base + page, "page indices")?);
            }
            for token in 0..u64::from(seat.rows) {
                let at = u64::from(seat.have) + token;
                out.write_page.push(narrow(
                    base + at / u64::from(paging.page_size),
                    "page indices",
                )?);
                out.write_offset
                    .push(narrow(at % u64::from(paging.page_size), "write offsets")?);
            }
        } else {
            if (table.len() as u64) < pages {
                return Err(Fault::Ceiling {
                    what: "kv pages this lane stated",
                    need: pages,
                    have: table.len() as u64,
                });
            }
            for &page in &table[..pages as usize] {
                out.indices.push(narrow(u64::from(page), "page indices")?);
            }
            for token in 0..u64::from(seat.rows) {
                let at = u64::from(seat.have) + token;
                let page = table[(at / u64::from(paging.page_size)) as usize];
                out.write_page
                    .push(narrow(u64::from(page), "page indices")?);
                out.write_offset
                    .push(narrow(at % u64::from(paging.page_size), "write offsets")?);
            }
        }

        out.indptr
            .push(narrow(out.indices.len() as u64, "kv indptr")?);
        out.last_page_len.push(narrow(
            after - (pages - 1) * u64::from(paging.page_size),
            "last page length",
        )?);
        out.kv_len.push(narrow(after, "kv length")?);
    }
    Ok(out)
}

/// A lane's table in the window list, as long as its table in the full
/// one so the lengths, schedules and mask columns read the same: a page
/// wholly behind the window of the lane's first row reads the null page 0,
/// the rest the windowed ids the lane was handed (`ids`, aligned with
/// `table`). A lane handed none keeps its own pages one past the null
/// page, refused past the pool rather than folded onto a live one, and a
/// lane seated by slot cycles through a ring of the slot's pages.
pub fn window_table(paging: &Paging, seat: &Seat, table: &[u32], ids: &[u32]) -> Result<Vec<u32>> {
    let Some(window) = paging.window else {
        return Ok(table.to_vec());
    };
    let page_size = u64::from(paging.page_size);
    let pages = (u64::from(seat.have) + u64::from(seat.rows))
        .div_ceil(page_size)
        .max(1);
    let first = u64::from(seat.have.saturating_sub(window.tokens)) / page_size;
    let ring = u64::from(paging.window_ring());
    let capacity = paging.window_pages();
    (0..pages)
        .map(|page| {
            if page < first {
                return Ok(0);
            }
            let id = if !ids.is_empty() {
                u64::from(*ids.get(page as usize).ok_or(Fault::Ceiling {
                    what: "windowed pages this lane stated",
                    need: page + 1,
                    have: ids.len() as u64,
                })?)
            } else if table.is_empty() {
                1 + u64::from(seat.slot) * ring + page % ring
            } else {
                u64::from(table.get(page as usize).copied().unwrap_or(u32::MAX)) + 1
            };
            if id == 0 {
                return Err(Fault::Unbound {
                    what: format!(
                        "windowed page {page} of a lane holding {} tokens, which its window \
                         still reads and the runtime has released",
                        seat.have
                    ),
                });
            }
            if id >= capacity {
                return Err(Fault::Ceiling {
                    what: "windowed kv pages",
                    need: id + 1,
                    have: capacity,
                });
            }
            narrow(id, "windowed page indices").map(|id| id as u32)
        })
        .collect()
}

pub fn indptr(seats: &[Seat]) -> Result<Vec<i32>> {
    let mut out = Vec::with_capacity(seats.len() + 1);
    let mut at = 0u64;
    out.push(0);
    for seat in seats {
        at += u64::from(seat.rows);
        out.push(narrow(at, "qo indptr")?);
    }
    Ok(out)
}

fn narrow(n: u64, what: &'static str) -> Result<i32> {
    i32::try_from(n).map_err(|_| Fault::Ceiling {
        what,
        need: n,
        have: u64::try_from(i32::MAX).unwrap_or(u64::MAX),
    })
}

#[cfg(test)]
mod tests {

    use super::*;

    fn paging() -> Paging {
        Paging::of(16, 64, 4, 16).expect("a page size of 16 spells geometry")
    }

    #[test]
    fn kv_every_case() {
        a_prefill_writes_its_own_prompt_and_then_attends_it();
        a_decode_step_appends_one_row_past_what_the_slot_holds();
        a_sequence_past_its_slots_pages_is_refused_rather_than_wrapped();
        a_windowed_table_reads_the_null_page_behind_the_window();
        a_held_sequence_holds_its_window_and_no_fire_past_it();
        a_kv_less_seat_wider_than_the_context_lays_no_pages();
        a_kv_less_seat_between_two_kv_seats_leaves_theirs_as_they_were();
        a_kv_seat_past_the_context_still_faults_naming_it();
    }

    fn a_held_sequence_holds_its_window_and_no_fire_past_it() {
        let of = || Paging::of(16, 1024, 1, 64).expect("a page size of 16 spells geometry");
        // A 32-token window straddles 3 pages; a fire of 100 rows adds 8.
        let fired = of().windowed(Some(32), 100);
        let held = of().held(Some(32));
        assert_eq!(fired.window_held(), 3);
        assert_eq!(fired.window_ring(), 3 + 8);
        assert_eq!(held.window_held(), 3);
        assert_eq!(held.window_ring(), 3, "no fire's pages past the window");
        // A window spanning the context is none: every page held.
        assert_eq!(of().held(Some(4096)).window_ring(), 64);
        assert_eq!(of().held(None), of().windowed(None, 100));
    }

    fn a_windowed_table_reads_the_null_page_behind_the_window() {
        let paging = Paging::of(16, 256, 1, 16)
            .expect("a page size of 16 spells geometry")
            .windowed(Some(32), 16);
        let seat = Seat {
            slot: 0,
            have: 70,
            rows: 1,
            kv_less: false,
        };
        let table = [4, 3, 2, 1, 0];
        assert_eq!(
            window_table(&paging, &seat, &table, &[0, 0, 3, 4, 2]).expect("the ids stand"),
            vec![0, 0, 3, 4, 2],
            "tokens 38 on sit from page 2, so pages 0 and 1 read the null page"
        );
        assert_eq!(
            window_table(&paging, &seat, &table, &[]).expect("the lane's own pages"),
            vec![0, 0, 3, 2, 1],
        );
        assert!(
            window_table(&paging, &seat, &table, &[5, 1, 0, 4, 2]).is_err(),
            "a page the window still reads is never the null page"
        );
    }

    fn a_prefill_writes_its_own_prompt_and_then_attends_it() {
        let g = geometry(
            &paging(),
            &[Seat {
                slot: 1,
                have: 0,
                rows: 20,
                kv_less: false,
            }],
        )
        .expect("one lane of 20 rows pages");

        assert_eq!(g.indptr, vec![0, 2]);
        assert_eq!(g.indices, vec![4, 5], "slot 1's block starts at page 4");
        assert_eq!(g.kv_len, vec![20], "the length is AFTER the append");
        assert_eq!(g.last_page_len, vec![4]);
        assert_eq!(g.write_page.len(), 20);
        assert_eq!(
            &g.write_page[..17],
            &[4; 16].iter().chain(&[5]).copied().collect::<Vec<_>>()[..]
        );
        assert_eq!(g.write_offset[0], 0);
        assert_eq!(g.write_offset[15], 15);
        assert_eq!(g.write_offset[16], 0, "row 16 opens the second page");
    }

    fn a_decode_step_appends_one_row_past_what_the_slot_holds() {
        let g = geometry(
            &paging(),
            &[Seat {
                slot: 0,
                have: 20,
                rows: 1,
                kv_less: false,
            }],
        )
        .expect("one decode row pages");

        assert_eq!(g.kv_len, vec![21]);
        assert_eq!(g.indptr, vec![0, 2]);
        assert_eq!(g.last_page_len, vec![5]);
        assert_eq!(
            g.write_page,
            vec![1],
            "token 20 is page 1 of slot 0's block"
        );
        assert_eq!(g.write_offset, vec![4]);
    }

    fn a_sequence_past_its_slots_pages_is_refused_rather_than_wrapped() {
        let refusal = geometry(
            &paging(),
            &[Seat {
                slot: 0,
                have: 60,
                rows: 8,
                kv_less: false,
            }],
        );
        assert!(
            matches!(
                refusal,
                Err(Fault::Ceiling {
                    need: 68,
                    have: 64,
                    ..
                })
            ),
            "a slot that overruns its block must name the numbers: {refusal:?}"
        );
    }

    fn seat(slot: u32, have: u32, rows: u32, kv_less: bool) -> Seat {
        Seat {
            slot,
            have,
            rows,
            kv_less,
        }
    }

    fn a_kv_less_seat_wider_than_the_context_lays_no_pages() {
        // 100 rows against a 64-token slot: a lane reading no kv lands none.
        let g = geometry(&paging(), &[seat(0, 0, 100, true)]).expect("a kv-less lane seats");
        assert_eq!(g.indptr, vec![0, 0]);
        assert!(g.indices.is_empty());
        assert_eq!(g.kv_len, vec![0]);
        assert_eq!(g.last_page_len, vec![0]);
        assert_eq!(g.write_page, vec![-1; 100], "its rows are written nowhere");
        assert_eq!(g.write_offset, vec![-1; 100]);
    }

    fn a_kv_less_seat_between_two_kv_seats_leaves_theirs_as_they_were() {
        let (first, last) = (seat(1, 0, 20, false), seat(2, 30, 3, false));
        let alone = geometry(&paging(), &[first, last]).expect("two kv lanes page");
        let mixed = geometry(&paging(), &[first, seat(0, 0, 100, true), last])
            .expect("a kv-less lane between them seats");
        assert_eq!(
            mixed.indices, alone.indices,
            "the kv lanes' pages, bit for bit"
        );
        assert_eq!(
            mixed.indptr,
            vec![
                alone.indptr[0],
                alone.indptr[1],
                alone.indptr[1],
                alone.indptr[2]
            ]
        );
        assert_eq!(mixed.kv_len, vec![alone.kv_len[0], 0, alone.kv_len[1]]);
        assert_eq!(
            mixed.last_page_len,
            vec![alone.last_page_len[0], 0, alone.last_page_len[1]]
        );
        let rows = |g: &Geometry, of: &[(usize, usize)]| -> (Vec<i32>, Vec<i32>) {
            of.iter()
                .flat_map(|&(from, to)| from..to)
                .map(|row| (g.write_page[row], g.write_offset[row]))
                .unzip()
        };
        assert_eq!(
            rows(&mixed, &[(0, 20), (120, 123)]),
            rows(&alone, &[(0, 23)])
        );
        assert_eq!(rows(&mixed, &[(20, 120)]), (vec![-1; 100], vec![-1; 100]));
    }

    fn a_kv_seat_past_the_context_still_faults_naming_it() {
        let refusal = geometry(&paging(), &[seat(0, 0, 100, true), seat(1, 0, 100, false)]);
        assert!(
            matches!(
                refusal,
                Err(Fault::Ceiling {
                    what: "kv tokens in one slot",
                    need: 100,
                    have: 64,
                })
            ),
            "{refusal:?}"
        );
    }
}
