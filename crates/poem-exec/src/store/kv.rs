use poem_ir::{Attn, CacheRow, Def, Dim, GeomKind, Operands as _, Operation, Trace, Ty, ValueId};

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
    /// As the [`Sliding`] it is of.
    pub outlives: bool,
}

/// The widest window a trace's kv rows are declared with, and whether a set
/// read through its windows alone runs on past any context (a codec's): a
/// reading of them reads no row kept whole and no token ids. The context is
/// its texts' then, and bounds neither its windows nor its tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sliding {
    pub tokens: u32,
    pub outlives: bool,
}

#[must_use]
pub fn sliding(trace: &Trace) -> Option<Sliding> {
    let tokens = declared_window(trace)?;
    let mut inputs: Vec<ValueId> = Vec::new();
    let outlives = trace.facts.requests().iter().any(|request| {
        let word = trace.facts.word(request);
        let (mut held, mut windowed) = (false, false);
        for node in trace.nodes.iter().filter(|node| node.guard.holds(word)) {
            inputs.clear();
            node.op.inputs(&mut inputs);
            for value in &inputs {
                match trace.values.get(value.0 as usize).map(|v| &v.def) {
                    Some(Def::Input(poem_ir::RuntimeInput::Tokens)) => held = true,
                    Some(Def::Cache(row)) => {
                        let row = trace.caches.get(*row as usize);
                        if let Some(CacheRow::Kv { window, .. }) = row {
                            held |= window.is_none();
                            windowed |= window.is_some();
                        }
                    }
                    _ => {}
                }
            }
        }
        windowed && !held
    });
    Some(Sliding { tokens, outlives })
}

/// The window from which on a row's is none, at `context`: one that spans it
/// holds every row a text keeps, and is listed as any row is. None is, of a
/// load whose sets outlive it.
#[must_use]
pub fn listed_from(context: u32, window: Option<Sliding>) -> u32 {
    (window.filter(|window| window.outlives)).map_or(context, |w| context.max(w.tokens + 1))
}

/// The widest window a kv row of `trace` is declared with: the model's
/// bounded half is then a window, whether or not the engine keeps a
/// windowed pool for it.
#[must_use]
pub fn declared_window(trace: &Trace) -> Option<u32> {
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

    /// The paging with windowed rows read through `window` and fires of
    /// at most `max_tokens` rows. A window that spans the context holds
    /// every page, so it is no window at all ([`listed_from`]).
    #[must_use]
    pub fn windowed(mut self, window: Option<Sliding>, max_tokens: u32) -> Paging {
        self.window = window
            .filter(|window| window.tokens < listed_from(self.context(), Some(*window)))
            .map(|Sliding { tokens, outlives }| Windowed {
                tokens,
                outlives,
                fire_pages: max_tokens.div_ceil(self.page_size) + 1,
                lanes: 0,
                spare: 0,
            });
        self
    }

    /// The paging as a sequence holds it between fires: windowed rows read
    /// through `window`, each holding its window alone
    /// ([`Paging::window_held`]), no fire's rows past it. What a sequence
    /// moved or seated between steps takes; a fire's rows past the window
    /// are the fire's ([`Paging::windowed`]).
    #[must_use]
    pub fn held(self, window: Option<Sliding>) -> Paging {
        let mut paging = self.windowed(window, 0);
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
            (w.tokens.div_ceil(self.page_size) + 1).min(self.most_pages())
        })
    }

    /// The windowed pages a slot-seated lane cycles through: its window
    /// and the most one fire's rows add past it.
    #[must_use]
    pub fn window_ring(&self) -> u32 {
        self.window.map_or(self.pages_per_slot, |w| {
            (self.window_held() + w.fire_pages).min(self.most_pages())
        })
    }

    /// The most pages a set holds between its fires and in one: the
    /// context's, which bounds no window that spans it.
    fn most_pages(&self) -> u32 {
        match self.window {
            Some(window) if window.tokens >= self.context() => u32::MAX,
            _ => self.pages_per_slot,
        }
    }

    /// The most pages a lane's table names in a fire of `rows`: the
    /// context's, or, where a set outlives it, its window's and the fire's,
    /// the first and the last of which may each stand part empty. Weighed at
    /// the rows a fire is laid for, not at the widest asked: a set takes no
    /// more of the pool for it.
    #[must_use]
    pub fn table_pages(&self, rows: u32) -> u32 {
        match self.window {
            Some(Windowed {
                tokens,
                outlives: true,
                ..
            }) => (self.pages_per_slot)
                .max(tokens.div_ceil(self.page_size) + rows.div_ceil(self.page_size) + 2),
            _ => self.pages_per_slot,
        }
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
                let kept = if window.outlives {
                    self.window_ring()
                } else {
                    0
                };
                1 + (pages.min(u64::from(self.window_ring()) + if short { past } else { past / 2 }))
                    .max(u64::from(kept))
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

/// The slot of the null chunk no lane's rows lie in and nothing reads, of a
/// list of `per_chunk` slots of `slot_bytes` a chunk: its last, where the null
/// slots of the pool's other shapes (`others`, their bytes) end before it.
/// What a table names until the device says a page.
#[must_use]
pub fn stand_in(
    per_chunk: u32,
    slot_bytes: u64,
    others: impl IntoIterator<Item = u64>,
) -> Option<u32> {
    let last = per_chunk.checked_sub(1).filter(|&last| last > 0)?;
    let first = u64::from(last) * slot_bytes;
    (slot_bytes > 0 && others.into_iter().all(|bytes| bytes <= first)).then_some(last)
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
    /// Holds the pages it names to the `room` staged for them: past it lie
    /// the numbers staged next.
    ///
    /// # Errors
    ///
    /// More pages than that.
    pub fn fits(&self, room: u64) -> Result<()> {
        let need = self.indices.len() as u64;
        match need > room {
            true => Err(Fault::Ceiling {
                what: "pages the tables of a fire name",
                need,
                have: room,
            }),
            false => Ok(()),
        }
    }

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

    #[test]
    fn a_slot_keeps_its_own_run_of_pages() {
        let paging = Paging::of(16, 64, 4, 16).expect("a page size of 16 spells geometry");
        assert_eq!(paging.run(1, 20), Ok(vec![4, 5]));
        assert_eq!(
            paging.run(0, 68),
            Err(Fault::Ceiling {
                what: "kv tokens in one slot",
                need: 68,
                have: 64,
            })
        );
    }

    #[test]
    fn a_held_sequence_holds_its_window_and_no_fire_past_it() {
        let of = || Paging::of(16, 1024, 1, 64).expect("a page size of 16 spells geometry");
        // A 32-token window straddles 3 pages; a fire of 100 rows adds 8.
        let sliding = |tokens| {
            Some(Sliding {
                tokens,
                outlives: false,
            })
        };
        let fired = of().windowed(sliding(32), 100);
        let held = of().held(sliding(32));
        assert_eq!(fired.window_held(), 3);
        assert_eq!(fired.window_ring(), 3 + 8);
        assert_eq!(held.window_held(), 3);
        assert_eq!(held.window_ring(), 3, "no fire's pages past the window");
        // A window spanning the context is none: every page held.
        assert_eq!(of().held(sliding(4096)).window_ring(), 64);
        assert_eq!(of().held(None), of().windowed(None, 100));
    }

    /// A codec of a 400-row window beside a text of 8192 tokens: its tables are
    /// room for the window and the fire a load lays, 512 rows or the 10240 it
    /// was asked for, and one sequence is no longer for either. At a context
    /// under the window it slides all the same, where a text's rows end.
    #[test]
    fn a_codec_asks_its_tables_room_of_the_fire_laid_and_no_longer_sequence() {
        let paged = |context, outlives, rows| {
            let paging = Paging::of(16, context, 1, 512).expect("a paging");
            paging.windowed(
                Some(Sliding {
                    tokens: 400,
                    outlives,
                }),
                rows,
            )
        };
        let codec = |context, rows| paged(context, true, rows).table_pages(rows) * 16;
        assert_eq!(codec(256, 512), 400 + 512 + 32);
        assert_eq!(codec(8192, 512), 8192);
        assert_eq!(codec(8192, 10_240), 400 + 10_240 + 32);
        assert_eq!(paged(8192, true, 10_240).context(), 8192);
        assert_eq!(paged(8192, false, 10_240).table_pages(10_240) * 16, 8192);
        assert_eq!(paged(256, false, 512).window, None);
        assert_eq!(paged(256, true, 512).window_ring(), 26 + 33);
        assert_eq!(paged(8192, true, 10_240).window_ring(), 512);
    }
}
