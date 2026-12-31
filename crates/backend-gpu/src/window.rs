//! A fire's windows as this engine binds them: where the rows of each start
//! is the shared cut's ([`poem_exec::fire::window`]), and here is what a
//! copied one carries of the fire's per-row tables, packed into one buffer.

use std::ops::Deref;

use crate::kernels_slang::Tensor;
use poem_compiler::CompiledModel;
use poem_exec::fire::window::{self, Copied, Copying, Cutting, Pages, Refused};
use poem_exec::fire::{LaneRow, WindowTable, fallback};
use poem_exec::store::check;
use poem_exec::store::kv::Geometry;
use poem_ir::{Dtype, PerAxis, Trace};

use crate::backend::GpuApi;
use crate::error::{Fault, Result};
use crate::handles::{Handles, NIL};

/// A window and its tables' views.
#[derive(Debug, Clone)]
pub struct Window {
    cut: window::Window,

    pub indptr: Tensor,

    /// The int of the fire's packed table [`Self::indptr`] starts at
    /// ([`Windows::table`] binds the table whole).
    pub indptr_at: u32,

    pub gathered: Option<Gathered>,
}

impl Deref for Window {
    type Target = window::Window;

    fn deref(&self) -> &window::Window {
        &self.cut
    }
}

/// The fire's per-row tables as a copied window's rows read them.
#[derive(Debug, Clone)]
pub struct Gathered {
    /// Each table's rows in the order of the fields below.
    host: [Vec<i32>; TABLES],

    pub rows: Tensor,

    pub positions: Tensor,

    pub rotations: Tensor,

    pub request_of_token: Tensor,

    /// The window's rows of the rows' table (`mask::row_table`), relayed as
    /// its positions are: a mask is per-row data, and the plane its entries
    /// point into stays where the fire staged it.
    pub row_table: Tensor,

    /// The window's rows' keys (two ints a row).
    pub spans: Tensor,

    /// The window's rows' last keys.
    pub lasts: Tensor,

    pub page_tables: Vec<GatheredTable>,
}

const TABLES: usize = 7;

#[derive(Debug, Clone, Copy)]
pub struct GatheredTable {
    pub page_indptr: Tensor,

    pub page_indices: Tensor,

    pub last_page_lens: Tensor,

    pub kv_len: Tensor,
}

#[derive(Debug, Clone, Copy)]
pub struct Copies<'a> {
    pub bucket: u32,

    pub enabled: bool,

    pub page_tables: &'a [Geometry],

    pub positions: &'a [i32],

    pub rotations: &'a [i32],

    pub request_of_token: &'a [i32],

    /// The fire's rows' table (`mask::row_table`).
    pub row_table: &'a [i32],

    /// The fire's rows' keys, two ints a row; empty where none is read.
    pub spans: &'a [i32],

    /// The fire's rows' last keys, an int a row; empty where none is read.
    pub lasts: &'a [i32],
}

#[derive(Debug, Clone, Default)]
pub struct Windows {
    windows: window::Windows<Window>,

    /// The fire's packed table bound whole, once [`Windows::bind`] has.
    table: Option<Tensor>,
}

impl Deref for Windows {
    type Target = window::Windows<Window>;

    fn deref(&self) -> &window::Windows<Window> {
        &self.windows
    }
}

/// What a copied window carries beside its token rows: each row's mask
/// entry ([`Gathered::row_table`]), the plane it points into staying whole
/// where the fire staged it. A mask is per-row data, so a mask-reading
/// region copies as one that reads none.
pub const CARRIES: fallback::Carries = fallback::Carries {
    masks: true,
    read_ints: false,
    every_dtype: false,
};

/// The ints each packed table starts on a multiple of: a binding starts no
/// lower on any device ([`crate::arena::ALIGN`]).
pub(crate) const GRAIN: u64 = crate::arena::ALIGN / 4;

const UNBOUND: Tensor = Tensor::new(NIL, 0, 1, Dtype::I32);

fn gathered(copied: &Copied, tables: &Copies<'_>) -> Gathered {
    // A table the fire holds none of is read by no region of it.
    let held = |table: &[i32], rows: Vec<i32>| {
        if table.is_empty() { Vec::new() } else { rows }
    };
    Gathered {
        host: [
            copied.rows.clone(),
            copied.relay(tables.positions, [0]),
            copied.relay(tables.rotations, [0]),
            copied.relay(tables.request_of_token, [0]),
            copied.relay(tables.row_table, [0, 0, crate::mask::NONE as i32, 0]),
            held(tables.spans, copied.relay(tables.spans, [0; 2])),
            held(tables.lasts, copied.relay(tables.lasts, [0])),
        ],
        rows: UNBOUND,
        positions: UNBOUND,
        rotations: UNBOUND,
        request_of_token: UNBOUND,
        row_table: UNBOUND,
        spans: UNBOUND,
        lasts: UNBOUND,
        page_tables: Vec::new(),
    }
}

impl Windows {
    pub fn of(
        trace: &Trace,
        compiled: &CompiledModel,
        tables: PerAxis<&WindowTable>,
        bounds: &[i32],
        copies: Copies<'_>,
        held_to: Option<&[LaneRow]>,
    ) -> Result<Windows> {
        let carries = |region: &poem_compiler::Region| {
            fallback::copyable_mask(trace, compiled, &region.mask, CARRIES)
        };
        let cutting = Cutting {
            copies: copies.enabled.then_some(Copying {
                bucket: copies.bucket,
                pages: copies.page_tables,
                carries: &carries,
            }),
            grouped: false,
            held_to,
        };
        let windows =
            window::Windows::cut(trace, compiled, tables, bounds, &cutting).map_err(|refused| {
                match refused {
                    Refused::Broken(broken) => Fault::Fragmented {
                        region: broken.region,
                        runs: broken.runs,
                        promised: broken.promised,
                    },
                    Refused::Bounds(fault) => fault.into(),
                    Refused::Unheld(why) => Fault::Program {
                        at: "window::cut",
                        why,
                    },
                }
            })?;
        Ok(Windows {
            windows: windows.map(|cut| Window {
                gathered: cut.copied.as_ref().map(|copied| gathered(copied, &copies)),
                cut,
                indptr: UNBOUND,
                indptr_at: 0,
            }),
            table: None,
        })
    }

    /// Whether a window gathers its rows (a gather of token ids there reads
    /// them compacted, not as the fire lays them).
    #[must_use]
    pub fn gathers(&self) -> bool {
        self.all().iter().any(|window| window.gathered.is_some())
    }

    /// Every window's tables, one after another, each from a [`GRAIN`].
    #[must_use]
    pub fn packed(&self) -> Vec<i32> {
        let mut out: Vec<i32> = Vec::new();
        let mut lay = |table: &[i32]| {
            out.resize(out.len().next_multiple_of(GRAIN as usize), 0);
            out.extend_from_slice(table);
        };
        for window in self.all() {
            lay(&window.bounds);
            let (Some(copied), Some(gathered)) = (&window.cut.copied, &window.gathered) else {
                continue;
            };
            gathered.host.iter().for_each(|table| lay(table));
            (copied.pages.iter().flat_map(tables_of)).for_each(|table| lay(table));
        }
        out
    }

    /// Binds the tables [`Self::packed`] laid at `packed`.
    pub fn bind<B: GpuApi>(&mut self, handles: &Handles<B>, packed: u32) -> Result<()> {
        let mut at = 0u64;
        let take = |at: &mut u64, ints: &[i32], cols: u32, dtype: Dtype| -> Result<Tensor> {
            let bytes = ints.len() as u64 * 4;
            *at = at.next_multiple_of(GRAIN * 4);
            let cut = handles.window(packed, *at, bytes)?;
            *at += bytes;
            Ok(Tensor::new(cut, ints.len() as u32 / cols, cols, dtype))
        };
        for window in self.windows.all_mut() {
            at = at.next_multiple_of(GRAIN * 4);
            window.indptr_at = crate::inputs::count("window table words", at / 4)?;
            window.indptr = take(&mut at, &window.cut.bounds, 1, Dtype::I32)?;
            let (Some(copied), Some(gathered)) = (&window.cut.copied, &mut window.gathered) else {
                continue;
            };
            let [rows, positions, rotations, requests, table, spans, lasts] = &gathered.host;
            gathered.rows = take(&mut at, rows, 1, Dtype::I32)?;
            gathered.positions = take(&mut at, positions, 1, Dtype::I32)?;
            gathered.rotations = take(&mut at, rotations, 1, Dtype::I32)?;
            gathered.request_of_token = take(&mut at, requests, 1, Dtype::I32)?;
            gathered.row_table = take(
                &mut at,
                table,
                crate::kernels_slang::attn::sdpa::ROW_WORDS,
                Dtype::U32,
            )?;
            gathered.spans = take(&mut at, spans, 2, Dtype::I32)?;
            gathered.lasts = take(&mut at, lasts, 1, Dtype::I32)?;
            for pages in &copied.pages {
                let [indptr, indices, last, len] = tables_of(pages);
                gathered.page_tables.push(GatheredTable {
                    page_indptr: take(&mut at, indptr, 1, Dtype::I32)?,
                    page_indices: take(&mut at, indices, 1, Dtype::I32)?,
                    last_page_lens: take(&mut at, last, 1, Dtype::I32)?,
                    kv_len: take(&mut at, len, 1, Dtype::I32)?,
                });
            }
        }
        let ints = crate::inputs::count("window table words", at / 4)?;
        self.table = Some(Tensor::new(packed, ints, 1, Dtype::I32));
        Ok(())
    }

    /// The fire's packed table, bound whole, once [`Self::bind`] has.
    #[must_use]
    pub fn table(&self) -> Tensor {
        self.table.unwrap_or(UNBOUND)
    }
}

/// A copy's page table in the order it is packed.
fn tables_of(pages: &Pages) -> [&Vec<i32>; 4] {
    [
        &pages.indptr,
        &pages.indices,
        &pages.last_page_len,
        &pages.kv_len,
    ]
}

pub fn no_schedule_straddles_its_readers(trace: &Trace, compiled: &CompiledModel) -> Result<()> {
    Ok(check::no_schedule_straddles_its_readers(trace, compiled)?)
}
