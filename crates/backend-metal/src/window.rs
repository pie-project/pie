//! A fire's windows as this engine binds them: where the rows of each start
//! is the shared cut's ([`poem_exec::fire::window`]), and here is what a
//! copied one carries of the fire's per-row tables, packed into one buffer.

use std::ops::Deref;

use crate::kernels_metal::Tensor;
use poem_compiler::CompiledModel;
use poem_exec::fire::window::{self, Copied, Copying, Cutting, Pages, Refused};
use poem_exec::fire::{LaneRow, MaskSpan, WindowTable, fallback};
use poem_exec::store::check;
use poem_exec::store::kv::Geometry;
use poem_ir::{Dtype, PerAxis, RowAxis, Trace};

use crate::device::Handles;
use crate::device::handles::NIL;
use crate::error::{Fault, Result};

/// A window and its tables' views.
#[derive(Debug, Clone)]
pub struct Window {
    cut: window::Window,
    pub indptr: Tensor,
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
    host: [Vec<i32>; 4],
    pub rows: Tensor,
    pub positions: Tensor,
    pub rotations: Tensor,
    pub request_of_token: Tensor,
    pub page_tables: Vec<GatheredTable>,
}

#[derive(Debug, Clone, Copy)]
pub struct GatheredTable {
    pub page_indptr: Tensor,
    pub page_indices: Tensor,
    pub last_page_lens: Tensor,
    pub kv_len: Tensor,
}

/// What a copied window carries beside its bf16 and f32 token rows
/// (`dispatch::copy`): each gathered row's mask word and mask row, and the
/// integer token rows a region only reads (its row gather moves i32).
pub const CARRIES: fallback::Carries = fallback::Carries {
    masks: true,
    read_ints: true,
    every_dtype: false,
};

#[derive(Debug, Clone, Copy)]
pub struct Copies<'a> {
    pub bucket: u32,
    pub enabled: bool,
    pub page_tables: &'a [Geometry],
    pub positions: &'a [i32],
    pub rotations: &'a [i32],
    pub request_of_token: &'a [i32],
}

#[derive(Debug, Clone, Default)]
pub struct Windows(window::Windows<Window>);

impl Deref for Windows {
    type Target = window::Windows<Window>;

    fn deref(&self) -> &window::Windows<Window> {
        &self.0
    }
}

const UNBOUND: Tensor = Tensor::new(NIL, 0, 1, Dtype::I32);

fn gathered(copied: &Copied, tables: &Copies<'_>) -> Gathered {
    Gathered {
        host: [
            copied.rows.clone(),
            copied.relay(tables.positions, [0]),
            copied.relay(tables.rotations, [0]),
            copied.relay(tables.request_of_token, [0]),
        ],
        rows: UNBOUND,
        positions: UNBOUND,
        rotations: UNBOUND,
        request_of_token: UNBOUND,
        page_tables: Vec::new(),
    }
}

impl Windows {
    /// One region's window over a lane of one row and a clip of `voxels`.
    pub(crate) fn one_row(voxels: u32) -> Windows {
        let row = MaskSpan {
            rows: 1,
            lanes: 1,
            ..MaskSpan::default()
        };
        Windows(window::Windows::laid([vec![Window {
            cut: window::Window {
                axis: RowAxis::Tokens,
                span: row,
                tokens: row,
                patch: row,
                voxel: MaskSpan {
                    rows: voxels,
                    ..row
                },
                bounds: vec![0, 1],
                groups: Vec::new(),
                copied: None,
            },
            indptr: Tensor::new(NIL, 2, 1, Dtype::I32),
            gathered: None,
        }]]))
    }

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
                    Refused::Unheld(why) => Fault::program("window::cut", why),
                }
            })?;
        Ok(Windows(windows.map(|cut| Window {
            gathered: cut.copied.as_ref().map(|copied| gathered(copied, &copies)),
            cut,
            indptr: UNBOUND,
        })))
    }

    /// Every window's tables, one after another.
    #[must_use]
    pub fn packed(&self) -> Vec<i32> {
        let mut out: Vec<i32> = Vec::new();
        for window in self.all() {
            out.extend_from_slice(&window.bounds);
            let (Some(copied), Some(gathered)) = (&window.cut.copied, &window.gathered) else {
                continue;
            };
            out.extend(gathered.host.iter().flatten());
            out.extend(copied.pages.iter().flat_map(tables_of).flatten());
        }
        out
    }

    /// Binds the tables [`Self::packed`] laid at `packed`.
    pub fn bind(&mut self, handles: &Handles, packed: u32) -> Result<()> {
        let mut at = 0u64;
        let mut take = |ints: &[i32]| -> Result<Tensor> {
            let bytes = ints.len() as u64 * 4;
            let cut = handles.cut(packed, at, bytes)?;
            at += bytes;
            Ok(Tensor::new(cut, ints.len() as u32, 1, Dtype::I32))
        };
        for window in self.0.all_mut() {
            window.indptr = take(&window.cut.bounds)?;
            let (Some(copied), Some(gathered)) = (&window.cut.copied, &mut window.gathered) else {
                continue;
            };
            let [rows, positions, rotations, requests] = &gathered.host;
            gathered.rows = take(rows)?;
            gathered.positions = take(positions)?;
            gathered.rotations = take(rotations)?;
            gathered.request_of_token = take(requests)?;
            for pages in &copied.pages {
                let [indptr, indices, last, len] = tables_of(pages);
                gathered.page_tables.push(GatheredTable {
                    page_indptr: take(indptr)?,
                    page_indices: take(indices)?,
                    last_page_lens: take(last)?,
                    kv_len: take(len)?,
                });
            }
        }
        Ok(())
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
