use crate::kernels_slang::Tensor;
use poem_compiler::CompiledModel;
use poem_exec::fire::{MaskSpan, WindowTable, fallback};
use poem_exec::store::check::{self, rebase};
use poem_exec::store::kv::Geometry;
use poem_ir::{Dtype, Trace};

use crate::backend::GpuApi;
use crate::error::{Fault, Result};
use crate::handles::{Handles, NIL};

#[derive(Debug, Clone)]
pub struct Window {
    pub span: MaskSpan,

    pub indptr_host: Vec<i32>,

    pub indptr: Tensor,

    /// The int of the fire's packed table [`Self::indptr`] starts at
    /// ([`Windows::table`] binds the table whole).
    pub indptr_at: u32,

    pub gathered: Option<Gathered>,

    pub pass: u32,
    pub passes: u32,

    pub patch: MaskSpan,

    pub voxel: MaskSpan,

    /// The token rows it reads: `span`'s, or a region's on another axis
    /// ([`fallback::token_reach`]).
    pub tokens: MaskSpan,
}

#[derive(Debug, Clone)]
pub struct Gathered {
    pub runs: Vec<MaskSpan>,

    pub rows_host: Vec<i32>,

    pub rows: Tensor,

    pub positions_host: Vec<i32>,

    pub positions: Tensor,

    pub rotations_host: Vec<i32>,

    pub rotations: Tensor,

    pub request_of_token_host: Vec<i32>,

    pub request_of_token: Tensor,

    /// The window's rows' mask entries (two words a row, as the fire's),
    /// relayed as its positions are: a mask is per-row data, and the plane
    /// they point into stays where the fire staged it.
    /// Bit for bit the u32 words, packed with the window's other ints.
    pub mask_words_host: Vec<i32>,

    pub mask_words: Tensor,

    /// The window's rows' keys (two ints a row), relayed as its positions.
    pub spans_host: Vec<i32>,

    pub spans: Tensor,

    /// The window's rows' last keys, relayed as its positions.
    pub lasts_host: Vec<i32>,

    pub lasts: Tensor,

    pub page_tables: Vec<GatheredTable>,
}

#[derive(Debug, Clone)]
pub struct GatheredTable {
    pub page_indptr_host: Vec<i32>,

    pub page_indices_host: Vec<i32>,

    pub last_page_lens_host: Vec<i32>,

    pub kv_len_host: Vec<i32>,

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

    /// The fire's mask entries, two words a row (`mask::Staged::words`);
    /// empty where no lane states a mask, every row's entry then stating
    /// none.
    pub mask_words: &'a [u32],

    /// The fire's rows' keys, two ints a row; empty where none is read.
    pub spans: &'a [i32],

    /// The fire's rows' last keys, an int a row; empty where none is read.
    pub lasts: &'a [i32],
}

impl Copies<'_> {
    #[must_use]
    pub fn off() -> Copies<'static> {
        Copies {
            bucket: 0,
            enabled: false,
            page_tables: &[],
            positions: &[],
            rotations: &[],
            request_of_token: &[],
            mask_words: &[],
            spans: &[],
            lasts: &[],
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Windows {
    windows: Vec<Window>,

    /// The fire's packed table bound whole, once [`Windows::bind`] has.
    table: Option<Tensor>,

    runs: Vec<u32>,

    of_region: Vec<(u32, u32)>,
}

impl Windows {
    /// Whether a window gathers its rows (a gather of token ids there reads
    /// them compacted, not as the fire lays them).
    #[must_use]
    pub fn gathers(&self) -> bool {
        self.windows.iter().any(|w| w.gathered.is_some())
    }
}

/// What a copied window carries beside its token rows: each row's mask
/// entry ([`Gathered::mask_words`]), the plane it points into staying whole
/// where the fire staged it. A mask is per-row data, so a mask-reading
/// region copies as one that reads none.
pub const CARRIES: fallback::Carries = fallback::Carries {
    masks: true,
    read_ints: false,
    every_dtype: false,
};

fn seat(windows: &mut Vec<Window>, window: Window) -> u32 {
    let same = |held: &Window| {
        held.span == window.span
            && [held.patch, held.voxel, held.tokens] == [window.patch, window.voxel, window.tokens]
            && held.pass == window.pass
            && held.passes == window.passes
            && held.gathered.as_ref().map(|g| &g.runs) == window.gathered.as_ref().map(|g| &g.runs)
    };
    let index = match windows.iter().position(same) {
        Some(index) => index,
        None => {
            windows.push(window);
            windows.len() - 1
        }
    };
    index as u32
}

fn gather_of(runs: &[MaskSpan], indptr_host: &[i32], copies: Copies<'_>) -> Window {
    let mut rows_host: Vec<i32> = Vec::new();
    let mut lanes: Vec<usize> = Vec::new();
    let mut bounds: Vec<i32> = vec![0];
    for run in runs {
        for row in run.row_offset..run.row_offset + run.rows {
            rows_host.push(row as i32);
        }
        for lane in run.lane_offset..run.lane_offset + run.lanes {
            let lane = lane as usize;

            let width = indptr_host
                .get(lane + 1)
                .zip(indptr_host.get(lane))
                .map_or(0, |(end, start)| end - start);
            bounds.push(bounds.last().copied().unwrap_or(0) + width);
            lanes.push(lane);
        }
    }

    let relay = |table: &[i32]| -> Vec<i32> {
        rows_host
            .iter()
            .map(|&row| table.get(row as usize).copied().unwrap_or(0))
            .collect()
    };
    let positions_host = relay(copies.positions);
    let rotations_host = relay(copies.rotations);
    let request_of_token_host = relay(copies.request_of_token);
    let mask_words_host: Vec<i32> = rows_host
        .iter()
        .flat_map(|&row| {
            let at = 2 * row as usize;
            match copies.mask_words.get(at..at + 2) {
                Some(entry) => [entry[0] as i32, entry[1] as i32],
                None => [crate::mask::NONE as i32, 0],
            }
        })
        .collect();

    let spans_host: Vec<i32> = rows_host
        .iter()
        .flat_map(|&row| {
            let at = 2 * row as usize;
            copies.spans.get(at..at + 2).unwrap_or(&[]).iter().copied()
        })
        .collect();

    let lasts_host: Vec<i32> = if copies.lasts.is_empty() {
        Vec::new()
    } else {
        relay(copies.lasts)
    };

    let page_tables = copies
        .page_tables
        .iter()
        .map(|table| {
            let mut page_indptr_host: Vec<i32> = vec![0];
            let mut page_indices_host: Vec<i32> = Vec::new();
            let mut last_page_lens_host: Vec<i32> = Vec::new();
            let mut kv_len_host: Vec<i32> = Vec::new();
            for &lane in &lanes {
                let start = table.indptr.get(lane).copied().unwrap_or(0).max(0) as usize;
                let end = table.indptr.get(lane + 1).copied().unwrap_or(0).max(0) as usize;
                let pages = table.indices.get(start..end).unwrap_or(&[]);
                page_indices_host.extend_from_slice(pages);
                page_indptr_host.push(page_indices_host.len() as i32);
                last_page_lens_host.push(table.last_page_len.get(lane).copied().unwrap_or(0));
                kv_len_host.push(table.kv_len.get(lane).copied().unwrap_or(0));
            }
            GatheredTable {
                page_indptr_host,
                page_indices_host,
                last_page_lens_host,
                kv_len_host,
                page_indptr: Tensor::new(NIL, 0, 1, Dtype::I32),
                page_indices: Tensor::new(NIL, 0, 1, Dtype::I32),
                last_page_lens: Tensor::new(NIL, 0, 1, Dtype::I32),
                kv_len: Tensor::new(NIL, 0, 1, Dtype::I32),
            }
        })
        .collect();

    let span = MaskSpan {
        row_offset: 0,
        rows: rows_host.len() as u32,
        lane_offset: 0,
        lanes: lanes.len() as u32,
    };
    Window {
        span,
        tokens: span,
        indptr_host: bounds,
        indptr: Tensor::new(NIL, 0, 1, Dtype::I32),
        indptr_at: 0,
        gathered: Some(Gathered {
            runs: runs.to_vec(),
            rows: Tensor::new(NIL, 0, 1, Dtype::I32),
            rows_host,
            positions: Tensor::new(NIL, 0, 1, Dtype::I32),
            positions_host,
            rotations: Tensor::new(NIL, 0, 1, Dtype::I32),
            rotations_host,
            request_of_token: Tensor::new(NIL, 0, 1, Dtype::I32),
            request_of_token_host,
            mask_words: Tensor::new(NIL, 0, 2, Dtype::U32),
            mask_words_host,
            spans: Tensor::new(NIL, 0, 2, Dtype::I32),
            spans_host,
            lasts: Tensor::new(NIL, 0, 1, Dtype::I32),
            lasts_host,
            page_tables,
        }),

        patch: MaskSpan::default(),
        voxel: MaskSpan::default(),
        pass: 0,
        passes: 1,
    }
}

impl Windows {
    #[allow(clippy::too_many_arguments)]
    pub fn of(
        trace: &Trace,
        compiled: &CompiledModel,
        classes: &WindowTable,
        patches: &WindowTable,
        voxels: &WindowTable,
        indptr_host: &[i32],
        copies: Copies<'_>,
        run_caps: &[u32],
        run_passes: &[u32],
    ) -> Result<Windows> {
        let mut windows: Vec<Window> = Vec::new();
        let mut runs: Vec<u32> = Vec::with_capacity(compiled.template().len());
        let mut of_region: Vec<(u32, u32)> = Vec::with_capacity(compiled.template().len());
        let mut spans: Vec<MaskSpan> = Vec::new();

        for (at, region) in compiled.template().iter().enumerate() {
            let axis = compiled.axis_of(at);
            match axis {
                poem_ir::RowAxis::Tokens => classes.spans_into(&region.mask, &mut spans),
                poem_ir::RowAxis::Patches => patches.spans_into(&region.mask, &mut spans),
                poem_ir::RowAxis::Voxels => voxels.spans_into(&region.mask, &mut spans),
            }

            let voxel = fallback::side_span(trace, voxels, region, poem_ir::RowAxis::Voxels)
                .map_err(|runs| Fault::Fragmented {
                    region: at as u32,
                    runs,
                    promised: None,
                })?;

            let patch = fallback::side_span(trace, patches, region, poem_ir::RowAxis::Patches)
                .map_err(|runs| Fault::Fragmented {
                    region: at as u32,
                    runs,
                    promised: None,
                })?;

            if let Some(promised) = fallback::own_runs_refused(compiled, axis, region, spans.len())
            {
                return Err(Fault::Fragmented {
                    region: at as u32,
                    runs: spans.len(),
                    promised,
                });
            }

            if spans.is_empty() {
                spans.push(MaskSpan::default());
            }

            if spans.len() > 1
                && copies.enabled
                && fallback::copies(compiled, axis, &region.mask, copies.bucket)
                && fallback::copyable_mask(trace, compiled, &region.mask, CARRIES)
            {
                let mut gathered = gather_of(&spans, indptr_host, copies);
                gathered.patch = patch;
                of_region.push((runs.len() as u32, 1));
                runs.push(seat(&mut windows, gathered));
                continue;
            }

            let cap = run_caps.get(at).copied().unwrap_or(0);
            let max_passes = run_passes.get(at).copied().unwrap_or(0);

            let (capped, passes) = if cap > 0 && max_passes > 1 {
                (
                    false,
                    poem_exec::fire::pass_spans(&mut spans, cap, max_passes),
                )
            } else {
                let capped = cap > 0 && spans.iter().any(|span| span.rows > cap);
                if capped {
                    poem_exec::fire::chunk_spans(&mut spans, cap);
                }
                (capped, 1)
            };
            let reach = (axis != poem_ir::RowAxis::Tokens)
                .then(|| fallback::token_reach(classes, &region.mask));
            of_region.push((runs.len() as u32, spans.len() as u32));
            for (i, &span) in spans.iter().enumerate() {
                let window = Window {
                    span,
                    tokens: reach.unwrap_or(span),
                    indptr_host: match axis {
                        poem_ir::RowAxis::Tokens if capped => vec![0, span.rows as i32],
                        poem_ir::RowAxis::Tokens => rebase(indptr_host, span)?,
                        poem_ir::RowAxis::Patches | poem_ir::RowAxis::Voxels => Vec::new(),
                    },
                    indptr: Tensor::new(NIL, 0, 1, Dtype::I32),
                    indptr_at: 0,
                    gathered: None,
                    patch,
                    voxel,
                    pass: (i as u32) % passes,
                    passes,
                };
                runs.push(seat(&mut windows, window));
            }
        }

        Ok(Windows {
            windows,
            table: None,
            runs,
            of_region,
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.windows.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.windows.is_empty()
    }

    #[must_use]
    pub fn packed(&self) -> Vec<i32> {
        let mut out: Vec<i32> = Vec::new();
        for window in &self.windows {
            out.extend_from_slice(&window.indptr_host);
            let Some(gathered) = &window.gathered else {
                continue;
            };
            out.extend_from_slice(&gathered.rows_host);
            out.extend_from_slice(&gathered.positions_host);
            out.extend_from_slice(&gathered.rotations_host);
            out.extend_from_slice(&gathered.request_of_token_host);
            out.extend_from_slice(&gathered.mask_words_host);
            out.extend_from_slice(&gathered.spans_host);
            out.extend_from_slice(&gathered.lasts_host);
            for table in &gathered.page_tables {
                out.extend_from_slice(&table.page_indptr_host);
                out.extend_from_slice(&table.page_indices_host);
                out.extend_from_slice(&table.last_page_lens_host);
                out.extend_from_slice(&table.kv_len_host);
            }
        }
        out
    }

    pub fn bind<B: GpuApi>(&mut self, handles: &Handles<B>, packed: u32) -> Result<()> {
        let ints = self.packed().len() as u32;
        self.table = Some(Tensor::new(packed, ints, 1, Dtype::I32));
        let mut at = 0u64;
        let take = |at: &mut u64, vector: &[i32]| -> Result<Tensor> {
            let rows = vector.len() as u32;
            let bytes = u64::from(rows) * 4;
            let cut = handles.window(packed, *at, bytes)?;
            *at += bytes;
            Ok(Tensor::new(cut, rows, 1, Dtype::I32))
        };
        for window in &mut self.windows {
            window.indptr_at = crate::inputs::count("window table words", at / 4)?;
            window.indptr = take(&mut at, &window.indptr_host)?;
            let Some(gathered) = &mut window.gathered else {
                continue;
            };
            gathered.rows = take(&mut at, &gathered.rows_host)?;
            gathered.positions = take(&mut at, &gathered.positions_host)?;
            gathered.rotations = take(&mut at, &gathered.rotations_host)?;
            gathered.request_of_token = take(&mut at, &gathered.request_of_token_host)?;
            let words = take(&mut at, &gathered.mask_words_host)?;
            gathered.mask_words = Tensor::new(words.buf, words.rows / 2, 2, Dtype::U32);
            let spans = take(&mut at, &gathered.spans_host)?;
            gathered.spans = Tensor::new(spans.buf, spans.rows / 2, 2, Dtype::I32);
            gathered.lasts = take(&mut at, &gathered.lasts_host)?;
            for table in &mut gathered.page_tables {
                table.page_indptr = take(&mut at, &table.page_indptr_host)?;
                table.page_indices = take(&mut at, &table.page_indices_host)?;
                table.last_page_lens = take(&mut at, &table.last_page_lens_host)?;
                table.kv_len = take(&mut at, &table.kv_len_host)?;
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn runs(&self, region: u32) -> u32 {
        self.of_region.get(region as usize).map_or(0, |held| held.1)
    }

    #[must_use]
    pub fn launches(&self) -> u32 {
        self.of_region.iter().map(|&(_, runs)| runs.max(1)).sum()
    }

    #[must_use]
    pub fn copied(&self) -> u32 {
        self.of_region
            .iter()
            .filter(|&&(start, _)| {
                self.runs
                    .get(start as usize)
                    .and_then(|&index| self.windows.get(index as usize))
                    .is_some_and(|window| window.gathered.is_some())
            })
            .count() as u32
    }

    #[must_use]
    pub fn max_runs(&self) -> u32 {
        self.of_region
            .iter()
            .map(|&(_, runs)| runs)
            .max()
            .unwrap_or(1)
            .max(1)
    }

    /// The fire's packed table, bound whole, once [`Self::bind`] has.
    #[must_use]
    pub fn table(&self) -> Tensor {
        self.table.unwrap_or(Tensor::new(NIL, 0, 1, Dtype::I32))
    }

    #[must_use]
    pub fn at(&self, region: u32, run: u32) -> &Window {
        self.of_region
            .get(region as usize)
            .filter(|&&(_, runs)| run < runs)
            .and_then(|&(start, _)| self.runs.get((start + run) as usize))
            .and_then(|index| self.windows.get(*index as usize))
            .unwrap_or_else(|| {
                panic!(
                    "region {region} has no run {run}; this fire cut it into {} \
                     over a template of {}",
                    self.runs(region),
                    self.of_region.len()
                )
            })
    }
}

pub fn no_schedule_straddles_its_readers(trace: &Trace, compiled: &CompiledModel) -> Result<()> {
    Ok(check::no_schedule_straddles_its_readers(trace, compiled)?)
}
