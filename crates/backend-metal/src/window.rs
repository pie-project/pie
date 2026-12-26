use crate::kernels_metal::Tensor;
use poem_compiler::CompiledModel;
use poem_exec::fire::{MaskSpan, WindowTable, fallback};
use poem_exec::store::check::{self, rebase};
use poem_exec::store::kv::Geometry;
use poem_ir::{Dtype, Trace};

use crate::device::Handles;
use crate::device::handles::NIL;
use crate::error::{Fault, Result};

#[derive(Debug, Clone)]
pub struct Window {
    pub span: MaskSpan,
    pub indptr_host: Vec<i32>,
    pub indptr: Tensor,
    pub gathered: Option<Gathered>,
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
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Windows {
    windows: Vec<Window>,
    runs: Vec<u32>,
    of_region: Vec<(u32, u32)>,
}

fn seat(windows: &mut Vec<Window>, window: Window) -> u32 {
    let same = |held: &Window| {
        held.span == window.span
            && [held.patch, held.voxel, held.tokens] == [window.patch, window.voxel, window.tokens]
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
            page_tables,
        }),
        patch: MaskSpan::default(),
        voxel: MaskSpan::default(),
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
        Windows {
            windows: vec![Window {
                span: row,
                tokens: row,
                indptr_host: vec![0, 1],
                indptr: Tensor::new(NIL, 2, 1, Dtype::I32),
                gathered: None,
                patch: row,
                voxel: MaskSpan {
                    rows: voxels,
                    ..row
                },
            }],
            runs: vec![0],
            of_region: vec![(0, 1)],
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn of(
        trace: &Trace,
        compiled: &CompiledModel,
        classes: &WindowTable,
        patches: &WindowTable,
        voxels: &WindowTable,
        indptr_host: &[i32],
        copies: Copies<'_>,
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
            let patch = fallback::side_span(trace, patches, region, poem_ir::RowAxis::Patches)
                .map_err(|runs| Fault::Fragmented {
                    region: at as u32,
                    runs,
                    promised: None,
                })?;
            let voxel = fallback::side_span(trace, voxels, region, poem_ir::RowAxis::Voxels)
                .map_err(|runs| Fault::Fragmented {
                    region: at as u32,
                    runs,
                    promised: None,
                })?;
            // Keep this refusal before the cut: input reservation bounds cut spans by it.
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

            let reach = (axis != poem_ir::RowAxis::Tokens)
                .then(|| fallback::token_reach(classes, &region.mask));
            of_region.push((runs.len() as u32, spans.len() as u32));
            for &span in &spans {
                let window = Window {
                    span,
                    tokens: reach.unwrap_or(span),
                    indptr_host: match axis {
                        poem_ir::RowAxis::Tokens => rebase(indptr_host, span)?,
                        poem_ir::RowAxis::Patches | poem_ir::RowAxis::Voxels => Vec::new(),
                    },
                    indptr: Tensor::new(NIL, 0, 1, Dtype::I32),
                    gathered: None,
                    patch,
                    voxel,
                };
                runs.push(seat(&mut windows, window));
            }
        }

        Ok(Windows {
            windows,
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
            for table in &gathered.page_tables {
                out.extend_from_slice(&table.page_indptr_host);
                out.extend_from_slice(&table.page_indices_host);
                out.extend_from_slice(&table.last_page_lens_host);
                out.extend_from_slice(&table.kv_len_host);
            }
        }
        out
    }

    pub fn bind(&mut self, handles: &Handles, packed: u32) -> Result<()> {
        let mut at = 0u64;
        let mut take = |vector: &[i32]| -> Result<Tensor> {
            let rows = vector.len() as u32;
            let bytes = u64::from(rows) * 4;
            let cut = handles.cut(packed, at, bytes)?;
            at += bytes;
            Ok(Tensor::new(cut, rows, 1, Dtype::I32))
        };
        for window in &mut self.windows {
            window.indptr = take(&window.indptr_host)?;
            let Some(gathered) = &mut window.gathered else {
                continue;
            };
            gathered.rows = take(&gathered.rows_host)?;
            gathered.positions = take(&gathered.positions_host)?;
            gathered.rotations = take(&gathered.rotations_host)?;
            gathered.request_of_token = take(&gathered.request_of_token_host)?;
            for table in &mut gathered.page_tables {
                table.page_indptr = take(&table.page_indptr_host)?;
                table.page_indices = take(&table.page_indices_host)?;
                table.last_page_lens = take(&table.last_page_lens_host)?;
                table.kv_len = take(&table.kv_len_host)?;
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

    /// Run `run` of region `region`'s window; `None` past the runs this
    /// fire cut the region into ([`Self::runs`]).
    #[must_use]
    pub fn at(&self, region: u32, run: u32) -> Option<&Window> {
        self.of_region
            .get(region as usize)
            .filter(|&&(_, runs)| run < runs)
            .and_then(|&(start, _)| self.runs.get((start + run) as usize))
            .and_then(|index| self.windows.get(*index as usize))
    }

    /// The regions this fire's windows are cut over.
    #[must_use]
    pub fn regions(&self) -> usize {
        self.of_region.len()
    }
}

pub fn no_schedule_straddles_its_readers(trace: &Trace, compiled: &CompiledModel) -> Result<()> {
    Ok(check::no_schedule_straddles_its_readers(trace, compiled)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem_exec::fire::ClassWindow;

    use poem_ir::ClassSet;

    fn table() -> WindowTable {
        WindowTable::new(vec![
            ClassWindow {
                row_offset: 0,
                rows: 10,
                lane_offset: 0,
                lanes: 2,
            },
            ClassWindow {
                row_offset: 10,
                rows: 3,
                lane_offset: 2,
                lanes: 3,
            },
        ])
    }

    #[test]
    fn a_mask_over_both_classes_is_the_whole_fire() {
        let span = table()
            .span(&ClassSet::of([0, 1]))
            .expect("consecutive")
            .expect("non-empty");
        assert_eq!(span.row_offset, 0);
        assert_eq!(span.rows, 13);
        assert_eq!(span.lane_offset, 0);
        assert_eq!(span.lanes, 5);
    }
}
