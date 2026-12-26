use crate::handle::Tensor;
use poem_compiler::CompiledModel;
use poem_exec::fire::{MaskSpan, WindowTable, fallback};
use poem_exec::store::check::{self, rebase};
use poem_ir::{Dtype, Trace};

use crate::inputs::Inputs;
use crate::trace::Handles;

/// A handle not yet bound to an input.
const NIL: u32 = u32::MAX;
use crate::error::{Fault, Result};

#[derive(Debug, Clone)]
pub struct Window {
    pub span: MaskSpan,

    pub indptr_host: Vec<i32>,

    pub indptr: Tensor,

    pub pass: u32,
    pub passes: u32,

    pub patch: MaskSpan,

    /// This region's span of the voxel axis (clips as lanes, voxels as
    /// rows): the one window a spatial launch covers.
    pub voxel: MaskSpan,

    /// The token rows this region reads: its span, or on another axis its
    /// classes' (`fallback::token_reach`).
    pub tokens: MaskSpan,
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
            && held.tokens == window.tokens
            && held.indptr_host == window.indptr_host
            && held.pass == window.pass
            && held.passes == window.passes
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

impl Windows {
    pub fn of(
        trace: &Trace,
        compiled: &CompiledModel,
        tables: poem_ir::PerAxis<&WindowTable>,
        indptr_host: &[i32],
        run_caps: &[u32],
        run_passes: &[u32],
    ) -> Result<Windows> {
        let (classes, patches, voxels) = (
            tables[poem_ir::RowAxis::Tokens],
            tables[poem_ir::RowAxis::Patches],
            tables[poem_ir::RowAxis::Voxels],
        );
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
            let reach = match axis {
                poem_ir::RowAxis::Tokens => None,
                _ => Some(fallback::token_reach(classes, &region.mask)),
            };
            of_region.push((runs.len() as u32, spans.len() as u32));
            for (i, &span) in spans.iter().enumerate() {
                let window = Window {
                    span,
                    indptr_host: match axis {
                        poem_ir::RowAxis::Tokens if capped => vec![0, span.rows as i32],
                        poem_ir::RowAxis::Tokens => rebase(indptr_host, span)?,
                        poem_ir::RowAxis::Patches | poem_ir::RowAxis::Voxels => Vec::new(),
                    },
                    indptr: Tensor::new(NIL, 0, 1, Dtype::I32),
                    patch,
                    voxel,
                    tokens: reach.unwrap_or(span),
                    pass: (i as u32) % passes,
                    passes,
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

    /// One window, `span`, every region's: a program traced outside a
    /// walk of the template (a readout program over a fire's rows).
    #[must_use]
    pub fn single(span: MaskSpan, indptr_host: Vec<i32>) -> Windows {
        Windows {
            windows: vec![Window {
                span,
                indptr_host,
                indptr: Tensor::new(NIL, 0, 1, Dtype::I32),
                patch: MaskSpan::default(),
                voxel: MaskSpan::default(),
                tokens: span,
                pass: 0,
                passes: 1,
            }],
            runs: vec![0],
            of_region: vec![(0, 1)],
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.windows.len()
    }

    /// Every distinct window of the fire.
    #[must_use]
    pub fn all(&self) -> &[Window] {
        &self.windows
    }

    /// What of the windows a traced program depends on when no window's
    /// lane offsets reach the text (no recurrent-state map): the spans and
    /// passes, not each lane's row offsets.
    #[must_use]
    pub fn shape(&self) -> String {
        let spans: Vec<_> = self
            .windows
            .iter()
            .map(|w| (w.span, w.pass, w.passes, w.patch, w.voxel, w.tokens))
            .collect();
        format!("{spans:?}|{:?}|{:?}", self.runs, self.of_region)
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
        }
        out
    }

    /// Lands every window's integer tables as fire inputs.
    pub fn bind(&mut self, handles: &Handles, inputs: &mut Inputs) -> Result<()> {
        let mut take = |vector: &[i32]| -> Tensor {
            let t = inputs.i32s(handles, vector, 1);
            Tensor::new(t.buf, vector.len() as u32, 1, Dtype::I32)
        };
        for window in &mut self.windows {
            window.indptr = take(&window.indptr_host);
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
    pub fn max_runs(&self) -> u32 {
        self.of_region
            .iter()
            .map(|&(_, runs)| runs)
            .max()
            .unwrap_or(1)
            .max(1)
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
