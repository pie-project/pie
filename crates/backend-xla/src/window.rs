use std::ops::Deref;

use crate::handle::Tensor;
use poem_compiler::CompiledModel;
use poem_exec::fire::window::{self, Cutting, Refused};
use poem_exec::fire::{LaneRow, MaskSpan, WindowTable};
use poem_exec::store::check;
use poem_ir::{Dtype, PerAxis, RowAxis, Trace};

use crate::inputs::Inputs;
use crate::trace::Handles;

/// A handle not yet bound to an input.
const NIL: u32 = u32::MAX;
use crate::error::{Fault, Result};

/// A window and the fire input its rows' bounds are.
#[derive(Debug, Clone)]
pub struct Window {
    cut: window::Window,

    pub indptr: Tensor,
}

impl Deref for Window {
    type Target = window::Window;

    fn deref(&self) -> &window::Window {
        &self.cut
    }
}

#[derive(Debug, Clone, Default)]
pub struct Windows(window::Windows<Window>);

impl Deref for Windows {
    type Target = window::Windows<Window>;

    fn deref(&self) -> &window::Windows<Window> {
        &self.0
    }
}

impl Windows {
    pub fn of(
        trace: &Trace,
        compiled: &CompiledModel,
        tables: PerAxis<&WindowTable>,
        bounds: &[i32],
        held_to: Option<&[LaneRow]>,
    ) -> Result<Windows> {
        let cutting = Cutting {
            copies: None,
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
        Ok(Windows(windows.map(|cut| Window {
            cut,
            indptr: Tensor::new(NIL, 0, 1, Dtype::I32),
        })))
    }

    /// One window, `span`, every region's: a program traced outside a
    /// walk of the template (a readout program over a fire's rows).
    #[must_use]
    pub fn single(span: MaskSpan, bounds: Vec<i32>) -> Windows {
        Windows(window::Windows::laid([vec![Window {
            cut: window::Window {
                axis: RowAxis::Tokens,
                span,
                tokens: span,
                patch: MaskSpan::default(),
                voxel: MaskSpan::default(),
                bounds,
                groups: Vec::new(),
                copied: None,
            },
            indptr: Tensor::new(NIL, 0, 1, Dtype::I32),
        }]]))
    }

    /// What of the windows a traced program depends on when no window's
    /// lane offsets reach the text (no recurrent-state map): the spans, not
    /// each lane's row offsets.
    #[must_use]
    pub fn shape(&self) -> String {
        let spans: Vec<_> = (self.all().iter())
            .map(|w| (w.axis, w.span, w.patch, w.voxel, w.tokens))
            .collect();
        format!("{spans:?}|{:?}", self.order())
    }

    /// Lands every window's integer tables as fire inputs.
    pub fn bind(&mut self, handles: &Handles, inputs: &mut Inputs) -> Result<()> {
        for window in self.0.all_mut() {
            let bounds = &window.cut.bounds;
            let bound = inputs.i32s(handles, bounds, 1);
            window.indptr = Tensor::new(bound.buf, bounds.len() as u32, 1, Dtype::I32);
        }
        Ok(())
    }
}

pub fn no_schedule_straddles_its_readers(trace: &Trace, compiled: &CompiledModel) -> Result<()> {
    Ok(check::no_schedule_straddles_its_readers(trace, compiled)?)
}
