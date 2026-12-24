use crate::kernels_cuda::{Tensor, gather};
use poem_compiler::Region;
use poem_exec::KernelError;
use poem_exec::fire::Serve;
use poem_ir::{Def, Dim, Operands, Ty, ValueId};

use crate::run::Run;

/// The slab a copied window gathers its rows into.
pub(crate) const SLAB: &str = "fallback.copy";

#[derive(Debug, Clone, Copy)]
pub(crate) struct CopySlot {
    pub(crate) wide: Tensor,
    pub(crate) offset: u64,
    pub(crate) tight: Tensor,
    pub(crate) read: bool,
    pub(crate) written: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct CopyPlan {
    pub(crate) region: u32,
    pub(crate) slots: Vec<CopySlot>,
    pub(crate) bytes: u64,
}

impl Default for CopyPlan {
    fn default() -> CopyPlan {
        CopyPlan {
            region: u32::MAX,
            slots: Vec::new(),
            bytes: 0,
        }
    }
}

impl CopyPlan {
    pub(crate) fn tight(&self, wide: u64) -> Option<Tensor> {
        self.slots
            .iter()
            .find(|slot| slot.wide.ptr == wide)
            .map(|slot| slot.tight)
    }
}

fn row_bytes(handle: Tensor) -> u64 {
    u64::from(handle.width) * poem_compiler::arena::elem_bytes(handle.dtype).unwrap_or(0)
}

fn align(at: u64) -> u64 {
    at.next_multiple_of(16)
}

/// Each value a copied window of `region` moves, as `each(value, times,
/// written)`, in the order its nodes read (then make) them: a value whose
/// rows are the fire's tokens (`times` a token's rows), save the mask's
/// bits (its lanes read them in place), a cache, a struct and a value the
/// arena holds no slot of (`slotted`: a cover's own intermediate). A value
/// is named again at each node that reads or makes it.
pub(crate) fn copied(
    values: &[poem_ir::ValueDecl],
    nodes: &[poem_ir::Node],
    region: &Region,
    slotted: &dyn Fn(ValueId) -> bool,
    mut each: impl FnMut(ValueId, u32, bool),
) {
    let mut note = |id: ValueId, written: bool| {
        let Some(decl) = values.get(id.0 as usize) else {
            return;
        };
        if matches!(
            decl.def,
            Def::Cache(_) | Def::Input(poem_ir::RuntimeInput::Mask)
        ) || matches!(decl.ty, Ty::Struct(_))
            || (matches!(decl.def, Def::Op(_) | Def::Merge(_)) && !slotted(id))
        {
            return;
        }
        let Ty::Tensor { shape, .. } = &decl.ty else {
            return;
        };
        let times = match shape.first() {
            Some(Dim::Tokens) => 1,
            Some(Dim::TokensTimes(k)) => *k,
            _ => return,
        };
        each(id, times, written);
    };
    let (mut ins, mut outs) = (Vec::new(), Vec::new());
    for node in region.nodes.clone() {
        let Some(node) = nodes.get(node as usize) else {
            continue;
        };
        ins.clear();
        outs.clear();
        node.op.inputs(&mut ins);
        node.op.outputs(&mut outs);
        for &id in &ins {
            note(id, false);
        }
        for &id in &outs {
            note(id, true);
        }
    }
}

/// The most a copied window of `region` lays of [`SLAB`] at `tokens`: each
/// value [`copied`] names once, its rows at `tokens` a token, at its width
/// and dtype, each 16-aligned. A walk keys the values it moves by their
/// slots, so two values one slot holds are laid once there and twice here.
#[cfg_attr(not(feature = "device"), allow(dead_code))]
pub(crate) fn stated_copy(
    trace: &poem_ir::Trace,
    region: &Region,
    slotted: &dyn Fn(ValueId) -> bool,
    tokens: u32,
) -> (&'static str, u64) {
    let mut seen = std::collections::BTreeSet::new();
    let mut at = 0u64;
    copied(
        &trace.values,
        &trace.nodes,
        region,
        slotted,
        |id, times, _| {
            if !seen.insert(id) {
                return;
            }
            let Ty::Tensor { dtype, .. } = &trace.values[id.0 as usize].ty else {
                return;
            };
            let width = trace.values[id.0 as usize]
                .ty
                .row_shape()
                .map_or(0, |(_, width)| width);
            let row = width * poem_compiler::arena::elem_bytes(*dtype).unwrap_or(0);
            at = align(at) + u64::from(tokens) * u64::from(times) * row;
        },
    );
    (SLAB, at)
}

impl Run<'_> {
    fn copy_plan(&self, region: &Region) -> CopyPlan {
        let mut plan = CopyPlan {
            region: self.at_region(),
            ..CopyPlan::default()
        };
        let rows = self.window().span().rows;
        let mut at = 0u64;
        copied(
            self.values(),
            self.nodes(),
            region,
            &|id| self.has_arena_slot(id),
            |id, times, written| {
                let wide = self.uncut(id);
                if let Some(held) = plan.slots.iter_mut().find(|slot| slot.wide.ptr == wide.ptr) {
                    held.read |= !written;
                    held.written |= written;
                    return;
                }
                let rows = rows * times;
                let offset = align(at);
                at = offset + u64::from(rows) * row_bytes(wide);
                plan.slots.push(CopySlot {
                    wide,
                    offset,
                    tight: Tensor::new(offset, rows, wide.width, wide.dtype),
                    read: !written,
                    written,
                });
            },
        );
        plan.bytes = at;
        plan
    }

    fn move_rows(&mut self, region: &Region, out: bool) -> Result<(), crate::kernels_cuda::Error> {
        let mut plan = self.copy_plan(region);
        if plan.slots.is_empty() {
            self.set_copy(plan);
            return Ok(());
        }
        let slab = self
            .ctx()
            .scratch("fallback.copy", SLAB, plan.bytes as usize)? as u64;
        for slot in &mut plan.slots {
            slot.tight.ptr = slab + slot.offset;
        }

        let index = self.gathered_rows(region);
        for slot in &plan.slots {
            let moving = if out { slot.written } else { slot.read };
            if !moving {
                continue;
            }
            let mut wide = slot.wide;
            let mut tight = slot.tight;
            if out {
                gather::scatter_rows(self.ctx(), tight, index, &mut wide)?;
            } else {
                gather::gather_rows(self.ctx(), wide, index, &mut tight)?;
            }
        }
        self.set_copy(plan);
        Ok(())
    }

    fn gathered_rows(&self, region: &Region) -> Tensor {
        self.window()
            .gathered
            .as_ref()
            .unwrap_or_else(|| {
                panic!(
                    "region {} is being copied and its window carries no row map; \
                     `Windows::of` and `Serve::copies` read the same table and cannot \
                     disagree",
                    region.nodes.start
                )
            })
            .rows
    }
}

impl Serve for Run<'_> {
    fn copies(&self, _region: &Region) -> bool {
        self.window().gathered.is_some()
    }

    fn gather(&mut self, region: &Region) -> Result<(), KernelError> {
        self.move_rows(region, false).map_err(crate::error::kernel)
    }

    fn scatter(&mut self, region: &Region) -> Result<(), KernelError> {
        self.move_rows(region, true).map_err(crate::error::kernel)
    }
}
