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

/// The bytes a row of `ty` is; a value of one axis is a column of its rows (a
/// token's id).
fn stated_row(ty: &Ty) -> u64 {
    let Ty::Tensor { dtype, shape } = ty else {
        return 0;
    };
    let width = match shape[..] {
        [_] => 1,
        _ => ty.row_shape().map_or(0, |(_, width)| width),
    };
    width * poem_compiler::arena::elem_bytes(*dtype).unwrap_or(0)
}

/// The most a copied window of `region` lays of [`SLAB`] at `tokens`: each
/// value [`copied`] names once, its rows at `tokens` a token, at its width
/// and dtype, each 16-aligned. A walk keys the values it moves by their
/// slots, so two values one slot holds are laid once there and twice here.
fn stated_copy(
    trace: &poem_ir::Trace,
    region: &Region,
    slotted: &dyn Fn(ValueId) -> bool,
    tokens: u32,
) -> u64 {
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
            let row = stated_row(&trace.values[id.0 as usize].ty);
            at = align(at) + u64::from(tokens) * u64::from(times) * row;
        },
    );
    at
}

/// Each region a fire of `compiled` may run over its runs copied together,
/// and the most of [`SLAB`] a copy of it lays at `tokens`: the load lays it
/// so, as the compositions it walks may lay no region's classes apart.
pub(crate) fn slabs(
    trace: &poem_ir::Trace,
    compiled: &poem_compiler::CompiledModel,
    tokens: u64,
) -> Vec<(u32, u64)> {
    let slotted = |id: ValueId| {
        !matches!(
            compiled.arena.placements.get(id.0 as usize),
            None | Some(poem_compiler::arena::Placement::Elided)
        )
    };
    let tokens = u32::try_from(tokens).unwrap_or(u32::MAX);
    let copied = poem_exec::fire::fallback::ever_copied(compiled);
    (0u32..)
        .zip(compiled.template())
        .filter(|&(at, region)| {
            let axis = compiled.axis_of(at as usize);
            copied.contains(&(axis, &region.mask)) && crate::window::copyable(trace, region)
        })
        .map(|(at, region)| (at, stated_copy(trace, region, &slotted, tokens)))
        .collect()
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
                self.unseated(|| gather::gather_rows(self.ctx(), wide, index, 1, &mut tight))?;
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

#[cfg(test)]
mod tests {
    use super::stated_row;
    use poem_ir::{Dim, Dtype, Ty};

    /// A region that copies a column of token ids alone lays them: counted at
    /// no width, its fires past the widest the load walked were refused the
    /// slab.
    #[test]
    fn a_copied_column_is_counted_at_its_width() {
        let ids = |shape| Ty::Tensor {
            shape,
            dtype: Dtype::I32,
        };
        assert_eq!(stated_row(&ids(vec![Dim::Tokens])), 4);
        assert_eq!(stated_row(&ids(vec![Dim::Tokens, Dim::Const(3)])), 12);
    }
}
