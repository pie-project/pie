//! Forms a backend's fused kernels from the primitive ops a model writes.
//!
//! Shared algebraic patterns live in `kernels/patterns/*.star` and per-backend
//! optimization manifests live in `kernels/<backend>/optim.star`, compiled at
//! `cargo build` time into static [`poem_ir::PatternSpec`] and
//! [`poem_ir::KernelSpec`] tables ([`crate::kernels`]). Single-pass
//! maximal-munch matching + bottom-up clustering ([`select`]) annotates
//! non-destructive laminar [`poem_ir::Cover`]s carrying canonical
//! [`poem_ir::BoundCall`]s. Past the static patterns, a backend that generates
//! kernels folds what `poem-loop` describes: each product's pointwise epilogue
//! into an anchored region ([`anchor`]), then each chain of row ops into a
//! region ([`chain`]).

pub mod anchor;
mod bound;
pub mod chain;
pub mod cover;
pub mod flags;
mod search;
pub mod select;

use poem_ir::{Dim, Dtype, Operation, Trace, Ty, ValueId};

use search::{Binding, Shape};

/// One match of a pattern alternative, as `BoundCall` construction reads it:
/// the trace's values and ops bound to the pattern's names.
struct Match<'a> {
    trace: &'a Trace,
    shape: &'a Shape,
    binding: &'a Binding,
}

#[allow(dead_code)]
impl Match<'_> {
    /// The trace value bound to `name`, if this alternative names it.
    fn get(&self, name: &str) -> Option<ValueId> {
        let p = self.shape.template.value(name)?;
        self.binding.values[p.0 as usize]
    }

    fn value(&self, name: &str) -> ValueId {
        self.get(name)
            .unwrap_or_else(|| panic!("the pattern binds no value `{name}`"))
    }

    /// The op that computes the value bound to `name`.
    fn op(&self, name: &str) -> &Operation {
        let v = self.value(name);
        match self.trace.values[v.0 as usize].def {
            poem_ir::Def::Op(i) => &self.trace.nodes[i as usize].op,
            _ => panic!("`{name}` is a hole, not a value the pattern computes"),
        }
    }

    fn attr(&self, name: &str) -> Option<&crate::tree::Tree> {
        let at = self
            .shape
            .template
            .attrs
            .iter()
            .position(|(n, _)| *n == name)?;
        self.binding.attrs[at].as_ref()
    }

    fn f32(&self, name: &str) -> f32 {
        match self.attr(name) {
            Some(crate::tree::Tree::F32(bits)) => f32::from_bits(*bits),
            other => panic!("`{name}` binds {other:?}, not an f32"),
        }
    }

    fn get_f32(&self, name: &str) -> Option<f32> {
        match self.attr(name)? {
            crate::tree::Tree::F32(bits) => Some(f32::from_bits(*bits)),
            _ => None,
        }
    }

    fn u32(&self, name: &str) -> u32 {
        self.get_u32(name)
            .unwrap_or_else(|| panic!("the pattern binds no u32 `{name}`"))
    }

    fn get_u32(&self, name: &str) -> Option<u32> {
        match self.attr(name)? {
            crate::tree::Tree::Int(n) => u32::try_from(*n).ok(),
            _ => None,
        }
    }

    fn ty(&self, name: &str) -> &Ty {
        &self.trace.values[self.value(name).0 as usize].ty
    }

    fn width(&self, name: &str) -> Option<u64> {
        match self.ty(name) {
            Ty::Tensor { shape, .. } => match shape.last() {
                Some(Dim::Const(width)) => Some(*width),
                _ => None,
            },
            Ty::Struct(_) => None,
        }
    }

    fn dtype(&self, name: &str) -> Option<Dtype> {
        match self.ty(name) {
            Ty::Tensor { dtype, .. } => Some(*dtype),
            Ty::Struct(_) => None,
        }
    }

    /// The trace nodes matched by this binding, in pattern order.
    fn ops(&self) -> impl Iterator<Item = &Operation> {
        self.binding
            .nodes
            .iter()
            .flatten()
            .map(|&idx| &self.trace.nodes[idx].op)
    }

    /// The trace nodes matched by this binding, sorted by trace position.
    fn span_nodes(&self) -> Vec<poem_ir::Node> {
        let mut idxs: Vec<usize> = self.binding.nodes.iter().flatten().copied().collect();
        idxs.sort_unstable();
        idxs.into_iter()
            .map(|i| self.trace.nodes[i].clone())
            .collect()
    }
}
