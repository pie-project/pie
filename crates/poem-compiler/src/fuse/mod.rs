//! Forms a backend's fused kernels from the primitive ops a model writes.
//!
//! Each rule is a pattern written by example with the model-writing ops
//! (`poem::pattern`) and the fused op that replaces a match of it. A rule is
//! built by its constructor in [`rules`], parameterised by the forms it
//! forms (`rules::matmul_glu(&[GluAct::Geglu])`). A backend owns the rules
//! it implements, so a rule it holds forms only ops its dispatch fires; the
//! compiler runs those rules alone, in the order [`rules::all`] gives, and
//! every match is replaced. Past the rules, a backend that generates kernels
//! folds what poem-loop describes: each product's pointwise epilogue into
//! an anchored region ([`anchor`]), then each chain of row ops into a region
//! ([`chain`]).

pub mod anchor;
mod bound;
pub mod chain;
pub mod cover;
pub mod flags;
pub mod rules;
mod search;
pub mod select;

use poem::pattern::Template;
use poem_ir::{Dim, Dtype, Operation, Trace, Ty, ValueId};

use search::{Binding, Shape};

/// One fusion: the cover symbol it forms (`kernel`, its label), the patterns
/// it matches, and its admission predicate.
pub struct Rule {
    kernel: &'static str,
    /// Which of its op's forms the rule forms, where it forms one of several
    /// (`""` where its op has one): the rules of one op may run apart.
    form: &'static str,
    shapes: Vec<Shape>,
    when: fn(&Match) -> bool,
}

impl Rule {
    /// The label of the cover symbol this rule forms; its profile flag is
    /// `fuse.<name>`.
    #[must_use]
    pub fn kernel(&self) -> &'static str {
        self.kernel
    }

    #[must_use]
    pub(crate) fn form_name(&self) -> &'static str {
        self.form
    }

    /// A rule whose alternatives are tried in order at each op.
    fn new(kernel: &'static str, alternatives: impl IntoIterator<Item = Template>) -> Rule {
        let shapes: Vec<Shape> = alternatives.into_iter().map(Shape::new).collect();
        assert!(!shapes.is_empty(), "`{kernel}` states no pattern");
        Rule {
            kernel,
            form: "",
            shapes,
            when: |_| true,
        }
    }

    /// The rule forms its op's `form`; it runs at that form's place.
    fn form(mut self, form: &'static str) -> Rule {
        self.form = form;
        self
    }

    fn when(mut self, when: fn(&Match) -> bool) -> Rule {
        self.when = when;
        self
    }
}

/// One match of a rule's pattern, as the replacement reads it: the trace's
/// values and ops bound to the pattern's names.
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

/// Every rule's op and form in the order rules run: a rule that forms a
/// longer chain runs before one that forms a piece of it.
const ORDER: &[(&str, &str)] = &[
    ("fused.qkv_fused_qknorm_rope_vnorm_write", ""),
    ("fused.qkv_fused_qknorm_rope_vnorm_write", "padded"),
    ("fused.rmsnorm_residual_add", ""),
    ("fused.residual_add_rmsnorm_matmul_swiglu_matmul", ""),
    ("fused.matmul_swiglu_matmul", ""),
    ("fused.matmul_glu", ""),
    ("fused.moe_mega", ""),
    ("fused.moe_experts", ""),
    ("fused.moe_select_glu", ""),
    ("fused.glu", ""),
    ("fused.matmul_softcap", ""),
    ("fused.softcap", ""),
    ("fused.mla_latents_rope", ""),
    ("fused.mla_latents", ""),
    ("fused.hc_mix", ""),
    ("fused.hc_inject", ""),
    ("fused.clamp", ""),
    ("fused.standardize", ""),
    ("fused.snake", ""),
    ("fused.ple_gate", ""),
    ("fused.matmul_bias", ""),
    ("fused.add_bias", ""),
    ("fused.gdn_gates", ""),
    ("fused.matmul_moe_route", ""),
    ("fused.matmul_split_rows", ""),
    ("fused.residual_add_rmsnorm_matmul", ""),
    ("fused.residual_add_rmsnorm", ""),
    ("fused.residual_add", ""),
    ("fused.norm_rope", "first"),
    ("fused.hc_norm_project", ""),
    ("fused.gdn_step", ""),
    ("fused.q_gate_norm_rope_append", "written"),
    ("fused.pool_compress", ""),
    ("fused.norm_rope_pair", ""),
    ("fused.index_topk_rope", ""),
    ("fused.norm_rope_last_append", ""),
    ("fused.norm_rope_last_append", "rows"),
    ("fused.norm_rope", "last"),
    ("fused.q_gate_norm_rope_append", "unwritten"),
    ("fused.pool_attention", ""),
    ("fused.hc_fold_pre", ""),
    ("fused.hc_pre", ""),
    ("fused.mla_prefill_expanded", ""),
    ("fused.hc_prenorm_project", ""),
    ("fused.hc_gates_norm", ""),
    ("fused.hc_gates", ""),
    ("fused.hc_rmsnorm_f32", ""),
    ("fused.hc_collapse", ""),
    ("fused.hc_fold", ""),
    ("fused.merge_lse", ""),
    ("fused.index_layernorm_rope", ""),
    ("fused.layernorm", ""),
    ("fused.rmsnorm_gated", ""),
    ("fused.norm_gate", ""),
    ("fused.index_rope", ""),
    ("fused.gate_sigmoid_mul", ""),
    ("fused.hadamard", ""),
    ("fused.relu2", ""),
    ("fused.moe_sigmoid_gate_add", ""),
    ("fused.modulate", ""),
    ("fused.moe_bias_sum", ""),
    ("fused.res_blend_rmsnorm", ""),
    ("fused.res_blend", ""),
    ("fused.rmsnorm", ""),
    ("fused.lse_sink", ""),
];

#[cfg(test)]
mod order_tests {
    use super::*;

    #[test]
    fn static_order_matches_rules_all() {
        let live: Vec<(&str, &str)> = rules::all()
            .iter()
            .map(|r| (r.kernel, r.form))
            .collect();
        assert_eq!(ORDER, live.as_slice());
    }
}
