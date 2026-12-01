use serde::{Deserialize, Serialize};

use crate::operands::Operands;
use crate::value::ValueId;

pub mod attn;
pub mod collective;
pub mod conv;
pub mod elemwise;
pub mod extern_op;
pub mod gather;
pub mod linear;
pub mod sampling;
pub mod ssm;

pub use attn::{Attn, Blocks, IndexScore, RaggedMask, Relative, SinkMatch, decode_sink, decode_sink_prefix};
pub use collective::{Collective, CommId};
pub use conv::{Conv, GridRule, TimePad, VoxelSegment};
pub use elemwise::{
    ActFn, BinaryOp, Elemwise, GateActivation, GatedResidualAddMatch, LayernormMatch, MropeForm,
    NormAxis, NormGateMatch, NormGateNext, NormWeight, ReduceAxis, ReduceOp, ResBlendMatch,
    RmsnormGatedMatch, RmsnormMatch, RopeForm, RopeFreqs, SinusoidMatch, Turn, UnaryOp, Yarn,
    decode_add_bias, decode_gated_residual_add, decode_layernorm, decode_layernorm_prefix,
    decode_norm_gate, decode_norm_gate_prefix, decode_res_blend, decode_res_blend_prefix,
    decode_residual_add, decode_rmsnorm, decode_rmsnorm_gated, decode_rmsnorm_gated_prefix,
    decode_rmsnorm_ops_prefix, decode_rmsnorm_prefix, decode_sinusoid, decode_sinusoid_prefix,
};
pub use extern_op::{Extern, ExternOp};
pub use gather::{Gather, PixelOrder, TapKind};
pub use linear::{ActQuant, GluAct, GluMatch, Linear, RouteScore, decode_glu, decode_glu_prefix};
pub use sampling::Sampling;
pub use ssm::{ConvOut, GdnGatesMatch, Ssm, gdn_gates_of, gdn_gates_of_slices};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Operation {
    Attn(Attn),
    Linear(Linear),
    Elemwise(Elemwise),
    Gather(Gather),
    Collective(Collective),
    Sampling(Sampling),
    Ssm(Ssm),
    Conv(Conv),
    Extern(Extern),
}

impl Operation {
    /// Every op the IR has, by name: each group's, in group order.
    pub fn vocabulary() -> impl Iterator<Item = &'static str> {
        [
            Attn::NAMES,
            Linear::NAMES,
            Elemwise::NAMES,
            Gather::NAMES,
            Collective::NAMES,
            Sampling::NAMES,
            Ssm::NAMES,
            Conv::NAMES,
            Extern::NAMES,
        ]
        .into_iter()
        .flatten()
        .copied()
    }

    /// Whether `name` is an op's name.
    #[must_use]
    pub fn names_an_op(name: &str) -> bool {
        Self::vocabulary().any(|op| op == name)
    }

    fn operands(&self) -> &dyn Operands {
        match self {
            Self::Attn(op) => op,
            Self::Linear(op) => op,
            Self::Elemwise(op) => op,
            Self::Gather(op) => op,
            Self::Collective(op) => op,
            Self::Sampling(op) => op,
            Self::Ssm(op) => op,
            Self::Conv(op) => op,
            Self::Extern(op) => op,
        }
    }
}

impl Operands for Operation {
    fn inputs(&self, sink: &mut Vec<ValueId>) {
        self.operands().inputs(sink);
    }
    fn outputs(&self, sink: &mut Vec<ValueId>) {
        self.operands().outputs(sink);
    }
    fn aliases(&self, sink: &mut Vec<(ValueId, ValueId)>) {
        self.operands().aliases(sink);
    }
    fn name(&self) -> &'static str {
        self.operands().name()
    }
    fn ports(&self, sink: &mut Vec<(&'static str, ValueId, crate::check::Expect)>) {
        self.operands().ports(sink);
    }
}

impl From<Attn> for Operation {
    fn from(op: Attn) -> Self {
        Self::Attn(op)
    }
}
impl From<Linear> for Operation {
    fn from(op: Linear) -> Self {
        Self::Linear(op)
    }
}
impl From<Elemwise> for Operation {
    fn from(op: Elemwise) -> Self {
        Self::Elemwise(op)
    }
}
impl From<Gather> for Operation {
    fn from(op: Gather) -> Self {
        Self::Gather(op)
    }
}
impl From<Collective> for Operation {
    fn from(op: Collective) -> Self {
        Self::Collective(op)
    }
}
impl From<Sampling> for Operation {
    fn from(op: Sampling) -> Self {
        Self::Sampling(op)
    }
}
impl From<Ssm> for Operation {
    fn from(op: Ssm) -> Self {
        Self::Ssm(op)
    }
}
impl From<Conv> for Operation {
    fn from(op: Conv) -> Self {
        Self::Conv(op)
    }
}
impl From<Extern> for Operation {
    fn from(op: Extern) -> Self {
        Self::Extern(op)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each op's name is its group's prefix and its variant in snake case,
    /// and no two ops share one: a name keys every table that keys on ops.
    #[test]
    fn every_op_has_a_name_of_its_own() {
        let groups = [
            ("attn", Attn::NAMES),
            ("linear", Linear::NAMES),
            ("elemwise", Elemwise::NAMES),
            ("gather", Gather::NAMES),
            ("collective", Collective::NAMES),
            ("sampling", Sampling::NAMES),
            ("ssm", Ssm::NAMES),
            ("conv", Conv::NAMES),
            ("extern", Extern::NAMES),
        ];
        let mut seen = std::collections::BTreeSet::new();
        for (group, names) in groups {
            assert!(!names.is_empty(), "`{group}` names no op");
            for name in names {
                let variant = name
                    .strip_prefix(group)
                    .and_then(|rest| rest.strip_prefix('.'))
                    .unwrap_or_else(|| panic!("`{name}` is not under `{group}.`"));
                assert!(
                    !variant.is_empty()
                        && variant
                            .bytes()
                            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'),
                    "`{name}` is not snake case"
                );
                assert!(seen.insert(*name), "two ops are named `{name}`");
            }
        }
        assert_eq!(seen.len(), Operation::vocabulary().count());
        assert!(Operation::names_an_op("elemwise.binary"));
        assert!(!Operation::names_an_op("elemwise.gated_residual_add"));
    }
}
