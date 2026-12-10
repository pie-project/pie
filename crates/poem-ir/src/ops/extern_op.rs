use serde::{Deserialize, Serialize};

use crate::cover::BoundAttr;
use crate::operands::Operands;
use crate::value::ValueId;

/// Tier-2 opaque external operation emitted by a `.poem` model when an
/// experimental or hardware-proprietary op cannot be expressed in Tier-1
/// math primitives.
///
/// Every `ExternOp` MUST be claimed by a `may_decline = false` [`crate::Cover`]
/// from a loaded kernel pack; uncovered `Operation::Extern` nodes are rejected
/// at compile time by `poem-compiler`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternOp {
    /// Namespaced symbol matched by drop-in `optim.star` (e.g. `"acme.flash_mla_v3"`).
    pub symbol: String,
    /// Ordered SSA input values.
    pub ins: Vec<ValueId>,
    /// Ordered SSA output values.
    pub outs: Vec<ValueId>,
    /// Named typed scalar/string attributes passed to the kernel.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attrs: Vec<(String, BoundAttr)>,
    /// Optional `(out, overwritten_in)` in-place aliasing pairs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<(ValueId, ValueId)>,
}

/// Group wrapper for Tier-2 external operations (`extern.*`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Extern {
    Call(ExternOp),
}

impl Extern {
    pub const NAMES: &'static [&'static str] = &["extern.call"];

    #[must_use]
    pub fn op(&self) -> &ExternOp {
        match self {
            Self::Call(op) => op,
        }
    }

    #[must_use]
    pub fn symbol(&self) -> &str {
        &self.op().symbol
    }
}

impl Operands for Extern {
    fn inputs(&self, sink: &mut Vec<ValueId>) {
        sink.extend_from_slice(&self.op().ins);
    }

    fn outputs(&self, sink: &mut Vec<ValueId>) {
        sink.extend_from_slice(&self.op().outs);
    }

    fn aliases(&self, sink: &mut Vec<(ValueId, ValueId)>) {
        sink.extend_from_slice(&self.op().aliases);
    }

    fn name(&self) -> &'static str {
        "extern.call"
    }
}
