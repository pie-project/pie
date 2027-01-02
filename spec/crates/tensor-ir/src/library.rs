//! Trusted builders emit ordinary operations. Hints can be erased without changing the body.
use crate::{Access, Definition, Invalid, Numerics, Value};
use spec_macros::{sketch, spec};

pub enum Source {
    Tensor(Value),
    State { port: u32, version: u32 },
}

pub struct Attention {
    pub query: Value,
    pub keys: Source,
    pub values: Source,
    pub candidates: Access,
    pub segments: Option<crate::Segments>,
    pub visible: Value,
    pub scale: Value,
    pub bias: Option<Value>,
    pub sink: Option<Value>,
    pub observe: Option<Value>,
    pub numerics: Numerics,
}

pub struct ResultRows {
    pub output: Value,
    pub lse: Value,
    pub observed: Option<Value>,
}

#[spec(
    "Append ordinary tensor operations. No launch, paging policy, private opcode or trusted function name enters the graph.",
    "Guard every lookup, including state and page metadata, before use. Visibility controls normalization. Observation restricts only the reported scores. A sink contributes mass with zero value.",
    "Return zeros and negative infinity for a segment with no mass before subtracting its maximum. LSE is log2(sum(exp(score))). Preserve compute precision, rounding and the declared reduction order."
)]
pub fn attention(graph: &mut Definition, input: Attention) -> Result<ResultRows, Invalid> {
    sketch! { r#"
        Emit Gather or versioned State reads with the same validity predicate. Use explicit ranges or repeated indices. Convert block membership to unique entries before passing a set. Never stop at a hole without proof of trailing padding.
        Form scaled contractions and bias on the participating entries. Add any sink.
        Per segment compute m = max(score), w = exp(score - m), z = sum(w) on the nonempty path.
        Contract w / z with the values. Return (m + ln(z)) * log2(e) and any requested shares.
        Merge with the empty path. Keep a transparent body even if no fast kernel matches.
    "# }
}
