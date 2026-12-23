use poem_ir::{Attn, Collective, Conv, Elemwise, Gather, Linear, Node, Operation, Sampling, Ssm};

use crate::error::KernelError;

pub trait DispatchAttn {
    fn dispatch(&mut self, op: &Attn) -> Result<(), KernelError>;
}

pub trait DispatchLinear {
    fn dispatch(&mut self, op: &Linear) -> Result<(), KernelError>;
}

pub trait DispatchElemwise {
    fn dispatch(&mut self, op: &Elemwise) -> Result<(), KernelError>;
}

pub trait DispatchGather {
    fn dispatch(&mut self, op: &Gather) -> Result<(), KernelError>;
}

pub trait DispatchCollective {
    fn dispatch(&mut self, op: &Collective) -> Result<(), KernelError>;
}

pub trait DispatchSampling {
    fn dispatch(&mut self, op: &Sampling) -> Result<(), KernelError>;
}

pub trait DispatchSsm {
    fn dispatch(&mut self, op: &Ssm) -> Result<(), KernelError>;
}

pub trait DispatchFused {
    /// Attempt to execute a laminar [`poem_ir::Cover`]'s same-span realizations.
    ///
    /// Return `Ok(true)` if one of `cover.candidates` handled `cover.span`, or
    /// `Ok(false)` to descend the laminar tree to `cover.children` and uncovered
    /// primitive leaves (Poem 3.0 Axiom 1).
    fn cover(
        &mut self,
        _trace: &poem_ir::Trace,
        _cover: &poem_ir::Cover,
        _rows: u32,
    ) -> Result<bool, KernelError> {
        Ok(false)
    }
}

pub trait DispatchConv {
    fn dispatch(&mut self, op: &Conv) -> Result<(), KernelError>;
}

pub trait DispatchProbe {
    /// Before `node` dispatches.
    fn enter(&mut self, _node: &Node) {}

    fn probe(&mut self, _node: &Node) {}

    /// After `cover` dispatched as one launch, its nodes never alone.
    fn probe_cover(&mut self, _cover: &poem_ir::Cover) {}

    /// After a node or cover ending at exclusive node index `node_end` finishes.
    fn reached(&mut self, _node_end: u32) {}
}

pub trait Dispatch:
    DispatchAttn
    + DispatchLinear
    + DispatchElemwise
    + DispatchGather
    + DispatchCollective
    + DispatchSampling
    + DispatchSsm
    + DispatchFused
    + DispatchConv
    + DispatchProbe
{
    fn exec(&mut self, node: &Node) -> Result<(), KernelError> {
        self.enter(node);
        let outcome = match &node.op {
            Operation::Attn(op) => DispatchAttn::dispatch(self, op),
            Operation::Linear(op) => DispatchLinear::dispatch(self, op),
            Operation::Elemwise(op) => DispatchElemwise::dispatch(self, op),
            Operation::Gather(op) => DispatchGather::dispatch(self, op),
            Operation::Collective(op) => DispatchCollective::dispatch(self, op),
            Operation::Sampling(op) => DispatchSampling::dispatch(self, op),
            Operation::Ssm(op) => DispatchSsm::dispatch(self, op),
            Operation::Conv(op) => DispatchConv::dispatch(self, op),
            Operation::Extern(op) => Err(KernelError::Backend {
                op: "extern.call",
                detail: format!(
                    "uncovered Tier-2 extern op `{}` reached primitive dispatch",
                    op.symbol()
                ),
            }),
        };
        if outcome.is_ok() {
            self.probe(node);
        }
        outcome
    }
}

impl<T> Dispatch for T where
    T: DispatchAttn
        + DispatchLinear
        + DispatchElemwise
        + DispatchGather
        + DispatchCollective
        + DispatchSampling
        + DispatchSsm
        + DispatchFused
        + DispatchConv
        + DispatchProbe
{
}
