use poem_ir::ops::{Attn, Elemwise};
use poem_ir::{
    CacheRow, Def, Dim, Dtype, Guard, Node, Output, Platform, RuntimeInput, StructKind, Trace, Ty,
    ValueDecl, ValueId,
};
use poem_ir::{NormAxis, NormWeight};

pub(crate) struct Build {
    pub(crate) trace: Trace,
    inputs: u32,
}

pub(crate) fn act(width: u64) -> Ty {
    Ty::Tensor {
        shape: vec![Dim::Tokens, Dim::Const(width)],
        dtype: Dtype::Bf16,
    }
}

pub(crate) fn patch(width: u64) -> Ty {
    Ty::Tensor {
        shape: vec![Dim::Patches, Dim::Const(width)],
        dtype: Dtype::Bf16,
    }
}

pub(crate) fn fact(bit: u8) -> Guard {
    Guard::Fact(bit)
}

/// A distinct row input of `width` bf16 columns, the `id`th the trace
/// states.
fn guest(trace: &mut Trace, id: u32, width: u64) -> RuntimeInput {
    trace.inputs.push(poem_ir::GuestInput {
        name: format!("in{id}"),
        rows: None,
    });
    RuntimeInput::Guest {
        id,
        axis: poem_ir::InputAxis::Row,
        width: u32::try_from(width).unwrap_or(u32::MAX),
        dtype: Dtype::Bf16,
    }
}

impl Build {
    pub(crate) fn new() -> Build {
        Build {
            trace: Trace {
                facts: Default::default(),
                name: "hand-built".to_string(),
                platform: Platform::Cuda,
                params: Vec::new(),
                caches: vec![CacheRow::State {
                    name: "state".to_string(),
                    slab: vec![1],
                    dtype: Dtype::Bf16,
                    shard: poem_ir::Shard::Replicated,
                }],
                values: Vec::new(),
                nodes: Vec::new(),
                outputs: Vec::new(),
                drafter: None,
                inputs: Vec::new(),
                covers: Vec::new(),
            },
            inputs: 0,
        }
    }

    pub(crate) fn value(&mut self, def: Def, ty: Ty) -> ValueId {
        self.trace.values.push(ValueDecl { def, ty });
        ValueId((self.trace.values.len() - 1) as u32)
    }

    pub(crate) fn input(&mut self, width: u64) -> ValueId {
        self.inputs += 1;
        let which = guest(&mut self.trace, self.inputs - 1, width);
        self.value(Def::Input(which), act(width))
    }

    pub(crate) fn cache(&mut self) -> ValueId {
        self.value(Def::Cache(0), act(1))
    }

    pub(crate) fn op(&mut self, x: ValueId, width: u64, guard: Guard) -> ValueId {
        let node = self.trace.nodes.len() as u32;
        let y = self.value(Def::Op(node), act(width));
        self.push(
            Elemwise::Rmsnorm {
                x,
                axis: NormAxis::Head(1),
                eps: 1e-6,
                y,
                weight: NormWeight::None,
            }
            .into(),
            guard,
        );
        y
    }

    pub(crate) fn shaped(&mut self, x: ValueId, ty: Ty, guard: Guard) -> ValueId {
        let node = self.trace.nodes.len() as u32;
        let y = self.value(Def::Op(node), ty);
        self.push(
            Elemwise::Rmsnorm {
                x,
                axis: NormAxis::Head(1),
                eps: 1e-6,
                y,
                weight: NormWeight::None,
            }
            .into(),
            guard,
        );
        y
    }

    pub(crate) fn prepare_over(&mut self, kv_indptr: ValueId, guard: Guard) -> ValueId {
        let kv_indices = self.input(1);
        let last_page_len = self.input(1);
        let kv_len = self.input(1);
        let node = self.trace.nodes.len() as u32;
        let plan = self.value(Def::Op(node), Ty::Struct(StructKind::AttnDecodePlan));
        self.push(
            Attn::PlanDecode {
                kv_indptr,
                kv_indices,
                last_page_len,
                kv_len,
                q_heads: 1,
                kv_heads: 1,
                head_dim: 4,
                window: None,
                plan,
            }
            .into(),
            guard,
        );
        plan
    }

    pub(crate) fn decode(&mut self, q: ValueId, plan: ValueId, guard: Guard) -> ValueId {
        let cache = self.cache();
        let node = self.trace.nodes.len() as u32;
        let o = self.value(Def::Op(node), act(4));
        self.push(
            Attn::Decode {
                q,
                plan,
                cache,
                mask: None,
                window: None,
                head_dim: 4,
                sm_scale: 1.0,
                o,
                selection: None,
                bias: None,
                selected: None,
                rel: None,
                lse: None,
            }
            .into(),
            guard,
        );
        o
    }

    pub(crate) fn append(&mut self, x: ValueId, guard: Guard) -> usize {
        let cache = self.cache();
        let write_page = self.input(1);
        let write_offset = self.input(1);
        self.push(
            Attn::KvAppend {
                k: x,
                v: None,
                cache,
                write_page,
                write_offset,
            }
            .into(),
            guard,
        );
        self.trace.nodes.len() - 1
    }

    pub(crate) fn merge(&mut self, arms: &[(ValueId, Guard)], width: u64) -> ValueId {
        self.value(Def::Merge(arms.to_vec()), act(width))
    }

    pub(crate) fn out(&mut self, v: ValueId) -> &mut Build {
        self.trace.outputs.push(Output {
            name: "logits".to_string(),
            value: v,
            layer: None,
            grid: None,
            planes: Vec::new(),
        });
        self
    }

    fn push(&mut self, op: poem_ir::Operation, guard: Guard) {
        self.trace.nodes.push(Node {
            op,
            guard,
            layer: None,
        });
    }
}
