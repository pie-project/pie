use crate::declare::{AdapterWeight, Weight};
use crate::record::{Recorder, Value};
use poem_ir::{
    ActQuant, Attn, Collective, ConvOut, Dim, Dtype, Elemwise, Gather, IndexScore, Linear,
    MropeForm, PixelOrder, Pooling, RaggedMask, RopeForm, Sampling, Ssm, StructKind, TapKind, Ty,
    ValueId,
};

pub mod attn;
pub mod collective;
#[cfg(any(test, feature = "test-support"))]
pub(crate) mod compat;
pub mod conv;
pub mod elemwise;
pub mod extern_op;
pub mod gather;
pub mod linear;
pub mod sampling;
pub mod ssm;

fn tensor(rows: Dim, width: impl Into<u64>, dtype: Dtype) -> Ty {
    Ty::Tensor {
        shape: vec![rows, Dim::Const(width.into())],
        dtype,
    }
}
