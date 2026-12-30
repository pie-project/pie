pub mod args;
pub mod declare;
pub mod fact;
pub mod forward;
mod handed;
pub mod import;
pub mod meta;
pub mod numpy;
pub mod ops;
mod order;
pub mod pattern;
mod record;
pub mod rope;
#[cfg(feature = "star")]
#[allow(
    unsafe_code,
    reason = "starlark 0.14's `ProvidesStaticType` derive emits an `unsafe impl`"
)]
pub mod star;

pub use args::{Arg, Args};
pub use declare::*;
pub use fact::Predicate;
pub use forward::*;
#[cfg(any(test, feature = "test-support"))]
pub use ops::elemwise::ModulateForm;
pub use poem_ir::{
    Attn, BlockDrafter, CacheRow, Collective, ConvOut, Def, Dim, Dtype, Elemwise, GateActivation,
    Gather, GeomKind, Guard, IndexScore, InputAxis, KernelSpec, KernelStage, Linear, MropeForm,
    Operands, Operation, Param, PatternAlt, PatternSpec, PixelOrder, PlanDigest, Platform, Pooling,
    RaggedMask, RopeForm, RuntimeInput, Sampling, Selection, Split, TapKind, TensorReq, Trace, Ty,
    Unread, ValueId, VoxelSegment, resolve_classes,
};
pub use record::{Arm, Primitive, Recorder, Refine, Switch, Value, restate, switch};

/// Reads `value` out to the guest as `name`; a voxel `value` laid out by
/// clips of its own names their `grid`.
pub fn output(name: &str, value: &Value, grid: Option<&Value>) {
    value.rec().output(name, value, grid);
}

/// [`output`], each entry's width laid out as `planes`, outermost first
/// (`[q_heads, kv_max]` for attention scores): what the guest reads the
/// entry's runs by, not a count it guesses.
pub fn output_in_planes(name: &str, value: &Value, grid: Option<&Value>, planes: &[u32]) {
    value.rec().output_in_planes(name, value, grid, planes);
}
