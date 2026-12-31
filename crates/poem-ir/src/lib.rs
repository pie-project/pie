extern crate self as poem_ir;

pub mod arms;
pub mod canon;
pub mod check;
pub mod cover;
pub mod decode;
pub mod deps;
pub mod distributed;
pub mod fact;
pub mod guard;
pub mod kernel;
pub mod lane;
pub mod operands;
pub mod ops;
pub mod packing;
pub mod reach;
pub mod reads;
pub mod regime;
pub mod request;
pub mod residency;
pub mod trace;
pub mod tree;
pub mod units;
pub mod value;

pub use check::classes::{
    Class, ClassSet, ClassTable, Fault as ClassFault, fact_width, resolve_classes,
};
pub use check::{Fault, check, checked};
pub use cover::{
    Binding, BindingAbi, BindingId, BoundAttr, BoundCall, BucketRows, Cover, CoverError, CoverId,
    DeviceWindowPtr, ExecCapability, HostLiveRows, LayoutReq, Realization, RealizeGuard,
    RegionRead, RowSource, SynthSite,
};
pub use decode::{
    GatedResidualAddMatch, GdnGatesMatch, GluMatch, LayernormMatch, NormGateMatch, NormGateNext,
    ResBlendMatch, RmsnormGatedMatch, RmsnormMatch, SinkMatch, SinusoidMatch, decode_add_bias,
    decode_gated_residual_add, decode_glu, decode_glu_prefix, decode_layernorm,
    decode_layernorm_prefix, decode_norm_gate, decode_norm_gate_prefix, decode_res_blend,
    decode_residual_add, decode_rmsnorm, decode_rmsnorm_gated, decode_rmsnorm_gated_prefix,
    decode_rmsnorm_ops_prefix, decode_rmsnorm_prefix, decode_sink, decode_sink_prefix,
    decode_sinusoid, decode_sinusoid_prefix, gdn_gates_of, gdn_gates_of_slices,
};
pub use distributed::{GlobalAnalysis, PortId, PortKind, PortRoute, ProjectedTrace};
pub use fact::{
    Builtin, Decode, DefaultFire, Fact, Facts, MAX_SCALAR_INTERVALS, ScalarAxis, ScalarField,
    SwitchDecl,
};
pub use guard::Guard;
pub use kernel::{
    BlasGemmPass, BucketArm, ConcreteLaunchPlan, ConfigureModule, ConfigureVariant, ConstantValue,
    GenericLaunchSpec, KernelImpl, KernelSpec, KernelStage, LaunchArg, LaunchPass, MemsetZeroPass,
    MosaicSpec, PassOp, PatternAlt, PatternSpec, PlanDigest, PoemConfigureSpec, ScratchSpec,
    StepPrepareSpec, TensorReq, WhenValue, plan_consensus_digest,
};
pub use operands::{Operands, Part, Slot};
pub use ops::{
    ActQuant, Along, Attn, BinaryOp, Blocks, Chunks, Collective, CommId, Conv, ConvOut, Elemwise,
    GateActivation, Gather, GluAct, GridRule, IndexScore, Linear, MropeForm, NormAxis, NormWeight,
    Operation, PadMode, PixelOrder, Pooling, RaggedMask, Reads, ReduceAxis, ReduceOp, Relative,
    RopeForm, RopeFreqs, RouteGroups, RouteScore, Sampling, Ssm, TapKind, Tiling, Turn, UnaryOp,
    VoxelSegment, Yarn, yarn_ramp,
};
pub use packing::{packing_rowed, pairs_readouts, readout_rowed};
pub use poem_ir_macros::Op;
pub use reads::{Bound, Reading, Whole};
pub use regime::{
    PrepareKind, PrepareSpec, RegimeArm, RegimePred, RegimeSplit, validate_regime_splits,
};
pub use request::Request;
pub use trace::{
    BankDecl, BankKind, BlockDrafter, CacheRow, ClassReach, ExpertSlots, GuestInput, InputDecl,
    KvRows, LaneClass, LaneClasses, Node, Output, OutputDecl, Param, ParamLayout, ParamPlacement,
    Platform, RaggedAxisDecl, RowCount, Split, TokenRows, Trace, Unread, gate_up_row,
    rows_lie_in_place,
};
pub use value::{
    AxisId, BIASES, Def, Dim, Dtype, GLOBAL_SCALES, GeomKind, INPUT_SCALES, InputAxis,
    MAX_RAGGED_AXES, PerAxis, RowAxis, RuntimeInput, SCALES, Selection, StructKind, TILED_BAND,
    TILED_STEP, Ty, ValueDecl, ValueId,
};
