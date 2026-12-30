use core::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmitterKind {
    CudaFused,
    CudaOrder,
    CudaScan,
    CudaMatMul,
    MetalReadiness,
    MetalCommit,
    MetalFused,
}

impl EmitterKind {
    fn label(self) -> &'static str {
        match self {
            EmitterKind::CudaFused => "CUDA fused",
            EmitterKind::CudaOrder => "CUDA order",
            EmitterKind::CudaScan => "CUDA scan",
            EmitterKind::CudaMatMul => "CUDA matmul",
            EmitterKind::MetalReadiness => "readiness kernel",
            EmitterKind::MetalCommit => "commit kernel",
            EmitterKind::MetalFused => "fused region",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EmitError {
    EntryNameNotCIdentifier(EmitterKind),

    ChannelLimitExceeded { emitter: EmitterKind, limit: usize },
    UnbindableOutput { name_index: u16 },
    FusedRequiresGeneratedRegion,
    GeneratedRegionHasBoundary { library_op: &'static str },

    RegionNodeOutOfRange(RegionForm),
    RegionNodesUnordered(RegionForm),
    RegionInputOutOfRange,
    RegionOutputOutOfRange,
    RegionSinkOutOfRange,
    StreamedReferenceMalformed,
    StreamedPlaneUndeclared,
    LibraryRegionAbiInvalid(RegionForm),
    ChannelRootBindingOutOfRange,
    ChannelSinkBindingOutOfRange,

    NormalizedValueTypeInvalid,
    NormalizedValueShapeOverflow,
    NormalizedOpArityMismatch,
    NormalizedOpResultRangeInvalid,
    NormalizedOperandNotPriorValue,
    PivotPredicatePayloadOutOfRange,
    NormalizedChannelSlotInvalid,
    NormalizedValueLayoutMismatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionForm {
    Fused,
    GroupedFused,
    GroupedNucleus,
    GroupedTopK,
    CudaOrder,
    CudaScan,
    CudaMatMul,
    Unnamed,
}

impl fmt::Display for EmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EmitError::EntryNameNotCIdentifier(emitter) => {
                write!(f, "{} entry name is not a C identifier", emitter.label())
            }
            EmitError::ChannelLimitExceeded { emitter, limit } => write!(
                f,
                "{} exceeds the {limit}-channel direct-binding limit",
                emitter.label()
            ),
            EmitError::UnbindableOutput { name_index } => write!(
                f,
                "Metal has no gather for output name #{name_index}'s element type"
            ),
            EmitError::FusedRequiresGeneratedRegion => {
                f.write_str("fused CUDA emitter requires a non-library generated region")
            }
            EmitError::GeneratedRegionHasBoundary { library_op } => write!(
                f,
                "generated region contains a non-generated boundary ({library_op})"
            ),
            EmitError::RegionNodeOutOfRange(form) => match form {
                RegionForm::Fused => f.write_str("fused region node out of range"),
                RegionForm::GroupedFused => f.write_str("grouped fused region node out of range"),
                RegionForm::GroupedTopK => f.write_str("TopK library node is out of range"),
                RegionForm::CudaOrder => f.write_str("CUDA order library node is out of range"),
                RegionForm::CudaScan => f.write_str("CUDA scan library node is out of range"),
                RegionForm::CudaMatMul => f.write_str("CUDA matmul library node is out of range"),
                RegionForm::GroupedNucleus | RegionForm::Unnamed => {
                    f.write_str("region node out of range")
                }
            },
            EmitError::RegionNodesUnordered(form) => match form {
                RegionForm::Fused => f.write_str("fused region nodes are not strictly ordered"),
                RegionForm::GroupedFused => {
                    f.write_str("grouped fused region nodes are not strictly ordered")
                }
                RegionForm::GroupedTopK => f.write_str("TopK library node is invalid"),
                RegionForm::CudaOrder => f.write_str("CUDA order library node is invalid"),
                RegionForm::CudaScan => f.write_str("CUDA scan library node is invalid"),
                RegionForm::CudaMatMul => f.write_str("CUDA matmul library node is invalid"),
                RegionForm::GroupedNucleus | RegionForm::Unnamed => {
                    f.write_str("region node indices are not strictly ordered")
                }
            },
            EmitError::RegionInputOutOfRange => f.write_str("region input out of range"),
            EmitError::RegionOutputOutOfRange => f.write_str("region output out of range"),
            EmitError::RegionSinkOutOfRange => f.write_str("region sink out of range"),
            EmitError::StreamedReferenceMalformed => {
                f.write_str("a streamed region's value or parameter reference is malformed")
            }
            EmitError::StreamedPlaneUndeclared => f.write_str(
                "a streamed region splits a reduction in no step that declares its plane",
            ),
            EmitError::LibraryRegionAbiInvalid(form) => match form {
                RegionForm::GroupedFused => f.write_str("grouped library region ABI is invalid"),
                RegionForm::GroupedNucleus => f.write_str("invalid grouped nucleus library region"),
                RegionForm::GroupedTopK => f.write_str("invalid grouped TopK library region"),
                RegionForm::CudaOrder => f.write_str("invalid CUDA order library region"),
                RegionForm::CudaScan => f.write_str("invalid CUDA scan library region"),
                RegionForm::CudaMatMul => f.write_str("invalid CUDA matmul library region"),
                RegionForm::Fused | RegionForm::Unnamed => {
                    f.write_str("library region ABI is invalid")
                }
            },
            EmitError::ChannelRootBindingOutOfRange => {
                f.write_str("fused channel root binding out of range")
            }
            EmitError::ChannelSinkBindingOutOfRange => {
                f.write_str("fused channel sink binding out of range")
            }
            EmitError::NormalizedValueTypeInvalid => f.write_str("invalid normalized value type"),
            EmitError::NormalizedValueShapeOverflow => {
                f.write_str("normalized value shape product exceeds u32")
            }
            EmitError::NormalizedOpArityMismatch => f.write_str("normalized op arity mismatch"),
            EmitError::NormalizedOpResultRangeInvalid => {
                f.write_str("normalized op result range is invalid")
            }
            EmitError::NormalizedOperandNotPriorValue => {
                f.write_str("normalized SSA operand is not a prior value")
            }
            EmitError::PivotPredicatePayloadOutOfRange => {
                f.write_str("pivot predicate payload is out of range")
            }
            EmitError::NormalizedChannelSlotInvalid => {
                f.write_str("normalized channel slot is invalid")
            }
            EmitError::NormalizedValueLayoutMismatch => {
                f.write_str("fused stage value layout does not match normalized ops")
            }
        }
    }
}
