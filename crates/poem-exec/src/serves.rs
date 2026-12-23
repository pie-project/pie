//! What a trace may ask of a backend beyond the ops and inputs every backend runs. Each backend
//! states the ones it serves, and a load checks its trace against them before anything lands, so
//! no fire of a trace it cannot run is planned.

use poem_ir::{Attn, Def, Gather, Operands, Operation, RuntimeInput, Trace};

use crate::error::KernelError;

/// An op or runtime input some backends have no kernel or staging for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feature {
    /// Attention biased by relative positions (`attn.rel_pos`).
    RelPosAttn,
    /// Attention across channels rather than rows (`attn.channel`).
    ChannelAttn,
    /// A lane's rows pooled to one (`gather.segment_pool`).
    SegmentPool,
    /// Each token row's image mark (`inputs.image_marks()`).
    ImageMarks,
    /// Each patch row's place in its run's mosaic (`inputs.patch_places()`)
    /// and the patch rows by run (`inputs.run_segments()`).
    PatchPlaces,
}

impl Feature {
    /// Every feature: a backend serving all of them.
    pub const ALL: &'static [Feature] = &[
        Feature::RelPosAttn,
        Feature::ChannelAttn,
        Feature::SegmentPool,
        Feature::ImageMarks,
        Feature::PatchPlaces,
    ];

    fn of_op(op: &Operation) -> Option<Feature> {
        match op {
            Operation::Attn(Attn::RelPos { .. }) => Some(Feature::RelPosAttn),
            Operation::Attn(Attn::Channel { .. }) => Some(Feature::ChannelAttn),
            Operation::Gather(Gather::SegmentPool { .. }) => Some(Feature::SegmentPool),
            _ => None,
        }
    }

    /// The name a refusal states for an input feature.
    fn input_name(self) -> &'static str {
        match self {
            Feature::ImageMarks => "inputs.image_marks",
            Feature::PatchPlaces => "inputs.patch_places",
            Feature::RelPosAttn | Feature::ChannelAttn | Feature::SegmentPool => {
                unreachable!("{self:?} is an op, named by its node")
            }
        }
    }

    fn of_input(def: &Def) -> Option<Feature> {
        match def {
            Def::Input(RuntimeInput::ImageMarks) => Some(Feature::ImageMarks),
            Def::Input(RuntimeInput::PatchPlaces | RuntimeInput::RunSegments) => {
                Some(Feature::PatchPlaces)
            }
            _ => None,
        }
    }
}

/// Refuses `trace` where it asks for a feature outside `serves`, by the first op's name, else
/// the first input's.
///
/// # Errors
/// [`KernelError::Unsupported`], naming the op or input.
pub fn admit(trace: &Trace, serves: &[Feature]) -> Result<(), KernelError> {
    if let Some(node) = trace
        .nodes
        .iter()
        .find(|node| Feature::of_op(&node.op).is_some_and(|f| !serves.contains(&f)))
    {
        return Err(KernelError::Unsupported { op: node.op.name() });
    }
    let input = trace
        .values
        .iter()
        .filter_map(|decl| Feature::of_input(&decl.def))
        .find(|f| !serves.contains(f));
    if let Some(feature) = input {
        return Err(KernelError::Unsupported {
            op: feature.input_name(),
        });
    }
    Ok(())
}
