//! What a trace may ask of a backend beyond the ops and inputs every backend runs. Each backend
//! states the ones it serves, and a load checks its trace against them before anything lands, so
//! no fire of a trace it cannot run is planned.

use std::collections::BTreeSet;

use poem_ir::{
    Attn, Def, Gather, Guard, Operands, Operation, Platform, Request, RuntimeInput, Trace,
};

use crate::error::KernelError;

pub mod cerebras;
pub mod metal;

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

/// Refuses `trace` where a load on `platform` refuses it before it reads a
/// weight, as far as a host with no device tells: every kernel on Metal and
/// Cerebras; elsewhere what the load states of f16 and, of ROCm (`rocm`, whose
/// traces are CUDA's), of grouped routes, as a missing kernel shows
/// only as that engine names its fires on its device.
///
/// # Errors
/// What the engine lacks, by name.
pub fn admit_on(platform: Platform, rocm: bool, trace: Trace) -> Result<(), String> {
    use engine::load::{
        f16_reads_f16, refuse_f16_compute, refuse_grouped_routes, refuse_unserved_products,
    };
    let said = |why| match why {
        engine::Error::Load(why) => why,
        why => why.to_string(),
    };
    match platform {
        Platform::Metal => metal::admit(&metal::a16(trace)),
        Platform::Cuda => {
            if rocm {
                refuse_grouped_routes("rocm", &trace).map_err(said)?;
            }
            refuse_unserved_products("cuda", &trace, f16_reads_f16).map_err(said)
        }
        Platform::Cerebras => {
            refuse_f16_compute(platform.backend(), &trace).map_err(said)?;
            cerebras::admit(&trace).map_err(|why| why.to_string())
        }
        Platform::Vulkan | Platform::Wgpu | Platform::Xla => {
            refuse_f16_compute(platform.backend(), &trace).map_err(said)
        }
    }
}

/// What the nodes of `lacking` lack of an engine's kernels, by the readings
/// that reach them; `None` where no request reaches one.
#[must_use]
pub fn unserved(trace: &Trace, lacking: &[(usize, KernelError)]) -> Option<String> {
    let mut lacks: Vec<(&Guard, String)> = Vec::new();
    for (at, why) in lacking {
        let lack = (&trace.nodes[*at].guard, why.to_string());
        if !lacks.contains(&lack) {
            lacks.push(lack);
        }
    }
    if lacks.is_empty() {
        return None;
    }
    let requests = trace.facts.requests();
    let of = |requests: &mut dyn Iterator<Item = Request>| -> BTreeSet<&str> {
        let words: BTreeSet<u64> = requests.map(|r| trace.facts.word(&r)).collect();
        (lacks.iter())
            .filter(|(guard, _)| words.iter().any(|&word| guard.holds(word)))
            .map(|(_, why)| why.as_str())
            .collect()
    };
    let list = |lacks: BTreeSet<&str>| lacks.into_iter().collect::<Vec<_>>().join(", ");
    let all = of(&mut requests.iter().cloned());
    if all.is_empty() {
        return None;
    }
    // A switch some of whose values reach none of them tells the readings
    // apart; one all of whose values do says nothing.
    let mut named = Vec::new();
    for switch in &trace.facts.switches {
        let lacking: Vec<(&String, BTreeSet<&str>)> = (switch.values.iter())
            .map(|value| {
                let mut chosen = (requests.iter()).map(|r| r.clone().switched(&switch.name, value));
                (value, of(&mut chosen))
            })
            .filter(|(_, lacks)| !lacks.is_empty())
            .collect();
        if lacking.len() < switch.values.len() {
            named.extend(
                (lacking.into_iter())
                    .map(|(value, lacks)| format!("{} `{value}`: {}", switch.name, list(lacks))),
            );
        }
    }
    Some(if named.is_empty() {
        list(all)
    } else {
        named.join("; ")
    })
}
