//! Inert, revisioned code and its native requirements. No live objects.
#![forbid(unsafe_code)]
mod dispatch;
use command::{Access, Command, CommandGraph, Slot};
pub use dispatch::*;
use spec_macros::spec;
use std::sync::Arc;
pub use target::Revision;
use target::{Architecture, Target};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    CudaCpp,
    Ptx,
    HipCpp,
    Msl,
    SpirV,
    Wgsl,
    Clif,
}

impl Format {
    /// A matching family is necessary. Specific schedules still need a legal emitter.
    pub fn matches(self, target: &Architecture) -> bool {
        matches!(
            (self, target),
            (Self::CudaCpp | Self::Ptx, Architecture::Cuda(_))
                | (Self::HipCpp, Architecture::Rocm(_))
                | (Self::Msl, Architecture::Metal(_))
                | (Self::SpirV, Architecture::Vulkan(_))
                | (Self::Wgsl, Architecture::WebGpu(_))
                | (Self::Clif, Architecture::Cpu(_))
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Placement {
    Accessible,
    Device,
    PinnedHost,
    Private,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Representation {
    Tensor {
        ty: tensor::TensorType,
        layout: tensor::Layout,
    },
    Bytes,
    Private,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parameter {
    pub representation: Representation,
    pub access: Access,
    pub placement: Placement,
    pub alignment: u64,
    pub min_bytes: u64,
}

/// The trusted publication binds the revision to the body, specialization,
/// layouts, numerical guarantees, synchronization and the complete ABI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub id: Revision,
    pub parameters: Vec<Parameter>,
    pub rule: String,
    /// Pairs of table and backing operand positions. Protect the entire reachable set.
    pub indirect_reads: Vec<(u32, u32)>,
    /// Permitted input sharing only. Mutations use one ReadWrite view.
    pub allowed_overlap: Vec<(u32, u32)>,
}

/// Several operands can share a bounded window. Indirect backing can
/// have no argument at all and still needs a logical read.
pub enum Argument {
    Window { operands: Vec<u32>, alignment: u64 },
    Uniform(u32),
    Scalar(Vec<u8>),
}

pub struct Kernel {
    pub entry: Entry,
    pub target: Arc<Target>,
    /// The native mapping is covered by the trusted revision, including installed code.
    pub arguments: Vec<Argument>,
    pub image: Image,
    /// A required workspace must also appear as a logical operand.
    pub scratch_bytes: u64,
}

pub enum Image {
    Installed,
    Kernel {
        format: Format,
        code: Vec<u8>,
        dispatch: Dispatch,
    },
    Cpu {
        clif: Vec<u8>,
    },
}

impl Kernel {
    pub fn format(&self) -> Option<Format> {
        match &self.image {
            Image::Kernel { format, .. } => Some(*format),
            Image::Cpu { .. } => Some(Format::Clif),
            _ => None,
        }
    }

    /// Structural checks only. The device still checks actual build facts.
    pub fn compatible(&self) -> bool {
        match (&self.image, &self.target.architecture) {
            (
                Image::Installed,
                Architecture::Cpu(_)
                | Architecture::Cuda(_)
                | Architecture::Rocm(_)
                | Architecture::Metal(_)
                | Architecture::WebGpu(_)
                | Architecture::Vulkan(_),
            )
            | (Image::Cpu { .. }, Architecture::Cpu(_)) => true,
            (
                Image::Kernel {
                    format, dispatch, ..
                },
                t,
            ) => format.matches(t) && dispatch.supported(t),
            _ => false,
        }
    }
}

#[spec(
    "Resolve every call exactly once. Installed references require an independent device publication. Generated code requires trusted provenance. Structural agreement alone grants no authority.",
    "Check the trusted rule against each view, coverage, placement and complete argument mapping separately. Reflect native bindings before admission."
)]
pub fn links(
    graph: &CommandGraph,
    kernels: &[Kernel],
    target: &Target,
    installed: &[Entry],
) -> bool {
    if !graph.acyclic() {
        return false;
    }
    let mut entries = std::collections::HashSet::new();
    for a in kernels {
        let id = &a.entry.id;
        if id.name.is_empty()
            || id.revision.is_empty()
            || a.target.as_ref() != target
            || !a.compatible()
            || !entries.insert(id)
        {
            return false;
        }
        let mut published = installed.iter().filter(|e| e.id == *id);
        if matches!(a.image, Image::Installed) {
            if target
                .installed(id)
                .is_none_or(|i| i.scratch_bound > a.scratch_bytes)
                || published.next() != Some(&a.entry)
                || published.next().is_some()
            {
                return false;
            }
        } else if published.next().is_some() || target.installed.iter().any(|i| &i.id == id) {
            return false;
        }
    }
    let mut used = std::collections::HashSet::new();
    for cmd in &graph.commands {
        if let Command::Call { kernel, operands } = cmd {
            let Some(a) = kernels.get(kernel.0 as usize) else {
                return false;
            };
            let entry = &a.entry;
            if entry.rule.is_empty()
                || entry.parameters.len() != operands.len()
                || entry.parameters.iter().zip(operands).any(|(p, o)| {
                    p.access != o.access()
                        || !p.alignment.is_power_of_two()
                        || matches!(p.representation, Representation::Private)
                            != matches!(p.placement, Placement::Private)
                        || matches!(p.representation, Representation::Private)
                            && (p.min_bytes != 0 || !matches!(o.view(), command::View::Whole(_)))
                })
            {
                return false;
            }
            let reads = |i: u32| {
                operands
                    .get(i as usize)
                    .is_some_and(|o| o.access() != Access::Write)
            };
            if entry
                .indirect_reads
                .iter()
                .any(|&(table, backing)| !reads(table) || !reads(backing))
            {
                return false;
            }
            if let Image::Kernel {
                dispatch:
                    Dispatch {
                        geometry:
                            Geometry::Indirect {
                                control, offset, ..
                            },
                        ..
                    },
                ..
            } = &a.image
                && (!reads(*control)
                    || !offset.is_multiple_of(4)
                    || offset
                        .checked_add(12)
                        .is_none_or(|end| end > entry.parameters[*control as usize].min_bytes))
            {
                return false;
            }
            used.insert(kernel);
        }
    }
    used.len() == entries.len()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceBounds {
    /// Proven upper bounds including hidden storage. Zero must be established.
    pub persistent_bytes: u64,
    pub temporary_bytes: u64,
}

/// All observable obligations survive lowering, including programs with no commands.
pub struct Interface {
    pub target: Arc<Target>,
    pub inputs: Vec<Port>,
    pub outputs: Vec<Port>,
    pub weights: Vec<Weight>,
    pub effects: Vec<Effect>,
    pub peers: Vec<PeerContract>,
    pub bounds: ResourceBounds,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Port {
    pub port: u32,
    pub slot: Slot,
    pub ty: tensor::TensorType,
    pub layout: tensor::Layout,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Weight {
    pub value: u32,
    pub slot: Slot,
    pub image: tensor::parameter::Assembly,
}

/// A dynamic extent or write count is an explicit result. No request identifiers.
pub struct Effect {
    pub operation: u32,
    pub port: u32,
    pub slot: Slot,
    pub action: EffectKind,
    pub rows: std::ops::Range<u64>,
    pub count_output: Option<u32>,
}

pub enum EffectKind {
    State(Access),
    Channel(Channel),
}

pub enum Channel {
    Peek,
    Take,
    Put,
}

pub struct PeerContract {
    pub channel: Slot,
    pub route: topology::Route,
    pub spans: Vec<(tensor::TensorType, tensor::Layout)>,
    pub numerical_rule: String,
    pub shared_revision: Option<Revision>,
}

impl Interface {
    /// Validate the public names before the compiler checks the meaning of each use.
    fn linked(&self, graph: &CommandGraph) -> bool {
        let slots: std::collections::HashSet<_> = graph.resources.iter().map(|r| r.slot).collect();
        let outputs: std::collections::HashSet<_> = self.outputs.iter().map(|p| p.port).collect();
        slots.len() == graph.resources.len()
            && outputs.len() == self.outputs.len()
            && self
                .inputs
                .iter()
                .chain(&self.outputs)
                .all(|p| slots.contains(&p.slot))
            && self.weights.iter().all(|w| slots.contains(&w.slot))
            && self.effects.iter().all(|e| {
                slots.contains(&e.slot) && e.count_output.is_none_or(|p| outputs.contains(&p))
            })
            && self.peers.iter().all(|p| slots.contains(&p.channel))
    }
}

macro_rules! command_programs {
    ($($variant:ident($ty:ident)),+) => {
        $(
        pub struct $ty {
            pub interface:Interface,
            pub kernels:Vec<Kernel>,
            pub graph: CommandGraph,
        }
        )+
        pub enum Program {
            $($variant($ty),)+
            Xla(XlaProgram),
            Cerebras(CerebrasProgram),
        }
        impl Program {
            pub fn interface(&self)->&Interface{
                match self {
                    $(Self::$variant(p)=>&p.interface,)+
                    Self::Xla(p)=>&p.interface,
                    Self::Cerebras(p)=>&p.interface,
                }
            }
            /// Inspect what was actually emitted, including whole-program entries.
            pub fn entries(&self) -> impl Iterator<Item = &Entry> {
                let (kernels, single): (&[Kernel], Option<&Entry>) = match self {
                    $(Self::$variant(p) => (&p.kernels, None),)+
                    Self::Xla(p) => (&[], Some(&p.entry)),
                    Self::Cerebras(p) => (&[], Some(&p.entry)),
                };
                kernels.iter().map(|k| &k.entry).chain(single)
            }
            /// Structural checks only. The compiler separately checks coverage against the rank graph.
            pub fn compatible(&self, target:&Target, installed:&[Entry])->bool{
                if self.interface().target.as_ref()!=target {return false;}
                match (self,&target.architecture){
                    $((Self::$variant(p),Architecture::$variant(_))=>p.interface.linked(&p.graph) && links(&p.graph,&p.kernels,target,installed),)+
                    (Self::Xla(p),Architecture::Xla(_))=>!p.stable_hlo.is_empty(),
                    (Self::Cerebras(p),Architecture::Cerebras(_))=>!p.image.is_empty() && !p.extent.contains(&0),
                    _=>false,
                }
            }
        }
    }
}
command_programs!(
    Cuda(CudaProgram),
    Rocm(RocmProgram),
    Metal(MetalProgram),
    Vulkan(VulkanProgram),
    WebGpu(WebGpuProgram),
    Cpu(CpuProgram)
);

pub struct XlaProgram {
    pub interface: Interface,
    pub entry: Entry,
    pub stable_hlo: Vec<u8>,
    pub input_output_aliases: Vec<(u32, u32)>,
}
pub struct CerebrasProgram {
    pub interface: Interface,
    pub entry: Entry,
    pub image: Vec<u8>,
    pub origin: [u32; 2],
    pub extent: [u32; 2],
    pub weight_groups: Vec<Vec<Slot>>,
}
