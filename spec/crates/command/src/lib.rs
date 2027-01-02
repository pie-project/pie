//! Static work shared by compiler output and weight materialization.
//! No queues, live handles, ownership of allocations or submission protocol.
#![forbid(unsafe_code)]
#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

mod indexed;

use spec_macros::{sketch, spec};
use std::ops::Range;
use tensor::{Layout, TensorType};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Slot(pub u32);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Access {
    Read,
    Write,
    ReadWrite,
}

/// Half-open byte range relative to the slot binding.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Region {
    pub slot: Slot,
    pub bytes: Range<u64>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum View {
    Whole(Slot),
    Range(Region),
}

impl View {
    pub fn slot(&self) -> Slot {
        match self {
            Self::Whole(s) => *s,
            Self::Range(r) => r.slot,
        }
    }
}

/// These are logical uses, including implicit backing and control buffers.
/// Write bounds what may change. It does not promise complete initialization.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Operand {
    Read(View),
    Write(View),
    ReadWrite(View),
}

impl Operand {
    pub fn view(&self) -> &View {
        match self {
            Self::Read(v) | Self::Write(v) | Self::ReadWrite(v) => v,
        }
    }

    pub fn access(&self) -> Access {
        match self {
            Self::Read(_) => Access::Read,
            Self::Write(_) => Access::Write,
            Self::ReadWrite(_) => Access::ReadWrite,
        }
    }
}

/// A zero-based index in this program's kernel or transform table.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct KernelId(pub u32);

/// Required capabilities can coexist on one allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Usage {
    HostRead,
    HostWrite,
    CopySource,
    CopyDestination,
    KernelRead,
    KernelWrite,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Kind {
    Buffer(Vec<Usage>),
    /// Immutable logical bytes. Only Copy.src and IndexedCopy.src may name
    /// this slot. Its extent grants neither an address nor residency.
    Source,
    Private,
    Channel,
}

pub struct Resource {
    pub slot: Slot,
    pub kind: Kind,
    pub max_bytes: u64,
    pub alignment: u64,
}

/// One physical span of a message. A logical exchange may carry several planes.
pub struct Transfer {
    pub region: Region,
    pub tensor: TensorType,
    pub layout: Layout,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Reduction {
    Sum,
    Min,
    Max,
    Product,
}

/// Peers are channel-local ordinals. Axis and argument layouts fix physical order.
pub enum Collective {
    AllReduce(Reduction),
    AllGather {
        axis: usize,
    },
    ReduceScatter {
        axis: usize,
        reduction: Reduction,
    },
    AllToAll {
        split: usize,
        join: usize,
    },
    /// One count per peer in channel order. Keep capacity for worst-case skew.
    Exchange {
        send_counts: Region,
        receive_counts: Region,
        max_rows: u64,
    },
    Send {
        peer: u32,
    },
    Receive {
        peer: u32,
    },
}

pub enum IndexType {
    U32,
    U64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Opcode {
    Fill,
    Copy,
    IndexedCopy,
    Call,
    Collective,
}

impl Command {
    pub fn opcode(&self) -> Opcode {
        match self {
            Self::Fill { .. } => Opcode::Fill,
            Self::Copy { .. } => Opcode::Copy,
            Self::IndexedCopy { .. } => Opcode::IndexedCopy,
            Self::Call { .. } => Opcode::Call,
            Self::Collective { .. } => Opcode::Collective,
        }
    }
}

#[spec(
    "Use exact relative ranges for fill and contiguous copy. Copy lengths agree. Require nonoverlap unless an explicit staging sequence protects the input.",
    "IndexedCopy reads count and indices in the declared integer format. Index zero selects the first block of src. Copy the active prefix in order, including repeats. Leave the destination tail untouched. Validate count before reading indices and all active IDs before accessing payloads. Host access to device results requires HostRead, producer success and visibility.",
    "Every call names a local kernel and its logical operands in trusted order. Include scratch, indirect backing, hidden reads and control ranges. Private state uses whole slots. Never address a channel as bytes.",
    "A collective specifies the local operation, channel order, typed spans, physical layout and scratch. Send has no output and receive has no input. Retain an ordered operation even for zero local rows. Match every remote write to the corresponding receiving span and bound each count before use."
)]
pub enum Command {
    Fill {
        dst: Region,
        value: u8,
    },
    Copy {
        src: Region,
        dst: Region,
    },
    IndexedCopy {
        indices: Region,
        count: Region,
        index_type: IndexType,
        src: Region,
        dst: Region,
        block_bytes: u64,
        max_count: u64,
    },
    Call {
        kernel: KernelId,
        operands: Vec<Operand>,
    },
    Collective {
        channel: Slot,
        order: u64,
        operation: Collective,
        inputs: Vec<Transfer>,
        outputs: Vec<Transfer>,
        scratch: Option<Region>,
    },
}

/// Ordinals refer to commands in this graph. An edge requires success and visibility.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Edge {
    pub from: u32,
    pub to: u32,
}

pub struct CommandGraph {
    pub resources: Vec<Resource>,
    pub commands: Vec<Command>,
    pub dependencies: Vec<Edge>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[spec(
    "Bindings describe one attempt, without physical identity. Bind changing scalars as small typed buffers. Opaque slots have no byte range or shape."
)]
pub struct Binding {
    pub slot: Slot,
    pub offset_bytes: u64,
    pub length_bytes: u64,
    pub shape: Vec<u64>,
}

impl CommandGraph {
    /// Command order in the vector has no synchronization meaning.
    pub fn acyclic(&self) -> bool {
        let n = self.commands.len();
        let mut incoming = vec![0usize; n];
        let mut next = vec![Vec::new(); n];
        for edge in &self.dependencies {
            let (a, b) = (edge.from as usize, edge.to as usize);
            if a >= n || b >= n {
                return false;
            }
            next[a].push(b);
            incoming[b] += 1;
        }
        let mut ready: Vec<_> = (0..n).filter(|&i| incoming[i] == 0).collect();
        let mut count = 0;
        while let Some(i) = ready.pop() {
            count += 1;
            for &j in &next[i] {
                incoming[j] -= 1;
                if incoming[j] == 0 {
                    ready.push(j)
                }
            }
        }
        count == n
    }

    #[spec(
        "Derive conservative uses from operands. Verify them against trusted implementations separately. Indexed reads cover all choices. Completion of a write does not define untouched rows."
    )]
    pub fn effects(&self, command: usize) -> Option<Vec<Operand>> {
        let read = |r: &Region| Operand::Read(View::Range(r.clone()));
        let write = |r: &Region| Operand::Write(View::Range(r.clone()));
        match self.commands.get(command)? {
            Command::Fill { dst, .. } => {
                dst.bytes.end.checked_sub(dst.bytes.start)?;
                Some(vec![write(dst)])
            }
            Command::Copy { src, dst } => {
                let bytes = src.bytes.end.checked_sub(src.bytes.start)?;
                if dst.bytes.end.checked_sub(dst.bytes.start)? != bytes {
                    return None;
                }
                Some(vec![read(src), write(dst)])
            }
            action @ Command::IndexedCopy {
                src,
                indices,
                count,
                dst,
                ..
            } => {
                action.block_count()?;
                Some(vec![read(src), read(indices), read(count), write(dst)])
            }
            Command::Call { operands, .. } => Some(operands.clone()),
            Command::Collective {
                channel,
                operation,
                inputs,
                outputs,
                scratch,
                ..
            } => {
                let mut uses = vec![Operand::ReadWrite(View::Whole(*channel))];
                uses.extend(inputs.iter().map(|t| read(&t.region)));
                uses.extend(outputs.iter().map(|t| write(&t.region)));
                if let Collective::Exchange {
                    send_counts,
                    receive_counts,
                    ..
                } = operation
                {
                    uses.extend([read(send_counts), write(receive_counts)]);
                }
                if let Some(r) = scratch {
                    uses.push(Operand::ReadWrite(View::Range(r.clone())));
                }
                Some(uses)
            }
        }
    }

    /// Only the data input of a transfer can be a logical source.
    pub fn source_roles_valid(&self) -> bool {
        let sources: std::collections::HashSet<_> = self
            .resources
            .iter()
            .filter(|r| r.kind == Kind::Source)
            .map(|r| r.slot)
            .collect();
        let concrete = |s: Slot| !sources.contains(&s);
        self.commands.iter().all(|cmd| match cmd {
            Command::Fill { dst, .. } | Command::Copy { dst, .. } => concrete(dst.slot),
            Command::IndexedCopy {
                dst,
                indices,
                count,
                ..
            } => [dst, indices, count].iter().all(|r| concrete(r.slot)),
            Command::Call { operands, .. } => operands.iter().all(|o| concrete(o.view().slot())),
            Command::Collective {
                channel,
                operation,
                inputs,
                outputs,
                scratch,
                ..
            } => {
                concrete(*channel)
                    && inputs
                        .iter()
                        .chain(outputs)
                        .all(|t| concrete(t.region.slot))
                    && scratch.iter().all(|r| concrete(r.slot))
                    && match operation {
                        Collective::Exchange {
                            send_counts,
                            receive_counts,
                            ..
                        } => concrete(send_counts.slot) && concrete(receive_counts.slot),
                        _ => true,
                    }
            }
        })
    }

    #[spec(
        "Check the acyclic dependencies, unique slots, kinds, usages, shapes, alignment, offsets and bounds with checked arithmetic. The enclosing program checks kernel references. Reject reversed views and conflicting writes through distinct operands. Check any permitted input overlap against an independent rule. A selected in-place update uses one ReadWrite view. Order it after every reader of the old value.",
        "Order conflicting effects and keep every unordered last user live. A live resource owner must separately check actual allocation overlap, generations, readiness, exclusivity and dynamic indices."
    )]
    pub fn accepts(&self, bindings: &[Binding]) -> bool {
        if !self.acyclic() || !self.source_roles_valid() {
            return false;
        }
        sketch!(
            "Check each operand against its slot and binding. Allow Source only as the input range of Copy or IndexedCopy. Check ordinary buffer usages for every other byte operand. Require producer edges for indices and count. A possible write to the maximum prefix does not initialize an unread tail. The compiler or load validator must prove each consumer reads only initialized bytes. Include every indirect target in access, lifetime and alias checks."
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn effects(action: Command) -> Option<Vec<Operand>> {
        CommandGraph {
            resources: vec![],
            commands: vec![action],
            dependencies: vec![],
        }
        .effects(0)
    }

    #[test]
    fn byte_effects_follow_the_operands() {
        let src = Region {
            slot: Slot(0),
            bytes: 5..9,
        };
        let dst = Region {
            slot: Slot(1),
            bytes: 12..16,
        };
        let read = Operand::Read(View::Range(src.clone()));
        let write = Operand::Write(View::Range(dst.clone()));
        assert_eq!(
            effects(Command::Fill {
                dst: dst.clone(),
                value: 0
            }),
            Some(vec![write.clone()])
        );
        assert_eq!(
            effects(Command::Copy {
                src: src.clone(),
                dst: dst.clone()
            }),
            Some(vec![read, write])
        );
        let short = Region {
            bytes: 12..15,
            ..dst
        };
        assert_eq!(effects(Command::Copy { src, dst: short }), None);
        let invalid = Region {
            bytes: Range { start: 4, end: 3 },
            ..dst
        };
        assert_eq!(
            effects(Command::Fill {
                dst: invalid,
                value: 0
            }),
            None
        );
    }
}
