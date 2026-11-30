//! Frozen whole-model distributed IR contracts (Rev 7 §2.3):
//! - [`PortId`], [`PortKind`], [`PortRoute`]: permanent global port IDs and
//!   stage routing across pipeline stages.
//! - [`GlobalAnalysis`]: frozen whole-model `ClassTable`, `Facts` bit positions,
//!   global `decoder_layers`, and port routing preserved identically across every
//!   projected rank trace (`project_rank`).

use serde::{Deserialize, Serialize};

use crate::check::classes::{ClassTable, Fault as ClassFault, resolve_classes};
use crate::fact::Facts;
use crate::ops::CommId;
use crate::trace::Trace;

/// Permanent global input/output port identifier assigned once on the canonical
/// whole-model [`Trace`] before `project_rank` (Rev 7 §2.3).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct PortId(pub u32);

/// How a global port traverses a multi-stage pipeline (Rev 7 §2.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PortKind {
    /// Host-known input (`Tokens`, `Patches`, `Voxels`, host guest feeds) riding
    /// `Fire(FramePacket)` directly to consuming stage(s).
    HostInput,
    /// Eta-generated device feed riding `comm` from Stage `P-1 -> Stage 0` and
    /// dropping off after the last consuming stage.
    DeviceFeed,
    /// Eta-consumed output (`logits`, intermediate `hidden`, per-stage
    /// `attn.scores`) piggybacking onto `WavePacket` to Stage `P-1` Rank 0.
    EtaOutput,
    /// External-only bulk output (`Taps`, non-Eta `Voxels`) exiting directly from
    /// its producing shard via `ShardEvent` / bulk channels.
    BulkOutput,
}

/// Global routing descriptor for one named port across pipeline stages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortRoute {
    pub id: PortId,
    pub name: String,
    pub kind: PortKind,
    /// Stage producing this port (`None` for host-supplied inputs).
    pub producer_stage: Option<u32>,
    /// Ordered stages that consume this port (empty for direct-exit bulk outputs).
    pub consumer_stages: Vec<u32>,
    /// Optional communicator carrying device-side hops (`DeviceFeed` / `EtaOutput`).
    pub comm: Option<CommId>,
}

/// Whole-model analysis computed once on the canonical trace before `project_rank`
/// and attached to every rank's projected trace (Rev 7 §2.3).
///
/// Guarantees that `lane.word` bit positions (`Facts`), `ClassTable` IDs, global
/// `decoder_layers`, and `PortId` routing remain 100% invariant across all
/// `P x T x E` shards even when an individual stage omits ops that use some facts.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlobalAnalysis {
    /// Frozen global `ClassTable` (if resolved prior to projection).
    pub classes: Option<ClassTable>,
    /// Frozen global `Facts` bit assignments (never renumbered per stage).
    pub facts: Facts,
    /// Total whole-model decoder layers across all pipeline stages.
    pub decoder_layers: u32,
    /// Global input/output port routing table.
    pub ports: Vec<PortRoute>,
}

/// Returns `true` when `output` is an external-only bulk output (`Taps`,
/// non-Eta `Voxels`) that exits directly from its producing stage rather than
/// piggybacking to Stage `P-1` Rank 0 (Rev 7 §2.3).
#[must_use]
pub fn is_bulk_output(output: &crate::trace::Output) -> bool {
    output.grid.is_some()
        || output.name == "voxels"
        || output.name.starts_with("voxels.")
        || output.name == "taps"
        || output.name.starts_with("tap.")
        || output.name.starts_with("taps.")
}

impl GlobalAnalysis {
    /// Computes the canonical whole-model [`GlobalAnalysis`] from an unprojected
    /// [`Trace`] before stage/rank projection (`project_rank`).
    ///
    /// Assigns permanent sequential [`PortId`]s to every guest input and unique
    /// named output in declaration order.
    pub fn from_trace(trace: &Trace) -> Result<Self, Vec<ClassFault>> {
        let classes = resolve_classes(trace)?;
        let mut ports = Vec::new();
        let mut next_port: u32 = 0;

        for input in &trace.inputs {
            ports.push(PortRoute {
                id: PortId(next_port),
                name: input.name.clone(),
                kind: PortKind::HostInput,
                producer_stage: None,
                consumer_stages: vec![0],
                comm: None,
            });
            next_port += 1;
        }

        for output in &trace.outputs {
            if ports.iter().any(|p| {
                p.name == output.name
                    && matches!(p.kind, PortKind::EtaOutput | PortKind::BulkOutput)
            }) {
                continue;
            }
            let bulk = is_bulk_output(output);
            ports.push(PortRoute {
                id: PortId(next_port),
                name: output.name.clone(),
                kind: if bulk {
                    PortKind::BulkOutput
                } else {
                    PortKind::EtaOutput
                },
                producer_stage: Some(0),
                consumer_stages: if bulk { Vec::new() } else { vec![0] },
                comm: None,
            });
            next_port += 1;
        }

        Ok(Self {
            classes: Some(classes),
            facts: trace.facts.clone(),
            decoder_layers: trace.decoder_layers(),
            ports,
        })
    }

    /// Looks up a [`PortRoute`] by its permanent [`PortId`].
    #[must_use]
    pub fn port(&self, id: PortId) -> Option<&PortRoute> {
        self.ports.iter().find(|p| p.id == id)
    }

    /// Looks up a [`PortRoute`] by port name.
    #[must_use]
    pub fn port_by_name(&self, name: &str) -> Option<&PortRoute> {
        self.ports.iter().find(|p| p.name == name)
    }
}

/// A rank-projected [`Trace`] bundled with its frozen whole-model
/// [`GlobalAnalysis`] (convenience envelope for compiler -> shard handoff).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectedTrace {
    pub trace: Trace,
    pub global: GlobalAnalysis,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fact::Facts;
    use crate::guard::Guard;
    use crate::operands::Operands;
    use crate::ops::{Collective, Operation};
    use crate::trace::{GuestInput, Node, Output, Platform, Trace};
    use crate::value::{Def, Dim, Dtype, InputAxis, RuntimeInput, Ty, ValueDecl, ValueId};

    #[test]
    fn collective_send_recv_operands_and_comm_roundtrip() {
        let send = Collective::Send {
            x: ValueId(0),
            comm: CommId(3),
            dst_stage: 1,
            tag: 42,
        };
        assert_eq!(send.comm(), CommId(3));
        assert!(send.is_p2p());
        assert!(send.is_liveness_root());

        let mut ins = Vec::new();
        let mut outs = Vec::new();
        Operation::Collective(send.clone()).inputs(&mut ins);
        Operation::Collective(send.clone()).outputs(&mut outs);
        assert_eq!(ins, vec![ValueId(0)]);
        assert!(outs.is_empty());

        let recv = Collective::Recv {
            comm: CommId(3),
            src_stage: 0,
            tag: 42,
            y: ValueId(1),
        };
        assert_eq!(recv.comm(), CommId(3));
        assert!(recv.is_p2p());
        assert!(!recv.is_liveness_root());

        ins.clear();
        outs.clear();
        Operation::Collective(recv.clone()).inputs(&mut ins);
        Operation::Collective(recv.clone()).outputs(&mut outs);
        assert!(ins.is_empty());
        assert_eq!(outs, vec![ValueId(1)]);

        let send_json = serde_json::to_string(&send).unwrap();
        let send_back: Collective = serde_json::from_str(&send_json).unwrap();
        assert_eq!(send_back, send);

        let recv_json = serde_json::to_string(&recv).unwrap();
        let recv_back: Collective = serde_json::from_str(&recv_json).unwrap();
        assert_eq!(recv_back, recv);
    }

    #[test]
    fn global_analysis_freezes_classes_facts_and_ports_across_serde() {
        let trace = Trace {
            name: "pp-contract-test".into(),
            platform: Platform::Cuda,
            params: Vec::new(),
            caches: Vec::new(),
            banks: Vec::new(),
            ragged_axes: Vec::new(),
            cover_hints: Vec::new(),
            covers: Vec::new(),
            values: vec![
                ValueDecl {
                    def: Def::Input(RuntimeInput::Guest {
                        id: 0,
                        axis: InputAxis::Row,
                        width: 4,
                        dtype: Dtype::F32,
                    }),
                    ty: Ty::Tensor {
                        shape: vec![Dim::Tokens, Dim::Const(4)],
                        dtype: Dtype::F32,
                    },
                },
                ValueDecl {
                    def: Def::Op(0),
                    ty: Ty::Tensor {
                        shape: vec![Dim::Tokens, Dim::Const(4)],
                        dtype: Dtype::F32,
                    },
                },
            ],
            nodes: vec![
                Node {
                    op: Operation::Collective(Collective::Recv {
                        comm: CommId(1),
                        src_stage: 0,
                        tag: 0,
                        y: ValueId(1),
                    }),
                    guard: Guard::Always,
                    layer: Some(3),
                },
                Node {
                    op: Operation::Collective(Collective::Send {
                        x: ValueId(1),
                        comm: CommId(2),
                        dst_stage: 2,
                        tag: 0,
                    }),
                    guard: Guard::Always,
                    layer: Some(3),
                },
            ],
            outputs: vec![Output {
                name: "logits".into(),
                value: ValueId(1),
                layer: Some(3),
                grid: None,
                planes: Vec::new(),
            }],
            drafter: None,
            facts: Facts::default(),
            inputs: vec![GuestInput {
                name: "embeds".into(),
                rows: None,
            }],
        };

        crate::check(&trace).expect("trace with Collective::Recv + Send must pass poem_ir::check");

        let global = GlobalAnalysis::from_trace(&trace).expect("GlobalAnalysis::from_trace");
        assert_eq!(global.decoder_layers, 4);
        assert!(global.classes.is_some());
        assert_eq!(global.ports.len(), 2);
        assert_eq!(global.port(PortId(0)).unwrap().name, "embeds");
        assert_eq!(global.port(PortId(0)).unwrap().kind, PortKind::HostInput);
        assert_eq!(global.port_by_name("logits").unwrap().id, PortId(1));

        let json = serde_json::to_string(&global).unwrap();
        let roundtrip: GlobalAnalysis = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, global);
    }
}
