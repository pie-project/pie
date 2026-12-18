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
