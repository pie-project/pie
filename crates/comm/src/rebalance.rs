//! Cross-process MoE expert rebalance exchange contracts (Rev 7 §3.4).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use poem_ir::CommId;
use serde::{Deserialize, Serialize};

use crate::gpu::{DevicePtr, GpuComm, StreamHandle};
use crate::{CommError, CommResult};

/// Sentinel slot index addressing the per-rank device spare buffer used to
/// break cycle swaps (matches `engine::placement::SPARE`).
pub const SPARE_SLOT: u32 = u32::MAX;

/// One logical expert weight transfer between two EP ranks within a stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExpertMove {
    pub layer: u32,
    pub expert: u32,
    pub src_rank: u32,
    pub src_slot: u32,
    pub dst_rank: u32,
    pub dst_slot: u32,
}

/// Ordered MoE placement rebalance plan executed over `comm` without cross-rank
/// CUDA context hopping.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RebalancePlan {
    pub comm: CommId,
    pub stage: u32,
    pub epoch: u64,
    pub moves: Vec<ExpertMove>,
}

/// Executes a [`RebalancePlan`] over point-to-point `comm` channels.
pub trait ExpertExchanger: Send + Sync {
    fn exchange(&self, plan: &RebalancePlan) -> CommResult<()>;
}

/// One device weight plane of a routed MoE bank on the local rank.
///
/// Physical slot `s` occupies `[ptr + s * slot_bytes, ptr + (s + 1) * slot_bytes)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertPlane {
    pub ptr: DevicePtr,
    pub slot_bytes: u64,
}

/// Cross-process GPU MoE expert slot exchanger backed by [`GpuComm`]
/// (`CudaIpc` same-node D2D or `Nccl` multi-GPU send/recv).
#[derive(Debug)]
pub struct GpuExpertExchanger {
    comm: Arc<GpuComm>,
    rank: u32,
    stream: StreamHandle,
    layers: BTreeMap<u32, Vec<ExpertPlane>>,
    spare_ptr: DevicePtr,
    spare_bytes: usize,
}

impl GpuExpertExchanger {
    #[must_use]
    pub fn new(
        comm: Arc<GpuComm>,
        rank: u32,
        stream: StreamHandle,
        layers: BTreeMap<u32, Vec<ExpertPlane>>,
        spare_ptr: DevicePtr,
        spare_bytes: usize,
    ) -> Self {
        Self {
            comm,
            rank,
            stream,
            layers,
            spare_ptr,
            spare_bytes,
        }
    }

    #[must_use]
    pub fn max_expert_bytes(&self) -> usize {
        self.layers
            .values()
            .map(|planes| planes.iter().map(|p| p.slot_bytes as usize).sum())
            .max()
            .unwrap_or(0)
    }

    fn resolve_plane_ptr(
        &self,
        planes: &[ExpertPlane],
        slot: u32,
        plane_idx: usize,
        plane_offset: u64,
    ) -> CommResult<DevicePtr> {
        let p = planes[plane_idx];
        if slot == SPARE_SLOT {
            let need = (plane_offset + p.slot_bytes) as usize;
            if self.spare_ptr == 0 || need > self.spare_bytes {
                return Err(CommError::SizeMismatch {
                    expected: need as u64,
                    actual: self.spare_bytes as u64,
                });
            }
            return Ok(self.spare_ptr + plane_offset);
        }
        Ok(p.ptr + u64::from(slot) * p.slot_bytes)
    }
}

impl ExpertExchanger for GpuExpertExchanger {
    fn exchange(&self, plan: &RebalancePlan) -> CommResult<()> {
        if plan.moves.is_empty() {
            return Ok(());
        }

        let mut by_layer: BTreeMap<u32, Vec<&ExpertMove>> = BTreeMap::new();
        for m in &plan.moves {
            by_layer.entry(m.layer).or_default().push(m);
        }

        for (layer, moves) in by_layer {
            let planes = self.layers.get(&layer).ok_or_else(|| {
                CommError::InvalidConfig(format!(
                    "rebalance move references unregistered MoE layer {layer}"
                ))
            })?;
            let uses_explicit_spare = moves
                .iter()
                .any(|m| m.src_slot == SPARE_SLOT || m.dst_slot == SPARE_SLOT);
            let has_simultaneous_conflict = !uses_explicit_spare && {
                let srcs: BTreeSet<(u32, u32)> =
                    moves.iter().map(|m| (m.src_rank, m.src_slot)).collect();
                moves
                    .iter()
                    .any(|m| srcs.contains(&(m.dst_rank, m.dst_slot)))
            };

            if !has_simultaneous_conflict {
                let mut gpu_moves: Vec<(u32, u32, DevicePtr, DevicePtr, usize)> = Vec::new();
                for m in &moves {
                    let mut offset = 0u64;
                    for (plane_idx, plane) in planes.iter().enumerate() {
                        let src_ptr = if m.src_rank == self.rank {
                            self.resolve_plane_ptr(planes, m.src_slot, plane_idx, offset)?
                        } else {
                            0
                        };
                        let dst_ptr = if m.dst_rank == self.rank {
                            self.resolve_plane_ptr(planes, m.dst_slot, plane_idx, offset)?
                        } else {
                            0
                        };
                        gpu_moves.push((
                            m.src_rank,
                            m.dst_rank,
                            src_ptr,
                            dst_ptr,
                            plane.slot_bytes as usize,
                        ));
                        offset += plane.slot_bytes;
                    }
                }
                // Explicit `SPARE_SLOT` cycle-breaking sequences must run sequentially
                // (`batched = false`) so NCCL never overlaps dependent hops or launches
                // local D2D copies before deferred P2P receives into `SPARE_SLOT`.
                self.comm.exchange_expert_slots(
                    plan.comm,
                    &gpu_moves,
                    !uses_explicit_spare,
                    self.stream,
                )?;
                continue;
            }

            // Simultaneous swap path: stage outgoing slots into `spare_ptr` via local
            // D2D copies outside NCCL groups before running the batched P2P exchange.
            let expert_bytes: usize = planes.iter().map(|p| p.slot_bytes as usize).sum();
            let mut staged_slots: BTreeMap<u32, u64> = BTreeMap::new();
            let mut stage_copies: Vec<(DevicePtr, DevicePtr, usize)> = Vec::new();
            for m in &moves {
                if m.src_rank != self.rank || staged_slots.contains_key(&m.src_slot) {
                    continue;
                }
                let base_off = (staged_slots.len() * expert_bytes) as u64;
                let need = base_off as usize + expert_bytes;
                if self.spare_ptr == 0 || need > self.spare_bytes {
                    return Err(CommError::SizeMismatch {
                        expected: need as u64,
                        actual: self.spare_bytes as u64,
                    });
                }
                let mut plane_off = 0u64;
                for (plane_idx, plane) in planes.iter().enumerate() {
                    let src_ptr =
                        self.resolve_plane_ptr(planes, m.src_slot, plane_idx, plane_off)?;
                    let dst_ptr = self.spare_ptr + base_off + plane_off;
                    stage_copies.push((src_ptr, dst_ptr, plane.slot_bytes as usize));
                    plane_off += plane.slot_bytes;
                }
                staged_slots.insert(m.src_slot, base_off);
            }
            if !stage_copies.is_empty() {
                self.comm.copy_d2d_batch(&stage_copies, self.stream)?;
            }
            let mut p2p_moves: Vec<(u32, u32, DevicePtr, DevicePtr, usize)> = Vec::new();
            for m in &moves {
                let mut plane_off = 0u64;
                for (plane_idx, plane) in planes.iter().enumerate() {
                    let src_ptr = if m.src_rank == self.rank {
                        let base_off = staged_slots[&m.src_slot];
                        self.spare_ptr + base_off + plane_off
                    } else {
                        0
                    };
                    let dst_ptr = if m.dst_rank == self.rank {
                        self.resolve_plane_ptr(planes, m.dst_slot, plane_idx, plane_off)?
                    } else {
                        0
                    };
                    p2p_moves.push((
                        m.src_rank,
                        m.dst_rank,
                        src_ptr,
                        dst_ptr,
                        plane.slot_bytes as usize,
                    ));
                    plane_off += plane.slot_bytes;
                }
            }
            self.comm
                .exchange_expert_slots(plan.comm, &p2p_moves, true, self.stream)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rebalance_plan_roundtrips() {
        let plan = RebalancePlan {
            comm: CommId(12),
            stage: 2,
            epoch: 9,
            moves: vec![ExpertMove {
                layer: 4,
                expert: 17,
                src_rank: 0,
                src_slot: 3,
                dst_rank: 1,
                dst_slot: 5,
            }],
        };
        let json = serde_json::to_string(&plan).unwrap();
        let back: RebalancePlan = serde_json::from_str(&json).unwrap();
        assert_eq!(back, plan);
    }
}
