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

/// Ordered MoE placement rebalance plan executed over `comm`.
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertPlane {
    pub ptr: DevicePtr,
    pub slot_bytes: u64,
}

/// Cross-process GPU MoE expert slot exchanger backed by [`GpuComm`].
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
        plane_off: u64,
    ) -> CommResult<DevicePtr> {
        let p = planes[plane_idx];
        if slot == SPARE_SLOT {
            let need = (plane_off + p.slot_bytes) as usize;
            if self.spare_ptr == 0 || need > self.spare_bytes {
                return Err(CommError::SizeMismatch {
                    expected: need as u64,
                    actual: self.spare_bytes as u64,
                });
            }
            return Ok(self.spare_ptr + plane_off);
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
            let has_conflict = !uses_explicit_spare && {
                let srcs: BTreeSet<(u32, u32)> =
                    moves.iter().map(|m| (m.src_rank, m.src_slot)).collect();
                moves
                    .iter()
                    .any(|m| srcs.contains(&(m.dst_rank, m.dst_slot)))
            };

            let mut staged_slots: BTreeMap<u32, u64> = BTreeMap::new();
            if has_conflict {
                let expert_bytes: usize = planes.iter().map(|p| p.slot_bytes as usize).sum();
                let mut stage_copies = Vec::new();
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
                    let mut off = 0u64;
                    for (idx, p) in planes.iter().enumerate() {
                        stage_copies.push((
                            self.resolve_plane_ptr(planes, m.src_slot, idx, off)?,
                            self.spare_ptr + base_off + off,
                            p.slot_bytes as usize,
                        ));
                        off += p.slot_bytes;
                    }
                    staged_slots.insert(m.src_slot, base_off);
                }
                if !stage_copies.is_empty() {
                    self.comm.copy_d2d_batch(&stage_copies, self.stream)?;
                }
            }

            let mut gpu_moves = Vec::with_capacity(moves.len() * planes.len());
            for m in &moves {
                let mut off = 0u64;
                for (idx, p) in planes.iter().enumerate() {
                    let src_ptr = if m.src_rank == self.rank {
                        if has_conflict {
                            self.spare_ptr + staged_slots[&m.src_slot] + off
                        } else {
                            self.resolve_plane_ptr(planes, m.src_slot, idx, off)?
                        }
                    } else {
                        0
                    };
                    let dst_ptr = if m.dst_rank == self.rank {
                        self.resolve_plane_ptr(planes, m.dst_slot, idx, off)?
                    } else {
                        0
                    };
                    gpu_moves.push((
                        m.src_rank,
                        m.dst_rank,
                        src_ptr,
                        dst_ptr,
                        p.slot_bytes as usize,
                    ));
                    off += p.slot_bytes;
                }
            }
            self.comm.exchange_expert_slots(
                plan.comm,
                &gpu_moves,
                !uses_explicit_spare,
                self.stream,
            )?;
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
        let back: RebalancePlan =
            serde_json::from_str(&serde_json::to_string(&plan).unwrap()).unwrap();
        assert_eq!(back, plan);
    }
}
