//! Cross-process MoE expert load reporting and rebalance exchange contracts (Rev 7 §3.4).

use poem_ir::CommId;
use serde::{Deserialize, Serialize};

use crate::CommResult;

/// Per-rank MoE routing load snapshot for one stage and layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertLoadSnapshot {
    pub comm: CommId,
    pub stage: u32,
    pub layer: u32,
    pub rank: u32,
    /// Number of routed tokens observed per local physical expert slot.
    pub slot_counts: Vec<u64>,
}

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
