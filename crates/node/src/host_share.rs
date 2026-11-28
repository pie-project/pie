//! `HostShare`: multi-model host memory quota & dynamic rebalancing ledger
//! (Rev 7 §4.2, Phase 3).
//!
//! Tracks each managed model's static CLI floor (`budget_device_bytes`,
//! `yield_ratio`) and computes fair host-DRAM shares responsive to Linux
//! cgroup v2 PSI memory pressure.

use std::collections::BTreeMap;

use fabric::node::HostMemorySnapshot;

/// Default shared-node yield ratio when not specified explicitly on the CLI.
pub const DEFAULT_SHARED_YIELD_RATIO: f32 = 0.5;

/// One managed model's memory reservation in `HostShare`.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelReservation {
    pub name: String,
    /// Optional explicit device budget override / static floor.
    pub budget_device_bytes: Option<u64>,
    /// Yield ratio (`0.0..=1.0`, higher = yields more memory under contention).
    pub yield_ratio: f32,
    /// Current computed host-RAM soft quota for this model.
    pub host_quota_bytes: u64,
}

/// Multi-model host memory ledger owned by [`crate::NodeSupervisor`].
#[derive(Debug, Default)]
pub struct HostShare {
    models: BTreeMap<String, ModelReservation>,
}

impl HostShare {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a managed model and rebalances host quotas.
    pub fn register(
        &mut self,
        name: String,
        budget_device_bytes: Option<u64>,
        yield_ratio: f32,
        mem: &HostMemorySnapshot,
    ) -> ModelReservation {
        let yield_ratio = yield_ratio.clamp(0.0, 1.0);
        self.models.insert(
            name.clone(),
            ModelReservation {
                name: name.clone(),
                budget_device_bytes,
                yield_ratio,
                host_quota_bytes: 0,
            },
        );
        self.rebalance(mem);
        self.models[&name].clone()
    }

    /// Releases a managed model's reservation and rebalances remaining models.
    pub fn release(&mut self, name: &str, mem: &HostMemorySnapshot) -> bool {
        let removed = self.models.remove(name).is_some();
        if removed {
            self.rebalance(mem);
        }
        removed
    }

    /// Updates a model's device budget & yield ratio (`pie memory`).
    pub fn update(
        &mut self,
        name: &str,
        budget_device_bytes: Option<u64>,
        yield_ratio: f32,
        mem: &HostMemorySnapshot,
    ) -> Result<ModelReservation, String> {
        let entry = self
            .models
            .get_mut(name)
            .ok_or_else(|| format!("unknown managed model `{name}`"))?;
        entry.budget_device_bytes = budget_device_bytes;
        entry.yield_ratio = yield_ratio.clamp(0.0, 1.0);
        self.rebalance(mem);
        Ok(self.models[name].clone())
    }

    pub fn get(&self, name: &str) -> Option<&ModelReservation> {
        self.models.get(name)
    }

    pub fn len(&self) -> usize {
        self.models.len()
    }

    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    /// Effective host DRAM cap under cgroup v2 limits & PSI pressure.
    pub fn effective_host_cap(mem: &HostMemorySnapshot) -> u64 {
        let raw_cap = match (mem.cgroup_max_bytes, mem.total_bytes) {
            (Some(cg), tot) if tot > 0 => cg.min(tot),
            (Some(cg), _) => cg,
            (None, tot) => tot,
        };
        // Leave 10% host headroom by default, tightening up to 40% under high PSI pressure.
        let pressure_penalty = if mem.psi_full_avg10 >= 10.0 {
            0.40
        } else if mem.psi_some_avg10 >= 20.0 {
            0.25
        } else if mem.psi_some_avg10 >= 5.0 {
            0.15
        } else {
            0.10
        };
        ((raw_cap as f64) * (1.0 - pressure_penalty)) as u64
    }

    /// Rebalances `host_quota_bytes` across all registered models weighted by
    /// `(1.0 - yield_ratio).max(0.1)` so lower-yield models retain larger share.
    pub fn rebalance(&mut self, mem: &HostMemorySnapshot) {
        if self.models.is_empty() {
            return;
        }
        let cap = Self::effective_host_cap(mem);
        let total_weight: f64 = self
            .models
            .values()
            .map(|m| (1.0 - m.yield_ratio as f64).max(0.1))
            .sum();
        for model in self.models.values_mut() {
            let weight = (1.0 - model.yield_ratio as f64).max(0.1);
            model.host_quota_bytes = ((cap as f64) * (weight / total_weight)) as u64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mem(total_gib: u64, psi_some: f32, psi_full: f32) -> HostMemorySnapshot {
        HostMemorySnapshot {
            total_bytes: total_gib << 30,
            available_bytes: (total_gib - 2) << 30,
            pie_rss_bytes: 0,
            cgroup_current_bytes: None,
            cgroup_max_bytes: None,
            psi_some_avg10: psi_some,
            psi_full_avg10: psi_full,
        }
    }

    #[test]
    fn rebalances_by_yield_ratio_and_psi_pressure() {
        let mut share = HostShare::new();
        let snap = mem(64, 0.0, 0.0);
        let a = share.register("a".into(), Some(16 << 30), 0.2, &snap);
        assert_eq!(a.host_quota_bytes, HostShare::effective_host_cap(&snap));

        // Co-locate a more yielding model `b` (yield=0.8 -> weight 0.2 vs a's 0.8).
        let _b = share.register("b".into(), None, 0.8, &snap);
        let qa = share.get("a").unwrap().host_quota_bytes;
        let qb = share.get("b").unwrap().host_quota_bytes;
        assert!(qa > qb * 3, "lower-yield model should get ~4x quota: {qa} vs {qb}");

        // Under high cgroup v2 PSI full pressure, effective cap tightens.
        let stressed = mem(64, 30.0, 15.0);
        share.rebalance(&stressed);
        assert!(share.get("a").unwrap().host_quota_bytes < qa);

        // Releasing all models leaves zero reservations.
        assert!(share.release("a", &snap));
        assert!(share.release("b", &snap));
        assert!(share.is_empty());
    }
}
