use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use fabric::control::{EpGroupId, EpGroupMember, Health, Role, WorkerStatus};
use ids::{GatewayId, MemberId, PoolId, WorkerId};

#[derive(Debug, Clone)]
pub struct Worker {
    pub role: Role,
    pub model: String,
    /// Its engine kind, as its config spells it.
    pub engine: String,
    pub addr: String,
    pub last_hb: Instant,
    pub load: WorkerStatus,
    /// Unreachable once its heartbeats have lagged for half the eviction
    /// timeout: routed around before it is evicted.
    pub health: Health,
    /// Coupled EP fault domain (`None` for independent `--dp` replicas).
    pub ep_group: Option<EpGroupMember>,
}

#[derive(Debug, Clone)]
pub struct Gateway {
    pub addr: String,
    pub last_hb: Instant,
}

#[derive(Debug, Clone)]
pub struct Pool {
    pub addr: String,
    pub last_hb: Instant,
}

#[derive(Debug, Default)]
pub struct Cluster {
    pub worker_epoch: u64,
    pub gateway_epoch: u64,
    pub workers: HashMap<WorkerId, Worker>,
    pub gateways: HashMap<GatewayId, Gateway>,
    pub pools: HashMap<PoolId, Pool>,
    /// Shared monotonic counter across runtime [`WorkerId`]s and [`PoolId`]s so
    /// `Directory` / PLEX site ids (`WorkerId(pool_id.0)`) never collide.
    next_worker_id: u64,
    next_gateway_id: u64,
}

impl Cluster {
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    pub fn insert_worker(
        &mut self,
        role: Role,
        model: String,
        addr: String,
        now: Instant,
    ) -> WorkerId {
        self.insert_worker_as(None, role, model, addr, now)
    }

    /// A worker registering: under `prior`, the id it had, if no one else
    /// holds it (a worker holding it at the same address is this one, whose
    /// registration lapsed); else a fresh one.
    pub fn insert_worker_as(
        &mut self,
        prior: Option<WorkerId>,
        role: Role,
        model: String,
        addr: String,
        now: Instant,
    ) -> WorkerId {
        let id = match prior {
            Some(id)
                if self.workers.get(&id).is_none_or(|w| w.addr == addr)
                    && !self.pools.contains_key(&PoolId(id.0)) =>
            {
                self.next_worker_id = self.next_worker_id.max(id.0 + 1);
                id
            }
            _ => {
                let id = WorkerId(self.next_worker_id);
                self.next_worker_id += 1;
                id
            }
        };
        self.workers.insert(
            id,
            Worker {
                role,
                model,
                engine: String::new(),
                addr,
                last_hb: now,
                health: Health::Healthy,
                load: WorkerStatus::default(),
                ep_group: None,
            },
        );
        id
    }

    #[cfg(test)]
    pub fn insert_gateway(&mut self, addr: String, now: Instant) -> GatewayId {
        self.insert_gateway_as(None, addr, now)
    }

    /// A gateway registering, under `prior` as a worker does.
    pub fn insert_gateway_as(
        &mut self,
        prior: Option<GatewayId>,
        addr: String,
        now: Instant,
    ) -> GatewayId {
        let id = match prior {
            Some(id) if self.gateways.get(&id).is_none_or(|g| g.addr == addr) => {
                self.next_gateway_id = self.next_gateway_id.max(id.0 + 1);
                id
            }
            _ => {
                let id = GatewayId(self.next_gateway_id);
                self.next_gateway_id += 1;
                id
            }
        };
        self.gateways.insert(id, Gateway { addr, last_hb: now });
        id
    }

    /// A pool registering, sharing the worker id namespace so `Directory` and
    /// PLEX tables can address both runtimes and pools without collisions.
    pub fn insert_pool_as(&mut self, prior: Option<PoolId>, addr: String, now: Instant) -> PoolId {
        let id = match prior {
            Some(id)
                if self.pools.get(&id).is_none_or(|p| p.addr == addr)
                    && !self.workers.contains_key(&WorkerId(id.0)) =>
            {
                self.next_worker_id = self.next_worker_id.max(id.0 + 1);
                id
            }
            _ => {
                let id = PoolId(self.next_worker_id);
                self.next_worker_id += 1;
                id
            }
        };
        self.pools.insert(id, Pool { addr, last_hb: now });
        id
    }

    pub fn remove_pool(&mut self, id: PoolId) -> bool {
        self.pools.remove(&id).is_some()
    }

    /// The gateway that authors the cluster-wide tables: the live one with
    /// the lowest id. One that is evicted hands it to the next.
    pub fn author(&self) -> Option<GatewayId> {
        self.gateways.keys().min().copied()
    }

    pub fn touch(&mut self, node: MemberId, now: Instant) -> bool {
        match node {
            MemberId::Runtime(id) => {
                let ep_group = match self.workers.get_mut(&id) {
                    Some(w) => {
                        w.last_hb = now;
                        if w.ep_group.is_none() && w.health == Health::Unreachable {
                            w.health = if w.load.draining {
                                Health::Degraded
                            } else {
                                Health::Healthy
                            };
                        }
                        w.ep_group.map(|ep| (ep.group, ep.ep_size))
                    }
                    None => return false,
                };
                // For coupled EP groups, never flip a single sibling back to Healthy while
                // any other rank in the same EpGroup is still unreachable/missing. Only when
                // every rank of the group is present and no sibling is lagging (we check by
                // confirming this touch wasn't blocked by an unreachable sibling — note
                // `grade()` re-evaluates exact lag, while a fresh heartbeat from the last
                // unreachable rank recovers the whole group only if all ranks beat >= that).
                if let Some((group, ep_size)) = ep_group {
                    let group_members: Vec<WorkerId> = self
                        .workers
                        .iter()
                        .filter_map(|(&wid, w)| {
                            w.ep_group
                                .is_some_and(|ep| ep.group == group)
                                .then_some(wid)
                        })
                        .collect();
                    let all_present = ep_size > 0 && group_members.len() == ep_size as usize;
                    // Only restore the group if every member has a fresh heartbeat
                    // (no member is still older than the touched rank's previous stale state:
                    // specifically, every sibling is either already non-Unreachable or is `id` itself).
                    let all_siblings_reachable = all_present
                        && group_members.iter().all(|&wid| {
                            wid == id || self.workers[&wid].health != Health::Unreachable
                        });
                    if all_siblings_reachable {
                        for wid in group_members {
                            if let Some(w) = self.workers.get_mut(&wid) {
                                w.health = if w.load.draining {
                                    Health::Degraded
                                } else {
                                    Health::Healthy
                                };
                            }
                        }
                    }
                }
                true
            }
            MemberId::Gateway(id) => match self.gateways.get_mut(&id) {
                Some(g) => {
                    g.last_hb = now;
                    true
                }
                None => false,
            },
            MemberId::Pool(id) => match self.pools.get_mut(&id) {
                Some(p) => {
                    p.last_hb = now;
                    true
                }
                None => false,
            },
        }
    }

    /// Deregisters a worker cleanly. If the worker belongs to a coupled
    /// `--ep` [`EpGroupId`], atomically withdraws EVERY rank of that group.
    /// Independent `--dp` replicas (`ep_group: None`) are unaffected.
    pub fn remove_worker(&mut self, id: WorkerId) -> bool {
        let Some(removed) = self.workers.remove(&id) else {
            return false;
        };
        if let Some(ep) = removed.ep_group {
            self.withdraw_ep_group(ep.group);
        }
        true
    }

    /// Atomically removes all remaining ranks belonging to `group`.
    pub fn withdraw_ep_group(&mut self, group: EpGroupId) -> usize {
        let before = self.workers.len();
        self.workers
            .retain(|_, w| w.ep_group.is_none_or(|ep| ep.group != group));
        before - self.workers.len()
    }

    /// Returns the set of coupled `EpGroupId`s that currently have all
    /// `ep_size` distinct ranks registered and individually reachable.
    pub fn healthy_ep_groups(&self) -> HashSet<EpGroupId> {
        let mut by_group: HashMap<EpGroupId, (u32, HashSet<u32>, bool)> = HashMap::new();
        for w in self.workers.values() {
            let Some(ep) = w.ep_group else {
                continue;
            };
            let entry = by_group
                .entry(ep.group)
                .or_insert_with(|| (ep.ep_size, HashSet::new(), true));
            if ep.ep_size == 0 || ep.ep_rank >= ep.ep_size || ep.ep_size != entry.0 {
                entry.2 = false;
                continue;
            }
            if w.health == Health::Unreachable {
                entry.2 = false;
            } else {
                entry.1.insert(ep.ep_rank);
            }
        }
        by_group
            .into_iter()
            .filter_map(|(group, (ep_size, ranks, ok))| {
                (ok && ep_size > 0 && ranks.len() == ep_size as usize).then_some(group)
            })
            .collect()
    }

    /// Answers whether the routing table changes: the kv bucket crossed, the
    /// inflight count moved, or the worker began or stopped draining.
    pub fn report(&mut self, id: WorkerId, status: WorkerStatus, now: Instant) -> Option<bool> {
        let w = self.workers.get_mut(&id)?;
        let bucket_crossed = w.load.kv_pressure_bucket != status.kv_pressure_bucket
            || w.load.inflight != status.inflight;
        let drain_changed = w.load.draining != status.draining;
        w.load = status;
        w.last_hb = now;
        if status.draining {
            w.health = Health::Degraded;
        } else if w.health == Health::Degraded {
            w.health = Health::Healthy;
        }
        Some(bucket_crossed || drain_changed)
    }

    /// Marks each worker whose heartbeats lag past `lag` unreachable, and
    /// answers whether any worker's health changed. Coupled `--ep` groups fail
    /// atomically: if any rank of an `EpGroupId` is unreachable or missing, all
    /// siblings in that group are marked `Unreachable`.
    pub fn grade(&mut self, now: Instant, lag: Duration) -> bool {
        let mut broken_groups: HashSet<EpGroupId> = HashSet::new();
        let mut group_ranks: HashMap<EpGroupId, (u32, HashSet<u32>)> = HashMap::new();
        let mut next_health: HashMap<WorkerId, Health> = HashMap::with_capacity(self.workers.len());
        for (&id, w) in &self.workers {
            let health = if now.duration_since(w.last_hb) > lag {
                Health::Unreachable
            } else if w.load.draining {
                Health::Degraded
            } else {
                Health::Healthy
            };
            if let Some(ep) = w.ep_group {
                if health == Health::Unreachable || ep.ep_size == 0 || ep.ep_rank >= ep.ep_size {
                    broken_groups.insert(ep.group);
                } else {
                    let entry = group_ranks
                        .entry(ep.group)
                        .or_insert_with(|| (ep.ep_size, HashSet::new()));
                    entry.1.insert(ep.ep_rank);
                }
            }
            next_health.insert(id, health);
        }
        for (group, (ep_size, ranks)) in group_ranks {
            if ranks.len() != ep_size as usize {
                broken_groups.insert(group);
            }
        }
        let mut changed = false;
        for (&id, w) in &mut self.workers {
            let mut target = next_health[&id];
            if w.ep_group
                .is_some_and(|ep| broken_groups.contains(&ep.group))
            {
                target = Health::Unreachable;
            }
            if target != w.health {
                w.health = target;
                changed = true;
            }
        }
        changed
    }

    pub fn evict_expired(&mut self, now: Instant, timeout: Duration) -> (usize, usize, usize) {
        let (before_w, before_g, before_p) =
            (self.workers.len(), self.gateways.len(), self.pools.len());
        let expired_ep_groups: HashSet<EpGroupId> = self
            .workers
            .values()
            .filter(|w| now.duration_since(w.last_hb) > timeout)
            .filter_map(|w| w.ep_group.map(|ep| ep.group))
            .collect();
        self.workers.retain(|_, w| {
            let fresh = now.duration_since(w.last_hb) <= timeout;
            let ep_intact = w
                .ep_group
                .is_none_or(|ep| !expired_ep_groups.contains(&ep.group));
            fresh && ep_intact
        });
        self.gateways
            .retain(|_, g| now.duration_since(g.last_hb) <= timeout);
        self.pools
            .retain(|_, p| now.duration_since(p.last_hb) <= timeout);
        (
            before_w - self.workers.len(),
            before_g - self.gateways.len(),
            before_p - self.pools.len(),
        )
    }
}

#[cfg(test)]
mod health {
    use super::*;

    #[test]
    fn a_node_registering_again_keeps_its_id_if_no_one_else_has_it() {
        let t0 = Instant::now();
        // A restarted controller: nothing registered, yet a worker says it
        // was 5 at its address.
        let mut cluster = Cluster::new();
        let w =
            cluster.insert_worker_as(Some(WorkerId(5)), Role::Decode, "m".into(), "a".into(), t0);
        assert_eq!(w, WorkerId(5));
        let fresh = cluster.insert_worker(Role::Decode, "m".into(), "b".into(), t0);
        assert_eq!(
            fresh,
            WorkerId(6),
            "fresh ids start past what was granted back"
        );
        // 5 again from 5's address is 5; from another, it is not.
        let again =
            cluster.insert_worker_as(Some(WorkerId(5)), Role::Decode, "m".into(), "a".into(), t0);
        assert_eq!(again, WorkerId(5));
        let other =
            cluster.insert_worker_as(Some(WorkerId(5)), Role::Decode, "m".into(), "c".into(), t0);
        assert_eq!(other, WorkerId(7));
        let g = cluster.insert_gateway_as(Some(GatewayId(3)), "g".into(), t0);
        assert_eq!(g, GatewayId(3));
        assert_eq!(cluster.insert_gateway("h".into(), t0), GatewayId(4));
    }

    #[test]
    fn a_worker_whose_heartbeats_lag_is_unreachable_until_it_beats_again() {
        let mut cluster = Cluster::new();
        let t0 = Instant::now();
        let id = cluster.insert_worker(Role::Decode, "m".into(), "a".into(), t0);
        let lag = Duration::from_secs(4);
        assert!(!cluster.grade(t0 + Duration::from_secs(3), lag));
        assert!(
            cluster.grade(t0 + Duration::from_secs(5), lag),
            "the change is told"
        );
        assert_eq!(cluster.workers[&id].health, Health::Unreachable);
        assert!(!cluster.grade(t0 + Duration::from_secs(6), lag), "once");
        cluster.touch(MemberId::Runtime(id), t0 + Duration::from_secs(6));
        assert_eq!(cluster.workers[&id].health, Health::Healthy);
    }

    #[test]
    fn ep_group_withdraws_atomically_while_dp_replicas_stay_isolated() {
        let mut cluster = Cluster::new();
        let t0 = Instant::now();
        let lag = Duration::from_secs(4);
        let timeout = Duration::from_secs(8);

        let ep0 = cluster.insert_worker(Role::Decode, "m".into(), "ep0".into(), t0);
        let ep1 = cluster.insert_worker(Role::Decode, "m".into(), "ep1".into(), t0);
        let dp0 = cluster.insert_worker(Role::Decode, "m".into(), "dp0".into(), t0);
        let dp1 = cluster.insert_worker(Role::Decode, "m".into(), "dp1".into(), t0);
        cluster.workers.get_mut(&ep0).unwrap().ep_group = Some(EpGroupMember {
            group: EpGroupId(7),
            ep_rank: 0,
            ep_size: 2,
        });
        cluster.workers.get_mut(&ep1).unwrap().ep_group = Some(EpGroupMember {
            group: EpGroupId(7),
            ep_rank: 1,
            ep_size: 2,
        });
        assert!(cluster.healthy_ep_groups().contains(&EpGroupId(7)));

        // Rank 1 lags while rank 0 and both DP replicas keep heartbeating.
        let t1 = t0 + Duration::from_secs(5);
        cluster.touch(MemberId::Runtime(ep0), t1);
        cluster.touch(MemberId::Runtime(dp0), t1);
        cluster.touch(MemberId::Runtime(dp1), t1);
        assert!(cluster.grade(t1, lag));
        assert_eq!(cluster.workers[&ep0].health, Health::Unreachable);
        assert_eq!(cluster.workers[&ep1].health, Health::Unreachable);
        assert_eq!(cluster.workers[&dp0].health, Health::Healthy);
        assert_eq!(cluster.workers[&dp1].health, Health::Healthy);

        // Rank 1 times out -> entire EpGroup(7) is atomically evicted.
        let t2 = t0 + Duration::from_secs(9);
        cluster.touch(MemberId::Runtime(ep0), t2);
        cluster.touch(MemberId::Runtime(dp0), t2);
        cluster.touch(MemberId::Runtime(dp1), t2);
        let (removed_w, _, _) = cluster.evict_expired(t2, timeout);
        assert_eq!(removed_w, 2);
        assert!(!cluster.workers.contains_key(&ep0));
        assert!(!cluster.workers.contains_key(&ep1));
        assert!(cluster.workers.contains_key(&dp0));
        assert!(cluster.workers.contains_key(&dp1));

        // Removing one independent DP replica never touches its sibling.
        assert!(cluster.remove_worker(dp0));
        assert!(!cluster.workers.contains_key(&dp0));
        assert!(cluster.workers.contains_key(&dp1));
    }

    #[test]
    fn touch_on_healthy_ep_sibling_does_not_oscillate_broken_ep_group() {
        let mut cluster = Cluster::new();
        let t0 = Instant::now();
        let lag = Duration::from_secs(4);

        let ep0 = cluster.insert_worker(Role::Decode, "m".into(), "ep0".into(), t0);
        let ep1 = cluster.insert_worker(Role::Decode, "m".into(), "ep1".into(), t0);
        for (idx, wid) in [ep0, ep1].into_iter().enumerate() {
            cluster.workers.get_mut(&wid).unwrap().ep_group = Some(EpGroupMember {
                group: EpGroupId(99),
                ep_rank: idx as u32,
                ep_size: 2,
            });
        }

        // Rank 1 stops heartbeating; grade marks the whole group Unreachable.
        let t1 = t0 + Duration::from_secs(5);
        cluster.touch(MemberId::Runtime(ep0), t1);
        assert!(cluster.grade(t1, lag));
        assert_eq!(cluster.workers[&ep0].health, Health::Unreachable);
        assert_eq!(cluster.workers[&ep1].health, Health::Unreachable);

        // Subsequent heartbeats from still-alive rank 0 MUST NOT flip rank 0 back to Healthy
        // (preventing routing-table oscillation storms while rank 1 is dead).
        let t2 = t0 + Duration::from_secs(6);
        cluster.touch(MemberId::Runtime(ep0), t2);
        assert_eq!(cluster.workers[&ep0].health, Health::Unreachable);
        assert!(!cluster.grade(t2, lag), "grade must see zero oscillation");
    }
}
