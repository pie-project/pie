//! Auto-synthesized physical + logical cluster topology mapping discovered
//! `NodeFacts` (host UUIDs, device capacities, L2 subnets, and active TB5 RDMA
//! devices) onto Pie's `comm` direct P2P and same-host IPC channels.

use std::collections::{BTreeMap, BTreeSet};
use std::net::IpAddr;

use anyhow::{Context, Result, ensure};
use comm::{
    CommAuth, CommChannelConfig, CommGroupKind, CommTopology, CommTransportKind, LinkEndpoint,
    PeerEndpoint,
};
use poem_ir::CommId;
use serde::{Deserialize, Serialize};

use crate::config::PpStageCut;

const TB_RDMA_MAX_QP_PER_DEVICE: usize = 3;
#[cfg(not(target_arch = "wasm32"))]
const _: () = assert!(TB_RDMA_MAX_QP_PER_DEVICE == comm::tb_rdma::MAX_QP_PER_DEVICE);

/// Probed non-loopback network interface on a cluster host, optionally paired
/// with an active macOS Thunderbolt 5 RDMA verbs device (`rdma_{if_name}`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NetIfFact {
    pub if_name: String,
    pub ip: IpAddr,
    pub prefix_len: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rdma_device: Option<String>,
}

/// Hardware, memory, and network facts auto-probed by each node during `--join`
/// (and by the `--rendezvous` leader locally).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeFacts {
    pub host_id: String,
    pub backend_kind: String,
    pub device_ordinal: u32,
    pub usable_device_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fire_ceiling: Option<engine::load::FireCeiling>,
    pub p2p_ports: [u16; 2],
    #[serde(default)]
    pub interfaces: Vec<NetIfFact>,
}

/// Member descriptor supplied to [`ClusterTopology::synthesize`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutoMemberFacts {
    pub node_name: String,
    /// `"local"` for the leader's local shard, or `"joined:<idx>"` for a joined shard.
    pub shard_key: String,
    pub peer_ip: Option<IpAddr>,
    pub facts: NodeFacts,
}

fn ip_subnet_key(ip: IpAddr, prefix_len: u8) -> Option<(u8, u128, u8)> {
    match ip {
        IpAddr::V4(v4) => {
            if prefix_len == 0 || prefix_len >= 32 {
                return None;
            }
            let bits = u32::from(v4);
            let mask = u32::MAX << (32 - prefix_len);
            Some((4, u128::from(bits & mask), prefix_len))
        }
        IpAddr::V6(v6) => {
            if prefix_len == 0 || prefix_len >= 128 || v6.is_unicast_link_local() {
                return None;
            }
            let bits = u128::from(v6);
            let mask = u128::MAX << (128 - prefix_len);
            Some((6, bits & mask, prefix_len))
        }
    }
}

fn pair_link_score(a: &NodeFacts, b: &NodeFacts) -> u8 {
    if a.host_id == b.host_id {
        return 3;
    }
    let mut has_subnet = false;
    for ifa in &a.interfaces {
        let Some(ka) = ip_subnet_key(ifa.ip, ifa.prefix_len) else {
            continue;
        };
        for ifb in &b.interfaces {
            if ifa.ip == ifb.ip {
                continue;
            }
            if ip_subnet_key(ifb.ip, ifb.prefix_len) == Some(ka) {
                if ifa.rdma_device.is_some() && ifb.rdma_device.is_some() {
                    return 2;
                }
                has_subnet = true;
            }
        }
    }
    u8::from(has_subnet)
}

/// Synthesized intra-stage tensor-parallel link topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageTpTopology {
    /// Direct 1-hop peer-to-peer mesh inside the TP stage.
    FullMesh,
    /// Bandwidth-optimal ring inside the TP stage (2 ports/host, scales to 5+ nodes).
    Ring,
}

impl std::fmt::Display for StageTpTopology {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::FullMesh => f.write_str("full-mesh"),
            Self::Ring => f.write_str("ring"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeEntry {
    /// Control-plane shard key (`"local"` or `"joined:<idx>"`).
    pub shard: String,
    /// Base TCP port on this host for direct P2P data listeners.
    pub data_port: Option<u16>,
    /// Bind IP for this host's P2P listeners (`"127.0.0.1"` when all nodes share
    /// a host, otherwise `"0.0.0.0"`).
    pub listen_ip: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkEntry {
    pub a: String,
    pub b: String,
    /// IP (or `ip:port`) of node `a` on this physical cable/L2 segment.
    pub a_addr: String,
    /// IP (or `ip:port`) of node `b` on this physical cable/L2 segment.
    pub b_addr: String,
    /// Optional macOS TB5 RDMA verbs device name on node `a` (e.g. `"rdma_en1"`).
    pub a_rdma_dev: Option<String>,
    /// Optional macOS TB5 RDMA verbs device name on node `b` (e.g. `"rdma_en2"`).
    pub b_rdma_dev: Option<String>,
    /// Relative multi-trunk striping weight (`>= 1`). Multiple links between
    /// the same `(a, b)` pair form a multi-trunk bundle.
    pub weight: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageEntry {
    /// Ordered node names belonging to this pipeline stage (`len() == tp_s`).
    pub members: Vec<String>,
    /// Synthesized intra-stage TP link topology.
    pub tp_topology: StageTpTopology,
    /// Optional relative capacity weight for uneven PP partitioning (`StageCut::Weighted`).
    pub weight: Option<u64>,
}

/// Complete physical + logical cluster topology synthesized from [`NodeFacts`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterTopology {
    pub nodes: BTreeMap<String, NodeEntry>,
    pub links: Vec<LinkEntry>,
    pub stages: Vec<StageEntry>,
}

impl ClusterTopology {
    /// Automatically synthesizes a complete [`ClusterTopology`] (host/TP stage
    /// grouping, shared-L2 multi-trunk links, TB5 RDMA device pairing within
    /// `MAX_QP_PER_DEVICE`, and VRAM-proportional PP stage weights) directly
    /// from the `NodeFacts` gathered during `--rendezvous` / `--join`.
    pub fn synthesize(members: &[AutoMemberFacts], pp: usize, tp: usize) -> Result<Self> {
        ensure!(
            pp >= 1 && tp >= 1,
            "mesh pp ({pp}) and tp ({tp}) must be >= 1"
        );
        let expected = pp
            .checked_mul(tp)
            .ok_or_else(|| anyhow::anyhow!("pp * tp overflow"))?;
        ensure!(
            members.len() == expected,
            "expected {expected} shard members for pp={pp} x tp={tp}, got {}",
            members.len()
        );

        let all_same_host = members.first().is_some_and(|first| {
            members
                .iter()
                .all(|m| m.facts.host_id == first.facts.host_id)
        });
        let listen_ip = all_same_host.then(|| "127.0.0.1".to_string());

        let mut nodes = BTreeMap::new();
        for m in members {
            nodes.insert(
                m.node_name.clone(),
                NodeEntry {
                    shard: m.shard_key.clone(),
                    data_port: Some(m.facts.p2p_ports[0]),
                    listen_ip: listen_ip.clone(),
                },
            );
        }

        // 1. Group members into `pp` stages of `tp` members each.
        //    Leader (`members[0]`) anchors Stage 0 Rank 0.
        let mut used = vec![false; members.len()];
        let mut stage_indices: Vec<Vec<usize>> = Vec::with_capacity(pp);

        // Stage 0: anchor at 0, pick `tp - 1` compatible peers by clique/triangle affinity
        // so bridged triangle topologies (`{m0,m1,m2} <-> {m3,m4,m5}`) never pull bridge
        // peer `m3` into Stage 0 ahead of `m0`'s triangle peers `m1, m2` regardless of join order.
        let mutual_affinity = |group: &[usize], cand: usize, used_mask: &[bool]| -> u32 {
            if tp < 3 {
                return 0;
            }
            (0..members.len())
                .filter(|&k| !used_mask[k] && k != cand && !group.contains(&k))
                .filter(|&k| members[k].facts.backend_kind == members[cand].facts.backend_kind)
                .map(|k| {
                    let to_cand =
                        u32::from(pair_link_score(&members[cand].facts, &members[k].facts));
                    let to_group = group
                        .iter()
                        .map(|&g| u32::from(pair_link_score(&members[g].facts, &members[k].facts)))
                        .min()
                        .unwrap_or(0);
                    to_cand.min(to_group)
                })
                .sum()
        };

        used[0] = true;
        let mut s0 = vec![0usize];
        let leader_kind = &members[0].facts.backend_kind;
        while s0.len() < tp {
            let best = (1..members.len())
                .filter(|&i| !used[i] && &members[i].facts.backend_kind == leader_kind)
                .max_by_key(|&i| {
                    let min_link = s0
                        .iter()
                        .map(|&g| pair_link_score(&members[g].facts, &members[i].facts))
                        .min()
                        .unwrap_or(0);
                    let triangles = mutual_affinity(&s0, i, &used);
                    (
                        min_link,
                        triangles,
                        std::cmp::Reverse(members[i].facts.device_ordinal),
                        std::cmp::Reverse(i),
                    )
                })
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "insufficient `{leader_kind}` shards to form stage 0 of TP={tp}"
                    )
                })?;
            used[best] = true;
            s0.push(best);
        }
        stage_indices.push(s0);

        // Remaining stages: form `pp - 1` groups of `tp` shards sharing a `backend_kind`,
        // prioritizing full same-host groups first.
        let mut unplaced_stages: Vec<Vec<usize>> = Vec::with_capacity(pp.saturating_sub(1));
        while unplaced_stages.len() < pp.saturating_sub(1) {
            // Check if any (backend_kind, host_id) has >= `tp` unused members.
            let mut by_host: BTreeMap<(&str, &str), Vec<usize>> = BTreeMap::new();
            for (idx, m) in members.iter().enumerate() {
                if !used[idx] {
                    by_host
                        .entry((m.facts.backend_kind.as_str(), m.facts.host_id.as_str()))
                        .or_default()
                        .push(idx);
                }
            }
            if let Some((_, mut group)) = by_host.into_iter().find(|(_, g)| g.len() >= tp) {
                group.sort_by_key(|&i| (members[i].facts.device_ordinal, i));
                let chosen: Vec<usize> = group.into_iter().take(tp).collect();
                for &i in &chosen {
                    used[i] = true;
                }
                unplaced_stages.push(chosen);
                continue;
            }
            // Otherwise seed from the first unused member and greedily attach best-linked peers
            // of the same `backend_kind`.
            let seed = (0..members.len())
                .find(|&i| !used[i])
                .ok_or_else(|| anyhow::anyhow!("ran out of members while building stages"))?;
            used[seed] = true;
            let kind = &members[seed].facts.backend_kind;
            let mut group = vec![seed];
            while group.len() < tp {
                let next = (0..members.len())
                    .filter(|&i| !used[i] && &members[i].facts.backend_kind == kind)
                    .max_by_key(|&i| {
                        let min_link = group
                            .iter()
                            .map(|&g| pair_link_score(&members[g].facts, &members[i].facts))
                            .min()
                            .unwrap_or(0);
                        let triangles = mutual_affinity(&group, i, &used);
                        (min_link, triangles, std::cmp::Reverse(i))
                    })
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "cannot form uniform-backend TP={tp} stage for backend `{kind}`"
                        )
                    })?;
                used[next] = true;
                group.push(next);
            }
            unplaced_stages.push(group);
        }

        // Order `unplaced_stages` into `stage_indices[1..pp]` maximizing bridge affinity
        // between `stage[s][0]` and `stage[s+1][0]` (preserving join order on ties).
        while !unplaced_stages.is_empty() {
            let prev_head = stage_indices.last().unwrap()[0];
            let (pick_pos, _) = unplaced_stages
                .iter()
                .enumerate()
                .max_by_key(|&(pos, st)| {
                    (
                        pair_link_score(&members[prev_head].facts, &members[st[0]].facts),
                        std::cmp::Reverse(pos),
                    )
                })
                .unwrap();
            stage_indices.push(unplaced_stages.remove(pick_pos));
        }

        // 2. Synthesize shared-L2 `LinkEntry`s across distinct hosts (including
        //    multi-trunk bundles when multiple subnets connect two hosts).
        let mut links = Vec::new();
        for i in 0..members.len() {
            for j in (i + 1)..members.len() {
                if members[i].facts.host_id == members[j].facts.host_id {
                    continue;
                }
                let mut used_if_a = BTreeSet::new();
                let mut used_if_b = BTreeSet::new();
                for (ia_idx, ifa) in members[i].facts.interfaces.iter().enumerate() {
                    let Some(ka) = ip_subnet_key(ifa.ip, ifa.prefix_len) else {
                        continue;
                    };
                    if used_if_a.contains(&ia_idx) {
                        continue;
                    }
                    // Prefer pairing with an RDMA-enabled peer interface on the same subnet.
                    let best_b = members[j]
                        .facts
                        .interfaces
                        .iter()
                        .enumerate()
                        .filter(|&(ib_idx, ifb)| {
                            !used_if_b.contains(&ib_idx)
                                && ifb.ip != ifa.ip
                                && ip_subnet_key(ifb.ip, ifb.prefix_len) == Some(ka)
                        })
                        .max_by_key(|&(_, ifb)| u8::from(ifb.rdma_device.is_some()));
                    if let Some((ib_idx, ifb)) = best_b {
                        used_if_a.insert(ia_idx);
                        used_if_b.insert(ib_idx);
                        let both_rdma = ifa.rdma_device.is_some() && ifb.rdma_device.is_some();
                        links.push(LinkEntry {
                            a: members[i].node_name.clone(),
                            b: members[j].node_name.clone(),
                            a_addr: ifa.ip.to_string(),
                            b_addr: ifb.ip.to_string(),
                            a_rdma_dev: both_rdma.then(|| ifa.rdma_device.clone()).flatten(),
                            b_rdma_dev: both_rdma.then(|| ifb.rdma_device.clone()).flatten(),
                            weight: 1,
                        });
                    }
                }
            }
        }

        // 3. Choose `tp_topology` per stage (`FullMesh` for <= 4, `Ring` for >= 5 or
        //    when `FullMesh` would exceed `TB_RDMA_MAX_QP_PER_DEVICE` on an RDMA device
        //    while `Ring` fits) and enforce `TB_RDMA_MAX_QP_PER_DEVICE` across all active edges.
        let mut stage_topos = Vec::with_capacity(pp);
        for st in &stage_indices {
            let n = st.len();
            if n >= 5 {
                stage_topos.push(StageTpTopology::Ring);
            } else if n <= 2 {
                stage_topos.push(StageTpTopology::FullMesh);
            } else {
                // Check if FullMesh exceeds MAX_QP_PER_DEVICE on any RDMA device inside this stage.
                let mut qps: BTreeMap<(&str, &str), usize> = BTreeMap::new();
                for x in 0..n {
                    for y in (x + 1)..n {
                        let na = &members[st[x]].node_name;
                        let nb = &members[st[y]].node_name;
                        for l in &links {
                            if ((l.a == *na && l.b == *nb) || (l.b == *na && l.a == *nb))
                                && let (Some(da), Some(db)) = (&l.a_rdma_dev, &l.b_rdma_dev)
                            {
                                let (ha, hb) = if l.a == *na {
                                    (
                                        members[st[x]].facts.host_id.as_str(),
                                        members[st[y]].facts.host_id.as_str(),
                                    )
                                } else {
                                    (
                                        members[st[y]].facts.host_id.as_str(),
                                        members[st[x]].facts.host_id.as_str(),
                                    )
                                };
                                *qps.entry((ha, da.as_str())).or_default() += 1;
                                *qps.entry((hb, db.as_str())).or_default() += 1;
                            }
                        }
                    }
                }
                if qps.values().any(|&c| c > TB_RDMA_MAX_QP_PER_DEVICE) {
                    stage_topos.push(StageTpTopology::Ring);
                } else {
                    stage_topos.push(StageTpTopology::FullMesh);
                }
            }
        }

        // Enforce global per-device QP cap across active edges (intra-stage TP + PP bridges).
        let mut active_pairs: BTreeSet<(String, String)> = BTreeSet::new();
        let canon = |a: &str, b: &str| {
            if a <= b {
                (a.to_string(), b.to_string())
            } else {
                (b.to_string(), a.to_string())
            }
        };
        for (s_idx, st) in stage_indices.iter().enumerate() {
            let n = st.len();
            if n > 1 {
                match stage_topos[s_idx] {
                    StageTpTopology::Ring => {
                        for i in 0..n {
                            active_pairs.insert(canon(
                                &members[st[i]].node_name,
                                &members[st[(i + 1) % n]].node_name,
                            ));
                        }
                    }
                    StageTpTopology::FullMesh => {
                        for i in 0..n {
                            for j in (i + 1)..n {
                                active_pairs.insert(canon(
                                    &members[st[i]].node_name,
                                    &members[st[j]].node_name,
                                ));
                            }
                        }
                    }
                }
            }
        }
        for s_idx in 0..pp.saturating_sub(1) {
            active_pairs.insert(canon(
                &members[stage_indices[s_idx][0]].node_name,
                &members[stage_indices[s_idx + 1][0]].node_name,
            ));
        }
        let host_by_node: BTreeMap<&str, &str> = members
            .iter()
            .map(|m| (m.node_name.as_str(), m.facts.host_id.as_str()))
            .collect();
        let mut used_qps: BTreeMap<(String, String), usize> = BTreeMap::new();
        for link in &mut links {
            if !active_pairs.contains(&canon(&link.a, &link.b)) {
                continue;
            }
            if let (Some(da), Some(db)) = (&link.a_rdma_dev, &link.b_rdma_dev) {
                let ka = (host_by_node[link.a.as_str()].to_string(), da.clone());
                let kb = (host_by_node[link.b.as_str()].to_string(), db.clone());
                let ca = used_qps.get(&ka).copied().unwrap_or(0);
                let cb = used_qps.get(&kb).copied().unwrap_or(0);
                if ca < TB_RDMA_MAX_QP_PER_DEVICE && cb < TB_RDMA_MAX_QP_PER_DEVICE {
                    used_qps.insert(ka, ca + 1);
                    used_qps.insert(kb, cb + 1);
                } else {
                    link.a_rdma_dev = None;
                    link.b_rdma_dev = None;
                }
            }
        }

        // 4. Compute VRAM-proportional stage weights when PP > 1 and capacities differ.
        let stage_caps: Vec<u64> = stage_indices
            .iter()
            .map(|st| {
                let min_bytes = st
                    .iter()
                    .map(|&i| members[i].facts.usable_device_bytes)
                    .min()
                    .unwrap_or(1);
                ((min_bytes >> 20).max(1)).saturating_mul(st.len() as u64)
            })
            .collect();
        let uneven_weights = pp > 1 && stage_caps.windows(2).any(|w| w[0] != w[1]);

        let mut stages = Vec::with_capacity(pp);
        for (s_idx, st) in stage_indices.iter().enumerate() {
            stages.push(StageEntry {
                members: st.iter().map(|&i| members[i].node_name.clone()).collect(),
                tp_topology: stage_topos[s_idx],
                weight: uneven_weights.then_some(stage_caps[s_idx]),
            });
        }

        Ok(Self {
            nodes,
            links,
            stages,
        })
    }

    /// Ordered per-stage control-plane shard keys (`"local"` or `"joined:<idx>"`).
    #[must_use]
    pub fn stage_endpoints(&self) -> Vec<Vec<String>> {
        self.stages
            .iter()
            .map(|st| {
                st.members
                    .iter()
                    .map(|m| self.nodes[m].shard.clone())
                    .collect()
            })
            .collect()
    }

    /// Resolves the [`PpStageCut`] implied by synthesized stage VRAM weights.
    #[must_use]
    pub fn stage_cut(&self) -> PpStageCut {
        if self.stages.iter().all(|s| s.weight.is_some()) {
            let weights: Vec<u64> = self.stages.iter().map(|s| s.weight.unwrap_or(1)).collect();
            return PpStageCut::Weighted(weights);
        }
        PpStageCut::Balanced
    }

    /// Returns `true` when at least one link connects `(a, b)` and every cable
    /// in that bundle specifies both `a_rdma_dev` and `b_rdma_dev`.
    #[must_use]
    pub fn has_rdma_link(&self, a: &str, b: &str) -> bool {
        let mut found = false;
        for link in &self.links {
            if (link.a == a && link.b == b) || (link.b == a && link.a == b) {
                found = true;
                if link.a_rdma_dev.is_none() || link.b_rdma_dev.is_none() {
                    return false;
                }
            }
        }
        found
    }

    /// Selects the intra-stage TP [`CommTransportKind`] for `stage`: `"metal"`
    /// stages whose required links all carry TB5 RDMA device names select
    /// `CommTransportKind::TbRdma`.
    #[must_use]
    pub fn stage_transport(&self, stage: usize, stage_kinds: &[String]) -> CommTransportKind {
        let st = &self.stages[stage];
        let n = st.members.len();
        if n <= 1 || !stage_kinds.iter().all(|k| k == "metal") {
            return CommTransportKind::Tcp;
        }
        let all_rdma = match st.tp_topology {
            StageTpTopology::Ring => {
                (0..n).all(|i| self.has_rdma_link(&st.members[i], &st.members[(i + 1) % n]))
            }
            StageTpTopology::FullMesh => (0..n)
                .all(|i| ((i + 1)..n).all(|j| self.has_rdma_link(&st.members[i], &st.members[j]))),
        };
        if all_rdma {
            CommTransportKind::TbRdma
        } else {
            CommTransportKind::Tcp
        }
    }

    /// Selects the inter-stage PP bridge [`CommTransportKind`] between `src_stage`
    /// rank 0 and `dst_stage` rank 0 (`TbRdma` when both endpoints are `"metal"`
    /// and connected by RDMA-tagged `[[links]]`, else `Tcp`).
    #[must_use]
    pub fn bridge_transport(
        &self,
        src_stage: usize,
        dst_stage: usize,
        src_kind: &str,
        dst_kind: &str,
    ) -> CommTransportKind {
        let src = &self.stages[src_stage].members[0];
        let dst = &self.stages[dst_stage].members[0];
        if src_kind == "metal" && dst_kind == "metal" && self.has_rdma_link(src, dst) {
            CommTransportKind::TbRdma
        } else {
            CommTransportKind::Tcp
        }
    }

    /// Base data port for `node` (explicit `nodes[node].data_port`, or shard-advertised
    /// `shard_data_port`, or deterministic fallback `19100 + idx * 16`).
    #[must_use]
    pub fn node_base_data_port(&self, node: &str, shard_data_port: Option<u16>) -> u16 {
        if let Some(p) = self.nodes.get(node).and_then(|n| n.data_port) {
            return p;
        }
        if let Some(p) = shard_data_port {
            return p;
        }
        let idx = self.nodes.keys().position(|k| k == node).unwrap_or(0) as u16;
        19100u16.saturating_add(idx.saturating_mul(16))
    }

    /// Collects all directed physical [`LinkEndpoint`]s from `src_node` to `dst_node`
    /// targeting `dst_port` (preserving multi-trunk bundles and optional `rdma_device`).
    #[must_use]
    pub fn directed_trunks(
        &self,
        src_node: &str,
        dst_node: &str,
        dst_port: u16,
    ) -> Vec<LinkEndpoint> {
        let mut out = Vec::new();
        for link in &self.links {
            if link.a == src_node && link.b == dst_node {
                out.push(LinkEndpoint {
                    address: attach_port(&link.b_addr, dst_port),
                    local_bind: Some(strip_port(&link.a_addr).to_string()),
                    rdma_device: link.a_rdma_dev.clone(),
                    weight: link.weight,
                });
            } else if link.b == src_node && link.a == dst_node {
                out.push(LinkEndpoint {
                    address: attach_port(&link.a_addr, dst_port),
                    local_bind: Some(strip_port(&link.b_addr).to_string()),
                    rdma_device: link.b_rdma_dev.clone(),
                    weight: link.weight,
                });
            }
        }
        out
    }

    /// Builds a direct P2P `COMM_TP` [`CommChannelConfig`] for `(stage, tp_rank)`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_stage_tp_channel(
        &self,
        stage: usize,
        tp_rank: usize,
        node_ports: &BTreeMap<String, u16>,
        default_ip_for: &dyn Fn(&str) -> String,
        transport: CommTransportKind,
        auth: &CommAuth,
    ) -> Result<CommChannelConfig> {
        let st = &self.stages[stage];
        let world_size = st.members.len() as u32;
        let my_name = &st.members[tp_rank];
        let my_tp_port = node_ports[my_name];
        let bind_ip = self.nodes[my_name]
            .listen_ip
            .clone()
            .unwrap_or_else(|| default_bind_ip(&self.nodes[my_name].shard, &self.links));
        let comm_topo = match st.tp_topology {
            StageTpTopology::Ring => CommTopology::Ring { order: Vec::new() },
            StageTpTopology::FullMesh => CommTopology::FullMesh,
        };

        let mut peers = Vec::with_capacity(st.members.len().saturating_sub(1));
        for (peer_rank, peer_name) in st.members.iter().enumerate() {
            if peer_rank == tp_rank {
                continue;
            }
            let peer_port = node_ports[peer_name];
            let mut trunks = self.directed_trunks(my_name, peer_name, peer_port);
            if trunks.is_empty() {
                let fallback_ip = default_ip_for(peer_name);
                trunks.push(LinkEndpoint::tcp(attach_port(&fallback_ip, peer_port)));
            }
            let primary_addr = trunks[0].address.clone();
            peers.push(PeerEndpoint {
                rank: peer_rank as u32,
                node_id: peer_name.clone(),
                address: primary_addr,
                device_ordinal: None,
                trunks,
            });
        }
        Ok(CommChannelConfig {
            id: CommId::DEFAULT_TP,
            kind: CommGroupKind::Tp,
            transport,
            world_size,
            local_rank: tp_rank as u32,
            peers,
            auth: auth.clone(),
            topology: comm_topo,
            listen_addr: Some(format!("{bind_ip}:{my_tp_port}")),
        })
    }

    /// Builds a direct P2P `BridgeBroadcast` `PpEdge` [`CommChannelConfig`]
    /// crossing `src_stage -> dst_stage` once (`rank 0 -> rank 0`), with empty
    /// peers on non-zero TP ranks so intra-island traffic stays local.
    #[allow(clippy::too_many_arguments)]
    pub fn build_pp_bridge_channel(
        &self,
        src_stage: u32,
        dst_stage: u32,
        is_sender: bool,
        tp_rank: u32,
        dst_edge_port: u16,
        default_ip_for: &dyn Fn(&str) -> String,
        transport: CommTransportKind,
        auth: &CommAuth,
    ) -> CommChannelConfig {
        let comm_id = CommId(100 + src_stage);
        let src_name = &self.stages[src_stage as usize].members[0];
        let dst_name = &self.stages[dst_stage as usize].members[0];

        let (local_rank, peers, listen_addr) = if is_sender {
            if tp_rank == 0 {
                let mut trunks = self.directed_trunks(src_name, dst_name, dst_edge_port);
                if trunks.is_empty() {
                    let ip = default_ip_for(dst_name);
                    trunks.push(LinkEndpoint::tcp(attach_port(&ip, dst_edge_port)));
                }
                let primary = trunks[0].address.clone();
                (
                    0u32,
                    vec![PeerEndpoint {
                        rank: 1,
                        node_id: dst_name.clone(),
                        address: primary,
                        device_ordinal: None,
                        trunks,
                    }],
                    None,
                )
            } else {
                // Passive non-zero sender rank on Stage `src_stage`.
                (0u32, Vec::new(), None)
            }
        } else if tp_rank == 0 {
            let mut trunks = self.directed_trunks(dst_name, src_name, dst_edge_port);
            if trunks.is_empty() {
                let ip = default_ip_for(src_name);
                trunks.push(LinkEndpoint::tcp(attach_port(&ip, dst_edge_port)));
            }
            let primary = trunks[0].address.clone();
            let bind_ip = self.nodes[dst_name]
                .listen_ip
                .clone()
                .unwrap_or_else(|| default_bind_ip(&self.nodes[dst_name].shard, &self.links));
            (
                1u32,
                vec![PeerEndpoint {
                    rank: 0,
                    node_id: src_name.clone(),
                    address: primary,
                    device_ordinal: None,
                    trunks,
                }],
                Some(format!("{bind_ip}:{dst_edge_port}")),
            )
        } else {
            // Non-zero receiver rank on Stage `dst_stage`: receives via Stage `dst_stage`'s
            // local `COMM_TP` broadcast (zero cross-bridge traffic).
            (1u32, Vec::new(), None)
        };

        CommChannelConfig {
            id: comm_id,
            kind: CommGroupKind::PpEdge {
                src_stage,
                dst_stage,
            },
            transport,
            world_size: 2,
            local_rank,
            peers,
            auth: auth.clone(),
            topology: CommTopology::BridgeBroadcast,
            listen_addr,
        }
    }
}

fn strip_port(addr: &str) -> &str {
    if let Some(rest) = addr.strip_prefix('[')
        && let Some((host, _)) = rest.split_once(']')
    {
        return host;
    }
    if addr.matches(':').count() == 1 {
        addr.split_once(':').map_or(addr, |(h, _)| h)
    } else {
        addr
    }
}

fn attach_port(addr: &str, default_port: u16) -> String {
    if addr.parse::<std::net::SocketAddr>().is_ok() {
        addr.to_string()
    } else if addr.contains(':') && !addr.starts_with('[') {
        format!("[{addr}]:{default_port}")
    } else {
        format!("{addr}:{default_port}")
    }
}

fn default_bind_ip(shard_ep: &str, links: &[LinkEntry]) -> String {
    let all_links_loopback = !links.is_empty()
        && links
            .iter()
            .all(|l| strip_port(&l.a_addr) == "127.0.0.1" && strip_port(&l.b_addr) == "127.0.0.1");
    if all_links_loopback || shard_ep.starts_with("127.0.0.1:") {
        "127.0.0.1".to_string()
    } else {
        "0.0.0.0".to_string()
    }
}

/// Probes an ephemeral free TCP port on `bind_ip` (used when building direct P2P
/// channels without explicit `data_port` entries in single-host or LAN runs).
pub fn reserve_ephemeral_port(bind_ip: &str) -> Result<u16> {
    let addr = format!("{bind_ip}:0");
    let l = std::net::TcpListener::bind(&addr)
        .with_context(|| format!("probe free P2P data port on {addr}"))?;
    Ok(l.local_addr()?.port())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_if(name: &str, ip: &str, prefix: u8, rdma: Option<&str>) -> NetIfFact {
        NetIfFact {
            if_name: name.into(),
            ip: ip.parse().unwrap(),
            prefix_len: prefix,
            rdma_device: rdma.map(str::to_string),
        }
    }

    #[test]
    fn synthesize_picks_ring_for_six_node_stage_and_rejects_mismatched_counts() {
        let members: Vec<AutoMemberFacts> = (0..6)
            .map(|i| AutoMemberFacts {
                node_name: format!("n{i}"),
                shard_key: if i == 0 {
                    "local".into()
                } else {
                    format!("joined:{i}")
                },
                peer_ip: (i > 0).then(|| format!("10.0.0.{}", i + 1).parse().unwrap()),
                facts: NodeFacts {
                    host_id: format!("host-{i}"),
                    backend_kind: "cuda".into(),
                    device_ordinal: 0,
                    usable_device_bytes: 80 << 30,
                    fire_ceiling: None,
                    p2p_ports: [19100 + i as u16 * 10, 19101 + i as u16 * 10],
                    interfaces: vec![mk_if("eth0", &format!("10.0.0.{}", i + 1), 24, None)],
                },
            })
            .collect();

        let topo = ClusterTopology::synthesize(&members, 1, 6).expect("6-node ring auto-topology");
        assert_eq!(topo.stages[0].tp_topology, StageTpTopology::Ring);
        assert_eq!(topo.stage_cut(), PpStageCut::Balanced);

        // Count mismatch must fail cleanly.
        assert!(ClusterTopology::synthesize(&members[..5], 1, 6).is_err());
    }

    #[test]
    fn synthesize_auto_topology_groups_hosts_matches_rdma_trunks_and_weights_vram() {
        // 3-Mac TB5 triangle on Stage 0 (128 GiB each) + 3-Mac TB5 triangle on Stage 1 (64 GiB each),
        // with a 2-cable multi-trunk TB5 bridge between m0 and m3.
        let members = vec![
            AutoMemberFacts {
                node_name: "m0".into(),
                shard_key: "local".into(),
                peer_ip: None,
                facts: NodeFacts {
                    host_id: "mac-0".into(),
                    backend_kind: "metal".into(),
                    device_ordinal: 0,
                    usable_device_bytes: 128 << 30,
                    fire_ceiling: None,
                    p2p_ports: [19100, 19101],
                    interfaces: vec![
                        mk_if("en1", "10.0.1.1", 24, Some("rdma_en1")),
                        mk_if("en2", "10.0.2.1", 24, Some("rdma_en2")),
                        mk_if("en5", "10.0.3.1", 24, Some("rdma_en5")),
                        mk_if("en6", "10.0.30.1", 24, Some("rdma_en6")),
                    ],
                },
            },
            AutoMemberFacts {
                node_name: "m3".into(),
                shard_key: "joined:1".into(),
                peer_ip: Some("10.0.3.4".parse().unwrap()),
                facts: NodeFacts {
                    host_id: "mac-3".into(),
                    backend_kind: "metal".into(),
                    device_ordinal: 0,
                    usable_device_bytes: 64 << 30,
                    fire_ceiling: None,
                    p2p_ports: [19200, 19201],
                    interfaces: vec![
                        mk_if("en5", "10.0.3.4", 24, Some("rdma_en5")),
                        mk_if("en6", "10.0.30.4", 24, Some("rdma_en6")),
                        mk_if("en1", "10.1.1.1", 24, Some("rdma_en1")),
                        mk_if("en2", "10.1.2.1", 24, Some("rdma_en2")),
                    ],
                },
            },
            AutoMemberFacts {
                node_name: "m1".into(),
                shard_key: "joined:2".into(),
                peer_ip: Some("10.0.1.2".parse().unwrap()),
                facts: NodeFacts {
                    host_id: "mac-1".into(),
                    backend_kind: "metal".into(),
                    device_ordinal: 0,
                    usable_device_bytes: 128 << 30,
                    fire_ceiling: None,
                    p2p_ports: [19110, 19111],
                    interfaces: vec![
                        mk_if("en1", "10.0.1.2", 24, Some("rdma_en1")),
                        mk_if("en2", "10.0.12.2", 24, Some("rdma_en2")),
                    ],
                },
            },
            AutoMemberFacts {
                node_name: "m2".into(),
                shard_key: "joined:3".into(),
                peer_ip: Some("10.0.2.3".parse().unwrap()),
                facts: NodeFacts {
                    host_id: "mac-2".into(),
                    backend_kind: "metal".into(),
                    device_ordinal: 0,
                    usable_device_bytes: 128 << 30,
                    fire_ceiling: None,
                    p2p_ports: [19120, 19121],
                    interfaces: vec![
                        mk_if("en2", "10.0.2.3", 24, Some("rdma_en2")),
                        mk_if("en1", "10.0.12.3", 24, Some("rdma_en1")),
                    ],
                },
            },
            AutoMemberFacts {
                node_name: "m4".into(),
                shard_key: "joined:4".into(),
                peer_ip: Some("192.168.1.4".parse().unwrap()),
                facts: NodeFacts {
                    host_id: "mac-4".into(),
                    backend_kind: "metal".into(),
                    device_ordinal: 0,
                    usable_device_bytes: 64 << 30,
                    fire_ceiling: None,
                    p2p_ports: [19210, 19211],
                    interfaces: vec![
                        mk_if("en1", "10.1.1.2", 24, Some("rdma_en1")),
                        mk_if("en2", "10.1.12.2", 24, Some("rdma_en2")),
                    ],
                },
            },
            AutoMemberFacts {
                node_name: "m5".into(),
                shard_key: "joined:5".into(),
                peer_ip: Some("192.168.1.5".parse().unwrap()),
                facts: NodeFacts {
                    host_id: "mac-5".into(),
                    backend_kind: "metal".into(),
                    device_ordinal: 0,
                    usable_device_bytes: 64 << 30,
                    fire_ceiling: None,
                    p2p_ports: [19220, 19221],
                    interfaces: vec![
                        mk_if("en2", "10.1.2.3", 24, Some("rdma_en2")),
                        mk_if("en1", "10.1.12.3", 24, Some("rdma_en1")),
                    ],
                },
            },
        ];

        let topo = ClusterTopology::synthesize(&members, 2, 3).expect("synthesize 2x3 TB5 mesh");
        assert_eq!(topo.stages[0].tp_topology, StageTpTopology::FullMesh);
        assert_eq!(topo.stages[1].tp_topology, StageTpTopology::FullMesh);

        let metal3 = vec!["metal".to_string(); 3];
        let cuda3 = vec!["cuda".to_string(); 3];
        assert_eq!(topo.stage_transport(0, &metal3), CommTransportKind::TbRdma);
        assert_eq!(topo.stage_transport(1, &metal3), CommTransportKind::TbRdma);
        assert_eq!(topo.stage_transport(0, &cuda3), CommTransportKind::Tcp);
        assert_eq!(
            topo.bridge_transport(0, 1, "metal", "metal"),
            CommTransportKind::TbRdma
        );
        assert_eq!(
            topo.bridge_transport(0, 1, "metal", "cuda"),
            CommTransportKind::Tcp
        );

        let ports: BTreeMap<String, u16> = topo
            .nodes
            .keys()
            .map(|k| (k.clone(), topo.node_base_data_port(k, None)))
            .collect();
        let fallback_ip = |_: &str| "127.0.0.1".to_string();

        // Stage 0 rank 0 (m0) TP FullMesh connects directly to m1 & m2 with RDMA tags.
        let s0_tp = topo
            .build_stage_tp_channel(
                0,
                0,
                &ports,
                &fallback_ip,
                CommTransportKind::TbRdma,
                &CommAuth::None,
            )
            .unwrap();
        assert_eq!(s0_tp.topology, CommTopology::FullMesh);
        assert_eq!(s0_tp.world_size, 3);
        assert_eq!(s0_tp.peers.len(), 2);
        assert!(s0_tp.peers[0].trunks[0].rdma_device.is_some());

        // Multi-trunk 2-cable bridge between m0 and m3 was auto-discovered!
        let pp_s0_r0 = topo.build_pp_bridge_channel(
            0,
            1,
            true,
            0,
            19201,
            &fallback_ip,
            CommTransportKind::TbRdma,
            &CommAuth::None,
        );
        assert_eq!(pp_s0_r0.topology, CommTopology::BridgeBroadcast);
        assert_eq!(pp_s0_r0.peers.len(), 1);
        assert_eq!(pp_s0_r0.peers[0].trunks.len(), 2);

        // Non-zero Stage 1 rank has zero cross-bridge peers (receives via local TP broadcast).
        let pp_s1_r1 = topo.build_pp_bridge_channel(
            0,
            1,
            false,
            1,
            19201,
            &fallback_ip,
            CommTransportKind::TbRdma,
            &CommAuth::None,
        );
        assert!(pp_s1_r1.peers.is_empty());

        // Uneven 3x128 GiB vs 3x64 GiB automatically yields 2:1 weighted PP cuts!
        match topo.stage_cut() {
            PpStageCut::Weighted(w) => assert_eq!(w[0], w[1] * 2),
            other => panic!("expected weighted stage cut, got {other:?}"),
        }
    }
}
