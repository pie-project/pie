//! Flexible physical cluster topology specification (`--topology cluster.toml`
//! and `--pp-topology auto|star|full-mesh|ring`) mapping arbitrary link graphs
//! (3+3 bridged triangles, rings, 4-node full meshes, multi-trunk bundles, and
//! heterogeneous accelerator islands) onto Pie's `comm` direct P2P channels.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use comm::{
    CommAuth, CommChannelConfig, CommGroupKind, CommTopology, CommTransportKind, LinkEndpoint,
    PeerEndpoint,
};
use poem_ir::CommId;
use serde::{Deserialize, Serialize};

use crate::config::{PpStageCut, parse_pp_cuts};

/// Collective / P2P fabric topology mode selected via `--pp-topology` or
/// `[stages].tp_topology`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PpTopologyKind {
    /// Preserve existing default behavior (same-node `CudaIpc`/`MetalShm`/`Shm`
    /// or `Star` coordinator relay unless a `--topology` file requests P2P).
    #[default]
    Auto,
    /// Legacy single-hub `HostCoordinator` star relay on `pie serve`.
    Star,
    /// Direct 1-hop peer-to-peer mesh inside each TP stage + direct P2P
    /// `BridgeBroadcast` across PP edges (no central star hub).
    #[serde(alias = "full-mesh")]
    FullMesh,
    /// Bandwidth-optimal ring inside each TP stage (2 ports/host, scales to 5+
    /// nodes) + direct P2P `BridgeBroadcast` across PP edges.
    Ring,
}

impl std::str::FromStr for PpTopologyKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "star" => Ok(Self::Star),
            "full_mesh" | "full-mesh" | "fullmesh" | "mesh" => Ok(Self::FullMesh),
            "ring" => Ok(Self::Ring),
            other => bail!(
                "invalid topology `{other}`: expected one of `auto`, `star`, `full-mesh`, `ring`"
            ),
        }
    }
}

impl std::fmt::Display for PpTopologyKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Star => f.write_str("star"),
            Self::FullMesh => f.write_str("full-mesh"),
            Self::Ring => f.write_str("ring"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeEntry {
    /// Control-plane endpoint (`"local"` or `"host:port"` of `pie shard`).
    pub shard: String,
    /// Optional base TCP port on this host for direct P2P data listeners.
    /// Defaults to `19100 + node_index * 16` (or `pie shard --comm-port`).
    #[serde(default)]
    pub data_port: Option<u16>,
    /// Optional bind IP for this host's P2P listeners (defaults to `"0.0.0.0"`
    /// for remote hosts, or `"127.0.0.1"` when all links are loopback).
    #[serde(default)]
    pub listen_ip: Option<String>,
}

const fn default_weight() -> u16 {
    1
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinkEntry {
    pub a: String,
    pub b: String,
    /// IP (or `ip:port`) of node `a` on this physical cable/L2 segment.
    pub a_addr: String,
    /// IP (or `ip:port`) of node `b` on this physical cable/L2 segment.
    pub b_addr: String,
    /// Optional macOS TB5 RDMA verbs device name on node `a` (e.g. `"rdma_en1"`).
    #[serde(default)]
    pub a_rdma_dev: Option<String>,
    /// Optional macOS TB5 RDMA verbs device name on node `b` (e.g. `"rdma_en2"`).
    #[serde(default)]
    pub b_rdma_dev: Option<String>,
    /// Relative multi-trunk striping weight (`>= 1`). Multiple `[[links]]`
    /// between the same `(a, b)` pair form a multi-trunk bundle.
    #[serde(default = "default_weight")]
    pub weight: u16,
}

/// How a stage's tensor-parallel ranks cut its routed experts
/// (`[[stages]].experts`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageExperts {
    /// As a product's weight is cut: each rank a share of every expert.
    #[default]
    Contract,
    /// By the experts: each rank whole experts, an even block of them
    /// (expert parallelism inside the stage).
    Cut,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageEntry {
    /// Ordered node names belonging to this pipeline stage (`len() == tp_s`).
    pub members: Vec<String>,
    /// Intra-stage TP link topology (`auto`, `full_mesh`, `ring`, `star`).
    #[serde(default)]
    pub tp_topology: PpTopologyKind,
    /// Optional explicit intra-stage transport (`"tcp"` or `"tb_rdma"`).
    /// When omitted, `"metal"` stages whose physical `[[links]]` declare
    /// `a_rdma_dev`/`b_rdma_dev` automatically select `CommTransportKind::TbRdma`.
    #[serde(default)]
    pub transport: Option<CommTransportKind>,
    /// Optional relative capacity weight for uneven PP partitioning (`StageCut::Weighted`).
    #[serde(default)]
    pub weight: Option<u64>,
    /// Optional explicit `"start:end"` layer interval (`StageCut::Explicit`).
    #[serde(default)]
    pub cut: Option<String>,
    /// How the stage's ranks cut its routed experts: `"contract"` (the
    /// default) or `"cut"`.
    #[serde(default)]
    pub experts: StageExperts,
}

/// Complete physical + logical cluster topology parsed from `--topology <cluster.toml>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterTopology {
    pub nodes: BTreeMap<String, NodeEntry>,
    #[serde(default)]
    pub links: Vec<LinkEntry>,
    pub stages: Vec<StageEntry>,
}

impl ClusterTopology {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("read cluster topology {}", path.display()))?;
        Self::from_toml(&raw).with_context(|| format!("parse cluster topology {}", path.display()))
    }

    pub fn from_toml(raw: &str) -> Result<Self> {
        let topo: Self = toml::from_str(raw).context("invalid cluster topology TOML")?;
        topo.validate()?;
        Ok(topo)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.stages.is_empty(),
            "cluster topology must declare at least one [[stages]] entry"
        );
        for (s_idx, st) in self.stages.iter().enumerate() {
            ensure!(
                !st.members.is_empty(),
                "topology stages[{s_idx}] must list at least one member node"
            );
            for m in &st.members {
                ensure!(
                    self.nodes.contains_key(m),
                    "topology stages[{s_idx}] references unknown node `{m}`"
                );
            }
            if let Some(w) = st.weight {
                ensure!(w > 0, "topology stages[{s_idx}].weight must be > 0");
            }
        }
        let any_cut = self.stages.iter().any(|s| s.cut.is_some());
        let any_weight = self.stages.iter().any(|s| s.weight.is_some());
        ensure!(
            !(any_cut && any_weight),
            "topology stages cannot mix `cut` and `weight`"
        );
        if any_cut {
            ensure!(
                self.stages.iter().all(|s| s.cut.is_some()),
                "when using explicit `cut`, every [[stages]] entry must specify `cut`"
            );
            let raw_cuts: Vec<String> = self
                .stages
                .iter()
                .map(|s| s.cut.clone().unwrap_or_default())
                .collect();
            let _ = parse_pp_cuts(&raw_cuts)?;
        }
        if any_weight {
            ensure!(
                self.stages.iter().all(|s| s.weight.is_some()),
                "when using `weight`, every [[stages]] entry must specify `weight`"
            );
        }
        for (l_idx, link) in self.links.iter().enumerate() {
            ensure!(
                self.nodes.contains_key(&link.a),
                "topology links[{l_idx}] references unknown node `{}`",
                link.a
            );
            ensure!(
                self.nodes.contains_key(&link.b),
                "topology links[{l_idx}] references unknown node `{}`",
                link.b
            );
            ensure!(
                link.a != link.b,
                "topology links[{l_idx}] self-link on `{}` is invalid",
                link.a
            );
            ensure!(
                link.weight > 0,
                "topology links[{l_idx}].weight must be >= 1"
            );
        }
        Ok(())
    }

    /// Synthesizes an in-memory [`ClusterTopology`] from parsed `--pp-shards` or
    /// `--tp-shards` stage endpoints when `--pp-topology full-mesh|ring` is passed
    /// without an explicit `--topology <cluster.toml>` file.
    #[must_use]
    pub fn from_stage_endpoints(
        stage_endpoints: &[Vec<String>],
        tp_topology: PpTopologyKind,
        all_loopback: bool,
    ) -> Self {
        let mut nodes = BTreeMap::new();
        let mut stages = Vec::with_capacity(stage_endpoints.len());
        let listen_ip = all_loopback.then(|| "127.0.0.1".to_string());
        for (s_idx, eps) in stage_endpoints.iter().enumerate() {
            let mut members = Vec::with_capacity(eps.len());
            for (r_idx, ep) in eps.iter().enumerate() {
                let name = format!("s{s_idx}_r{r_idx}");
                nodes.insert(
                    name.clone(),
                    NodeEntry {
                        shard: ep.clone(),
                        data_port: None,
                        listen_ip: listen_ip.clone(),
                    },
                );
                members.push(name);
            }
            stages.push(StageEntry {
                members,
                tp_topology,
                transport: None,
                weight: None,
                cut: None,
                experts: StageExperts::default(),
            });
        }
        Self {
            nodes,
            links: Vec::new(),
            stages,
        }
    }

    /// Whether the topology is served through the stage projection
    /// (`poem_compiler::project`): a pipeline, or a lone group whose stage
    /// cuts its experts, which only the projection reads.
    #[must_use]
    pub fn staged(&self) -> bool {
        self.stages.len() > 1 || self.stages.iter().any(|st| st.experts == StageExperts::Cut)
    }

    /// Formats `stages` into `--pp-shards` format (`'+'`-delimited intra-stage TP groups).
    #[must_use]
    pub fn pp_shards(&self) -> Vec<String> {
        self.stages
            .iter()
            .map(|st| {
                st.members
                    .iter()
                    .map(|m| self.nodes[m].shard.as_str())
                    .collect::<Vec<_>>()
                    .join("+")
            })
            .collect()
    }

    /// Resolves the [`PpStageCut`] implied by `[[stages]]` `cut` / `weight` fields.
    pub fn stage_cut(&self) -> Result<PpStageCut> {
        if self.stages.iter().all(|s| s.cut.is_some()) {
            let raw: Vec<String> = self
                .stages
                .iter()
                .map(|s| s.cut.clone().unwrap_or_default())
                .collect();
            return Ok(PpStageCut::Explicit(parse_pp_cuts(&raw)?));
        }
        if self.stages.iter().all(|s| s.weight.is_some()) {
            let weights: Vec<u64> = self.stages.iter().map(|s| s.weight.unwrap_or(1)).collect();
            return Ok(PpStageCut::Weighted(weights));
        }
        Ok(PpStageCut::Balanced)
    }

    /// Each stage's cut of its routed experts, in stage order.
    #[must_use]
    pub fn stage_experts(&self) -> Vec<StageExperts> {
        self.stages.iter().map(|s| s.experts).collect()
    }

    /// Resolves the effective TP topology for `stage` (`Auto` defaults to `FullMesh`
    /// for 2–4 members and `Ring` for 5+ members when a topology file is active).
    #[must_use]
    pub fn effective_stage_tp_topology(&self, stage: usize) -> PpTopologyKind {
        let st = &self.stages[stage];
        match st.tp_topology {
            PpTopologyKind::Auto => {
                if st.members.len() >= 5 {
                    PpTopologyKind::Ring
                } else {
                    PpTopologyKind::FullMesh
                }
            }
            explicit => explicit,
        }
    }

    /// Returns `true` when at least one `[[links]]` entry connects `(a, b)` and
    /// every cable in that bundle specifies both `a_rdma_dev` and `b_rdma_dev`.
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

    /// Selects the intra-stage TP [`CommTransportKind`] for `stage`: explicit
    /// `stage.transport` wins; otherwise `"metal"` stages whose required links
    /// all carry TB5 RDMA device names select `CommTransportKind::TbRdma`.
    #[must_use]
    pub fn stage_transport(&self, stage: usize, stage_kinds: &[String]) -> CommTransportKind {
        let st = &self.stages[stage];
        if let Some(explicit) = st.transport {
            return explicit;
        }
        let n = st.members.len();
        if n <= 1 || !stage_kinds.iter().all(|k| k == "metal") {
            return CommTransportKind::Tcp;
        }
        let all_rdma = match self.effective_stage_tp_topology(stage) {
            PpTopologyKind::Ring => {
                (0..n).all(|i| self.has_rdma_link(&st.members[i], &st.members[(i + 1) % n]))
            }
            PpTopologyKind::FullMesh | PpTopologyKind::Auto => (0..n)
                .all(|i| ((i + 1)..n).all(|j| self.has_rdma_link(&st.members[i], &st.members[j]))),
            PpTopologyKind::Star => false,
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
        let topo_kind = self.effective_stage_tp_topology(stage);
        let comm_topo = match topo_kind {
            PpTopologyKind::Ring => CommTopology::Ring { order: Vec::new() },
            PpTopologyKind::Star => CommTopology::Star,
            PpTopologyKind::FullMesh | PpTopologyKind::Auto => CommTopology::FullMesh,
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

    #[test]
    fn parses_3x3_bridged_triangles_with_multi_trunk_and_rdma_devices() {
        let toml = r#"
[nodes.m1]
shard = "local"
data_port = 19100
[nodes.m2]
shard = "10.0.1.2:9001"
data_port = 19100
[nodes.m3]
shard = "10.0.2.3:9001"
data_port = 19100
[nodes.m4]
shard = "10.0.3.4:9001"
data_port = 19100
[nodes.m5]
shard = "10.0.4.5:9001"
data_port = 19100
[nodes.m6]
shard = "10.0.5.6:9001"
data_port = 19100

[[links]]
a = "m1"
b = "m2"
a_addr = "10.0.1.1"
b_addr = "10.0.1.2"
a_rdma_dev = "rdma_en1"
b_rdma_dev = "rdma_en1"

[[links]]
a = "m1"
b = "m3"
a_addr = "10.0.2.1"
b_addr = "10.0.2.3"
a_rdma_dev = "rdma_en2"
b_rdma_dev = "rdma_en2"

[[links]]
a = "m2"
b = "m3"
a_addr = "10.0.12.2"
b_addr = "10.0.12.3"
a_rdma_dev = "rdma_en2"
b_rdma_dev = "rdma_en1"

# 2-trunk bridge between m1 (Stage 0 rank 0) and m4 (Stage 1 rank 0).
[[links]]
a = "m1"
b = "m4"
a_addr = "10.0.3.1"
b_addr = "10.0.3.4"
a_rdma_dev = "rdma_en6"
b_rdma_dev = "rdma_en6"
weight = 1

[[links]]
a = "m1"
b = "m4"
a_addr = "10.0.30.1"
b_addr = "10.0.30.4"
a_rdma_dev = "rdma_en6"
b_rdma_dev = "rdma_en6"
weight = 2

[[stages]]
members = ["m1", "m2", "m3"]
tp_topology = "full_mesh"
weight = 128

[[stages]]
members = ["m4", "m5", "m6"]
tp_topology = "full_mesh"
weight = 128
"#;
        let topo = ClusterTopology::from_toml(toml).expect("parse 3+3 triangle topology");
        assert_eq!(
            topo.pp_shards(),
            vec![
                "local+10.0.1.2:9001+10.0.2.3:9001",
                "10.0.3.4:9001+10.0.4.5:9001+10.0.5.6:9001",
            ]
        );
        assert_eq!(
            topo.stage_cut().unwrap(),
            PpStageCut::Weighted(vec![128, 128])
        );

        let ports: BTreeMap<String, u16> = topo
            .nodes
            .keys()
            .map(|k| (k.clone(), topo.node_base_data_port(k, None)))
            .collect();
        let fallback_ip = |_: &str| "127.0.0.1".to_string();

        // Stage 0 rank 0 (m1) TP FullMesh connects directly to m2 & m3 with RDMA device tags.
        let s0_tp = topo
            .build_stage_tp_channel(
                0,
                0,
                &ports,
                &fallback_ip,
                CommTransportKind::Tcp,
                &CommAuth::None,
            )
            .unwrap();
        assert_eq!(s0_tp.topology, CommTopology::FullMesh);
        assert_eq!(s0_tp.world_size, 3);
        assert_eq!(s0_tp.peers.len(), 2);
        assert_eq!(s0_tp.peers[0].trunks[0].address, "10.0.1.2:19100");
        assert_eq!(
            s0_tp.peers[0].trunks[0].rdma_device.as_deref(),
            Some("rdma_en1")
        );
        // Metal island with RDMA-tagged links selects TbRdma; CUDA/mixed stays Tcp.
        let metal3 = vec!["metal".to_string(); 3];
        let cuda3 = vec!["cuda".to_string(); 3];
        assert_eq!(topo.stage_transport(0, &metal3), CommTransportKind::TbRdma);
        assert_eq!(topo.stage_transport(0, &cuda3), CommTransportKind::Tcp);
        assert_eq!(
            topo.bridge_transport(0, 1, "metal", "metal"),
            CommTransportKind::TbRdma
        );
        assert_eq!(
            topo.bridge_transport(0, 1, "metal", "cuda"),
            CommTransportKind::Tcp
        );

        // PP Bridge m1 -> m4 carries BOTH weighted trunks (Multi-Trunk!).
        let pp_s0_r0 = topo.build_pp_bridge_channel(
            0,
            1,
            true,
            0,
            19101,
            &fallback_ip,
            CommTransportKind::Tcp,
            &CommAuth::None,
        );
        assert_eq!(pp_s0_r0.topology, CommTopology::BridgeBroadcast);
        assert_eq!(pp_s0_r0.peers.len(), 1);
        assert_eq!(pp_s0_r0.peers[0].trunks.len(), 2);
        assert_eq!(pp_s0_r0.peers[0].trunks[0].address, "10.0.3.4:19101");
        assert_eq!(pp_s0_r0.peers[0].trunks[1].address, "10.0.30.4:19101");
        assert_eq!(pp_s0_r0.peers[0].trunks[1].weight, 2);

        // Non-zero Stage 1 rank (m5) has ZERO cross-bridge peers (receives via local TP broadcast).
        let pp_s1_r1 = topo.build_pp_bridge_channel(
            0,
            1,
            false,
            1,
            19101,
            &fallback_ip,
            CommTransportKind::Tcp,
            &CommAuth::None,
        );
        assert!(pp_s1_r1.peers.is_empty());
        assert_eq!(pp_s1_r1.topology, CommTopology::BridgeBroadcast);
    }

    #[test]
    fn auto_topology_picks_ring_for_five_plus_nodes_and_rejects_bad_toml() {
        let toml = r#"
[nodes.n0]
shard = "local"
[nodes.n1]
shard = "10.0.0.2:9001"
[nodes.n2]
shard = "10.0.0.3:9001"
[nodes.n3]
shard = "10.0.0.4:9001"
[nodes.n4]
shard = "10.0.0.5:9001"
[nodes.n5]
shard = "10.0.0.6:9001"

[[stages]]
members = ["n0", "n1", "n2", "n3", "n4", "n5"]
"#;
        let topo = ClusterTopology::from_toml(toml).expect("6-node ring auto-topology");
        assert_eq!(topo.effective_stage_tp_topology(0), PpTopologyKind::Ring);

        // Mixing cut and weight must fail cleanly.
        let bad = r#"
[nodes.a]
shard = "local"
[nodes.b]
shard = "10.0.0.2:9001"
[[stages]]
members = ["a"]
cut = "0:14"
[[stages]]
members = ["b"]
weight = 128
"#;
        assert!(ClusterTopology::from_toml(bad).is_err());
    }

    #[test]
    fn a_stage_states_how_its_ranks_cut_the_experts() {
        let toml = r#"
[nodes.a]
shard = "local"
[nodes.b]
shard = "10.0.0.2:9001"
[nodes.c]
shard = "10.0.0.3:9001"
[[stages]]
members = ["a", "b"]
experts = "cut"
[[stages]]
members = ["c"]
"#;
        let topo = ClusterTopology::from_toml(toml).expect("parse per-stage experts");
        assert_eq!(
            topo.stage_experts(),
            vec![StageExperts::Cut, StageExperts::Contract]
        );
        let explicit = toml.replace(
            "members = [\"c\"]",
            "members = [\"c\"]\nexperts = \"contract\"",
        );
        let topo = ClusterTopology::from_toml(&explicit).expect("parse explicit contract");
        assert_eq!(
            topo.stage_experts(),
            vec![StageExperts::Cut, StageExperts::Contract]
        );
        let bad = toml.replace("experts = \"cut\"", "experts = \"slice\"");
        assert!(ClusterTopology::from_toml(&bad).is_err());
    }
}
