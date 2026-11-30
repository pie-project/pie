use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct WorkerId(pub u64);

impl std::fmt::Display for WorkerId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "worker#{}", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct GatewayId(pub u64);

impl std::fmt::Display for GatewayId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "gateway#{}", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct NodeId(pub u64);

impl std::fmt::Display for NodeId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "node#{}", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PoolId(pub u64);

impl std::fmt::Display for PoolId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "pool#{}", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MemberId {
    Runtime(WorkerId),
    Gateway(GatewayId),
    Node(NodeId),
    Pool(PoolId),
}

impl MemberId {
    /// Typed prefixed PLEX `worker-id` wire encoding (`"rt:<id>"`, `"pool:<id>"`).
    #[must_use]
    pub fn plex_worker_id(self) -> Option<String> {
        match self {
            MemberId::Runtime(id) => Some(format!("rt:{}", id.0)),
            MemberId::Pool(id) => Some(format!("pool:{}", id.0)),
            MemberId::Gateway(_) | MemberId::Node(_) => None,
        }
    }

    /// Parses a typed prefixed PLEX `worker-id` (`"rt:<id>"` or `"pool:<id>"`).
    #[must_use]
    pub fn from_plex_worker_id(tag: &str) -> Option<Self> {
        if let Some(rest) = tag.strip_prefix("rt:") {
            rest.parse::<u64>()
                .ok()
                .map(|n| MemberId::Runtime(WorkerId(n)))
        } else if let Some(rest) = tag.strip_prefix("pool:") {
            rest.parse::<u64>().ok().map(|n| MemberId::Pool(PoolId(n)))
        } else {
            None
        }
    }
}

impl From<WorkerId> for MemberId {
    fn from(id: WorkerId) -> Self {
        MemberId::Runtime(id)
    }
}

impl From<GatewayId> for MemberId {
    fn from(id: GatewayId) -> Self {
        MemberId::Gateway(id)
    }
}

impl From<NodeId> for MemberId {
    fn from(id: NodeId) -> Self {
        MemberId::Node(id)
    }
}

impl From<PoolId> for MemberId {
    fn from(id: PoolId) -> Self {
        MemberId::Pool(id)
    }
}

impl std::fmt::Display for MemberId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MemberId::Runtime(id) => write!(f, "rt#{}", id.0),
            MemberId::Gateway(id) => write!(f, "{id}"),
            MemberId::Node(id) => write!(f, "{id}"),
            MemberId::Pool(id) => write!(f, "{id}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SessionId(pub u64);

impl std::fmt::Display for SessionId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "sess#{}", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ReqId(pub u64);

impl std::fmt::Display for ReqId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "req#{}", self.0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TenantId(pub String);

impl std::fmt::Display for TenantId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
