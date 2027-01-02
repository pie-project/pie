//! The adapter binds guest-local resources to a specific runtime owner.
use crate::Worker;
use inferlet_host::{Edit, Error, Invocation, Services};
use spec_macros::{sketch, spec};
use std::sync::Arc;
use tensor_ir::Graph;

/// A startup grant for a named group of weights. Table aliases are local to one set.
#[derive(Clone)]
pub struct SetGrant {
    pub owner: u64,
    pub name: String,
    pub tables: Vec<(String, String)>,
    pub max_bytes: u64,
}

/// Scope names before exposing them to any guest.
pub(super) fn grants_for(grants: &[SetGrant], owner: u64) -> Result<Vec<SetGrant>, Error> {
    let mut allowed: Vec<_> = grants
        .iter()
        .filter(|g| g.owner == owner)
        .cloned()
        .collect();
    allowed.sort_by(|a, b| a.name.cmp(&b.name));
    if allowed.windows(2).any(|w| w[0].name == w[1].name) {
        return Err(Error::Invalid);
    }
    for grant in &allowed {
        let mut seen = std::collections::BTreeSet::new();
        if grant.name.is_empty()
            || grant
                .tables
                .iter()
                .any(|(local, key)| local.is_empty() || key.is_empty() || !seen.insert(local))
        {
            return Err(Error::Invalid);
        }
    }
    Ok(allowed)
}

pub struct GuestServices {
    sets: Vec<SetGrant>,
    registration: batch::GraphId,
    runtime: runtime::Handle,
    group: Arc<shard::ShardGroup>,
    model: Arc<model::Model>,
}

impl Worker {
    #[spec("Attach the authenticated principal once. Never use a guest-supplied process ID.")]
    pub fn services(&self, owner: u64) -> Result<GuestServices, Error> {
        sketch!(
            "Bind this worker and principal. Use grants_for with the authenticated owner and the fixed registration."
        )
    }
}

impl Services for GuestServices {
    async fn fits(
        &self,
        graph: u64,
        shapes: &[(u32, Vec<u64>)],
    ) -> Result<inferlet_host::Fit, Error> {
        sketch!(
            "Resolve this owner's graph and query registered joint limits across ranks. Reject unbound facts as Unavailable. Never probe a default device, compile or reserve."
        )
    }
    fn weight_sets(&self) -> Vec<String> {
        self.sets.iter().map(|s| s.name.clone()).collect()
    }

    #[spec(
        "Check the guest and exact grant before I/O. Never interpret an unchecked prefix or path. Recheck access on reuse. Enforce total size before allocation. No direct guest read of model parameters.",
        "Return only complete verified tables from the startup snapshot. Distinguish unlisted names, denial, incomplete data, corruption and temporary I/O failure without revealing other owners' names. Cancellation publishes nothing."
    )]
    async fn read_set(&self, name: &str) -> Result<Vec<(String, Vec<u8>)>, Error> {
        sketch!(
            "Resolve each local name to its exact granted weight. Call group.read_host on this registration with its byte limit. Pair verified outputs with local aliases in order. Fail the requested set alone."
        )
    }

    #[spec(
        "Register only a checked guest graph with no parameter declarations. Publish the handle after installing checked limits in the runtime."
    )]
    async fn register(&self, graph: Arc<Graph>) -> Result<u64, Error> {
        sketch!(
            "Allocate a fresh identity. Register on this group without model files, then await runtime.register with the checked limits. Release on denial."
        )
    }

    #[spec(
        "Translate guest resources to authorized batch inputs. Pin immutable typed backing through completion. Establish identity from trusted values, coordinates and versions. A guest digest is only a hint. Preserve requested rows even when shapes match."
    )]
    async fn invoke(&self, call: Invocation) -> Result<Vec<u64>, Error> {
        sketch!(
            "Resolve the registered graph, input tensors and channel permissions. Reject any attempt to bind a model weight through a port or option. Await the runtime and route only the caller's results."
        )
    }

    #[spec("A state edit carries no beam search or speculative decoding policy.")]
    async fn edit(&self, state: u64, operation: Edit) -> Result<Vec<u64>, Error> {
        sketch!(
            "Resolve handles through current permissions and request generic state operations from the runtime."
        )
    }
}

#[test]
fn grants_are_scoped_and_never_renamed() {
    let grant = |owner, name: &str| SetGrant {
        owner,
        name: name.into(),
        tables: vec![("descriptor".into(), format!("{owner}.{name}"))],
        max_bytes: 100,
    };
    let names = |sets: &[SetGrant], owner| {
        grants_for(sets, owner)
            .ok()
            .unwrap()
            .into_iter()
            .map(|s| s.name)
            .collect::<Vec<_>>()
    };
    let grants = [grant(1, "words"), grant(2, "words"), grant(1, "speech")];
    assert!(names(&grants, 3).is_empty());
    assert_eq!(names(&grants[..1], 1), ["words"]);
    assert_eq!(names(&grants, 1), ["speech", "words"]);
    assert_eq!(names(&grants, 2), ["words"]);
    assert!(grants_for(&[grant(1, "a"), grant(1, "a")], 1).is_err());
    let mut duplicate = grant(1, "words");
    duplicate.tables.push(("descriptor".into(), "other".into()));
    assert!(grants_for(&[duplicate], 1).is_err());
}
