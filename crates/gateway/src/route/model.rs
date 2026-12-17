//! Which model a request is for. Each pool (the workers serving one
//! `[model] name`) advertises the path prefixes its `[routes]` mount, and a
//! request goes to:
//!
//! 1. the model its `x-pie-model` header names; else
//! 2. the one pool with the longest prefix of its path; else, where several
//!    pools tie,
//! 3. the one of them a JSON body's top-level `"model"` names.
//!
//! Anything else is refused, asking for `x-pie-model`. A cluster of one pool
//! takes every request, matched or not.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use fabric::control::{Role, RoutingTable};
use ids::WorkerId;

/// The header a client names its model by.
pub const MODEL_HEADER: &str = "x-pie-model";

/// A request no pool can be picked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Unrouted {
    /// No pool serves the path.
    NoPool { path: String },
    /// Several pools serve the path equally well, and the request names
    /// none of them.
    Ambiguous { path: String, models: Vec<String> },
}

impl std::fmt::Display for Unrouted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoPool { path } => write!(
                f,
                "no model serves {path}; name one with the {MODEL_HEADER} header"
            ),
            Self::Ambiguous { path, models } => write!(
                f,
                "{path} is served by several models ({}); name one with the {MODEL_HEADER} header",
                models.join(", ")
            ),
        }
    }
}

impl std::error::Error for Unrouted {}

/// What of a request picks its model.
#[derive(Debug, Clone, Copy, Default)]
pub struct Asked<'a> {
    pub path: &'a str,
    /// The `x-pie-model` header, when stated.
    pub header: Option<&'a str>,
    pub content_type: Option<&'a str>,
    pub body: &'a [u8],
}

/// The model `asked` is for, among the pools of the workers in `eligible`
/// (healthy, linked, of a whole expert-parallel group): `None` where those
/// are one pool (or none), which takes it.
///
/// # Errors
///
/// No pool, or several equally, serve its path and it names none.
pub fn pick(
    table: &RoutingTable,
    eligible: &HashSet<WorkerId>,
    asked: Asked<'_>,
) -> Result<Option<String>, Unrouted> {
    if let Some(named) = asked.header.map(str::trim).filter(|m| !m.is_empty()) {
        return Ok(Some(named.to_string()));
    }
    // Each pool's longest prefix of the path.
    let mut pools: BTreeMap<&str, Option<usize>> = BTreeMap::new();
    for worker in table
        .workers
        .iter()
        .filter(|w| w.role == Role::Decode && eligible.contains(&w.id))
    {
        let best = worker
            .routes
            .iter()
            .filter_map(|prefix| client::route::rank(prefix, asked.path))
            .max();
        let pool = pools.entry(worker.model.as_str()).or_default();
        *pool = (*pool).max(best);
    }
    if pools.len() <= 1 {
        return Ok(None);
    }
    let Some(longest) = pools.values().flatten().max().copied() else {
        return Err(Unrouted::NoPool {
            path: asked.path.to_string(),
        });
    };
    let tied: BTreeSet<&str> = pools
        .iter()
        .filter(|(_, best)| **best == Some(longest))
        .map(|(model, _)| *model)
        .collect();
    if let [only] = tied.iter().collect::<Vec<_>>()[..] {
        return Ok(Some((*only).to_string()));
    }
    if is_json(asked.content_type)
        && let Some(named) = body_model(asked.body)
        && tied.contains(named.as_str())
    {
        return Ok(Some(named));
    }
    Err(Unrouted::Ambiguous {
        path: asked.path.to_string(),
        models: tied.into_iter().map(str::to_string).collect(),
    })
}

fn is_json(content_type: Option<&str>) -> bool {
    content_type
        .and_then(|stated| stated.split(';').next())
        .is_some_and(|essence| essence.trim().eq_ignore_ascii_case("application/json"))
}

/// The top-level `"model"` string of a JSON body.
fn body_model(body: &[u8]) -> Option<String> {
    #[derive(serde::Deserialize)]
    struct Peek {
        model: Option<serde_json::Value>,
    }
    let peek: Peek = serde_json::from_slice(body).ok()?;
    match peek.model? {
        serde_json::Value::String(model) => Some(model),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fabric::control::{Health, RoutableWorker, WorkerStatus};

    fn worker(id: u64, model: &str, routes: &[&str]) -> RoutableWorker {
        RoutableWorker {
            id: WorkerId(id),
            addr: String::new(),
            role: Role::Decode,
            model: model.to_string(),
            engine: String::new(),
            health: Health::Healthy,
            coarse_load: WorkerStatus::default(),
            ep_group: None,
            routes: routes.iter().map(|r| (*r).to_string()).collect(),
        }
    }

    fn every(table: &RoutingTable) -> HashSet<WorkerId> {
        table.workers.iter().map(|w| w.id).collect()
    }

    fn table(workers: Vec<RoutableWorker>) -> RoutingTable {
        RoutingTable {
            epoch: 1,
            workers,
            author: None,
        }
    }

    fn cluster() -> RoutingTable {
        table(vec![
            worker(1, "chat-a", &["/v1"]),
            worker(2, "chat-a", &["/v1"]),
            worker(3, "chat-b", &["/v1"]),
            worker(4, "picture", &["/v1/images", "/v1"]),
        ])
    }

    fn at(path: &str) -> Asked<'_> {
        Asked {
            path,
            ..Asked::default()
        }
    }

    #[test]
    fn the_header_names_the_model_whatever_the_path() {
        let asked = Asked {
            header: Some(" chat-b "),
            ..at("/nowhere")
        };
        assert_eq!(
            pick(&cluster(), &every(&cluster()), asked),
            Ok(Some("chat-b".into()))
        );
    }

    #[test]
    fn the_unique_longest_prefix_picks_the_pool() {
        let picked = pick(&cluster(), &every(&cluster()), at("/v1/images/generations"));
        assert_eq!(picked, Ok(Some("picture".into())));
    }

    #[test]
    fn a_prefix_mounts_only_whole_segments() {
        let picked = pick(&cluster(), &every(&cluster()), at("/v1/imagesx"));
        assert!(matches!(picked, Err(Unrouted::Ambiguous { .. })));
    }

    #[test]
    fn a_tie_is_broken_by_the_json_body_s_model() {
        let asked = Asked {
            content_type: Some("application/json; charset=utf-8"),
            body: br#"{"messages": [{"model": "picture"}], "model": "chat-b"}"#,
            ..at("/v1/chat/completions")
        };
        assert_eq!(
            pick(&cluster(), &every(&cluster()), asked),
            Ok(Some("chat-b".into()))
        );
    }

    #[test]
    fn a_tie_with_no_json_model_is_refused_asking_for_the_header() {
        let form = Asked {
            content_type: Some("multipart/form-data; boundary=x"),
            body: br#"{"model": "chat-b"}"#,
            ..at("/v1/audio")
        };
        let Err(refused) = pick(&cluster(), &every(&cluster()), form) else {
            panic!("a form is not peeked")
        };
        assert_eq!(
            refused.to_string(),
            "/v1/audio is served by several models (chat-a, chat-b, picture); \
             name one with the x-pie-model header"
        );
        // a JSON model outside the tie decides nothing either
        let elsewhere = Asked {
            content_type: Some("application/json"),
            body: br#"{"model": "nobody"}"#,
            ..at("/v1/chat")
        };
        assert!(matches!(
            pick(&cluster(), &every(&cluster()), elsewhere),
            Err(Unrouted::Ambiguous { .. })
        ));
    }

    /// A pool with no worker a request could reach is no candidate: it
    /// makes no tie.
    #[test]
    fn an_unreachable_pool_ties_with_none() {
        let reachable: HashSet<WorkerId> = [WorkerId(1), WorkerId(4)].into();
        let picked = pick(&cluster(), &reachable, at("/v1/chat"));
        assert!(matches!(picked, Err(Unrouted::Ambiguous { ref models, .. }) if models.len() == 2));
        let reachable: HashSet<WorkerId> = [WorkerId(3)].into();
        assert_eq!(pick(&cluster(), &reachable, at("/v1/chat")), Ok(None));
    }

    #[test]
    fn a_path_no_pool_mounts_is_refused() {
        assert_eq!(
            pick(&cluster(), &every(&cluster()), at("/other")),
            Err(Unrouted::NoPool {
                path: "/other".into()
            })
        );
    }

    #[test]
    fn one_pool_takes_every_request() {
        let one = table(vec![worker(1, "only", &["/v1"]), worker(2, "only", &[])]);
        assert_eq!(pick(&one, &every(&one), at("/other")), Ok(None));
        assert_eq!(
            pick(&table(Vec::new()), &every(&table(Vec::new())), at("/v1")),
            Ok(None)
        );
    }
}
