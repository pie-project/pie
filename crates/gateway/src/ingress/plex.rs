//! Session props and `close` between a session's processes (PLEX 1.0 §9), to
//! the cluster policy and every worker's worker policy.

use std::sync::atomic::{AtomicU64, Ordering};

use axum::Json;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use client::Props;
use fabric::control::{BudgetDirective, BudgetDirectives, BudgetScope, BudgetTarget};
use serde::Deserialize;
use serde_json::json;

static LOCAL_BUDGET_VERSION: AtomicU64 = AtomicU64::new(1_000_000);

#[derive(Debug, Deserialize)]
pub struct LocalBudgetRequest {
    pub worker: Option<String>,
    pub shard: Option<u32>,
    pub device_bytes: Option<u64>,
    pub yield_ratio: f32,
    #[serde(default)]
    pub lease_ms: u64,
}

/// Applies a live local/node memory budget override to every
/// worker linked to this gateway via `WorkerControl::memory_budgets`.
pub async fn memory_budget(
    State(state): State<GatewayState>,
    Json(req): Json<LocalBudgetRequest>,
) -> Response {
    if !req.yield_ratio.is_finite() || !(0.0..=1.0).contains(&req.yield_ratio) {
        return refused("`yield_ratio` must be within 0.0..=1.0".into());
    }
    let version = LOCAL_BUDGET_VERSION.fetch_add(1, Ordering::AcqRel);
    let directive = BudgetDirective {
        device_bytes: req.device_bytes,
        yield_ratio: req.yield_ratio,
        lease_ms: if req.lease_ms == 0 {
            60_000
        } else {
            req.lease_ms
        },
    };
    let (rows, default) = match (req.worker, req.shard) {
        (Some(worker), Some(shard)) => (
            vec![(
                BudgetTarget {
                    worker,
                    scope: BudgetScope::Shard(shard),
                },
                directive,
            )],
            None,
        ),
        (Some(worker), None) => (
            vec![(
                BudgetTarget {
                    worker,
                    scope: BudgetScope::All,
                },
                directive,
            )],
            None,
        ),
        (None, _) => (Vec::new(), Some(directive)),
    };
    let directives = BudgetDirectives {
        version,
        rows,
        default,
    };
    let calls = state.workers.clients().into_iter().map(|client| {
        let directives = directives.clone();
        async move {
            let _ = client
                .memory_budgets(tarpc::context::current(), directives)
                .await;
        }
    });
    futures::future::join_all(calls).await;
    Json(json!({"ok": true, "version": version})).into_response()
}

use crate::GatewayState;
use crate::ingress::serve::tenant;

pub async fn session_props(
    State(state): State<GatewayState>,
    Path(session): Path<String>,
    headers: HeaderMap,
    Json(changes): Json<Props>,
) -> Response {
    if let Err(why) = check(&session, &changes) {
        return refused(why);
    }
    let id = format!("{}/{session}", tenant(&headers));
    let text = serde_json::to_string(&changes).unwrap_or_default();
    state.router.session_props(id.clone(), changes);
    fan_out(&state, id, Some(text)).await;
    Json(json!({"ok": true})).into_response()
}

pub async fn session_close(
    State(state): State<GatewayState>,
    Path(session): Path<String>,
    headers: HeaderMap,
) -> Response {
    if let Err(why) = client::props::check_session(Some(&session)) {
        return refused(why);
    }
    let id = format!("{}/{session}", tenant(&headers));
    state.router.session_closed(id.clone());
    fan_out(&state, id, None).await;
    Json(json!({"ok": true})).into_response()
}

fn check(session: &str, changes: &Props) -> Result<(), String> {
    client::props::check_session(Some(session))?;
    client::props::from_client(&mut changes.clone())?;
    if let Some(name) = changes
        .keys()
        .find(|n| n.starts_with(client::props::CLUSTER_PREFIX))
    {
        return Err(format!("`{name}` is the cluster policy's to set"));
    }
    Ok(())
}

async fn fan_out(state: &GatewayState, session: String, changes: Option<String>) {
    let calls = state.workers.clients().into_iter().map(|client| {
        let (session, changes) = (session.clone(), changes.clone());
        async move {
            let _ = client
                .plex_session(tarpc::context::current(), session, changes)
                .await;
        }
    });
    futures::future::join_all(calls).await;
}

/// A refusal in the shape these endpoints answer in: `{"ok": false,
/// "error": why}`, as a success is `{"ok": true}`.
fn refused(why: String) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({"ok": false, "error": why})),
    )
        .into_response()
}
