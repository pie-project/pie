pub mod compat;
pub mod http;
pub mod identity;
pub mod plex;
pub mod ws;

use axum::{
    Router,
    extract::{Request, State},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};

use crate::GatewayState;

pub fn router(state: GatewayState, token: Option<blake3::Hash>) -> Router {
    let router = Router::new()
        .route("/v1/generate", post(http::generate)) // REST + SSE, one-shot
        .route("/v1/ws", get(ws::ws)) // WebSocket, multi-turn
        .route("/v1/models", get(compat::models))
        .route(
            "/v1/policy/sessions/{session}/hints",
            post(plex::session_props),
        )
        .route(
            "/v1/policy/sessions/{session}/close",
            post(plex::session_close),
        )
        .route("/v1/policy/memory-budget", post(plex::memory_budget));
    // The API-compatible routes: each a relay to one built-in inferlet.
    let router = compat::ROUTES
        .iter()
        .fold(router, |router, (path, inferlet)| {
            router.route(path, compat::route(inferlet))
        })
        .with_state(state);
    match token {
        Some(token) => router.route_layer(middleware::from_fn_with_state(token, authorized)),
        None => router,
    }
}

async fn authorized(State(token): State<blake3::Hash>, request: Request, next: Next) -> Response {
    let given = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|value| value.as_bytes().strip_prefix(b"Bearer "));
    if given.is_some_and(|given| blake3::hash(given) == token) {
        return next.run(request).await;
    }
    StatusCode::UNAUTHORIZED.into_response()
}
