pub mod compat;
pub mod http;
pub mod identity;
mod multipart;
pub mod plex;
pub mod ws;

use axum::{
    Router,
    extract::DefaultBodyLimit,
    routing::{any, get, post},
};

use crate::GatewayState;
use crate::worker::MAX_CLIENT_FRAME_BYTES;

pub fn router(state: GatewayState) -> Router {
    Router::new()
        .route("/v1/generate", post(http::generate)) // REST + SSE, one-shot
        .route("/v1/ws", get(ws::ws)) // WebSocket, multi-turn
        .route("/v1/models", get(compat::models))
        .route("/v1/models/{*id}", get(compat::model))
        .route(
            "/v1/policy/sessions/{session}/hints",
            post(plex::session_props),
        )
        .route(
            "/v1/policy/sessions/{session}/close",
            post(plex::session_close),
        )
        .route("/v1/policy/memory-budget", post(plex::memory_budget))
        // Every other path, of any method: the request relayed to the driver
        // of the model it names, which answers the paths it serves.
        .route("/v1/{*path}", any(compat::relay_request))
        .route("/v1beta/{*path}", any(compat::relay_request))
        // A request is as large here as over the socket.
        .layer(DefaultBodyLimit::max(MAX_CLIENT_FRAME_BYTES))
        .with_state(state)
}
