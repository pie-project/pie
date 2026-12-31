//! The relay: every path outside `/_pie/*`, of any method, goes as it came to
//! the driver mounted at that path's longest route prefix on a worker serving
//! the model the request names, and the driver's response comes back as it
//! sent it.
//!
//! The gateway reads no API here: it picks the request's model
//! ([`crate::route::model`]) and relays the rest untouched. The request
//! crosses as a
//! [`ClientMessage::Serve`]: method, path, query, headers (less the
//! connection's own and credentials, [`UNFORWARDED`]) and the body: inline up
//! to [`ServeBody::INLINE_MAX`], past it by reference to the copy the gateway
//! holds at `/_pie/blobs/{hash}` until the response's head comes back.
//! The answer is a [`ServerMessage::ServeHead`] (the status and headers),
//! the body's [`ServerMessage::ServeChunk`]s, then
//! [`ServerMessage::ServeEnd`]; a [`ServerMessage::ServeAbort`] cuts the
//! connection, so a body cut short is never taken for a whole one. A request
//! no route takes is a 404, one of a method no driver serves a 405, and one
//! whose body is past [`GatewayState::max_upload`] a 413.
//!
//! A body that states no length, unless it is JSON, and a WebSocket's
//! messages cross as they come ([`super::stream`]).
//!
//! A request whose worker is lost before its head is sent runs again; once
//! the client has the head it is not.
//!
//! These paths carry no authentication of their own: a request runs as the
//! tenant of the identity its edge verified (`x-pie-identity`), else as
//! tenant `default`. Hints (props,
//! to the runtime) come from `x-plex-hint-<name>` headers (JSON if it
//! parses); `x-plex-session` names the session; `x-pie-model` names the
//! model.

use axum::{
    body::{Body, Bytes},
    extract::{FromRequestParts, Request, State, ws::WebSocketUpgrade},
    http::{HeaderMap, HeaderName, HeaderValue, StatusCode, Uri, header},
    response::{IntoResponse, Response},
};
use bytes::BytesMut;
use client::{ClientMessage, Props, ServeBody, ServerMessage};
use fabric::gateway::{Priority, Tokens};
use futures::StreamExt;
use ids::TenantId;
use serde_json::Value;
use tokio::time::{Duration, Instant};

use crate::GatewayState;
use crate::blob::Staged;
use crate::ingress::identity::REQUEST_ID_HEADER;
use crate::ingress::stream;
use crate::route::model::{self, Asked, Unrouted};
use crate::session::{Identity, SessionError, SessionHandle, TokenRx, TurnInput};

const PROP_HEADER_PREFIX: &str = "x-plex-hint-";
const SESSION_HEADER: &str = "x-plex-session";

/// The correlation id of a relayed request: one per turn.
const CORR: u32 = 1;

/// Headers no driver is handed: the connection's own, the body's length
/// (the body crosses whole), credentials (these paths carry no
/// authentication, and a driver has no use for a client's keys), and the
/// gateway's own `x-plex-*`, which it reads itself.
const UNFORWARDED: &[&str] = &[
    "authorization",
    "proxy-authorization",
    "cookie",
    "x-api-key",
    "api-key",
    "x-goog-api-key",
    "host",
    "connection",
    "keep-alive",
    "transfer-encoding",
    "te",
    "trailer",
    "upgrade",
    "content-length",
];

/// The most bytes of headers a driver is handed: past it, the rest are left.
const FORWARDED_BYTES: usize = 16 * 1024;

/// Response headers the gateway sets itself: the connection's own.
const UNRETURNED: &[&str] = &[
    "connection",
    "keep-alive",
    "transfer-encoding",
    "te",
    "trailer",
    "upgrade",
    "content-length",
];

/// The tenant a request runs as: its verified identity's, else `default`.
pub fn tenant(headers: &HeaderMap) -> String {
    identity(headers).tenant.0
}

/// Who a request is: the identity its edge verified, else user `http` of
/// tenant `default`.
fn identity(headers: &HeaderMap) -> Identity {
    crate::ingress::identity::extract(headers).unwrap_or_else(|_| Identity {
        tenant: TenantId("default".to_string()),
        user: "http".to_string(),
        client_ip: None,
        request_id: headers
            .get(REQUEST_ID_HEADER)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
            .filter(|s| !s.is_empty()),
    })
}

/// The hints the request's `x-plex-hint-*` headers state.
fn props(headers: &HeaderMap) -> Props {
    let mut props = Props::new();
    for (name, value) in headers {
        let (Some(name), Ok(value)) = (
            name.as_str().strip_prefix(PROP_HEADER_PREFIX),
            value.to_str(),
        ) else {
            continue;
        };
        let value =
            serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.to_string()));
        props.insert(name.to_string(), value);
    }
    props
}

/// The request's headers as a driver reads them: lowercased names, values
/// that are text; none of [`UNFORWARDED`] or `x-plex-*`, and at most
/// [`FORWARDED_BYTES`] of them.
fn forwarded(headers: &HeaderMap) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut bytes = 0;
    for (name, value) in headers {
        let name = name.as_str();
        if UNFORWARDED.contains(&name) || name.starts_with("x-plex-") {
            continue;
        }
        let Ok(value) = value.to_str() else {
            continue;
        };
        bytes += name.len() + value.len();
        if bytes > FORWARDED_BYTES {
            break;
        }
        out.push((name.to_string(), value.to_string()));
    }
    out
}

/// The most bytes of a failed answer's body its log line carries.
const LOGGED_BYTES: usize = 2 * 1024;

/// Logs a request that failed by the server's own fault, which its client
/// alone would see otherwise.
fn log_fault(path: &str, status: u16, why: &[u8]) {
    let why = String::from_utf8_lossy(&why[..why.len().min(LOGGED_BYTES)]);
    tracing::error!(path, status, %why, "a request failed");
}

/// A response of the gateway's own: `status`, with `message` as text.
fn said(status: StatusCode, message: impl Into<String>) -> Response {
    let mut message = message.into();
    message.push('\n');
    (
        status,
        [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
        message,
    )
        .into_response()
}

/// How long a client goes on sending a body already refused: one that reads
/// no answer before it has sent the whole is told why all the same.
const REFUSED_READ: Duration = Duration::from_secs(60);

/// A request's body, or the status and the reason it is refused by: a 413 past
/// `max` bytes.
async fn whole(headers: &HeaderMap, body: Body, max: usize) -> Result<Bytes, (StatusCode, String)> {
    let refused = || {
        let why = format!(
            "the request's body is past the {max} bytes this server takes \
             (`[server] max_upload`)"
        );
        (StatusCode::PAYLOAD_TOO_LARGE, why)
    };
    let stated = (headers.get(header::CONTENT_LENGTH))
        .and_then(|v| v.to_str().ok()?.parse::<u64>().ok())
        .unwrap_or(0);
    let mut past = stated > max as u64;
    // (one that asks first sends nothing it is not told to)
    if past && headers.contains_key(header::EXPECT) {
        return Err(refused());
    }
    let mut held = BytesMut::with_capacity(if past { 0 } else { stated as usize });
    let mut parts = body.into_data_stream();
    let until = Instant::now() + REFUSED_READ;
    loop {
        let part = match past {
            false => parts.next().await,
            true => match tokio::time::timeout_at(until, parts.next()).await {
                Ok(part) => part,
                Err(_) => break,
            },
        };
        match part {
            Some(Ok(part)) if !past && held.len() + part.len() <= max => {
                held.extend_from_slice(&part);
            }
            Some(Ok(_)) => {
                past = true;
                held = BytesMut::new();
            }
            Some(Err(why)) if !past => {
                let why = format!("the request's body did not come whole: {why}");
                return Err((StatusCode::BAD_REQUEST, why));
            }
            Some(Err(_)) | None => break,
        }
    }
    if past {
        return Err(refused());
    }
    Ok(held.freeze())
}

/// The handler of every path outside `/_pie/*`, of any method.
pub async fn relay(State(state): State<GatewayState>, request: Request) -> Response {
    let (mut parts, body) = request.into_parts();
    let upgrade = match stream::wants_websocket(&parts.headers) {
        false => None,
        true => match WebSocketUpgrade::from_request_parts(&mut parts, &state).await {
            Ok(upgrade) => Some(upgrade),
            Err(why) => return why.into_response(),
        },
    };
    let (method, uri, headers) = (
        parts.method.clone(),
        parts.uri.clone(),
        parts.headers.clone(),
    );
    if client::route::is_reserved(uri.path()) {
        return unknown(uri).await;
    }
    if !client::route::METHODS.contains(&method.as_str()) {
        return said(
            StatusCode::METHOD_NOT_ALLOWED,
            format!("a driver serves no `{method}` request"),
        );
    }
    // A stated identity is read before a socket opens, never guessed.
    if upgrade.is_some()
        && headers.contains_key(crate::ingress::identity::IDENTITY_HEADER)
        && let Err(why) = crate::ingress::identity::extract(&headers)
    {
        return said(StatusCode::UNAUTHORIZED, format!("identity: {why}"));
    }
    let (body, open) = if upgrade.is_some() {
        (Bytes::new(), None)
    } else if stream::is_open(&headers, &body) {
        (Bytes::new(), Some(body))
    } else {
        match whole(&headers, body, state.max_upload).await {
            Ok(body) => (body, None),
            Err((status, why)) => return said(status, why),
        }
    };
    let asked = Asked {
        path: uri.path(),
        header: headers
            .get(model::MODEL_HEADER)
            .and_then(|v| v.to_str().ok()),
        content_type: headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        body: &body,
    };
    let want_model = match state.routing.pick_model(asked) {
        Ok(want_model) => want_model,
        Err(why @ Unrouted::NoPool { .. }) => return said(StatusCode::NOT_FOUND, why.to_string()),
        Err(why) => return said(StatusCode::BAD_REQUEST, why.to_string()),
    };
    // A body past the inline limit crosses by reference, held here for as
    // long as the exchange lasts.
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/octet-stream")
        .to_string();
    let streams = upgrade.is_some() || open.is_some();
    let staged = if streams {
        None
    } else {
        Some(state.blobs.stage(content_type, body))
    };
    let (body, blobs, lease) = match staged {
        None => {
            let body = ServeBody::Open {
                websocket: upgrade.is_some(),
                id: 0,
            };
            (body, Vec::new(), None)
        }
        Some(staged) => match staged {
            Staged::Inline(bytes) => (ServeBody::inline(bytes.to_vec()), Vec::new(), None),
            Staged::Held(lease) => {
                let reference = lease.reference().clone();
                let body = ServeBody::Blob {
                    hash: reference.hash.clone(),
                    size: reference.size,
                };
                (body, vec![reference], Some(lease))
            }
        },
    };
    let turn = TurnInput {
        message: ClientMessage::Serve {
            corr_id: CORR,
            method: method.as_str().to_string(),
            path: uri.path().to_string(),
            query: uri.query().unwrap_or_default().to_string(),
            headers: forwarded(&headers),
            body,
            props: props(&headers),
            session: headers
                .get(SESSION_HEADER)
                .and_then(|v| v.to_str().ok())
                .map(str::to_string),
            cluster_props: Props::default(),
            executors: Vec::new(),
        },
        blobs,
        priority: Priority::Normal,
        resume: None,
        want_model,
    };
    // A turn whose worker is lost before it sent its head runs again,
    // elsewhere, in the session; one lost after is cut short.
    let (handle, mut rx) = match state.sessions.create(identity(&headers), turn).await {
        Ok(pair) => pair,
        Err(e @ SessionError::Launch(_)) => return said(StatusCode::BAD_GATEWAY, e.to_string()),
        Err(e @ SessionError::Refused(_)) => {
            return said(StatusCode::TOO_MANY_REQUESTS, e.to_string());
        }
        Err(e) => return said(StatusCode::SERVICE_UNAVAILABLE, format!("admission: {e}")),
    };
    let fed = open
        .zip(handle.feeder())
        .map(|(body, feeder)| stream::Fed::start(body, feeder));
    // The head decides the response.
    let failed = |why: String| {
        log_fault(uri.path(), StatusCode::BAD_GATEWAY.as_u16(), why.as_bytes());
        said(StatusCode::BAD_GATEWAY, why)
    };
    loop {
        match rx.recv().await {
            Some(Tokens::Chunk(ServerMessage::ServeHead {
                status, headers, ..
            })) => {
                // The worker read the body as it admitted the request, and a
                // request with its head out never runs again: the held copy
                // has no reader left.
                drop(lease);
                if let Some(upgrade) = upgrade
                    && status == StatusCode::SWITCHING_PROTOCOLS.as_u16()
                {
                    return stream::socket(upgrade, &headers, handle, rx, state.beat);
                }
                return streamed(uri.path(), status, &headers, (handle, fed), rx);
            }
            Some(Tokens::Chunk(ServerMessage::Response {
                ok: false, result, ..
            })) => return failed(result),
            Some(Tokens::Chunk(ServerMessage::ServeAbort { reason, .. })) => {
                return if rx.lost() {
                    said(StatusCode::SERVICE_UNAVAILABLE, reason)
                } else {
                    failed(reason)
                };
            }
            Some(Tokens::Chunk(_)) => {}
            Some(Tokens::Eos) => {
                return failed("the driver ended without answering".to_string());
            }
            None => {
                return match fed.as_ref().and_then(stream::Fed::why) {
                    Some(why) => said(StatusCode::REQUEST_TIMEOUT, why),
                    None => said(
                        StatusCode::SERVICE_UNAVAILABLE,
                        crate::session::LOST_AFTER_OUTPUT,
                    ),
                };
            }
        }
    }
}

/// The response whose head is `status` and `headers`, its body the chunks
/// `rx` brings. The turn lives as long as the body does: a client that goes
/// away drops it, which cancels the turn. A 500's first chunk, the driver's
/// word for what failed, is logged.
fn streamed(
    path: &str,
    status: u16,
    headers: &[(String, String)],
    held: (SessionHandle, Option<stream::Fed>),
    rx: TokenRx,
) -> Response {
    let fault = (status == 500).then(|| path.to_string());
    let body = futures::stream::unfold(Some((rx, held, fault)), |state| async move {
        let (mut rx, held, mut fault) = state?;
        loop {
            match rx.recv().await {
                Some(Tokens::Chunk(ServerMessage::ServeChunk { data, .. })) => {
                    if let Some(path) = fault.take() {
                        log_fault(&path, 500, &data);
                    }
                    let next = Some((rx, held, fault));
                    return Some((Ok::<_, std::io::Error>(Bytes::from(data)), next));
                }
                Some(Tokens::Chunk(ServerMessage::ServeEnd { .. })) => return None,
                Some(Tokens::Chunk(ServerMessage::ServeAbort { reason, .. })) => {
                    return Some((Err(std::io::Error::other(reason)), None));
                }
                Some(Tokens::Chunk(_)) => {}
                Some(Tokens::Eos) | None => {
                    let why = "the response was cut short: its worker ended the turn";
                    return Some((Err(std::io::Error::other(why)), None));
                }
            }
        }
    });
    let mut response = Response::new(Body::from_stream(body));
    *response.status_mut() =
        StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let out = response.headers_mut();
    for (name, value) in headers {
        let (Ok(name), Ok(value)) = (
            HeaderName::try_from(name.as_str()),
            HeaderValue::try_from(value.as_str()),
        ) else {
            continue;
        };
        if !UNRETURNED.contains(&name.as_str()) {
            out.append(name, value);
        }
    }
    response
}

/// A `/_pie/*` path the gateway serves nothing at.
pub async fn unknown(uri: Uri) -> Response {
    said(
        StatusCode::NOT_FOUND,
        format!("the gateway serves nothing at `{}`", uri.path()),
    )
}

/// `/_pie/health`: ready once a request can reach a worker. 503 until a
/// healthy worker is linked to this gateway, 200 after; the body names the
/// pools a request can reach and the path prefixes each mounts, as
/// `{"status": "ok", "pools": {"<model>": ["/", ...]}}` (`"waiting"` and no
/// pools before).
pub async fn health(State(state): State<GatewayState>) -> Response {
    let pools = state.routing.routable_pools();
    let (status, word) = if pools.is_empty() {
        (StatusCode::SERVICE_UNAVAILABLE, "waiting")
    } else {
        (StatusCode::OK, "ok")
    };
    (
        status,
        axum::Json(serde_json::json!({ "status": word, "pools": pools })),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for (name, value) in pairs {
            map.append(
                HeaderName::try_from(*name).unwrap(),
                HeaderValue::try_from(*value).unwrap(),
            );
        }
        map
    }

    #[test]
    fn a_driver_is_handed_no_credentials_and_no_gateway_header() {
        let given = headers(&[
            ("authorization", "Bearer sk"),
            ("x-api-key", "k"),
            ("content-type", "application/json"),
            ("content-length", "12"),
            ("x-plex-tenant", "acme"),
            ("x-api-version", "2023-06-01"),
        ]);
        assert_eq!(
            forwarded(&given),
            [
                ("content-type".to_string(), "application/json".to_string()),
                ("x-api-version".to_string(), "2023-06-01".to_string()),
            ]
        );
    }
}
