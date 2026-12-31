//! A request whose body is a stream: a WebSocket, or a body of no stated
//! length. Each part goes to the request's worker as it comes, and the next
//! is read off the connection only once the worker has room, so a driver
//! behind its client holds the client back. The driver decides a socket: a
//! response of status 101 opens it, any other refuses it.

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use axum::{
    body::{Body, HttpBody},
    extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade, close_code},
    http::{HeaderMap, header},
    response::Response,
};
use client::{BodyPart, ServerMessage};
use fabric::gateway::Tokens;
use futures::{SinkExt, StreamExt};
use tokio::time::Instant;

use crate::Beat;
use crate::session::{Feeder, SessionHandle, TokenRx};

/// How long a request whose body comes as a stream (a WebSocket, or a body of
/// no stated length) may pass nothing either way before it is ended.
const IDLE: Duration = Duration::from_secs(300);

/// The largest message a client may send over a socket.
const MESSAGE_MAX: usize = 16 << 20;
/// The most of a body one part carries.
const PART_MAX: usize = 1 << 20;
/// How long a client may take to read what it is sent.
const READ_WITHIN: Duration = Duration::from_secs(30);

/// Whether the request asks for a WebSocket.
pub fn wants_websocket(headers: &HeaderMap) -> bool {
    headers
        .get(header::UPGRADE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("websocket"))
}

/// Whether the body goes on as it comes: it states no length. One of JSON is
/// read whole all the same: it is of no use in part, and may name its model.
pub fn is_open(headers: &HeaderMap, body: &Body) -> bool {
    let json = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| {
            let media = v.split(';').next().unwrap_or(v).trim();
            media.eq_ignore_ascii_case("application/json")
        });
    !json && !headers.contains_key(header::CONTENT_LENGTH) && !body.is_end_stream()
}

/// A body on its way to its worker, for as long as this lives.
pub struct Fed {
    task: tokio::task::JoinHandle<()>,
    why: Arc<OnceLock<String>>,
}

impl Fed {
    pub fn start(body: Body, to: Feeder) -> Fed {
        let why = Arc::new(OnceLock::new());
        let said = why.clone();
        let task = tokio::spawn(async move {
            if let Err(cut) = feed(body, &to).await {
                let _ = said.set(cut);
                to.cut().await;
            }
        });
        Fed { task, why }
    }

    /// Why the body was cut short, where it was.
    pub fn why(&self) -> Option<String> {
        self.why.get().cloned()
    }
}

impl Drop for Fed {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn feed(body: Body, to: &Feeder) -> Result<(), String> {
    let mut body = body.into_data_stream();
    loop {
        let next = tokio::time::timeout(IDLE, body.next())
            .await
            .map_err(|_| idled())?;
        let Some(next) = next else {
            return to.feed(BodyPart::End).await;
        };
        let bytes = next.map_err(|why| format!("the request body was cut short: {why}"))?;
        for part in bytes.chunks(PART_MAX) {
            to.feed(BodyPart::Binary(part.to_vec().into())).await?;
        }
    }
}

fn idled() -> String {
    format!("idle: nothing passed for {} s", IDLE.as_secs())
}

/// Why a socket is ended whose client is not there.
pub fn unanswered(beat: Beat) -> String {
    format!(
        "the client answered no ping for {} s",
        beat.within.as_secs_f32()
    )
}

/// The socket a driver opened with a head of `headers`.
pub fn socket(
    upgrade: WebSocketUpgrade,
    headers: &[(String, String)],
    held: SessionHandle,
    rx: TokenRx,
    beat: Beat,
) -> Response {
    let protocols: Vec<String> = headers
        .iter()
        .filter(|(name, _)| name.eq_ignore_ascii_case("sec-websocket-protocol"))
        .map(|(_, value)| value.clone())
        .collect();
    upgrade
        .protocols(protocols)
        .max_message_size(MESSAGE_MAX)
        .max_frame_size(MESSAGE_MAX)
        .on_upgrade(move |socket| talk(socket, held, rx, beat))
}

/// Carries both ways until either side ends: the driver's end closes the
/// socket, and a client that goes, or answers no ping, ends the driver.
async fn talk(socket: WebSocket, held: SessionHandle, mut rx: TokenRx, beat: Beat) {
    let Some(to) = held.feeder() else { return };
    let (mut tx, mut from) = socket.split();
    let (passed, quiet) = tokio::sync::watch::channel(Instant::now());
    let hearing = async {
        loop {
            // (only while it is listened to: a driver behind its client holds
            // the client's pongs back too)
            let Ok(next) = tokio::time::timeout(beat.within, from.next()).await else {
                return Some((close_code::POLICY, unanswered(beat)));
            };
            let part = match next {
                Some(Ok(Message::Text(text))) => BodyPart::Text(text.as_str().to_string()),
                Some(Ok(Message::Binary(bytes))) => BodyPart::Binary(bytes.to_vec().into()),
                Some(Ok(Message::Close(_))) | None => return None,
                Some(Ok(_)) => continue,
                Some(Err(why)) => return Some((close_code::POLICY, why.to_string())),
            };
            passed.send_replace(Instant::now());
            if let Err(why) = to.feed(part).await {
                return Some((close_code::ERROR, why));
            }
        }
    };
    let saying = async {
        let mut ping = tokio::time::interval(beat.every);
        let mut whole = Vec::new();
        loop {
            let message = tokio::select! {
                next = rx.recv() => match next {
                    Some(Tokens::Chunk(ServerMessage::ServeChunk { data, text, more, .. })) => {
                        whole.extend(data);
                        if more {
                            continue;
                        }
                        let data = std::mem::take(&mut whole);
                        passed.send_replace(Instant::now());
                        match text {
                            true => match String::from_utf8(data) {
                                Ok(text) => Message::Text(text.into()),
                                Err(why) => return (close_code::ERROR, why.to_string()),
                            },
                            false => Message::Binary(data.into()),
                        }
                    }
                    Some(Tokens::Chunk(ServerMessage::ServeEnd { .. })) => {
                        return (close_code::NORMAL, String::new());
                    }
                    Some(Tokens::Chunk(ServerMessage::ServeAbort { reason, .. })) => {
                        return (close_code::ERROR, reason);
                    }
                    Some(Tokens::Chunk(_)) => continue,
                    Some(Tokens::Eos) | None => {
                        return (close_code::ERROR, "its worker ended the session".to_string());
                    }
                },
                _ = ping.tick() => {
                    if quiet.borrow().elapsed() >= IDLE {
                        return (close_code::POLICY, idled());
                    }
                    Message::Ping(Default::default())
                }
            };
            match tokio::time::timeout(READ_WITHIN, tx.send(message)).await {
                Ok(Ok(())) => {}
                Ok(Err(why)) => return (close_code::ERROR, why.to_string()),
                Err(_) => {
                    let why = format!("the client read nothing for {} s", READ_WITHIN.as_secs());
                    return (close_code::POLICY, why);
                }
            }
        }
    };
    let ended = tokio::select! {
        ended = hearing => ended,
        ended = saying => Some(ended),
    };
    held.close().await;
    if let Some((code, why)) = ended {
        // A close frame's reason is at most 123 bytes.
        let mut cut = why.len().min(123);
        while !why.is_char_boundary(cut) {
            cut -= 1;
        }
        let close = Message::Close(Some(CloseFrame {
            code,
            reason: why[..cut].into(),
        }));
        let _ = tokio::time::timeout(READ_WITHIN, tx.send(close)).await;
    }
}
