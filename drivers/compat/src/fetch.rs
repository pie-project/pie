//! The pictures and clips a request names by URL, fetched over `wasi:http`: http(s)
//! only, at most [`LIMIT`] bytes, the whole fetch bounded by [`DEADLINE`].
//! A fetch that fails, or answers other than 2xx, is the request's mistake.

use std::future::Future;
use std::pin::pin;
use std::task::Poll;

use inferlet::wasi::http::{client, types};
use inferlet::wit_bindgen::StreamResult;

use crate::request::ChatRequest;

/// The most bytes a fetched picture may hold.
pub const LIMIT: usize = 20 << 20;
/// The whole fetch, its body read included, in nanoseconds.
pub const DEADLINE: u64 = 60_000_000_000;
/// The host's own timeouts on the connection: to connect, to the first byte,
/// between bytes.
const CONNECT: u64 = 10_000_000_000;
const FIRST_BYTE: u64 = 30_000_000_000;
const BETWEEN_BYTES: u64 = 30_000_000_000;

/// An http(s) URL split as a request states it.
#[derive(Debug, PartialEq, Eq)]
pub struct Target {
    pub https: bool,
    pub authority: String,
    /// The path and query, `/` where the URL has none; the fragment dropped.
    pub path: String,
}

/// Whether `url` is one [`get`] fetches: `http://` or `https://`.
pub fn is_remote(url: &str) -> bool {
    let starts = |scheme: &str| {
        url.get(..scheme.len())
            .is_some_and(|s| s.eq_ignore_ascii_case(scheme))
    };
    starts("https://") || starts("http://")
}

/// `url` split; an error where it is no http(s) URL with a host.
pub fn target(url: &str) -> Result<Target, String> {
    let (https, rest) = match url.split_once("://") {
        Some((scheme, rest)) if scheme.eq_ignore_ascii_case("https") => (true, rest),
        Some((scheme, rest)) if scheme.eq_ignore_ascii_case("http") => (false, rest),
        _ => return Err(format!("`{url}` is no http(s) URL")),
    };
    let rest = rest.split_once('#').map_or(rest, |(head, _)| head);
    let at = rest.find(['/', '?']).unwrap_or(rest.len());
    let (authority, path) = rest.split_at(at);
    if authority.is_empty() {
        return Err(format!("`{url}` names no host"));
    }
    if authority.contains('@') {
        return Err(format!("`{url}` carries credentials"));
    }
    let path = match path.strip_prefix('?') {
        Some(_) => format!("/{path}"),
        None if path.is_empty() => "/".into(),
        None => path.into(),
    };
    Ok(Target {
        https,
        authority: authority.into(),
        path,
    })
}

/// Every message's pictures and clips named by URL, fetched into its
/// [`crate::Message::images`] and [`crate::Message::clips`].
pub async fn media(req: &mut ChatRequest) -> Result<(), String> {
    for message in &mut req.messages {
        for (image, url) in std::mem::take(&mut message.remote) {
            message.images[image] = get(&url).await?;
        }
        for (clip, url) in std::mem::take(&mut message.remote_clips) {
            message.clips[clip] = get(&url).await?;
        }
    }
    Ok(())
}

/// The body `url` answers with.
pub async fn get(url: &str) -> Result<Vec<u8>, String> {
    let target = target(url)?;
    let deadline = inferlet::wasi::clocks::monotonic_clock::wait_for(DEADLINE);
    match race(fetch(&target), deadline).await {
        Some(got) => got.map_err(|why| format!("fetching `{url}`: {why}")),
        None => Err(format!(
            "fetching `{url}` took over {}s",
            DEADLINE / 1_000_000_000
        )),
    }
}

async fn fetch(target: &Target) -> Result<Vec<u8>, String> {
    let options = types::RequestOptions::new();
    // A host that keeps none of these refuses them; the deadline still holds.
    _ = options.set_connect_timeout(Some(CONNECT));
    _ = options.set_first_byte_timeout(Some(FIRST_BYTE));
    _ = options.set_between_bytes_timeout(Some(BETWEEN_BYTES));
    let (no_trailers, trailers) =
        inferlet::wit_future::new::<Result<Option<types::Trailers>, types::ErrorCode>>(|| Ok(None));
    let (request, _sent) = types::Request::new(types::Fields::new(), None, trailers, Some(options));
    // Dropped, it sends its default: no body, no trailers.
    drop(no_trailers);
    let scheme = if target.https {
        types::Scheme::Https
    } else {
        types::Scheme::Http
    };
    request
        .set_scheme(Some(&scheme))
        .and_then(|()| request.set_authority(Some(target.authority.as_str())))
        .and_then(|()| request.set_path_with_query(Some(target.path.as_str())))
        .map_err(|()| "not a URL a request can name".to_string())?;
    let response = client::send(request).await.map_err(|e| format!("{e:?}"))?;
    let status = response.get_status_code();
    if !(200..300).contains(&status) {
        return Err(format!("answered {status}"));
    }
    let length = response.get_headers().get("content-length");
    if let Some(n) = length
        .first()
        .and_then(|v| std::str::from_utf8(v).ok())
        .and_then(|v| v.trim().parse::<u64>().ok())
        && n > LIMIT as u64
    {
        return Err(format!("{n} bytes, past the {LIMIT}-byte limit"));
    }
    let (_done, done) = inferlet::wit_future::new::<Result<(), types::ErrorCode>>(|| Ok(()));
    let (mut body, ended) = types::Response::consume_body(response, done);
    let mut bytes = Vec::new();
    loop {
        let (result, chunk) = body.read(Vec::with_capacity(64 << 10)).await;
        bytes.extend_from_slice(&chunk);
        if bytes.len() > LIMIT {
            return Err(format!("past the {LIMIT}-byte limit"));
        }
        if !matches!(result, StreamResult::Complete(_)) {
            break;
        }
    }
    drop(body);
    ended.await.map_err(|e| format!("{e:?}"))?;
    Ok(bytes)
}

/// `work`'s output, or None where `deadline` comes first.
async fn race<T>(work: impl Future<Output = T>, deadline: impl Future<Output = ()>) -> Option<T> {
    let (mut work, mut deadline) = (pin!(work), pin!(deadline));
    std::future::poll_fn(|cx| {
        if let Poll::Ready(out) = work.as_mut().poll(cx) {
            return Poll::Ready(Some(out));
        }
        deadline.as_mut().poll(cx).map(|()| None)
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_http_url_splits_and_another_scheme_is_refused() {
        assert_eq!(
            target("HTTPS://example.com:8443/a/b.png?x=1#frag").unwrap(),
            Target {
                https: true,
                authority: "example.com:8443".into(),
                path: "/a/b.png?x=1".into(),
            }
        );
        let bare = target("http://example.com").unwrap();
        assert_eq!((bare.https, bare.path.as_str()), (false, "/"));
        assert_eq!(target("http://example.com?q").unwrap().path, "/?q");
        assert!(target("gs://bucket/a.png").is_err());
        assert!(target("https:///a.png").is_err());
        assert!(target("https://user:pw@example.com/").is_err());
        assert!(is_remote("Https://example.com/a.png"));
        assert!(!is_remote("data:image/png;base64,aGk="));
    }
}
