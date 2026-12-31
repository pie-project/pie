//! Requests a driver makes itself, over `wasi:http`. The pictures and
//! clips a request names by URL are fetched ([`get`]): http(s) only, at most [`LIMIT`] bytes,
//! the whole fetch bounded by [`DEADLINE`]. A fetch that fails, or answers
//! other than 2xx, is the request's mistake. Another route is asked with a
//! body and read as its answer comes ([`post`]).

use std::future::Future;
use std::pin::pin;
use std::task::Poll;

use inferlet::wasi::http::{client, types};
use inferlet::wit_bindgen::{FutureReader, FutureWriter, StreamReader, StreamResult};

use crate::request::ChatRequest;

/// The most bytes a fetched picture may hold.
pub const LIMIT: usize = 20 << 20;
/// The most a fetched video may, about what a request's body holds of one.
pub const VIDEO_LIMIT: usize = 64 << 20;
/// The whole fetch, its body read included, in nanoseconds.
pub const DEADLINE: u64 = 60_000_000_000;
/// The host's own timeouts on the connection: to connect, and to the first
/// byte and between two.
const CONNECT: u64 = 10_000_000_000;
const FIRST_BYTE: u64 = 30_000_000_000;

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
            message.images[image] = get(&url).await?.into();
        }
        for (clip, url) in std::mem::take(&mut message.remote_clips) {
            message.clips[clip] = get(&url).await?;
        }
        for (video, url) in std::mem::take(&mut message.remote_videos) {
            message.videos[video].bytes = get_within(&url, VIDEO_LIMIT).await?;
        }
    }
    Ok(())
}

/// The body `url` answers with.
pub async fn get(url: &str) -> Result<Vec<u8>, String> {
    get_within(url, LIMIT).await
}

/// The body `url` answers with, of at most `limit` bytes.
async fn get_within(url: &str, limit: usize) -> Result<Vec<u8>, String> {
    let target = target(url)?;
    let deadline = inferlet::wasi::clocks::monotonic_clock::wait_for(DEADLINE);
    match race(fetch(&target, limit), deadline).await {
        Some(got) => got.map_err(|why| format!("fetching `{url}`: {why}")),
        None => Err(format!(
            "fetching `{url}` took over {}s",
            DEADLINE / 1_000_000_000
        )),
    }
}

/// What says a request was sent: held while its answer is read, since the
/// host ends a request whose sending no one waits for.
type Sent = FutureReader<Result<(), types::ErrorCode>>;

/// A request to `target` with `headers`, its body `contents`, the host
/// waiting `quiet` nanoseconds for the first byte and between two.
fn request(
    target: &Target,
    headers: types::Fields,
    contents: Option<StreamReader<u8>>,
    quiet: u64,
) -> Result<(types::Request, Sent), String> {
    let options = types::RequestOptions::new();
    // A host that keeps none of these refuses them; a deadline still holds.
    _ = options.set_connect_timeout(Some(CONNECT));
    _ = options.set_first_byte_timeout(Some(quiet));
    _ = options.set_between_bytes_timeout(Some(quiet));
    let (no_trailers, trailers) =
        inferlet::wit_future::new::<Result<Option<types::Trailers>, types::ErrorCode>>(|| Ok(None));
    let (request, sent) = types::Request::new(headers, contents, trailers, Some(options));
    // Dropped, it sends its default: no trailers.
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
    Ok((request, sent))
}

/// The nanoseconds another route may be silent.
const SILENCE: u64 = 120_000_000_000;

/// Another route's answer, as it comes. Dropped, the request ends.
pub struct Answer {
    pub status: u16,
    body: StreamReader<u8>,
    ended: Option<FutureReader<Result<Option<types::Trailers>, types::ErrorCode>>>,
    /// Held while the body is read: gone, the host takes it for refused.
    _read: FutureWriter<Result<(), types::ErrorCode>>,
    _sent: Sent,
}

impl Answer {
    /// The next of its bytes; none where it has ended.
    ///
    /// # Errors
    /// It broke off.
    pub async fn next(&mut self) -> Result<Option<Vec<u8>>, String> {
        while let Some(ended) = self.ended.take() {
            let (result, chunk) = self.body.read(Vec::with_capacity(64 << 10)).await;
            if matches!(result, StreamResult::Complete(_)) {
                self.ended = Some(ended);
                if !chunk.is_empty() {
                    return Ok(Some(chunk));
                }
                continue;
            }
            ended.await.map_err(|e| format!("it broke off: {e:?}"))?;
            return Ok((!chunk.is_empty()).then_some(chunk));
        }
        Ok(None)
    }

    /// What is left of it, as text, at most `most` bytes.
    pub async fn text(mut self, most: usize) -> String {
        let mut bytes = Vec::new();
        while let Ok(Some(chunk)) = self.next().await {
            bytes.extend(chunk);
            if bytes.len() >= most {
                bytes.truncate(most);
                break;
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// The answer of `url` to `body`, a JSON object sent with `headers`, a part
/// of it made as the one before has gone.
///
/// # Errors
/// It is no URL, or did not answer.
pub async fn post(
    url: &str,
    headers: &[(&str, &str)],
    body: impl Iterator<Item = Vec<u8>>,
) -> Result<Answer, String> {
    let target = target(url)?;
    let fields = types::Fields::new();
    let json = [("content-type", "application/json")];
    for (name, value) in json.iter().chain(headers) {
        (fields.append(name, value.as_bytes()))
            .map_err(|e| format!("the header `{name}`: {e:?}"))?;
    }
    let (mut writer, reader) = inferlet::wit_stream::new::<u8>();
    let (request, sent) = request(&target, fields, Some(reader), SILENCE)?;
    request
        .set_method(&types::Method::Post)
        .map_err(|()| "the host sends no POST".to_string())?;
    let sending = async move {
        for part in body {
            // What is left unsent, the other side did not want.
            if !writer.write_all(part).await.is_empty() {
                break;
            }
        }
        drop(writer);
    };
    let (response, ()) = futures::join!(client::send(request), sending);
    let response = response.map_err(|e| format!("`{url}` did not answer: {e:?}"))?;
    let status = response.get_status_code();
    let (read, done) = inferlet::wit_future::new::<Result<(), types::ErrorCode>>(|| Ok(()));
    let (body, ended) = types::Response::consume_body(response, done);
    Ok(Answer {
        status,
        body,
        ended: Some(ended),
        _read: read,
        _sent: sent,
    })
}

async fn fetch(target: &Target, limit: usize) -> Result<Vec<u8>, String> {
    let (request, _sent) = request(target, types::Fields::new(), None, FIRST_BYTE)?;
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
        && n > limit as u64
    {
        return Err(format!("{n} bytes, past the {limit}-byte limit"));
    }
    let (_done, done) = inferlet::wit_future::new::<Result<(), types::ErrorCode>>(|| Ok(()));
    let (mut body, ended) = types::Response::consume_body(response, done);
    let mut bytes = Vec::new();
    loop {
        let (result, chunk) = body.read(Vec::with_capacity(64 << 10)).await;
        bytes.extend_from_slice(&chunk);
        if bytes.len() > limit {
            return Err(format!("past the {limit}-byte limit"));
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
