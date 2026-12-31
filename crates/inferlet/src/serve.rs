//! A driver's side of the HTTP API: the request its route hands it, and the
//! responses it builds (`#[inferlet::driver]`). The host owns a response; a
//! driver makes one only through these constructors.

pub use crate::pie::inferlet::blob::Blob;
pub use crate::pie::inferlet::serve::{Body, BodyStream, Message, Method, Request, Response};

/// A header list as the WIT states it.
pub type Headers = Vec<(String, String)>;

impl Request {
    /// The value of the header `name`, matched without regard to case.
    #[must_use]
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// The body's media type, without its parameters.
    #[must_use]
    pub fn content_type(&self) -> Option<&str> {
        self.header("content-type")
            .map(|v| v.split(';').next().unwrap_or(v).trim())
    }

    /// The whole body, copied into the guest.
    ///
    /// # Errors
    /// The body is past the largest a request may be.
    pub async fn bytes(&self) -> Result<Vec<u8>, Response> {
        let body = self.body.whole().await;
        Ok(body.map_err(|why| Response::text(413, &why))?.bytes())
    }

    /// The body read as JSON.
    ///
    /// # Errors
    /// The body is not JSON of the shape `T`.
    pub async fn json<T: serde::de::DeserializeOwned>(&self) -> Result<T, Response> {
        serde_json::from_slice(&self.bytes().await?).map_err(|why| {
            Response::text(
                400,
                &format!("the request body is not the JSON expected: {why}"),
            )
        })
    }

    /// The query's `name`, decoded, where the query states it.
    #[must_use]
    pub fn query_param(&self, name: &str) -> Option<String> {
        self.query.split('&').find_map(|pair| {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            (decode(k) == name).then(|| decode(v))
        })
    }
}

/// The byte a `%xx` escape's two digits spell, where both are hex digits:
/// read from the bytes, so a digit that is part of a wider character, or a
/// sign (`%+a`), spells none.
#[must_use]
pub fn hex_byte(high: u8, low: u8) -> Option<u8> {
    let digit = |d: u8| {
        d.is_ascii_hexdigit()
            .then(|| char::from(d).to_digit(16))
            .flatten()
    };
    u8::try_from(digit(high)? * 16 + digit(low)?).ok()
}

/// `text` with its `%xx` escapes and `+` decoded.
fn decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < bytes.len() => match hex_byte(bytes[i + 1], bytes[i + 2]) {
                Some(b) => {
                    out.push(b);
                    i += 2;
                }
                None => out.push(b'%'),
            },
            b => out.push(b),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

impl Response {
    /// `body` as JSON, with `status`.
    #[must_use]
    pub fn json<T: serde::Serialize + ?Sized>(status: u16, body: &T) -> Response {
        match serde_json::to_vec(body) {
            Ok(body) => Response::bytes(status, json_headers(), &body),
            Err(why) => Response::text(500, &format!("the response does not serialize: {why}")),
        }
    }

    /// `body` as plain text, with `status`.
    #[must_use]
    pub fn text(status: u16, body: &str) -> Response {
        Response::bytes(
            status,
            &[(
                "content-type".to_string(),
                "text/plain; charset=utf-8".to_string(),
            )],
            body.as_bytes(),
        )
    }

    /// An empty response with `status`.
    #[must_use]
    pub fn empty(status: u16) -> Response {
        Response::bytes(status, &[], &[])
    }

    /// A body streamed as it is written, its `status` and `headers` sent now.
    ///
    /// # Errors
    /// The host does not open the stream.
    pub fn stream(status: u16, headers: &[(String, String)]) -> Result<BodyStream, Response> {
        BodyStream::open(status, headers).map_err(|why| Response::text(500, &why))
    }

    /// A server-sent event stream, status 200.
    ///
    /// # Errors
    /// The host does not open the stream.
    pub fn sse() -> Result<SseStream, Response> {
        Response::sse_with(&[])
    }

    /// [`Response::sse`], `more` among its headers.
    ///
    /// # Errors
    /// As [`Response::sse`]'s.
    pub fn sse_with(more: &[(String, String)]) -> Result<SseStream, Response> {
        let mut headers = vec![
            ("content-type".to_string(), "text/event-stream".to_string()),
            ("cache-control".to_string(), "no-cache".to_string()),
        ];
        headers.extend_from_slice(more);
        Ok(SseStream {
            body: Response::stream(200, &headers)?,
        })
    }
}

fn json_headers() -> &'static [(String, String)] {
    static HEADERS: std::sync::OnceLock<Vec<(String, String)>> = std::sync::OnceLock::new();
    HEADERS.get_or_init(|| vec![("content-type".to_string(), "application/json".to_string())])
}

/// A failure a driver answers with plain text, status 500.
impl From<String> for Response {
    fn from(why: String) -> Response {
        Response::text(500, &why)
    }
}

impl From<&str> for Response {
    fn from(why: &str) -> Response {
        Response::text(500, why)
    }
}

/// Server-sent events over a [`BodyStream`]. Dropped without
/// [`SseStream::finish`], the client's stream is aborted.
pub struct SseStream {
    body: BodyStream,
}

impl SseStream {
    /// One event: its `event` name, where it has one, and its `data`, each
    /// of its lines a `data:` line.
    pub fn send(&mut self, event: Option<&str>, data: &str) {
        let mut frame = String::with_capacity(data.len() + 16);
        if let Some(event) = event {
            frame.push_str("event: ");
            frame.push_str(event);
            frame.push('\n');
        }
        for line in data.split('\n') {
            frame.push_str("data: ");
            frame.push_str(line);
            frame.push('\n');
        }
        frame.push('\n');
        self.body.write(&Message::Text(frame));
    }

    /// One event whose data is `value` as JSON.
    pub fn send_json<T: serde::Serialize + ?Sized>(&mut self, event: Option<&str>, value: &T) {
        let data = serde_json::to_string(value).unwrap_or_else(|_| "null".to_string());
        self.send(event, &data);
    }

    /// A comment line, which a client ignores: a keep-alive.
    pub fn comment(&mut self, text: &str) {
        self.body.write(&Message::Text(format!(": {text}\n\n")));
    }

    /// The stream's end: the whole body is sent.
    #[must_use]
    pub fn finish(self) -> Response {
        BodyStream::finish(self.body)
    }
}

#[cfg(test)]
mod tests {
    /// An escape is two hex digits read from the bytes: a `%` before a
    /// wider character, a sign, a short end or a non-digit stays as it is,
    /// and none panics.
    #[test]
    fn an_escape_is_two_hex_digits() {
        let decode = super::decode;
        assert_eq!(decode("%C3%A9"), "é");
        assert_eq!(decode("a+b%2Bc"), "a b+c");
        assert_eq!(decode("%a\u{e9}"), "%a\u{e9}");
        assert_eq!(decode("%+a"), "% a");
        assert_eq!(decode("%-a"), "%-a");
        assert_eq!(decode("%\u{e9}"), "%\u{e9}");
        assert_eq!(decode("x%"), "x%");
        assert_eq!(decode("x%4"), "x%4");
        assert_eq!(decode("%4g"), "%4g");
    }
}
