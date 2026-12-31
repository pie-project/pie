//! The pictures a request carries: base64 bytes, in a `data:` URL (OpenAI's
//! chat and Responses) or a bare payload beside its media type (Anthropic's
//! `base64` source, Gemini's `inlineData`), or an http(s) URL the server
//! fetches ([`crate::fetch`]).

/// A picture, or a clip, as a request gives it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Picture {
    Bytes(Vec<u8>),
    /// An http(s) URL, fetched ahead of the generation.
    Remote(String),
}

/// The picture an image URL names: a base64 `data:` URL's bytes, or an
/// http(s) URL to fetch.
pub fn url(url: &str) -> Result<Picture, String> {
    named(url, "image")
}

/// The clip an audio URL names, as [`url`] reads a picture's.
pub fn clip_url(url: &str) -> Result<Picture, String> {
    named(url, "audio")
}

/// The video a video URL names, as [`url`] reads a picture's.
pub fn video_url(url: &str) -> Result<Picture, String> {
    named(url, "video")
}

fn named(url: &str, what: &str) -> Result<Picture, String> {
    if crate::fetch::is_remote(url) {
        return Ok(Picture::Remote(url.into()));
    }
    let Some((head, body)) = url.strip_prefix("data:").and_then(|u| u.split_once(',')) else {
        return Err(format!(
            "{what} URL: it must be a `data:` or an http(s) URL"
        ));
    };
    if !head.ends_with(";base64") {
        return Err(format!("{what}: a `data:` URL must be base64"));
    }
    base64(body)
        .map(Picture::Bytes)
        .map_err(|_| format!("{what}: the `data:` URL is not valid base64"))
}

/// An image URL that must be fetched: http(s) only.
pub fn remote(url: &str) -> Result<Picture, String> {
    if crate::fetch::is_remote(url) {
        Ok(Picture::Remote(url.into()))
    } else {
        Err(format!("`{url}` is no http(s) URL"))
    }
}

/// Standard or URL-safe base64, padded or not, line breaks skipped.
pub fn base64(body: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(body.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in body.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\n' | b'\r' => continue,
            _ => return Err("not valid base64".into()),
        };
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Ok(out)
}

/// Standard, padded base64.
pub fn to_base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(ALPHABET[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_reads_back_what_it_writes() {
        assert_eq!(to_base64(b""), "");
        assert_eq!(to_base64(b"h"), "aA==");
        assert_eq!(to_base64(b"he"), "aGU=");
        assert_eq!(to_base64(b"hello"), "aGVsbG8=");
        let all: Vec<u8> = (0..=255).collect();
        assert_eq!(base64(&to_base64(&all)).unwrap(), all);
    }

    #[test]
    fn a_data_url_decodes_and_a_remote_one_is_fetched() {
        assert_eq!(
            url("data:image/png;base64,aGVsbG8=").unwrap(),
            Picture::Bytes(b"hello".to_vec())
        );
        assert_eq!(base64("aGVs\nbG8").unwrap(), b"hello");
        assert_eq!(
            url("https://example.com/a.png").unwrap(),
            Picture::Remote("https://example.com/a.png".into())
        );
        assert!(url("ftp://example.com/a.png").is_err());
        assert!(remote("gs://a/b.png").is_err());
        assert!(url("data:image/png,raw").unwrap_err().contains("base64"));
        assert!(url("data:image/png;base64,a*b").is_err());
    }
}
