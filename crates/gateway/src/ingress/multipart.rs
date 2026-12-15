//! A `multipart/form-data` body as the JSON object the routes' programs read:
//! each text field a string under its name, each file
//! `{"filename", "content_type", "data"}` with its bytes in base64. A name
//! ending `[]` is a list under the name without it. No field means anything
//! here.
//!
//! The object is what travels to the worker, so it is what
//! [`MAX_CLIENT_FRAME_BYTES`] bounds: base64 writes 3 bytes as 4, and an
//! upload well within the limit on the wire can be past it as JSON. Such an
//! upload is refused with the size a file could have had.

use axum::http::{HeaderMap, header::CONTENT_TYPE};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use bytes::Bytes;
use serde_json::{Map, Value, json};

use crate::worker::MAX_CLIENT_FRAME_BYTES;

/// What a refusal leaves for the fields beside the file where the body was
/// too long to read them.
const FIELDS: usize = 64 * 1024;

#[derive(Debug, PartialEq, Eq)]
pub enum Unread {
    /// The body is no form, for this reason.
    Malformed(String),
    /// The form is past the limit; a file of at most this many bytes fits.
    TooLarge { largest: usize },
}

/// The boundary `headers` state, where they state a form.
#[must_use]
pub fn boundary(headers: &HeaderMap) -> Option<Result<String, Unread>> {
    let stated = headers.get(CONTENT_TYPE)?.to_str().ok()?;
    let essence = stated.split(';').next()?.trim();
    essence
        .eq_ignore_ascii_case("multipart/form-data")
        .then(|| multer::parse_boundary(stated).map_err(|e| Unread::Malformed(e.to_string())))
}

/// The most bytes whose base64 is at most `room` long.
const fn raw_within(room: usize) -> usize {
    room / 4 * 3
}

/// The largest file that fits a form whose other fields are ordinary: what a
/// body too long to be read is refused with.
#[must_use]
pub const fn largest_file() -> usize {
    raw_within(MAX_CLIENT_FRAME_BYTES - FIELDS)
}

/// The form `body` as its object.
///
/// # Errors
///
/// It is malformed, states a plain name twice, or is past the limit as JSON.
pub async fn object(body: Bytes, boundary: String) -> Result<Value, Unread> {
    let malformed = |why: multer::Error| Unread::Malformed(why.to_string());
    let stream = futures::stream::once(async move { Ok::<_, std::convert::Infallible>(body) });
    let mut form = multer::Multipart::new(stream, boundary);
    let mut object = Map::new();
    // The base64 length of the form's longest file.
    let mut longest = 0;
    while let Some(field) = form.next_field().await.map_err(malformed)? {
        let name = (field.name())
            .ok_or_else(|| Unread::Malformed("a field has no name".into()))?
            .to_string();
        let value = match field.file_name().map(str::to_string) {
            Some(filename) => {
                let content_type = field.content_type().map_or_else(
                    || "application/octet-stream".to_string(),
                    ToString::to_string,
                );
                let data = STANDARD.encode(field.bytes().await.map_err(malformed)?);
                longest = longest.max(data.len());
                json!({"filename": filename, "content_type": content_type, "data": data})
            }
            None => {
                let bytes = field.bytes().await.map_err(malformed)?;
                let text = std::str::from_utf8(&bytes)
                    .map_err(|_| Unread::Malformed(format!("the field `{name}` is not UTF-8")))?;
                Value::String(text.to_string())
            }
        };
        if let Some(list) = name.strip_suffix("[]") {
            match object.entry(list).or_insert_with(|| json!([])) {
                Value::Array(values) => values.push(value),
                _ => return Err(twice(list)),
            }
        } else if object.contains_key(&name) {
            return Err(twice(&name));
        } else {
            object.insert(name, value);
        }
    }
    let object = Value::Object(object);
    let len = object.to_string().len();
    if len > MAX_CLIENT_FRAME_BYTES {
        let beside = len - longest;
        return Err(Unread::TooLarge {
            largest: raw_within(MAX_CLIENT_FRAME_BYTES.saturating_sub(beside)),
        });
    }
    Ok(object)
}

fn twice(name: &str) -> Unread {
    Unread::Malformed(format!("the field `{name}` is stated twice"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn form(parts: &[(&str, &[u8])]) -> Bytes {
        let mut out = Vec::new();
        for (head, body) in parts {
            out.extend_from_slice(b"--b\r\nContent-Disposition: form-data; ");
            out.extend_from_slice(head.as_bytes());
            out.extend_from_slice(b"\r\n\r\n");
            out.extend_from_slice(body);
            out.extend_from_slice(b"\r\n");
        }
        out.extend_from_slice(b"--b--\r\n");
        out.into()
    }

    async fn read(parts: &[(&str, &[u8])]) -> Result<Value, Unread> {
        object(form(parts), "b".into()).await
    }

    #[test]
    fn only_a_form_states_a_boundary() {
        let of = |stated: &str| {
            let mut headers = HeaderMap::new();
            headers.insert(CONTENT_TYPE, stated.parse().unwrap());
            boundary(&headers)
        };
        assert_eq!(of("application/json"), None);
        assert_eq!(
            of("Multipart/Form-Data; boundary=\"x y\""),
            Some(Ok("x y".into()))
        );
        assert!(matches!(
            of("multipart/form-data"),
            Some(Err(Unread::Malformed(_)))
        ));
        assert_eq!(boundary(&HeaderMap::new()), None);
    }

    #[tokio::test]
    async fn a_form_is_its_fields_by_name() {
        let got = read(&[
            (
                "name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav",
                &[0, 255, 13, 10],
            ),
            ("name=\"raw\"; filename=\"b\"", b""),
            ("name=\"model\"", b"m"),
            ("name=\"stream\"", b"true"),
            ("name=\"include[]\"", b"x"),
            ("name=\"include[]\"", b"y"),
        ])
        .await;
        assert_eq!(
            got,
            Ok(json!({
                "file": {"filename": "a.wav", "content_type": "audio/wav", "data": "AP8NCg=="},
                "raw": {"filename": "b", "content_type": "application/octet-stream", "data": ""},
                "model": "m",
                "stream": "true",
                "include": ["x", "y"],
            }))
        );
    }

    #[tokio::test]
    async fn what_is_no_form_is_malformed() {
        for parts in [
            &[("name=\"a\"", &b"1"[..]), ("name=\"a\"", b"2")][..],
            &[("name=\"a\"", b"1"), ("name=\"a[]\"", b"2")],
            &[("name=\"a\"", &[0xff])],
            &[("filename=\"a\"", b"1")],
        ] {
            assert!(
                matches!(read(parts).await, Err(Unread::Malformed(_))),
                "{parts:?}"
            );
        }
        let cut = object(Bytes::from_static(b"--b\r\nnothing"), "b".into()).await;
        assert!(matches!(cut, Err(Unread::Malformed(_))), "{cut:?}");
    }

    /// The size a refusal names fits, and a byte more does not.
    #[tokio::test]
    async fn the_largest_file_named_is_the_largest_that_fits() {
        let head = "name=\"file\"; filename=\"a.wav\"";
        let of = async |len: usize| {
            read(&[(head, &vec![7; len]), ("name=\"prompt\"", "\"é".as_bytes())]).await
        };
        let Err(Unread::TooLarge { largest }) = of(MAX_CLIENT_FRAME_BYTES - 4096).await else {
            panic!("past the limit as JSON")
        };
        assert!(largest >= largest_file());
        assert!(of(largest).await.is_ok());
        assert_eq!(of(largest + 1).await, Err(Unread::TooLarge { largest }));
    }
}
