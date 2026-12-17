//! `multipart/form-data` (RFC 7578), read in place: each part's bytes are a
//! slice of the body, never copied, so a file upload costs nothing past the
//! body the request already holds.
//!
//! [`parse`] takes the request's `Content-Type` (for its `boundary`) and its
//! body, and answers the parts in order; [`Form`] looks them up by name.
//! [`Part::blob`] hands a part on as a slice of the request's body blob,
//! the host's bytes, so a file a host decodes never crosses into the guest.
//! A part's headers are read for `Content-Disposition` (`name`, `filename`,
//! `filename*`) and `Content-Type`; any other is skipped. Lines end in CRLF,
//! as the RFC says and every client sends; a bare LF is taken too.

use std::fmt;

/// One part of a form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part<'a> {
    /// The field's name, `name=` of its `Content-Disposition`.
    pub name: String,
    /// The file's name, for a file part.
    pub filename: Option<String>,
    /// The part's own `Content-Type`, as sent.
    pub content_type: Option<String>,
    /// The part's bytes, a slice of the body.
    pub data: &'a [u8],
    /// Where `data` starts in the body.
    pub offset: usize,
}

impl Part<'_> {
    /// Its bytes as text, for a field.
    pub fn text(&self) -> Result<&str, MultipartError> {
        std::str::from_utf8(self.data)
            .map_err(|_| MultipartError(format!("the field `{}` is not UTF-8 text", self.name)))
    }

    /// The part as a slice of `body`, the blob of the body it was read from:
    /// the same host bytes, not a copy. Its content type is the part's own,
    /// `application/octet-stream` where it sent none.
    pub fn blob(
        &self,
        body: &inferlet::serve::Blob,
    ) -> Result<inferlet::serve::Blob, MultipartError> {
        let content_type = self
            .content_type
            .as_deref()
            .unwrap_or("application/octet-stream");
        body.slice(self.offset as u64, self.data.len() as u64, content_type)
            .map_err(|e| MultipartError(format!("the part `{}`: {e:?}", self.name)))
    }
}

/// A form that does not read as one, saying why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultipartError(pub String);

impl fmt::Display for MultipartError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for MultipartError {}

fn fail<T>(why: impl Into<String>) -> Result<T, MultipartError> {
    Err(MultipartError(why.into()))
}

/// The `boundary` of a `multipart/form-data` content type.
pub fn boundary(content_type: &str) -> Result<String, MultipartError> {
    let mut params = split_params(content_type);
    let essence = params.next().unwrap_or("").trim();
    if !essence.eq_ignore_ascii_case("multipart/form-data") {
        return fail(format!(
            "the body is `{essence}`, not `multipart/form-data`"
        ));
    }
    for param in params {
        let Some((key, value)) = param.split_once('=') else {
            continue;
        };
        if key.trim().eq_ignore_ascii_case("boundary") {
            let value = unquote(value.trim());
            if value.is_empty() || value.len() > 70 {
                return fail("the form's boundary is empty or longer than 70 characters");
            }
            return Ok(value);
        }
    }
    fail("the form's content type names no boundary")
}

/// A header parameter's value, its quotes and escapes taken off.
fn unquote(value: &str) -> String {
    let Some(inner) = value.strip_prefix('"').and_then(|v| v.strip_suffix('"')) else {
        return value.to_string();
    };
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => out.extend(chars.next()),
            c => out.push(c),
        }
    }
    out
}

/// The first `needle` in `hay` at or after `from`.
fn find(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    let (&first, rest) = needle.split_first()?;
    let mut at = from;
    while at + needle.len() <= hay.len() {
        let hit = at
            + hay[at..=hay.len() - needle.len()]
                .iter()
                .position(|&b| b == first)?;
        if &hay[hit + 1..hit + needle.len()] == rest {
            return Some(hit);
        }
        at = hit + 1;
    }
    None
}

/// The end of the line starting at `at`: the index of its LF, and of the
/// next line.
fn line_end(body: &[u8], at: usize) -> Option<(usize, usize)> {
    let lf = at + body[at..].iter().position(|&b| b == b'\n')?;
    let end = if lf > at && body[lf - 1] == b'\r' {
        lf - 1
    } else {
        lf
    };
    Some((end, lf + 1))
}

/// The parts of `body`, a `multipart/form-data` body of `content_type`.
pub fn parse<'a>(content_type: &str, body: &'a [u8]) -> Result<Vec<Part<'a>>, MultipartError> {
    let boundary = boundary(content_type)?;
    let delimiter = format!("--{boundary}");
    let delimiter = delimiter.as_bytes();

    // The first delimiter starts the body or a line (after a preamble).
    let mut at = if body.starts_with(delimiter) {
        0
    } else {
        let lf = format!("\n--{boundary}").into_bytes();
        match find(body, &lf, 0) {
            Some(i) => i + 1,
            None => return fail("the form holds no part: its boundary is never sent"),
        }
    };

    let mut parts = Vec::new();
    loop {
        // `at` is a delimiter: the close, or the next part's headers.
        at += delimiter.len();
        if body[at..].starts_with(b"--") {
            return Ok(parts);
        }
        // Transport padding, then the line's end.
        let Some((end, next)) = line_end(body, at) else {
            return fail("the form ends inside a boundary line");
        };
        if body[at..end].iter().any(|&b| b != b' ' && b != b'\t') {
            return fail("a boundary line carries more than the boundary");
        }
        at = next;

        let mut name = None;
        let mut filename = None;
        let mut filename_star = None;
        let mut part_type = None;
        loop {
            let Some((end, next)) = line_end(body, at) else {
                return fail("the form ends inside a part's headers");
            };
            let line = &body[at..end];
            at = next;
            if line.is_empty() {
                break;
            }
            let Ok(line) = std::str::from_utf8(line) else {
                return fail("a part's header is not UTF-8");
            };
            let Some((key, value)) = line.split_once(':') else {
                return fail(format!("a part's header `{line}` has no colon"));
            };
            let key = key.trim();
            if key.eq_ignore_ascii_case("content-disposition") {
                let mut params = split_params(value);
                let kind = params.next().unwrap_or_default();
                if !kind.trim().eq_ignore_ascii_case("form-data") {
                    return fail(format!("a part is `{}`, not `form-data`", kind.trim()));
                }
                for param in params {
                    let Some((k, v)) = param.split_once('=') else {
                        continue;
                    };
                    let k = k.trim().to_ascii_lowercase();
                    let v = v.trim();
                    match k.as_str() {
                        "name" => name = Some(unquote(v)),
                        "filename" => filename = Some(unquote(v)),
                        "filename*" => filename_star = ext_value(v),
                        _ => {}
                    }
                }
            } else if key.eq_ignore_ascii_case("content-type") {
                part_type = Some(value.trim().to_string());
            }
        }
        let Some(name) = name else {
            return fail("a part's Content-Disposition names no field");
        };

        // The data runs to the CRLF (or LF) before the next delimiter.
        let mut close = format!("\r\n--{boundary}").into_bytes();
        let (data_end, delim_at) = match find(body, &close, at) {
            Some(i) => (i, i + 2),
            None => {
                close.remove(0);
                match find(body, &close, at) {
                    Some(i) => (i, i + 1),
                    None => {
                        return fail(format!("the part `{name}` is never closed by the boundary"));
                    }
                }
            }
        };
        parts.push(Part {
            name,
            filename: filename_star.or(filename),
            content_type: part_type,
            data: &body[at..data_end],
            offset: at,
        });
        at = delim_at;
    }
}

/// A header value's `;`-separated parameters, a `;` inside quotes kept.
fn split_params(value: &str) -> impl Iterator<Item = &str> {
    let mut quoted = false;
    let mut escaped = false;
    let mut start = 0;
    let mut cuts = Vec::new();
    for (i, c) in value.char_indices() {
        match c {
            _ if escaped => escaped = false,
            '\\' if quoted => escaped = true,
            '"' => quoted = !quoted,
            ';' if !quoted => {
                cuts.push(&value[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    cuts.push(&value[start..]);
    cuts.into_iter()
}

/// An RFC 8187 `charset'lang'pct-encoded` value, for UTF-8 (or ASCII).
fn ext_value(v: &str) -> Option<String> {
    let mut fields = v.splitn(3, '\'');
    let charset = fields.next()?;
    let _lang = fields.next()?;
    let encoded = fields.next()?;
    if !charset.eq_ignore_ascii_case("utf-8") && !charset.eq_ignore_ascii_case("us-ascii") {
        return None;
    }
    let bytes = encoded.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).ok()?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// A form's parts, looked up by name.
#[derive(Clone, Debug, Default)]
pub struct Form<'a> {
    pub parts: Vec<Part<'a>>,
}

impl<'a> Form<'a> {
    /// The form of `body`, a `multipart/form-data` body of `content_type`.
    pub fn parse(content_type: &str, body: &'a [u8]) -> Result<Form<'a>, MultipartError> {
        Ok(Form {
            parts: parse(content_type, body)?,
        })
    }

    /// The first part named `name`.
    pub fn part(&self, name: &str) -> Option<&Part<'a>> {
        self.parts.iter().find(|p| p.name == name)
    }

    /// Every part named `name`, in order (`include[]` and its kind).
    pub fn all<'s>(&'s self, name: &'s str) -> impl Iterator<Item = &'s Part<'a>> + 's {
        self.parts.iter().filter(move |p| p.name == name)
    }

    /// The text of the field `name`, if it was sent.
    pub fn text(&self, name: &str) -> Result<Option<&str>, MultipartError> {
        self.part(name).map(Part::text).transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TYPE: &str = "multipart/form-data; boundary=XyZ";

    fn body(parts: &[&str]) -> Vec<u8> {
        let mut out = String::new();
        for part in parts {
            out.push_str("--XyZ\r\n");
            out.push_str(part);
            out.push_str("\r\n");
        }
        out.push_str("--XyZ--\r\n");
        out.into_bytes()
    }

    #[test]
    fn a_form_reads_its_fields_and_files_in_order() {
        let body = body(&[
            "Content-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1",
            "Content-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF\r\n\0\x7f",
        ]);
        let form = Form::parse(TYPE, &body).unwrap();
        assert_eq!(form.parts.len(), 2);
        assert_eq!(form.text("model").unwrap(), Some("whisper-1"));
        let file = form.part("file").unwrap();
        assert_eq!(file.filename.as_deref(), Some("a.wav"));
        assert_eq!(file.content_type.as_deref(), Some("audio/wav"));
        assert_eq!(file.data, b"RIFF\r\n\0\x7f");
        assert_eq!(form.text("language").unwrap(), None);
    }

    /// A part's offset is where its bytes sit in the body: the slice a
    /// [`Part::blob`] cuts from the body's blob.
    #[test]
    fn each_part_s_offset_finds_its_bytes_in_the_body() {
        let body = body(&[
            "Content-Disposition: form-data; name=\"model\"\r\n\r\nm",
            "Content-Disposition: form-data; name=\"file\"; filename=\"a\"\r\n\r\nRIFF\r\n\0",
        ]);
        let form = Form::parse(TYPE, &body).unwrap();
        for part in &form.parts {
            assert_eq!(&body[part.offset..part.offset + part.data.len()], part.data);
        }
        assert_eq!(
            form.part("file").unwrap().offset,
            body.len() - b"RIFF\r\n\0\r\n--XyZ--\r\n".len()
        );
    }

    #[test]
    fn a_file_holding_the_boundary_text_mid_line_is_whole() {
        let body = body(&[
            "Content-Disposition: form-data; name=\"file\"; filename=\"x\"\r\n\r\nab--XyZ cd\r\n-XyZ",
        ]);
        let form = Form::parse(TYPE, &body).unwrap();
        assert_eq!(form.part("file").unwrap().data, b"ab--XyZ cd\r\n-XyZ");
    }

    #[test]
    fn a_quoted_boundary_a_preamble_and_padding_are_read() {
        let raw = b"preamble\r\n--a;b  \r\nContent-Disposition: form-data; name=\"x\"\r\n\r\n1\r\n--a;b--";
        let form =
            Form::parse("Multipart/Form-Data; charset=utf-8; boundary=\"a;b\"", raw).unwrap();
        assert_eq!(form.text("x").unwrap(), Some("1"));
    }

    #[test]
    fn an_empty_field_and_repeated_names_are_kept() {
        let body = body(&[
            "Content-Disposition: form-data; name=\"prompt\"\r\n\r\n",
            "content-disposition: form-data; name=\"timestamp_granularities[]\"\r\n\r\nword",
            "Content-Disposition: form-data; name=\"timestamp_granularities[]\"\r\n\r\nsegment",
        ]);
        let form = Form::parse(TYPE, &body).unwrap();
        assert_eq!(form.text("prompt").unwrap(), Some(""));
        let all: Vec<_> = form
            .all("timestamp_granularities[]")
            .map(|p| p.text().unwrap())
            .collect();
        assert_eq!(all, ["word", "segment"]);
    }

    #[test]
    fn bare_lf_lines_and_a_semicolon_in_a_quoted_filename_are_read() {
        let raw = b"--XyZ\nContent-Disposition: form-data; name=\"file\"; filename=\"a;b.wav\"\n\nRIFF\n--XyZ--\n";
        let form = Form::parse(TYPE, raw).unwrap();
        let file = form.part("file").unwrap();
        assert_eq!(file.filename.as_deref(), Some("a;b.wav"));
        assert_eq!(file.data, b"RIFF");
    }

    #[test]
    fn an_extended_filename_wins_over_the_plain_one() {
        let body = body(&[
            "Content-Disposition: form-data; name=\"file\"; filename=\"a.wav\"; filename*=UTF-8''%C3%A9t%C3%A9.wav\r\n\r\nx",
        ]);
        let form = Form::parse(TYPE, &body).unwrap();
        assert_eq!(
            form.part("file").unwrap().filename.as_deref(),
            Some("\u{e9}t\u{e9}.wav")
        );
    }

    #[test]
    fn a_body_that_is_not_a_form_is_refused_saying_why() {
        let why = |t: &str, b: &[u8]| parse(t, b).unwrap_err().0;
        assert!(why("application/json", b"{}").contains("not `multipart/form-data`"));
        assert!(why("multipart/form-data", b"").contains("names no boundary"));
        assert!(why(TYPE, b"no parts").contains("never sent"));
        assert!(
            why(
                TYPE,
                b"--XyZ\r\nContent-Disposition: form-data; name=\"a\"\r\n\r\nopen"
            )
            .contains("never closed")
        );
        assert!(
            why(
                TYPE,
                b"--XyZ\r\nContent-Type: text/plain\r\n\r\nx\r\n--XyZ--"
            )
            .contains("names no field")
        );
        assert!(why(TYPE, b"--XyZ\r\nContent-Disposition: form-data").contains("headers"));
    }
}
