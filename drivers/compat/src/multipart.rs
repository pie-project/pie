//! `multipart/form-data` (RFC 7578), read where the body is: a [`Source`]
//! is searched for the boundaries, and only a part's headers and the text
//! fields asked for are read, so a file part never crosses into the guest.
//!
//! [`parse`] takes the request's `Content-Type` (for its `boundary`) and its
//! body, and answers the parts in order; [`Form`] looks them up by name.
//! [`Part::blob`] hands a part on as a slice of the request's body blob,
//! the host's bytes, so a file a host decodes is never copied.
//! A part's headers are read for `Content-Disposition` (`name`, `filename`,
//! `filename*`) and `Content-Type`; any other is skipped. Lines end in CRLF,
//! as the RFC says and every client sends; a bare LF is taken too.

use std::fmt;

/// Bytes a form is read from: a guest's own, or a blob the host holds.
pub trait Source {
    /// Its length.
    fn size(&self) -> u64;
    /// Where `needle` first starts at or after `start`.
    fn find(&self, needle: &[u8], start: u64) -> Option<u64>;
    /// The `len` bytes at `offset`, fewer at the end.
    fn read(&self, offset: u64, len: u64) -> Vec<u8>;
}

impl Source for [u8] {
    fn size(&self) -> u64 {
        self.len() as u64
    }

    fn find(&self, needle: &[u8], start: u64) -> Option<u64> {
        let start = usize::try_from(start).ok().filter(|&s| s <= self.len())?;
        if needle.is_empty() {
            return None;
        }
        self[start..]
            .windows(needle.len())
            .position(|w| w == needle)
            .map(|at| (start + at) as u64)
    }

    fn read(&self, offset: u64, len: u64) -> Vec<u8> {
        let start = (offset as usize).min(self.len());
        let end = start.saturating_add(len as usize).min(self.len());
        self[start..end].to_vec()
    }
}

impl Source for inferlet::serve::Blob {
    fn size(&self) -> u64 {
        self.len()
    }

    fn find(&self, needle: &[u8], start: u64) -> Option<u64> {
        inferlet::serve::Blob::find(self, needle, start)
    }

    fn read(&self, offset: u64, len: u64) -> Vec<u8> {
        let mut out = Vec::new();
        while (out.len() as u64) < len {
            let want = (len - out.len() as u64).min(u64::from(u32::MAX)) as u32;
            let chunk = inferlet::serve::Blob::read(self, offset + out.len() as u64, want);
            if chunk.is_empty() {
                break;
            }
            out.extend(chunk);
        }
        out
    }
}

/// One part of a form: where its bytes sit in the body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    /// The field's name, `name=` of its `Content-Disposition`.
    pub name: String,
    /// The file's name, for a file part.
    pub filename: Option<String>,
    /// The part's own `Content-Type`, as sent.
    pub content_type: Option<String>,
    /// Where its bytes start in the body.
    pub offset: u64,
    /// How many there are.
    pub len: u64,
}

impl Part {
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
        body.slice(self.offset, self.len, content_type)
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

/// The end of the line starting at `at`: where its CR (or LF) is, and
/// the next line.
fn line_end<S: Source + ?Sized>(body: &S, at: u64) -> Option<(u64, u64)> {
    let lf = body.find(b"\n", at)?;
    let end = if lf > at && body.read(lf - 1, 1) == b"\r" {
        lf - 1
    } else {
        lf
    };
    Some((end, lf + 1))
}

/// The parts of `body`, a `multipart/form-data` body of `content_type`.
pub fn parse<S: Source + ?Sized>(
    content_type: &str,
    body: &S,
) -> Result<Vec<Part>, MultipartError> {
    let boundary = boundary(content_type)?;
    let delimiter = format!("--{boundary}");
    let delimiter = delimiter.as_bytes();
    let span = delimiter.len() as u64;

    // The first delimiter starts the body or a line (after a preamble).
    let mut at = if body.read(0, span) == delimiter {
        0
    } else {
        let lf = format!("\n--{boundary}").into_bytes();
        match body.find(&lf, 0) {
            Some(i) => i + 1,
            None => return fail("the form holds no part: its boundary is never sent"),
        }
    };

    let mut parts = Vec::new();
    loop {
        // `at` is a delimiter: the close, or the next part's headers.
        at += span;
        if body.read(at, 2) == b"--" {
            return Ok(parts);
        }
        // Transport padding, then the line's end.
        let Some((end, next)) = line_end(body, at) else {
            return fail("the form ends inside a boundary line");
        };
        if body
            .read(at, end - at)
            .iter()
            .any(|&b| b != b' ' && b != b'\t')
        {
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
            let line = body.read(at, end - at);
            at = next;
            if line.is_empty() {
                break;
            }
            let Ok(line) = std::str::from_utf8(&line) else {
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
        let (data_end, delim_at) = match body.find(&close, at) {
            Some(i) => (i, i + 2),
            None => {
                close.remove(0);
                match body.find(&close, at) {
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
            offset: at,
            len: data_end - at,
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

/// A form's parts, looked up by name, over the body they are read from.
pub struct Form<'a, S: Source + ?Sized> {
    pub parts: Vec<Part>,
    body: &'a S,
}

impl<'a, S: Source + ?Sized> Form<'a, S> {
    /// The form of `body`, a `multipart/form-data` body of `content_type`.
    pub fn parse(content_type: &str, body: &'a S) -> Result<Form<'a, S>, MultipartError> {
        Ok(Form {
            parts: parse(content_type, body)?,
            body,
        })
    }

    /// The first part named `name`.
    pub fn part(&self, name: &str) -> Option<&Part> {
        self.parts.iter().find(|p| p.name == name)
    }

    /// Every part named `name`, in order (`include[]` and its kind).
    pub fn all<'s>(&'s self, name: &'s str) -> impl Iterator<Item = &'s Part> + 's {
        self.parts.iter().filter(move |p| p.name == name)
    }

    /// A part's bytes, read in: for a field, or a test.
    pub fn bytes(&self, part: &Part) -> Vec<u8> {
        self.body.read(part.offset, part.len)
    }

    /// A part's bytes as text, for a field.
    pub fn text_of(&self, part: &Part) -> Result<String, MultipartError> {
        String::from_utf8(self.bytes(part))
            .map_err(|_| MultipartError(format!("the field `{}` is not UTF-8 text", part.name)))
    }

    /// The text of the field `name`, if it was sent.
    pub fn text(&self, name: &str) -> Result<Option<String>, MultipartError> {
        self.part(name).map(|p| self.text_of(p)).transpose()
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
        let form = Form::parse(TYPE, body.as_slice()).unwrap();
        assert_eq!(form.parts.len(), 2);
        assert_eq!(form.text("model").unwrap().as_deref(), Some("whisper-1"));
        let file = form.part("file").unwrap();
        assert_eq!(file.filename.as_deref(), Some("a.wav"));
        assert_eq!(file.content_type.as_deref(), Some("audio/wav"));
        assert_eq!(form.bytes(file), b"RIFF\r\n\0\x7f");
        assert_eq!(
            &body[file.offset as usize..][..file.len as usize],
            b"RIFF\r\n\0\x7f"
        );
        assert_eq!(form.text("language").unwrap(), None);
    }

    #[test]
    fn a_file_holding_the_boundary_text_mid_line_is_whole() {
        let body = body(&[
            "Content-Disposition: form-data; name=\"file\"; filename=\"x\"\r\n\r\nab--XyZ cd\r\n-XyZ",
        ]);
        let form = Form::parse(TYPE, body.as_slice()).unwrap();
        assert_eq!(
            form.bytes(form.part("file").unwrap()),
            b"ab--XyZ cd\r\n-XyZ"
        );
    }

    #[test]
    fn a_quoted_boundary_a_preamble_and_padding_are_read() {
        let raw = b"preamble\r\n--a;b  \r\nContent-Disposition: form-data; name=\"x\"\r\n\r\n1\r\n--a;b--";
        let form = Form::parse(
            "Multipart/Form-Data; charset=utf-8; boundary=\"a;b\"",
            &raw[..],
        )
        .unwrap();
        assert_eq!(form.text("x").unwrap().as_deref(), Some("1"));
    }

    #[test]
    fn an_empty_field_and_repeated_names_are_kept() {
        let body = body(&[
            "Content-Disposition: form-data; name=\"prompt\"\r\n\r\n",
            "content-disposition: form-data; name=\"timestamp_granularities[]\"\r\n\r\nword",
            "Content-Disposition: form-data; name=\"timestamp_granularities[]\"\r\n\r\nsegment",
        ]);
        let form = Form::parse(TYPE, body.as_slice()).unwrap();
        assert_eq!(form.text("prompt").unwrap().as_deref(), Some(""));
        let all: Vec<_> = form
            .all("timestamp_granularities[]")
            .map(|p| form.text_of(p).unwrap())
            .collect();
        assert_eq!(all, ["word", "segment"]);
    }

    #[test]
    fn bare_lf_lines_and_a_semicolon_in_a_quoted_filename_are_read() {
        let raw = b"--XyZ\nContent-Disposition: form-data; name=\"file\"; filename=\"a;b.wav\"\n\nRIFF\n--XyZ--\n";
        let form = Form::parse(TYPE, &raw[..]).unwrap();
        let file = form.part("file").unwrap();
        assert_eq!(file.filename.as_deref(), Some("a;b.wav"));
        assert_eq!(form.bytes(file), b"RIFF");
    }

    #[test]
    fn an_extended_filename_wins_over_the_plain_one() {
        let body = body(&[
            "Content-Disposition: form-data; name=\"file\"; filename=\"a.wav\"; filename*=UTF-8''%C3%A9t%C3%A9.wav\r\n\r\nx",
        ]);
        let form = Form::parse(TYPE, body.as_slice()).unwrap();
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
