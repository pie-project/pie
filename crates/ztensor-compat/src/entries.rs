//! A file of numpy-typed planes under a JSON header: eight bytes of magic,
//! the header's length (u64), and the header, whose `entries` each name a
//! plane, its numpy `dtype`, its `shape`, and the `offset` in the file its
//! `nbytes` lie at. Whatever else the header states rides as attributes.

use serde_json::Value as Json;
use ztensor::format::cbor::Value;
use ztensor::provide::{Catalog, Entry, Location};
use ztensor::{Error, Leaf, Result, Store, StoreId};

use crate::project::Projection;
use crate::safe;

const MAX_HEADER: u64 = 100 << 20;
const HEADER_AT: u64 = 16;

fn bad(detail: impl Into<String>) -> Error {
    Error::InvalidInput(format!("entries: {}", detail.into()))
}

fn leaf(descr: &str) -> Result<Leaf> {
    Ok(match descr {
        "<f8" => Leaf::F64,
        "<f4" => Leaf::F32,
        "<f2" => Leaf::F16,
        "<i8" => Leaf::I64,
        "<i4" => Leaf::I32,
        "<i2" => Leaf::I16,
        "|i1" => Leaf::I8,
        "<u8" => Leaf::U64,
        "<u4" => Leaf::U32,
        "<u2" => Leaf::U16,
        "|u1" => Leaf::U8,
        "|b1" => Leaf::Bool,
        other => {
            return Err(Error::Unsupported(format!(
                "entries: numpy descr {other:?} has no projection"
            )));
        }
    })
}

pub(crate) fn project(store: &Store) -> Result<Projection> {
    let file_len = store.len();
    if file_len < HEADER_AT {
        return Err(bad("file shorter than its header's length field"));
    }
    let header_len = u64::from_le_bytes(
        store
            .read(8, 8)?
            .try_into()
            .map_err(|_| bad("header length field cut short"))?,
    );
    if header_len > MAX_HEADER {
        return Err(bad(format!("header length {header_len} exceeds cap")));
    }
    let data_start = safe::add("entries header", HEADER_AT, header_len)?;
    if data_start > file_len {
        return Err(bad("header extends past end of file"));
    }
    let header: Json = serde_json::from_slice(&store.read(HEADER_AT, header_len)?)
        .map_err(|e| bad(format!("header is not valid JSON: {e}")))?;
    let Json::Object(mut header) = header else {
        return Err(bad("header root must be a JSON object"));
    };
    let Some(Json::Array(entries)) = header.remove("entries") else {
        return Err(bad("header lists no `entries`"));
    };

    let mut catalog = Catalog::new();
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    for entry in &entries {
        let text = |key: &str| entry.get(key).and_then(Json::as_str);
        let name = text("name").ok_or_else(|| bad("an entry states no name"))?;
        let stated = |key: &str| {
            (entry.get(key).and_then(Json::as_u64))
                .ok_or_else(|| bad(format!("entry {name:?} states no {key}")))
        };
        let leaf = leaf(text("dtype").ok_or_else(|| bad(format!("entry {name:?} has no dtype")))?)?;
        let shape: Vec<u64> = (entry.get("shape").and_then(Json::as_array))
            .and_then(|dims| dims.iter().map(Json::as_u64).collect())
            .ok_or_else(|| bad(format!("entry {name:?} states no shape")))?;
        let (offset, len) = (stated("offset")?, stated("nbytes")?);
        let end = safe::add("entries plane", offset, len)?;
        if offset < data_start || end > file_len {
            return Err(bad(format!(
                "entry {name:?} at {offset}..{end} lies outside the data, {data_start}..{file_len}"
            )));
        }
        let expected = leaf.size(safe::product("entries shape", &shape)?);
        if expected != Some(len) {
            return Err(bad(format!(
                "entry {name:?} holds {len} bytes, not those of {shape:?}"
            )));
        }
        if len > 0 {
            ranges.push((offset, len));
        }
        let at = Location {
            store: StoreId(0),
            offset,
            len,
        };
        if (catalog.insert(name.to_string(), Entry::leaf(shape, leaf, at))).is_some() {
            return Err(bad(format!("duplicate entry {name:?}")));
        }
    }
    ranges.sort_unstable();
    if let Some(two) = ranges.windows(2).find(|w| w[0].0 + w[0].1 > w[1].0) {
        return Err(bad(format!(
            "two entries overlap at byte {} of the file",
            two[1].0
        )));
    }

    let attributes = (header.into_iter())
        .map(|(k, v)| (Value::Text(k), attribute(v)))
        .collect::<Vec<_>>();
    if !attributes.is_empty() {
        catalog.set_attributes(Some(Value::Map(attributes)));
    }
    let mut occupied = vec![(0, data_start)];
    occupied.extend(ranges);
    Ok(Projection::new(catalog).occupying(occupied))
}

/// A header's JSON value as an attribute.
fn attribute(json: Json) -> Value {
    match json {
        Json::Null => Value::Null,
        Json::Bool(b) => Value::Bool(b),
        Json::Number(n) => match (n.as_u64(), n.as_i64(), n.as_f64()) {
            (Some(u), _, _) => Value::Uint(u),
            (None, Some(i), _) => Value::Nint(i.unsigned_abs() - 1),
            (_, _, Some(f)) => Value::Float(f),
            _ => Value::Null,
        },
        Json::String(s) => Value::Text(s),
        Json::Array(items) => Value::Array(items.into_iter().map(attribute).collect()),
        Json::Object(map) => Value::Map(
            map.into_iter()
                .map(|(k, v)| (Value::Text(k), attribute(v)))
                .collect(),
        ),
    }
}
