//! What a plane stands for in the weight it is a plane of: the format the
//! weight is held in (`fp8b128`, `u4g64tiled`, ...) and the plane's role in
//! it (its codes, its scales, ...). How a plane's bytes stand for a weight
//! is a container fact: a reader maps a plane's term and this to the
//! weight's format one to one, guessing nothing from its name.

use crate::format::cbor::Value;
use crate::{Error, Result, Rule};

/// The attribute an object states it under: `{"format": ..., "role": ...}`.
pub const KEY: &str = "plane_of";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaneOf {
    /// The format of the weight, by the word its writer spells it with.
    pub format: String,
    pub role: Role,
}

/// A plane's role in its weight's format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Codes,
    Scales,
    Biases,
    GlobalScales,
    InputScales,
}

impl Role {
    pub const ALL: [Role; 5] = [
        Role::Codes,
        Role::Scales,
        Role::Biases,
        Role::GlobalScales,
        Role::InputScales,
    ];

    #[must_use]
    pub fn word(self) -> &'static str {
        match self {
            Role::Codes => "codes",
            Role::Scales => "scales",
            Role::Biases => "biases",
            Role::GlobalScales => "global_scales",
            Role::InputScales => "input_scales",
        }
    }

    #[must_use]
    pub fn of(word: &str) -> Option<Role> {
        Role::ALL.into_iter().find(|r| r.word() == word)
    }
}

impl PlaneOf {
    #[must_use]
    pub fn value(&self) -> Value {
        Value::Map(vec![
            (
                Value::Text("format".into()),
                Value::Text(self.format.clone()),
            ),
            (
                Value::Text("role".into()),
                Value::Text(self.role.word().into()),
            ),
        ])
    }

    /// `attributes` (a map, or none) stating this beside what it states.
    #[must_use]
    pub fn with(&self, attributes: Option<Value>) -> Value {
        let mut entries = match attributes {
            Some(Value::Map(entries)) => entries,
            _ => Vec::new(),
        };
        entries.retain(|(k, _)| k.as_text() != Some(KEY));
        entries.push((Value::Text(KEY.into()), self.value()));
        Value::Map(entries)
    }

    /// What an object's `attributes` state of its plane: none where they
    /// state nothing of it; refused where they state it ill-formed.
    pub fn of(attributes: Option<&Value>) -> Result<Option<PlaneOf>> {
        let Some(stated) = attributes.and_then(|a| a.get(KEY)) else {
            return Ok(None);
        };
        let ill = |why: &str| Error::reject(Rule::Schema, format!("`{KEY}` {why}"));
        let text = |field: &str| {
            stated
                .get(field)
                .and_then(Value::as_text)
                .ok_or_else(|| ill(&format!("states no text `{field}`")))
        };
        let format = text("format")?;
        if format.is_empty() {
            return Err(ill("states an empty `format`"));
        }
        let role = text("role")?;
        let role = Role::of(role).ok_or_else(|| ill(&format!("states no role `{role}`")))?;
        Ok(Some(PlaneOf {
            format: format.to_string(),
            role,
        }))
    }
}
