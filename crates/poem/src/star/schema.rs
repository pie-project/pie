//! Hierarchical `schema(...)`, path-glob `Package::instantiate(...)`, subtree
//! `mounts`, and named `ragged_axis(...)` (`AxisId(u8)`, Poem v3.5 §6).
//!
//! Replaces closed `DEPLOYMENTS` lists, hyphenated `struct Deploy` strings,
//! and static `PUBLISHED` tables with open, typed, path-globbed instantiation.

use std::collections::BTreeMap;
use std::fmt;

use poem_ir::{AxisId, MAX_RAGGED_AXES, RaggedAxisDecl};

/// Typed schema field value resolved during [`Schema::resolve`].
#[derive(Debug, Clone, PartialEq)]
pub enum SchemaVal {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
}

/// Type constraint declared by a [`SchemaField`].
#[derive(Debug, Clone, PartialEq)]
pub enum SchemaType {
    Int,
    Float,
    Bool,
    Str,
    Choice(Vec<String>),
}

impl SchemaType {
    pub fn accepts(&self, v: &SchemaVal) -> bool {
        match (self, v) {
            (SchemaType::Int, SchemaVal::Int(_)) => true,
            (SchemaType::Float, SchemaVal::Float(_) | SchemaVal::Int(_)) => true,
            (SchemaType::Bool, SchemaVal::Bool(_)) => true,
            (SchemaType::Str, SchemaVal::Str(_)) => true,
            (SchemaType::Choice(opts), SchemaVal::Str(s)) => opts.iter().any(|o| o == s),
            _ => false,
        }
    }
}

/// One typed field declared inside a hierarchical [`Schema`].
#[derive(Debug, Clone, PartialEq)]
pub struct SchemaField {
    pub path: String,
    pub ty: SchemaType,
    pub default: SchemaVal,
}

/// Hierarchical configuration schema collected across root and leaf modules.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Schema {
    pub fields: BTreeMap<String, SchemaField>,
}

/// Error returned by [`Schema::resolve`] / [`InstantiatedPackage`] validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rejection(pub String);

impl fmt::Display for Rejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Rejection {}

/// Result of instantiating a package against a path-glob override map.
#[derive(Debug, Clone, PartialEq)]
pub struct InstantiatedPackage {
    pub package: String,
    pub resolved: BTreeMap<String, SchemaVal>,
    pub mounts: BTreeMap<String, String>,
    pub ragged_axes: Vec<RaggedAxisDecl>,
}

impl Schema {
    /// Declares a typed field at `path` (e.g., `"layers.0.attn.kv.dtype"`).
    pub fn declare(
        &mut self,
        path: impl Into<String>,
        ty: SchemaType,
        default: SchemaVal,
    ) -> Result<(), Rejection> {
        let path = path.into();
        if !ty.accepts(&default) {
            return Err(Rejection(format!(
                "schema field `{path}` default {default:?} does not match type {ty:?}"
            )));
        }
        self.fields.insert(
            path.clone(),
            SchemaField { path, ty, default },
        );
        Ok(())
    }

    /// Resolves one path-glob override map (`"layers.*.attn.kv.dtype"` -> all
    /// matching leaf paths; exact paths override globs; unknown/unmatched or
    /// mistyped overrides return a deterministic [`Rejection`]).
    pub fn resolve(
        &self,
        overrides: &BTreeMap<String, SchemaVal>,
    ) -> Result<BTreeMap<String, SchemaVal>, Rejection> {
        let mut out: BTreeMap<String, SchemaVal> = self
            .fields
            .iter()
            .map(|(k, f)| (k.clone(), f.default.clone()))
            .collect();

        // Pass 1: apply glob patterns (`*` wildcard per dot-separated segment).
        for (pattern, val) in overrides {
            if !pattern.contains('*') {
                continue;
            }
            let mut matched = 0usize;
            for (path, field) in &self.fields {
                if glob_matches(pattern, path) {
                    if !field.ty.accepts(val) {
                        return Err(Rejection(format!(
                            "override `{pattern}` = {val:?} rejected for `{path}` (expected {:?})",
                            field.ty
                        )));
                    }
                    out.insert(path.clone(), val.clone());
                    matched += 1;
                }
            }
            if matched == 0 {
                return Err(Rejection(format!(
                    "glob override `{pattern}` matched no field in schema"
                )));
            }
        }

        // Pass 2: apply exact-path overrides (taking precedence over globs).
        for (path, val) in overrides {
            if path.contains('*') {
                continue;
            }
            let Some(field) = self.fields.get(path) else {
                return Err(Rejection(format!(
                    "unknown schema override path `{path}`"
                )));
            };
            if !field.ty.accepts(val) {
                return Err(Rejection(format!(
                    "override `{path}` = {val:?} rejected (expected {:?})",
                    field.ty
                )));
            }
            out.insert(path.clone(), val.clone());
        }

        Ok(out)
    }
}

/// Segment-level dot-separated glob matcher (`*` matches any single segment,
/// `**` matches zero or more segments).
#[must_use]
pub fn glob_matches(pattern: &str, path: &str) -> bool {
    let p: Vec<&str> = pattern.split('.').collect();
    let s: Vec<&str> = path.split('.').collect();
    glob_rec(&p, &s)
}

fn glob_rec(p: &[&str], s: &[&str]) -> bool {
    match (p.first(), s.first()) {
        (None, None) => true,
        (Some(&"**"), _) => glob_rec(&p[1..], s) || (!s.is_empty() && glob_rec(p, &s[1..])),
        (Some(&"*"), Some(_)) => glob_rec(&p[1..], &s[1..]),
        (Some(a), Some(b)) if a == b => glob_rec(&p[1..], &s[1..]),
        _ => false,
    }
}

/// Registry of model-declared named ragged row axes (`AxisId(0..MAX_RAGGED_AXES)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AxisRegistry {
    axes: Vec<RaggedAxisDecl>,
}

impl Default for AxisRegistry {
    fn default() -> Self {
        Self {
            axes: vec![
                RaggedAxisDecl {
                    id: AxisId::TOKENS,
                    name: "tokens".into(),
                },
                RaggedAxisDecl {
                    id: AxisId::PATCHES,
                    name: "patches".into(),
                },
                RaggedAxisDecl {
                    id: AxisId::VOXELS,
                    name: "voxels".into(),
                },
            ],
        }
    }
}

impl AxisRegistry {
    /// Declares or retrieves a named ragged row axis (`<= MAX_RAGGED_AXES = 8`).
    pub fn declare(&mut self, name: &str) -> Result<AxisId, Rejection> {
        if name.is_empty() {
            return Err(Rejection("ragged axis name must be non-empty".into()));
        }
        if let Some(existing) = self.axes.iter().find(|a| a.name == name) {
            return Ok(existing.id);
        }
        if self.axes.len() >= MAX_RAGGED_AXES {
            return Err(Rejection(format!(
                "cannot declare ragged axis `{name}`: limit MAX_RAGGED_AXES = {MAX_RAGGED_AXES} reached"
            )));
        }
        let id = AxisId(self.axes.len() as u8);
        self.axes.push(RaggedAxisDecl {
            id,
            name: name.to_string(),
        });
        Ok(id)
    }

    #[must_use]
    pub fn decls(&self) -> &[RaggedAxisDecl] {
        &self.axes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hierarchical_schema_resolves_globs_exact_precedence_and_rejects_bad_overrides() {
        let mut schema = Schema::default();
        for l in 0..4 {
            schema
                .declare(
                    format!("layers.{l}.attn.kv.dtype"),
                    SchemaType::Choice(vec!["bf16".into(), "e4m3".into()]),
                    SchemaVal::Str("bf16".into()),
                )
                .unwrap();
            schema
                .declare(
                    format!("layers.{l}.mlp.scheme"),
                    SchemaType::Choice(vec!["bf16".into(), "fp8_block128".into(), "nvfp4".into()]),
                    SchemaVal::Str("bf16".into()),
                )
                .unwrap();
        }

        // Glob override + exact override taking precedence on layer 0!
        let mut overrides = BTreeMap::new();
        overrides.insert(
            "layers.*.attn.kv.dtype".into(),
            SchemaVal::Str("e4m3".into()),
        );
        overrides.insert(
            "layers.0.attn.kv.dtype".into(),
            SchemaVal::Str("bf16".into()),
        );
        overrides.insert(
            "layers.**.scheme".into(),
            SchemaVal::Str("fp8_block128".into()),
        );

        let resolved = schema.resolve(&overrides).unwrap();
        assert_eq!(
            resolved["layers.0.attn.kv.dtype"],
            SchemaVal::Str("bf16".into())
        );
        assert_eq!(
            resolved["layers.3.attn.kv.dtype"],
            SchemaVal::Str("e4m3".into())
        );
        assert_eq!(
            resolved["layers.2.mlp.scheme"],
            SchemaVal::Str("fp8_block128".into())
        );

        // Mistyped choice rejected deterministically!
        let mut bad = BTreeMap::new();
        bad.insert(
            "layers.*.attn.kv.dtype".into(),
            SchemaVal::Str("int3".into()),
        );
        assert!(schema.resolve(&bad).is_err());

        // Named ragged axis registry enforces MAX_RAGGED_AXES = 8!
        let mut axes = AxisRegistry::default();
        let audio = axes.declare("audio").unwrap();
        assert_eq!(audio, AxisId(3));
        assert_eq!(axes.declare("audio").unwrap(), audio);
        for i in 4..MAX_RAGGED_AXES {
            axes.declare(&format!("ax{i}")).unwrap();
        }
        assert!(axes.declare("overflow").is_err());
    }
}
