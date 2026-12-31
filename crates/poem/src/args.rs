//! The arguments a program's entry is opened with: what a config's
//! `[model] args` table or a command line's `-a key=value` states, passed to
//! the entry's `def model(...)` as keyword arguments.
//!
//! A program is the entry file and its arguments: two openings of one file
//! with other arguments are two programs, with two digests.

use std::collections::BTreeMap;
use std::fmt;

/// One argument's value: a scalar, as TOML spells it.
#[derive(Debug, Clone, PartialEq)]
pub enum Arg {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
}

impl Arg {
    /// The value `text` spells: a TOML scalar literal (`2`, `false`, `4.0`,
    /// `"4b"`), or else the text itself as a string (`4b`).
    #[must_use]
    pub fn parse(text: &str) -> Arg {
        let t = text.trim();
        match t {
            "true" => return Arg::Bool(true),
            "false" => return Arg::Bool(false),
            _ => {}
        }
        let digits = t.replace('_', "");
        let unsigned = digits.strip_prefix(['+', '-']).unwrap_or(&digits);
        let numeric = !unsigned.is_empty()
            && unsigned.starts_with(|c: char| c.is_ascii_digit())
            && !digits.contains("__");
        if numeric {
            if let Ok(i) = digits.parse::<i64>() {
                return Arg::Int(i);
            }
            let float_like = unsigned
                .chars()
                .all(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | 'E' | '+' | '-'));
            if float_like && let Ok(f) = digits.parse::<f64>() {
                return Arg::Float(f);
            }
        }
        for quote in ['"', '\''] {
            if t.len() >= 2 && t.starts_with(quote) && t.ends_with(quote) {
                return Arg::Str(t[1..t.len() - 1].to_string());
            }
        }
        Arg::Str(text.to_string())
    }
}

impl fmt::Display for Arg {
    /// As a TOML scalar: a string quoted where it would otherwise read as
    /// another value, or holds what a bare word may not.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Arg::Bool(b) => write!(f, "{b}"),
            Arg::Int(i) => write!(f, "{i}"),
            Arg::Float(x) if x.is_finite() && x.fract() == 0.0 => write!(f, "{x:.1}"),
            Arg::Float(x) => write!(f, "{x}"),
            Arg::Str(s) => {
                let bare = !s.is_empty()
                    && s.chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/'))
                    && Arg::parse(s) == Arg::Str(s.clone());
                if bare {
                    write!(f, "{s}")
                } else {
                    write!(f, "{s:?}")
                }
            }
        }
    }
}

/// The argument naming the dtype a model keeps its kv at, by its word
/// (`"e4m3"`): every model with a kv is asked it, its entry taking it or not,
/// and a deployment's kv knob states it where its arguments do not.
pub const KV_DTYPE: &str = "kv_dtype";

/// The argument naming the precision a model's products compute in.
pub const DTYPE: &str = "dtype";

/// The one naming its routed experts', where a release may hold them in codes
/// of their own.
pub const EXPERTS_DTYPE: &str = "experts_dtype";

pub const DTYPES: [&str; 2] = [DTYPE, EXPERTS_DTYPE];

/// The arguments of one program, by name.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Args(BTreeMap<String, Arg>);

impl Args {
    #[must_use]
    pub fn new() -> Args {
        Args::default()
    }

    /// The arguments `pairs` state, each `key=value` ([`Arg::parse`]); a
    /// later key stands over an earlier one.
    ///
    /// # Errors
    ///
    /// A pair with no `=`, or with no key before it.
    pub fn parse<'a>(pairs: impl IntoIterator<Item = &'a str>) -> anyhow::Result<Args> {
        let mut args = Args::new();
        for pair in pairs {
            let Some((key, value)) = pair.split_once('=') else {
                anyhow::bail!("`{pair}`: an argument is `key=value`");
            };
            let key = key.trim();
            let named = key.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
                && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
            if !named {
                anyhow::bail!("`{pair}`: an argument's key is a name, as a keyword argument's is");
            }
            args.set(key, Arg::parse(value));
        }
        Ok(args)
    }

    /// Sets `key` to `value`, over any value it had.
    pub fn set(&mut self, key: &str, value: Arg) -> &mut Args {
        self.0.insert(key.to_string(), value);
        self
    }

    /// [`Args::set`], consuming and returning the arguments.
    #[must_use]
    pub fn with(mut self, key: &str, value: Arg) -> Args {
        self.set(key, value);
        self
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Arg> {
        self.0.get(key)
    }

    /// The kv dtype the arguments state ([`KV_DTYPE`]), if any.
    ///
    /// # Errors
    ///
    /// A value that is no dtype's word.
    pub fn kv(&self) -> anyhow::Result<Option<crate::Dtype>> {
        let Some(value) = self.get(KV_DTYPE) else {
            return Ok(None);
        };
        let spelled = match value {
            Arg::Str(said) => crate::Dtype::ALL.into_iter().find(|d| word(*d) == *said),
            _ => None,
        };
        spelled
            .map(Some)
            .ok_or_else(|| anyhow::anyhow!("-a {KV_DTYPE}={value}: no dtype is so spelled"))
    }

    /// These arguments stating the kv dtype `kv` ([`KV_DTYPE`]).
    #[must_use]
    pub fn with_kv(self, kv: crate::Dtype) -> Args {
        self.with(KV_DTYPE, Arg::Str(word(kv)))
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Each argument, in key order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Arg)> {
        self.0.iter().map(|(k, v)| (k.as_str(), v))
    }
}

impl fmt::Display for Args {
    /// `key=value` each, in key order, space-separated: what `-a` takes
    /// back.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, (key, value)) in self.0.iter().enumerate() {
            if i > 0 {
                write!(f, " ")?;
            }
            write!(f, "{key}={value}")?;
        }
        Ok(())
    }
}

impl<'a> FromIterator<(&'a str, Arg)> for Args {
    fn from_iter<I: IntoIterator<Item = (&'a str, Arg)>>(iter: I) -> Args {
        Args(iter.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    }
}

/// The name a dtype is spelled by.
#[must_use]
pub fn word(dtype: crate::Dtype) -> String {
    format!("{dtype:?}").to_lowercase()
}
