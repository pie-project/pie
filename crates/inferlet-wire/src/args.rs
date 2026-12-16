//! `[model] driver_args` read by name: a `format`, the release whose values
//! the driver holds, then the fields stated over it.
//!
//! ```
//! # use inferlet_wire::args::Args;
//! #[derive(Clone)]
//! struct Variant {
//!     date: &'static str,
//!     trims: bool,
//! }
//! const FORMATS: &[(&str, Variant)] = &[
//!     ("old", Variant { date: "", trims: true }),
//!     ("new", Variant { date: "today", trims: false }),
//! ];
//! let stated = serde_json::json!({"format": "new", "trims": true});
//! let mut args = Args::of("example", &stated)?;
//! let mut variant = args.format(FORMATS)?;
//! args.flag("trims", &mut variant.trims)?;
//! args.finish()?;
//! assert!(variant.date == "today" && variant.trims);
//! # Ok::<(), String>(())
//! ```

use serde_json::{Map, Value};

/// Where an operator finds the format of a model.
pub const TABLE: &str = "drivers/README.md lists each model's";

/// A driver's `driver_args` as it reads them. What it has not read by
/// [`Args::finish`] is refused by name.
#[derive(Clone, Debug)]
pub struct Args {
    driver: &'static str,
    left: Map<String, Value>,
    read: Vec<&'static str>,
}

impl Args {
    /// The table `args` (`null` is an empty one), for the driver named
    /// `driver`.
    ///
    /// # Errors
    ///
    /// It is no table.
    pub fn of(driver: &'static str, args: &Value) -> Result<Self, String> {
        let left = match args {
            Value::Null => Map::new(),
            Value::Object(table) => table.clone(),
            other => {
                return Err(format!(
                    "the {driver} driver's `driver_args` is a table, not {other}"
                ));
            }
        };
        Ok(Self {
            driver,
            left,
            read: Vec::new(),
        })
    }

    /// The value stated for `key`, where one is.
    pub fn take(&mut self, key: &'static str) -> Option<Value> {
        self.read.push(key);
        self.left.remove(key)
    }

    /// What `formats` holds under the stated `format`.
    ///
    /// # Errors
    ///
    /// None is stated, or one `formats` does not hold: a driver picks none by
    /// itself, whose prompt would be another release's.
    pub fn format<T: Clone>(&mut self, formats: &[(&str, T)]) -> Result<T, String> {
        self.stated_format(formats)?.ok_or_else(|| {
            format!(
                "the {} driver needs `driver_args.format`: {}; {TABLE}",
                self.driver,
                one_of(formats)
            )
        })
    }

    /// [`Args::format`], or `None` where none is stated.
    ///
    /// # Errors
    ///
    /// One is stated that `formats` does not hold.
    pub fn stated_format<T: Clone>(&mut self, formats: &[(&str, T)]) -> Result<Option<T>, String> {
        let Some(stated) = self.take("format") else {
            return Ok(None);
        };
        formats
            .iter()
            .find(|(name, _)| stated.as_str() == Some(name))
            .map(|(_, format)| Some(format.clone()))
            .ok_or_else(|| {
                format!(
                    "the {} driver's `driver_args.format` is {}, not {stated}; {TABLE}",
                    self.driver,
                    one_of(formats)
                )
            })
    }

    /// Sets `field` where the boolean `key` is stated.
    ///
    /// # Errors
    ///
    /// It is stated as no boolean.
    pub fn flag(&mut self, key: &'static str, field: &mut bool) -> Result<(), String> {
        if let Some(value) = self.take(key) {
            *field = value
                .as_bool()
                .ok_or_else(|| format!("`driver_args.{key}` is a boolean, not {value}"))?;
        }
        Ok(())
    }

    /// The string stated for `key`, where one is.
    ///
    /// # Errors
    ///
    /// It is stated as no string.
    pub fn text(&mut self, key: &'static str) -> Result<Option<String>, String> {
        match self.take(key) {
            None => Ok(None),
            Some(Value::String(text)) => Ok(Some(text)),
            Some(value) => Err(format!("`driver_args.{key}` is a string, not {value}")),
        }
    }

    /// Ends the reading.
    ///
    /// # Errors
    ///
    /// A key is stated that the driver did not read.
    pub fn finish(self) -> Result<(), String> {
        let Some(unread) = self.left.keys().next() else {
            return Ok(());
        };
        if self.read.is_empty() {
            return Err(format!(
                "the {} driver reads no `driver_args`, and `{unread}` is stated",
                self.driver
            ));
        }
        Err(format!(
            "the {} driver reads {} from `driver_args`, not `{unread}`",
            self.driver,
            listed(self.read.iter().map(|key| format!("`{key}`")), "and")
        ))
    }
}

pub fn one_of<T>(formats: &[(&str, T)]) -> String {
    listed(formats.iter().map(|(name, _)| format!("{name:?}")), "or")
}

/// `a`, `a or b`, `a, b or c`.
fn listed(items: impl Iterator<Item = String>, last: &str) -> String {
    let mut items: Vec<String> = items.collect();
    let Some(end) = items.pop() else {
        return String::new();
    };
    if items.is_empty() {
        return end;
    }
    format!("{} {last} {end}", items.join(", "))
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use serde_json::json;

    use super::*;

    #[derive(Clone, Debug, PartialEq)]
    struct Variant {
        date: Cow<'static, str>,
        system: Option<String>,
        trims: bool,
    }

    const FORMATS: &[(&str, Variant)] = &[
        (
            "a",
            Variant {
                date: Cow::Borrowed("26 Jul 2024"),
                system: None,
                trims: true,
            },
        ),
        (
            "b",
            Variant {
                date: Cow::Borrowed("today"),
                system: None,
                trims: false,
            },
        ),
        (
            "c",
            Variant {
                date: Cow::Borrowed(""),
                system: None,
                trims: false,
            },
        ),
    ];

    fn read(args: &Value) -> Result<Variant, String> {
        let mut args = Args::of("example", args)?;
        let mut variant = args.format(FORMATS)?;
        if let Some(date) = args.text("date")? {
            variant.date = date.into();
        }
        variant.system = args.text("system")?;
        args.flag("trims", &mut variant.trims)?;
        args.finish()?;
        Ok(variant)
    }

    #[test]
    fn a_format_gives_its_values_and_a_stated_field_wins() {
        assert_eq!(read(&json!({"format": "b"})).unwrap(), FORMATS[1].1);
        let over = read(&json!({"trims": false, "date": "", "system": "Be brief.", "format": "a"}));
        assert_eq!(
            over.unwrap(),
            Variant {
                date: "".into(),
                system: Some("Be brief.".into()),
                trims: false,
            }
        );
    }

    #[test]
    fn what_is_missing_unknown_or_of_another_type_is_refused_by_name() {
        for (args, said) in [
            (
                json!({}),
                "the example driver needs `driver_args.format`: \"a\", \"b\" or \"c\"; \
                 drivers/README.md lists each model's",
            ),
            (
                json!(null),
                "the example driver needs `driver_args.format`: \"a\", \"b\" or \"c\"; \
                 drivers/README.md lists each model's",
            ),
            (
                json!({"format": "d"}),
                "the example driver's `driver_args.format` is \"a\", \"b\" or \"c\", not \"d\"; \
                 drivers/README.md lists each model's",
            ),
            (
                json!({"format": 1}),
                "the example driver's `driver_args.format` is \"a\", \"b\" or \"c\", not 1; \
                 drivers/README.md lists each model's",
            ),
            (
                json!({"format": "a", "trims": "no"}),
                "`driver_args.trims` is a boolean, not \"no\"",
            ),
            (
                json!({"format": "a", "date": 3}),
                "`driver_args.date` is a string, not 3",
            ),
            (
                json!({"format": "a", "dates": ""}),
                "the example driver reads `format`, `date`, `system` and `trims` from \
                 `driver_args`, not `dates`",
            ),
            (
                json!(["a"]),
                "the example driver's `driver_args` is a table, not [\"a\"]",
            ),
        ] {
            assert_eq!(read(&args).unwrap_err(), said);
        }
    }

    #[test]
    fn a_driver_may_do_without_a_format_or_any_args() {
        let mut args = Args::of("example", &json!({"stop": "</s>"})).unwrap();
        assert_eq!(args.stated_format(FORMATS).unwrap(), None);
        assert_eq!(args.take("stop"), Some(json!("</s>")));
        args.finish().unwrap();
        let why = Args::of("example", &json!({"stop": "</s>"}))
            .unwrap()
            .finish()
            .unwrap_err();
        assert_eq!(
            why,
            "the example driver reads no `driver_args`, and `stop` is stated"
        );
    }
}
