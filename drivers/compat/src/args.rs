//! A route's `args` read by name, over the facts the bound model states of
//! itself (its meta): its `format`, the release whose values the driver
//! holds, then the fields a route states over them.
//!
//! ```
//! # use compat::args::Args;
//! #[derive(Clone)]
//! struct Variant {
//!     date: &'static str,
//!     trims: bool,
//! }
//! const FORMATS: &[(&str, Variant)] = &[
//!     ("old", Variant { date: "", trims: true }),
//!     ("new", Variant { date: "today", trims: false }),
//! ];
//! let model = serde_json::json!({"format": "new"});
//! let stated = serde_json::json!({"trims": true});
//! let mut args = Args::of("example", &model, &stated)?;
//! let mut variant = args.format(FORMATS)?;
//! args.flag("trims", &mut variant.trims)?;
//! args.finish()?;
//! assert!(variant.date == "today" && variant.trims);
//! # Ok::<(), String>(())
//! ```

use serde_json::{Map, Value};

use crate::vision::Vision;

/// A driver's `args` as it reads them, beside the model's meta. What it
/// has not read of the `args` by [`Args::finish`] is refused by name.
#[derive(Clone, Debug)]
pub struct Args {
    driver: &'static str,
    model: Map<String, Value>,
    left: Map<String, Value>,
    read: Vec<&'static str>,
}

impl Args {
    /// The table `args` (`null` is an empty one), for the driver named
    /// `driver`, over the bound model's meta `model`.
    ///
    /// # Errors
    ///
    /// It is no table.
    pub fn of(driver: &'static str, model: &Value, args: &Value) -> Result<Self, String> {
        let model = match model {
            Value::Object(table) => table.clone(),
            _ => Map::new(),
        };
        let left = match args {
            Value::Null => Map::new(),
            Value::Object(table) => table.clone(),
            other => {
                return Err(format!(
                    "the {driver} driver's `args` is a table, not {other}"
                ));
            }
        };
        Ok(Self {
            driver,
            model,
            left,
            read: Vec::new(),
        })
    }

    /// The value stated for `key`, where one is.
    pub fn take(&mut self, key: &'static str) -> Option<Value> {
        self.read.push(key);
        self.left.remove(key)
    }

    /// What `formats` holds under the `format` the model states.
    ///
    /// # Errors
    ///
    /// The model states none, or one `formats` does not hold: a driver picks
    /// none by itself, whose prompt would be another release's.
    pub fn format<T: Clone>(&self, formats: &[(&str, T)]) -> Result<T, String> {
        self.stated_format(formats)?.ok_or_else(|| {
            format!(
                "the {} driver serves a model whose meta states its `format`, the chat \
                 format of its release ({}), and this one states none",
                self.driver,
                one_of(formats)
            )
        })
    }

    /// [`Args::format`], or `None` where the model states none.
    ///
    /// # Errors
    ///
    /// It states one that `formats` does not hold.
    pub fn stated_format<T: Clone>(&self, formats: &[(&str, T)]) -> Result<Option<T>, String> {
        let Some(stated) = self.model.get("format") else {
            return Ok(None);
        };
        formats
            .iter()
            .find(|(name, _)| stated.as_str() == Some(name))
            .map(|(_, format)| Some(format.clone()))
            .ok_or_else(|| {
                format!(
                    "the model's `format` is {stated}, and the {} driver holds {}",
                    self.driver,
                    one_of(formats)
                )
            })
    }

    /// The boolean the model states of itself under `key`, where it states
    /// one.
    ///
    /// # Errors
    ///
    /// It states one as no boolean.
    pub fn model_flag(&self, key: &str) -> Result<Option<bool>, String> {
        match self.model.get(key) {
            None => Ok(None),
            Some(value) => value
                .as_bool()
                .map(Some)
                .ok_or_else(|| format!("the model's `{key}` is a boolean, not {value}")),
        }
    }

    /// The string the model states of itself under `key`, where it states
    /// one.
    ///
    /// # Errors
    ///
    /// It states one as no string.
    pub fn model_text(&self, key: &str) -> Result<Option<&str>, String> {
        match self.model.get(key) {
            None => Ok(None),
            Some(Value::String(text)) => Ok(Some(text)),
            Some(value) => Err(format!("the model's `{key}` is a string, not {value}")),
        }
    }

    /// The table the model states of itself under `key`, where it states
    /// one.
    ///
    /// # Errors
    ///
    /// It states one as no table.
    pub fn model_table(&self, key: &str) -> Result<Option<&Map<String, Value>>, String> {
        match self.model.get(key) {
            None => Ok(None),
            Some(Value::Object(table)) => Ok(Some(table)),
            Some(value) => Err(format!("the model's `{key}` is a table, not {value}")),
        }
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
                .ok_or_else(|| format!("`args.{key}` is a boolean, not {value}"))?;
        }
        Ok(())
    }

    /// How the model reads a picture, as its meta states it; `None` where it
    /// takes none, or a route's `vision = false` turns its pictures off.
    ///
    /// # Errors
    ///
    /// A `meta.picture` that does not read, or pictures turned on of a model
    /// that takes none.
    pub fn vision(&mut self) -> Result<Option<Vision>, String> {
        let vision = Vision::stated(self.model.get("picture"))?;
        let mut on = vision.is_some();
        self.flag("vision", &mut on)?;
        if on && vision.is_none() {
            return Err(
                "`args.vision` may only turn off pictures the model takes, and this model \
                 takes none"
                    .into(),
            );
        }
        Ok(vision.filter(|_| on))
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
            Some(value) => Err(format!("`args.{key}` is a string, not {value}")),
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
        if unread == "format" {
            return Err(format!(
                "a model's `format` is stated by its meta, not by a route's `args`: the {} \
                 driver reads the bound model's",
                self.driver
            ));
        }
        if self.read.is_empty() {
            return Err(format!(
                "the {} driver reads no `args`, and `{unread}` is stated",
                self.driver
            ));
        }
        Err(format!(
            "the {} driver reads {} from `args`, not `{unread}`",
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

    fn read(model: &Value, args: &Value) -> Result<Variant, String> {
        let mut args = Args::of("example", model, args)?;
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
    fn the_model_s_format_gives_its_values_and_a_stated_field_wins() {
        assert_eq!(
            read(&json!({"format": "b"}), &json!({})).unwrap(),
            FORMATS[1].1
        );
        let over = read(
            &json!({"format": "a"}),
            &json!({"trims": false, "date": "", "system": "Be brief."}),
        );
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
        let a = json!({"format": "a"});
        for (model, args, said) in [
            (
                json!({}),
                json!({}),
                "the example driver serves a model whose meta states its `format`, the chat \
                 format of its release (\"a\", \"b\" or \"c\"), and this one states none",
            ),
            (
                json!({"format": "d"}),
                json!(null),
                "the model's `format` is \"d\", and the example driver holds \"a\", \"b\" or \"c\"",
            ),
            (
                json!({"format": 1}),
                json!({}),
                "the model's `format` is 1, and the example driver holds \"a\", \"b\" or \"c\"",
            ),
            (
                a.clone(),
                json!({"trims": "no"}),
                "`args.trims` is a boolean, not \"no\"",
            ),
            (
                a.clone(),
                json!({"date": 3}),
                "`args.date` is a string, not 3",
            ),
            (
                a.clone(),
                json!({"dates": ""}),
                "the example driver reads `date`, `system` and `trims` from `args`, not `dates`",
            ),
            (
                a.clone(),
                json!({"format": "b"}),
                "a model's `format` is stated by its meta, not by a route's `args`: the example \
                 driver reads the bound model's",
            ),
            (
                a,
                json!(["a"]),
                "the example driver's `args` is a table, not [\"a\"]",
            ),
        ] {
            assert_eq!(read(&model, &args).unwrap_err(), said);
        }
    }

    #[test]
    fn a_driver_may_do_without_a_format_or_any_args() {
        let none = json!({});
        let args = Args::of("example", &json!({"vision": true}), &none).unwrap();
        assert_eq!(args.stated_format(FORMATS).unwrap(), None);
        assert_eq!(args.model_flag("vision"), Ok(Some(true)));
        args.finish().unwrap();
        let why = Args::of("example", &none, &json!({"stop": "</s>"}))
            .unwrap()
            .finish()
            .unwrap_err();
        assert_eq!(
            why,
            "the example driver reads no `args`, and `stop` is stated"
        );
    }
}
