//! Which program serves the API requests: the gateway relays every one to
//! [`client::DRIVER`], and the worker runs under that name the driver its
//! configuration binds (`[model] driver`). With none bound, nothing runs
//! there and every request answers 404.

use std::sync::RwLock;

use serde_json::Value;

use crate::bootstrap::BuiltinProgram;

/// A driver bound to serve the API requests.
#[derive(Debug, Clone)]
pub struct Driver {
    /// What its configuration names it by: a name, or a path.
    pub name: String,
    pub component: &'static [u8],
    /// As [`BuiltinProgram::source`].
    pub source: &'static str,
    /// Its knobs, opaque here.
    pub args: Value,
}

/// What the boot bound: the knobs a launched driver is given, whether the
/// host itself runs a program under the API routes, and, where it runs none,
/// what a request is told of the driver to bind.
#[derive(Debug, Clone)]
struct Bound {
    args: Option<Value>,
    routed: bool,
    hint: Option<String>,
}

static BOUND: RwLock<Bound> = RwLock::new(Bound {
    args: None,
    routed: false,
    hint: None,
});

impl Bound {
    fn of(args: Option<Value>, builtins: &[BuiltinProgram]) -> Self {
        Self {
            args,
            routed: builtins.iter().any(|program| serves_a_route(program.name)),
            hint: None,
        }
    }
}

/// Binds the knobs `args`, whichever of `builtins` run the API routes, and
/// the `hint` a request is given where none does. Knobs alone bind no
/// program: a browser's page installs its own, after the boot.
pub(crate) fn bind(args: Option<Value>, hint: Option<String>, builtins: &[BuiltinProgram]) {
    *BOUND.write().unwrap() = Bound {
        hint,
        ..Bound::of(args, builtins)
    };
}

/// The knobs a launched driver is given, where any are bound.
pub(crate) fn args() -> Option<Value> {
    BOUND.read().unwrap().args.clone()
}

/// Whether the host itself gave the API routes a program to run.
pub(crate) fn is_bound() -> bool {
    BOUND.read().unwrap().routed
}

/// Whether `name` is the one the API requests run, [`client::DRIVER`].
#[must_use]
pub fn serves_a_route(name: &str) -> bool {
    name == client::DRIVER
}

/// The path of a launch's input, where it is an Envelope that states one:
/// read without building the body.
#[must_use]
pub fn input_path(input: &str) -> String {
    #[derive(serde::Deserialize)]
    struct Path {
        #[serde(default)]
        path: String,
    }
    serde_json::from_str::<Path>(input)
        .map(|p| p.path)
        .unwrap_or_default()
}

/// `builtins` with [`client::DRIVER`] running `driver`, where one is bound:
/// with none, the API requests run nothing.
#[must_use]
pub fn route(mut builtins: Vec<BuiltinProgram>, driver: Option<&Driver>) -> Vec<BuiltinProgram> {
    builtins.retain(|builtin| !serves_a_route(builtin.name));
    let Some(driver) = driver else {
        return builtins;
    };
    builtins.push(BuiltinProgram {
        name: client::DRIVER,
        component: driver.component,
        source: driver.source,
    });
    builtins
}

/// Whether `input` is an Envelope asking for the start check
/// ([`client::DRIVER_CHECK`]), which the worker alone launches.
pub(crate) fn asks_for_the_check(input: &str) -> bool {
    input_path(input).trim_end_matches('/') == client::DRIVER_CHECK
}

/// What an API request is told with no driver bound and nothing installed
/// under [`client::DRIVER`], with the boot's hint of the one to bind. The
/// gateway answers it as a 404 by its first words ([`client::NO_DRIVER`]).
pub(crate) fn refusal() -> String {
    refused(BOUND.read().unwrap().hint.as_deref())
}

/// [`refusal`], with `hint`, where there is one, in place of the README's
/// name alone.
fn refused(hint: Option<&str>) -> String {
    let listed = hint.unwrap_or("drivers/README.md lists each model's");
    format!(
        "{}, so nothing answers this route. Bind one in the configuration (`driver = \"<name>\"` \
         under `[model]`) or with `--driver <name>`: {listed}. `pie run` needs none",
        client::NO_DRIVER
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn builtin(name: &'static str, component: &'static [u8]) -> BuiltinProgram {
        BuiltinProgram {
            name,
            component,
            source: name,
        }
    }

    fn builtins() -> Vec<BuiltinProgram> {
        vec![builtin("prefill", b"prefill")]
    }

    fn runs(programs: &[BuiltinProgram]) -> Vec<(&str, &[u8])> {
        programs.iter().map(|p| (p.name, p.component)).collect()
    }

    #[test]
    fn the_bound_driver_runs_under_one_name_and_no_other() {
        let latent = Driver {
            name: "latent".into(),
            component: b"latent",
            source: "latent",
            args: Value::Null,
        };
        let driven_name = [(client::DRIVER, &b"latent"[..])];
        let driven = route(builtins(), Some(&latent));
        let mut want = vec![("prefill", &b"prefill"[..])];
        want.extend(driven_name);
        assert_eq!(runs(&driven), want);
        assert_eq!(driven[1].source, "latent");
        // Of a build that embeds no built-in too.
        assert_eq!(runs(&route(Vec::new(), Some(&latent))), driven_name);
        // With none, the requests run nothing: a built-in under the name is no
        // driver.
        let mut squatter = builtins();
        squatter.push(builtin(client::DRIVER, b"other"));
        assert_eq!(runs(&route(squatter, None)), runs(&builtins()));
        assert!(serves_a_route(client::DRIVER));
        assert!(!serves_a_route("chatml"));
    }

    #[test]
    fn an_envelope_s_path_is_read_without_its_body() {
        assert_eq!(
            input_path(r#"{"path":"/v1/messages","body":{"big":[1,2,3]}}"#),
            "/v1/messages"
        );
        assert_eq!(input_path(r#"{"messages":[]}"#), "");
        assert_eq!(input_path("not json"), "");
    }

    #[test]
    fn knobs_alone_bind_no_program() {
        let args = Some(serde_json::json!({"format": "a"}));
        let alone = Bound::of(args.clone(), &route(builtins(), None));
        assert!(!alone.routed);
        assert_eq!(alone.args, args);
        let latent = Driver {
            name: "latent".into(),
            component: b"latent",
            source: "latent",
            args: Value::Null,
        };
        assert!(Bound::of(args, &route(builtins(), Some(&latent))).routed);
        assert!(!Bound::of(None, &[]).routed);
    }

    #[test]
    fn only_the_check_s_path_asks_for_it() {
        let input = |path: &str| serde_json::json!({"path": path, "body": {}}).to_string();
        assert!(asks_for_the_check(&input("/driver/check")));
        assert!(asks_for_the_check(&input("/driver/check/")));
        for other in [
            input("/v1/chat/completions"),
            input(""),
            "/driver/check".into(),
            "[]".into(),
        ] {
            assert!(!asks_for_the_check(&other), "{other}");
        }
    }

    #[test]
    fn a_route_with_no_driver_bound_is_told_so_by_its_first_words() {
        assert!(refusal().starts_with(client::NO_DRIVER));
        assert!(refusal().contains("--driver") && refusal().contains("drivers/README.md"));
        let hint = "drivers/README.md lists `driver = \"llama\"` for `llama32_1b`";
        assert!(refused(Some(hint)).starts_with(client::NO_DRIVER));
        assert!(refused(Some(hint)).contains(hint));
    }
}
