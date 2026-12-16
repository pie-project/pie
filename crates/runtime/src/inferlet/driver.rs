//! Which program serves the API routes (`client::COMPAT_ROUTES`' names): the
//! driver the worker's configuration binds (`[model] driver`), under every one
//! of them. With none bound a model a program describes has nothing to run
//! there and its routes answer 404; one an older package describes keeps the
//! built-in of each name.

use std::sync::RwLock;

use serde_json::Value;

use crate::bootstrap::BuiltinProgram;

/// A driver bound to the API routes.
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

/// What the boot bound: the knobs a launched driver is given, and whether
/// the host itself runs a program under the API routes.
#[derive(Debug, Clone)]
struct Bound {
    args: Option<Value>,
    routed: bool,
}

static BOUND: RwLock<Bound> = RwLock::new(Bound {
    args: None,
    routed: false,
});

impl Bound {
    fn of(args: Option<Value>, builtins: &[BuiltinProgram]) -> Self {
        Self {
            args,
            routed: builtins.iter().any(|program| serves_a_route(program.name)),
        }
    }
}

/// Binds the knobs `args`, and whichever of `builtins` run the API routes.
/// Knobs alone bind no program: a browser's page installs its own, after the
/// boot.
pub(crate) fn bind(args: Option<Value>, builtins: &[BuiltinProgram]) {
    *BOUND.write().unwrap() = Bound::of(args, builtins);
}

/// The knobs a launched driver is given, where any are bound.
pub(crate) fn args() -> Option<Value> {
    BOUND.read().unwrap().args.clone()
}

/// Whether the host itself gave the API routes a program to run.
pub(crate) fn is_bound() -> bool {
    BOUND.read().unwrap().routed
}

/// Whether `name` is one the API routes run.
#[must_use]
pub fn serves_a_route(name: &str) -> bool {
    client::COMPAT_ROUTES.iter().any(|(_, run)| *run == name)
}

/// `builtins` with the API routes' names running `driver`. With none, they
/// run nothing for a model a program describes (`program`), and the built-ins
/// for one a package does.
#[must_use]
pub fn route(
    mut builtins: Vec<BuiltinProgram>,
    driver: Option<&Driver>,
    program: bool,
) -> Vec<BuiltinProgram> {
    if driver.is_some() || program {
        builtins.retain(|builtin| !serves_a_route(builtin.name));
    }
    let Some(driver) = driver else {
        return builtins;
    };
    for (_, name) in client::COMPAT_ROUTES {
        if !builtins.iter().any(|builtin| builtin.name == *name) {
            builtins.push(BuiltinProgram {
                name,
                component: driver.component,
                source: driver.source,
            });
        }
    }
    builtins
}

/// What a request to an API route is told with no driver bound and nothing
/// installed under its name. The gateway answers it as a 404 by its first
/// words ([`client::NO_DRIVER`]).
pub(crate) fn refusal() -> String {
    format!(
        "{}, so nothing answers this route. Bind one in the configuration (`driver = \"<name>\"` \
         under `[model]`) or with `--driver <name>`: drivers/README.md lists each model's. `pie \
         run` needs none",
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
        vec![
            builtin("compat-openai", b"compat"),
            builtin("compat-anthropic", b"compat"),
            builtin("prefill", b"prefill"),
        ]
    }

    fn runs(programs: &[BuiltinProgram]) -> Vec<(&str, &[u8])> {
        programs.iter().map(|p| (p.name, p.component)).collect()
    }

    #[test]
    fn the_bound_driver_takes_every_route_and_no_other_name() {
        let latent = Driver {
            name: "latent".into(),
            component: b"latent",
            source: "latent",
            args: Value::Null,
        };
        let every_route = [
            ("compat-openai", &b"latent"[..]),
            ("compat-anthropic", b"latent"),
            ("compat-gemini", b"latent"),
        ];
        // Over a package's model as over a program's.
        for program in [true, false] {
            let driven = route(builtins(), Some(&latent), program);
            let mut want = vec![("prefill", &b"prefill"[..])];
            want.extend(every_route);
            assert_eq!(runs(&driven), want);
            assert_eq!(driven[1].source, "latent");
        }
        // Of a build that embeds no built-in too.
        assert_eq!(runs(&route(Vec::new(), Some(&latent), true)), every_route);
        // With none, a program's routes run nothing and a package's the built-ins.
        let bare = route(builtins(), None, true);
        assert_eq!(runs(&bare), [("prefill", &b"prefill"[..])]);
        assert_eq!(runs(&route(builtins(), None, false)), runs(&builtins()));
    }

    #[test]
    fn knobs_alone_bind_no_program() {
        let args = Some(serde_json::json!({"format": "a"}));
        let alone = Bound::of(args.clone(), &route(builtins(), None, true));
        assert!(!alone.routed);
        assert_eq!(alone.args, args);
        let latent = Driver {
            name: "latent".into(),
            component: b"latent",
            source: "latent",
            args: Value::Null,
        };
        assert!(Bound::of(args, &route(builtins(), Some(&latent), true)).routed);
        assert!(!Bound::of(None, &[]).routed);
    }

    #[test]
    fn a_route_with_no_driver_bound_is_told_so_by_its_first_words() {
        assert!(refusal().starts_with(client::NO_DRIVER));
        assert!(refusal().contains("--driver") && refusal().contains("drivers/README.md"));
    }
}
