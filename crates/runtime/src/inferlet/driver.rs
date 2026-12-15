//! Which program serves the API routes (`client::COMPAT_ROUTES`' names) for
//! the model this worker serves. A model a package describes keeps the
//! built-in of each name. A model a program describes is served by the driver
//! it states (`model(..., driver = "chatml")`), under every one of them; one
//! stating none is served by whatever the operator installs under them, or
//! refused by name. The driver's name means nothing more here: it is looked
//! up among those this build embeds.

use anyhow::{Result, bail};
use poem::star::Program;

use crate::bootstrap::BuiltinProgram;

/// Whether `name` is one the API routes run.
#[must_use]
pub fn serves_a_route(name: &str) -> bool {
    client::COMPAT_ROUTES.iter().any(|(_, run)| *run == name)
}

/// `builtins` as they serve the model `served` describes, where a program
/// does: the API routes' names run the driver it states, of `drivers`, or
/// nothing where it states none.
///
/// # Errors
///
/// It states a driver that is not among `drivers`. With no `drivers` at all
/// (a build that embeds none) its routes are left with nothing to run.
pub fn route(
    builtins: Vec<BuiltinProgram>,
    drivers: &[BuiltinProgram],
    served: Option<&Program>,
) -> Result<Vec<BuiltinProgram>> {
    let Some(program) = served else {
        return Ok(builtins);
    };
    let entry = program.entry();
    let driver = match program.driver() {
        Some((name, _)) => find(entry, &name, drivers)?,
        None => {
            tracing::info!(
                entry,
                "the model states no driver: its API routes answer only with a program \
                 installed under their names"
            );
            None
        }
    };
    Ok(builtins
        .into_iter()
        .filter_map(|builtin| {
            if !serves_a_route(builtin.name) {
                return Some(builtin);
            }
            driver.map(|driver| BuiltinProgram {
                name: builtin.name,
                ..driver
            })
        })
        .collect())
}

/// The driver `entry` states by `name`, of `drivers`; none where there are
/// none to look among.
pub fn find(entry: &str, name: &str, drivers: &[BuiltinProgram]) -> Result<Option<BuiltinProgram>> {
    if drivers.is_empty() {
        return Ok(None);
    }
    match drivers.iter().find(|driver| driver.name == name) {
        Some(driver) => Ok(Some(*driver)),
        None => bail!(
            "`{entry}` states the driver `{name}`, and this build embeds no driver so named; it \
             embeds {}",
            drivers
                .iter()
                .map(|driver| format!("`{}`", driver.name))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// The entry of the model served where it states no driver to serve the API
/// routes.
pub(crate) fn undriven() -> Option<String> {
    let served = crate::catalog::served_program()?;
    let program = &served.program()?.program;
    program
        .driver()
        .is_none()
        .then(|| program.entry().to_string())
}

/// What a request to an API route is told where `entry`'s model states no
/// driver and nothing is installed under `name`. The gateway answers it as a
/// 422 by its first words ([`client::NO_DRIVER`]).
pub(crate) fn refusal(entry: &str, name: &str) -> String {
    format!(
        "{}: `{entry}` names none to answer a request by, so this route serves nothing. State the \
         one that serves it in the entry (`model(..., driver = \"...\")`), or install a program \
         under the name `{name}`",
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

    /// A program whose model states `driver`, where any.
    fn program(driver: Option<&str>) -> Program {
        let states = driver.map_or(String::new(), |name| format!(", driver = \"{name}\""));
        let entry = format!("MODEL = model(struct(), lambda s, inputs: None{states})\n");
        let source = poem::star::Source::files([("entry.poem", entry.as_str())]).unwrap();
        Program::open(&source, "entry.poem").unwrap_or_else(|e| panic!("{e:#}"))
    }

    fn runs(programs: &[BuiltinProgram]) -> Vec<(&str, &[u8])> {
        programs.iter().map(|p| (p.name, p.component)).collect()
    }

    #[test]
    fn a_route_runs_the_driver_its_model_states() {
        let drivers = [builtin("chatml", b"chatml"), builtin("latent", b"latent")];
        // A package keeps the built-ins.
        let kept = route(builtins(), &drivers, None).unwrap();
        assert_eq!(runs(&kept), runs(&builtins()));
        // A program's driver takes the routes' names, and no other.
        let driven = route(builtins(), &drivers, Some(&program(Some("latent")))).unwrap();
        assert_eq!(
            runs(&driven),
            [
                ("compat-openai", &b"latent"[..]),
                ("compat-anthropic", b"latent"),
                ("prefill", b"prefill"),
            ]
        );
        assert_eq!(driven[0].source, "latent");
        // One stating none leaves them nothing to run.
        let bare = route(builtins(), &drivers, Some(&program(None))).unwrap();
        assert_eq!(runs(&bare), [("prefill", &b"prefill"[..])]);
    }

    #[test]
    fn a_driver_no_build_embeds_is_refused_by_name() {
        let drivers = [builtin("chatml", b"chatml"), builtin("latent", b"latent")];
        let why = route(builtins(), &drivers, Some(&program(Some("mine"))))
            .unwrap_err()
            .to_string();
        assert!(
            why.contains("`entry.poem` states the driver `mine`")
                && why.contains("`chatml`, `latent`"),
            "{why}"
        );
        // A build embedding none has none to look among.
        let none = route(builtins(), &[], Some(&program(Some("mine")))).unwrap();
        assert_eq!(runs(&none), [("prefill", &b"prefill"[..])]);
    }
}
