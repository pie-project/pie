//! Device profiles: the hardware-dependent decisions a backend exposes, read
//! from layered TOML files (a checked-in family file, a checked-in device
//! file, the user's file) against a [`Registry`], each layer checked against
//! the probed facts and applied whole or not at all.

pub mod curves;
pub mod files;
pub mod ladder;
pub mod profile;
pub mod rates;
pub mod region;
pub mod registry;
pub mod render;
pub mod routes;
pub mod search;
pub mod shelf;
pub mod spec;
pub mod tune;
pub mod vendor;
pub mod when;

pub use ladder::{Anywhere, Decision, Ladder, Mark, Pick, Point, Rung};
pub use profile::{Candidate, Facts, Pair, Profile, Report, Source, coord};
pub use profile_macros::Decision;
pub use region::{Region, Set};
pub use registry::{API, Diagnostic, File, Refusal, Registry, Strict, Target};
pub use shelf::{
    MEASURED_SUFFIX, Shelf, export, export_rates, export_reporting, id_of, measured_name,
    merge_committed, settles_carried,
};
pub use spec::{Alternative, Constant, Domain, Kind, Shape, Sort, Spec, Tune, Value, Var};
pub use when::When;

/// The backends `pie-tune` can measure.
const TUNABLE: &[&str] = &["metal", "cuda", "vulkan"];

/// What `pie` prints when a device runs without a profile measured on it.
fn untuned_hint(device: &str, backend: &str, id: &str, report: &Report) -> String {
    let mut out = if report.layers.is_empty() {
        format!("{device}: no profile for it, running the registry defaults.")
    } else {
        format!(
            "{device}: running {}: {}.",
            report.describe(),
            report.what_was_measured()
        )
    };
    for (source, why) in &report.rejected {
        out.push_str(&format!("\n  {source} was not used: {why}"));
    }
    if TUNABLE.contains(&backend) {
        out.push_str(&format!(
            "\nTo tune it (minutes; --full for a file to contribute):\n    \
             pie-tune {backend}\n\
             and consider contributing the result:\n    \
             pie-tune profile export {id} {backend} > {id}.toml\n\
             and open a PR at https://github.com/pie-project/pie adding it under \
             crates/backend-{backend}/profiles/. The file holds device facts and measured \
             numbers, nothing else."
        ));
    } else {
        out.push_str(&format!(
            "\nTo tune it, start from the profile it runs now:\n    \
             pie-tune profile dump {backend} > {id}.toml\n\
             change what you measure, point `[engine] profile` at `{id}.toml`, \
             and consider contributing `{id}.toml` in a PR at https://github.com/pie-project/pie \
             under crates/backend-{backend}/profiles/. The file holds device facts and measured \
             numbers, nothing else."
        ));
    }
    out
}
