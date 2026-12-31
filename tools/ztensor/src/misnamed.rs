//! A path an importer's `precisions` states and no weight has: a weight meant
//! by it would be stored as any other, and nothing would say so.

use std::collections::BTreeSet;

use anyhow::{Result, anyhow, bail};
use poem::Arg;
use poem::star::Program;

/// The most names offered for one misspelled.
const OFFERED: usize = 3;

/// Refuses each path `program`'s importer departs by at `target` that names no
/// weight of it, nor of another form of its family: a path may be one size's,
/// or of a part its other arguments leave out (`-a vision=false`).
pub fn refused(program: &Program, target: Option<poem::Dtype>) -> Result<()> {
    let of = |program: &Program| program.unmatched(target).map_err(|why| anyhow!("{why:#}"));
    let mut stray = of(program)?;
    let own = program.args().get("size").cloned();
    let sizes: Vec<Option<Arg>> = std::iter::once(own)
        .chain(program.sizes().into_iter().map(|size| Some(Arg::Str(size))))
        .collect();
    // Each size under its arguments as stated, then under none of them.
    let forms = [program.args().clone(), poem::Args::new()]
        .into_iter()
        .flat_map(|args| {
            sizes.iter().map(move |size| match size {
                Some(size) => args.clone().with("size", size.clone()),
                None => args.clone(),
            })
        });
    for args in forms {
        if stray.is_empty() {
            break;
        }
        // (a size its other arguments do not fit names nothing here)
        if let Ok(other) = program.with_args(&args) {
            let unmatched = of(&other)?;
            stray.retain(|path| unmatched.contains(path));
        }
    }
    if stray.is_empty() {
        return Ok(());
    }
    let any_layer = |path: &String| {
        let named = |part| match str::parse::<u32>(part) {
            Ok(_) => "*",
            Err(_) => part,
        };
        path.split('.').map(named).collect::<Vec<_>>().join(".")
    };
    let weights: BTreeSet<String> = ["**", "experts"]
        .iter()
        .flat_map(|all| program.named(all))
        .map(|path| any_layer(&path))
        .collect();
    let said: Vec<String> = (stray.iter())
        .map(|path| {
            format!(
                "  `{path}`: nearest are {}",
                nearest(path, &weights).join(", ")
            )
        })
        .collect();
    bail!(
        "the importer's `precisions` names what is no weight of this model:\n{}",
        said.join("\n")
    );
}

/// Those of `weights` spelled most like `path`, nearest first.
fn nearest(path: &str, weights: &BTreeSet<String>) -> Vec<String> {
    let mut near: Vec<(usize, &String)> = weights.iter().map(|w| (apart(path, w), w)).collect();
    near.sort();
    (near.into_iter().take(OFFERED))
        .map(|(_, weight)| format!("`{weight}`"))
        .collect()
}

/// How many letters put in, taken out or changed make `a` of `b`.
fn apart(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.chars().enumerate() {
        let mut left_above = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let above = row[j + 1];
            let changed = left_above + usize::from(x != *y);
            row[j + 1] = changed.min(above + 1).min(row[j] + 1);
            left_above = above;
        }
    }
    row[b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_misspelled_path_is_offered_the_nearest_weights() {
        let weights = [
            "blocks.*.mlp.fc1.w",
            "blocks.*.attn.q.w",
            "head.w",
            "stem.w",
        ]
        .map(String::from)
        .into();
        let near = nearest("blocks.*.mlp.fc_1.w", &weights);
        assert_eq!(near[0], "`blocks.*.mlp.fc1.w`");
        assert_eq!(near.len(), OFFERED);
    }
}
