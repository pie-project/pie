//! A family's closure: every older deployment of its packages gated against
//! the program of its size, each over a fixture checkpoint of the size's
//! release, the way the family's fixture builder writes it.

use std::collections::BTreeMap;
use std::fmt::Debug;
use std::path::Path;

use poem::star::{Program, Source, same_lanes};

use super::{Ids, Scratch, acts_by_group, gate, gate_as_stored, gate_by_target, knobs, models};

/// How many deployments passed each gate: `gate`, `gate_by_target` (every
/// deployment of one dtype) and `gate_as_stored` (every deployment whose
/// release a layout stores).
#[derive(Debug, PartialEq, Eq)]
pub struct Gated {
    pub weighed: usize,
    pub targeted: usize,
    pub stored: usize,
}

/// Every deployment of `packages` gated by the entry `entries` names for its
/// model id: `gate` and `gate_by_target` over the release it is imported
/// from (`imported`), `gate_as_stored` over the layout `stored_as` says a
/// release stores its one dtype in, which `gate` and `gate_by_target` then
/// read too. `write(dir, id, layout)` writes a size's fixture; `ids` are
/// the release's tokenizer's added tokens, where a part reads stills.
/// Panics listing every failure.
pub fn gate_family<L: Copy + Ord + Debug>(
    packages: &[&str],
    entries: &BTreeMap<&str, &str>,
    ids: Option<&Ids>,
    imported: L,
    stored_as: impl Fn(poem::Dtype) -> Option<L>,
    write: impl Fn(&Path, &str, L) -> ztensor::Source,
) -> Gated {
    let mut gated = Gated {
        weighed: 0,
        targeted: 0,
        stored: 0,
    };
    let mut failed = Vec::new();
    let mut fixtures: BTreeMap<(String, L), (Scratch, ztensor::Source)> = BTreeMap::new();
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| packages.contains(&p.name())))
    {
        let id = d.model.id.as_str();
        let entry = entries
            .get(id)
            .unwrap_or_else(|| panic!("`{}`: no program serves `{id}`", d.name));
        let one = match d.deploy.weights[..] {
            [one] => Some(one.dtype),
            _ => None,
        };
        let as_stored = one.and_then(&stored_as);
        let layout = as_stored.unwrap_or(imported);
        let (_, src) = fixtures.entry((id.to_string(), layout)).or_insert_with(|| {
            let dir = Scratch::new(&format!("{id}-{layout:?}"));
            let src = write(dir.path(), id, layout);
            (dir, src)
        });
        let src = &*src;
        match gate(&d.name, entry, Some(src), ids) {
            Ok(alike) if alike.contract => gated.weighed += 1,
            Ok(alike) => failed.push(format!("gate `{}`: no contract read: {alike:?}", d.name)),
            Err(e) => failed.push(format!("gate: {e}")),
        }
        if one.is_some() {
            match gate_by_target(&d.name, entry, Some(src), ids) {
                Ok(_) => gated.targeted += 1,
                Err(e) => failed.push(format!("gate_by_target: {e}")),
            }
        }
        if as_stored.is_some() {
            match gate_as_stored(&d.name, entry, src, ids) {
                Ok(_) => gated.stored += 1,
                Err(e) => failed.push(format!("gate_as_stored: {e}")),
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
    gated
}

/// Whether a quantization stated for `group`'s activations reaches its
/// weights in the program `entry` as `deployment` serves it: held at NVFP4,
/// which forms a product with quantized activations, the group's weights
/// trace otherwise with it than without. (A dtype that forms none, bf16 or
/// u4g64, reads its activations as they are whatever its group states.)
pub fn acts_reach(deployment: &str, entry: &str, group: &str) -> Result<(), String> {
    let d = poem_compiler::catalog::deployment(deployment)
        .ok_or_else(|| format!("the catalog serves no `{deployment}`"))?;
    let program = Program::open(&Source::dir(models()), entry).map_err(|e| format!("{e:#}"))?;
    let mut knobs = knobs(d)?;
    acts_by_group(&mut knobs, program.groups())?;
    for (name, precision) in &mut knobs.precisions {
        if program.groups().get(name).is_some_and(|g| g == group) {
            precision.dtype = poem::Dtype::Nvfp4;
        }
    }
    let trace = |knobs: &_| {
        program
            .trace(&d.name, poem::Platform::Cuda, knobs)
            .map_err(|e| format!("`{entry}` does not trace: {e:#}"))
    };
    let plain = trace(&knobs)?;
    knobs
        .act
        .get_or_insert_default()
        .insert(group.to_string(), poem_ir::ActQuant::Nvfp4);
    match same_lanes(&plain, &trace(&knobs)?) {
        Ok(_) => Err(format!(
            "`{entry}`: the group `{group}`'s activations are quantized nowhere"
        )),
        Err(_) => Ok(()),
    }
}
