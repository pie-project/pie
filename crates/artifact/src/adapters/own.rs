//! An adapter of a method of one's own (`[[adapters]] method = "ia3.poem"`):
//! a folder whose adapter_model.safetensors holds, for each module it
//! corrects, the banks its method states, each named `<module>.<bank>`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use poem::import::lay::Shapes;
use poem::star::{Method, Program};

use super::{Fitted, Refused, open, refused, split, values_of};

/// What one place holds: the rank its banks are shaped at, and each bank's
/// shape and values, a page an expert where it is an `expert_bank`.
#[derive(Clone, Debug)]
pub(super) struct Own {
    pub(super) rank: u32,
    pub(super) banks: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

/// A bank of a module, its shape and its values.
type Bank = (Vec<usize>, Vec<f32>);

/// The method `file` names: one that ships, or a path. None is LoRA, which
/// PEFT's folders are read by.
///
/// # Errors
///
/// No such file, or one that is no method.
pub fn method(file: &str) -> Result<Option<Method>, Refused> {
    let dirs = poem_compiler::catalog::models_dirs();
    let ships = |dir: &&std::path::PathBuf| dir.join("lib/adapters").join(file).is_file();
    // One that doesn't ship is a path, which reads the library beside it, or
    // is told as missing.
    let held = || dirs.iter().find(|dir| dir.is_dir());
    let models = (dirs.iter().find(ships).or_else(held)).map_or(Path::new(""), |dir| dir);
    let method = Method::open(models, file)
        .map_err(|why| Refused(format!("the method `{file}`: {why:#}")))?;
    Ok((method != *Method::lora()).then_some(method))
}

/// The adapter in the folder `dir`, laid onto `program` by `method`: its
/// banks at `rank`, else at the rank the folder's adapter_config.json states.
///
/// # Errors
///
/// A bank its method does not keep, or keeps in another shape; a module that
/// holds one of them and not another; a module the program has no `linear`
/// for, or holds split or joined.
pub(super) fn read(
    dir: &Path,
    program: &Program,
    method: &Method,
    rank: Option<u32>,
) -> Result<Fitted, Refused> {
    let said = |why: String| refused(dir, why);
    let named = method.name();
    let stated = || {
        let config = std::fs::read(dir.join("adapter_config.json")).ok()?;
        let config: serde_json::Value = serde_json::from_slice(&config).ok()?;
        config["r"].as_u64()?.try_into().ok()
    };
    // (a method whose banks have no rank is asked them at 1)
    let rank = rank.or_else(stated).unwrap_or(1);
    let source = open(dir)?;
    let mut modules: BTreeMap<String, BTreeMap<String, Bank>> = BTreeMap::new();
    let mut hasher = blake3::Hasher::new();
    hasher.update(&method.digest());
    let mut names: Vec<&str> = source.names().collect();
    names.sort_unstable();
    for name in names {
        let own = name.strip_prefix("base_model.model.").unwrap_or(name);
        let own = own.strip_suffix(".weight").unwrap_or(own);
        let (module, bank) = own
            .rsplit_once('.')
            .ok_or_else(|| said(format!("`{name}` names no `<module>.<bank>`")))?;
        let tensor = (source.tensor(name)).map_err(|e| said(format!("`{name}`: {e}")))?;
        let shape: Vec<usize> = tensor.shape().iter().map(|&n| n as usize).collect();
        let values = values_of(&tensor).map_err(said)?;
        for part in [module.as_bytes(), bank.as_bytes()] {
            hasher.update(&(part.len() as u64).to_le_bytes());
            hasher.update(part);
        }
        for extent in &shape {
            hasher.update(&(*extent as u64).to_le_bytes());
        }
        for value in &values {
            hasher.update(&value.to_le_bytes());
        }
        let banks = modules.entry(module.to_string()).or_default();
        banks.insert(bank.to_string(), (shape, values));
    }
    if modules.is_empty() {
        return Err(said("it holds no tensor".to_string()));
    }
    let own = laid(program, method, rank, &modules).map_err(said)?;
    let left = modules.keys().find(|module| !own.1.contains(*module));
    if let Some(module) = left {
        return Err(said(format!(
            "`{}`: `{named}` corrects no module `{module}`: the model reads no such tensor as a \
             `linear` or an `expert_bank`",
            program.entry()
        )));
    }
    Ok(Fitted {
        identity: hasher.finalize().into(),
        sites: BTreeMap::new(),
        own: own.0,
    })
}

/// Each place of `program` that `modules` correct, and the modules laid.
fn laid(
    program: &Program,
    method: &Method,
    rank: u32,
    modules: &BTreeMap<String, BTreeMap<String, Bank>>,
) -> Result<(BTreeMap<String, Own>, BTreeSet<String>), String> {
    let (entry, named) = (program.entry(), method.name());
    let tensor = |module: &str| format!("{module}.weight");
    // Each module's own matrix, by the `linear` that reads its tensor.
    let linears = program
        .read_linears()
        .map_err(|e| format!("`{entry}`: {e:#}"))?;
    let tail = |name: &str| name.rfind("layers.").map(|at| name[at..].to_string());
    let shapes: Shapes = (modules.keys())
        .filter_map(|module| {
            let asked = tensor(module);
            let same = |read: &String| {
                *read == asked || (tail(read).is_some() && tail(read) == tail(&asked))
            };
            let linear = linears.iter().find(|at| at.tensors.iter().any(same))?;
            Some((asked, [linear.shape[0] / linear.experts, linear.shape[1]]))
        })
        .collect();
    let sites = (program.sites(&shapes)).map_err(|e| format!("`{entry}`: {e:#}"))?;
    let mut places = BTreeMap::new();
    let mut done = BTreeSet::new();
    for site in &sites.sites {
        let at = |why: &str| format!("`{entry}`: `{named}` corrects no `{}`: {why}", site.path);
        let legs = site.legs.as_ref().map_err(|why| at(why))?;
        let [outputs, inputs] = [site.shape[0] / site.experts, site.shape[1]];
        let stated = (method.banks([outputs as u64, inputs as u64], rank))
            .map_err(|why| format!("{why:#}"))?;
        let mut whole: Vec<Vec<f32>> = vec![Vec::new(); stated.len()];
        for legs in split(legs, outputs) {
            // (a method may do anything with a row, so no part of one is told
            // what the rest of it holds)
            let [leg] = &legs[..] else {
                return Err(at("the model joins several tensors in it"));
            };
            let own = !leg.turned
                && leg.rows.iter().copied().eq(0..outputs)
                && leg.cols.iter().copied().eq(0..inputs);
            let module = leg.tensor.strip_suffix(".weight").unwrap_or(&leg.tensor);
            let banks = modules.get(module).ok_or_else(|| {
                at(&format!(
                    "the adapter leaves `{module}` alone, an expert of it"
                ))
            })?;
            if !own {
                return Err(at(&format!("the model holds a part of `{module}` there")));
            }
            let kept = || {
                let kept: Vec<String> =
                    stated.iter().map(|(b, s)| format!("`{b}` {s:?}")).collect();
                kept.join(", ")
            };
            if let Some(odd) = banks
                .keys()
                .find(|b| !stated.iter().any(|(own, _)| own == *b))
            {
                return Err(format!(
                    "`{module}.{odd}` is no bank of `{named}`: it keeps {}",
                    kept()
                ));
            }
            for ((bank, shape), whole) in stated.iter().zip(&mut whole) {
                let (held, values) = banks.get(bank).ok_or_else(|| {
                    format!("`{module}` holds no `{bank}`, which `{named}` keeps")
                })?;
                if !held.iter().map(|&n| n as u64).eq(shape.iter().copied()) {
                    return Err(format!(
                        "`{module}.{bank}` is {held:?}, and `{named}` keeps {shape:?} there"
                    ));
                }
                whole.extend_from_slice(values);
            }
            done.insert(module.to_string());
        }
        let banks = stated
            .into_iter()
            .zip(whole)
            .map(|((bank, shape), values)| {
                let own = shape.iter().map(|&n| n as usize);
                let shape: Vec<usize> = match (site.experts, shape.len()) {
                    (1, _) => own.collect(),
                    (experts, 1) => [experts, 1].into_iter().chain(own).collect(),
                    (experts, _) => std::iter::once(experts).chain(own).collect(),
                };
                (bank, (shape, values))
            });
        let banks = banks.collect();
        places.insert(site.path.clone(), Own { rank, banks });
    }
    Ok((places, done))
}
