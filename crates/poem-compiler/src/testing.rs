//! The deployments tests name, in every crate that compiles a model: those
//! [`crate::catalog::deployment`] spells, and a program held at a mix of
//! precisions, which no one target is. A server reads a mix from the
//! checkpoint that stores it; a test without one names the dtype of its
//! weights itself, after an `@`: `{deployment}@{weights}={dtype},...`, e.g.
//! `gpt_oss(size=20b)-bf16-mxfp4-kv-bf16@experts=mxfp4`. The weights are the
//! routed experts' (`experts`), or those a path names as an importer's
//! `precisions` does (`embed`, `layers.**`, which reaches no expert), the later
//! over the earlier; one not named is laid as an import to the first dtype. A family may hold
//! sizes of the tests' own, which no release has, beside the tests
//! ([`SIZES`]): `flux2(size=mini)-bf16-kv-bf16` spells one as any size.

pub mod paired;

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

use poem::Precision;
use poem::star::{Deploy, Knobs, Program, Source, dtype_of};
use poem_ir::{Dtype, Platform, Trace};

use crate::catalog::{self, Deployment};

/// The tests' own sizes of the repository's families: `<entry>.poem` here
/// is read after the family's entry `models/<entry>.poem`, adding to its
/// `SIZES`.
const SIZES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/poem_compiler/sizes");

/// The deployment `name` spells: a mix ([`mixed`]), else one
/// [`catalog::deployment`] knows, else one of a size of the tests' own
/// ([`sized`]).
///
/// # Panics
///
/// Where `name` spells none, or its program does not serve it: a test names
/// a deployment it means to check.
#[must_use]
pub fn deployment(name: &str) -> Deployment {
    mixed(name)
        .or_else(|| catalog::deployment(name).cloned())
        .or_else(|| catalog::parse(name))
        .or_else(|| sized(name))
        .unwrap_or_else(|| panic!("`{name}` spells no deployment"))
}

/// The repository's programs with the family `entry` (`flux2.poem`) read
/// with the tests' own sizes after it ([`SIZES`]); `None` where it has none.
///
/// # Panics
///
/// Where the repository's models cannot be read.
#[must_use]
pub fn sized_source(entry: &str) -> Option<Source> {
    let sizes = std::fs::read_to_string(std::path::Path::new(SIZES).join(entry)).ok()?;
    let models = catalog::models_dir();
    let mut files = poem::star::shared_files(models)
        .unwrap_or_else(|why| panic!("the models under {models:?}: {why:#}"));
    let (_, text) = files.iter_mut().find(|(key, _)| key == entry)?;
    text.push('\n');
    text.push_str(&sizes);
    Some(Source::files(files).expect("the files are held"))
}

/// The deployment `name` spells of a family read with the tests' own sizes
/// after its entry ([`SIZES`]), its release read by its importer, once a
/// process; `None` where the family has no sizes of the tests' own.
///
/// # Panics
///
/// Where the family with its tests' sizes does not open, or does not serve
/// what `name` spells.
#[must_use]
pub fn sized(name: &str) -> Option<Deployment> {
    static SIZED: LazyLock<Mutex<HashMap<String, Deployment>>> = LazyLock::new(Default::default);
    if let Some(d) = SIZED.lock().expect("the sized lock").get(name) {
        return Some(d.clone());
    }
    let (stem, rest) = name.split_once('-')?;
    let program = Arc::new(with_sizes(stem)?);
    let served = |deploy: Deploy| {
        Deployment::of_target(Arc::clone(&program), deploy)
            .unwrap_or_else(|why| panic!("`{name}` is not served: {}", why.0))
    };
    let deploy = served(catalog::one_rank(Dtype::Bf16, Dtype::Bf16))
        .model
        .parse(rest)
        .unwrap_or_else(|| panic!("`{name}` spells no deployment of `{stem}`"));
    let d = Deployment {
        name: name.to_string(),
        ..served(deploy)
    };
    Some(
        SIZED
            .lock()
            .expect("the sized lock")
            .entry(name.to_string())
            .or_insert(d)
            .clone(),
    )
}

/// The program `stem` spells, its family read with the tests' own sizes
/// after its entry ([`SIZES`]) and its release by its importer; `None`
/// where the family has no sizes of the tests' own.
///
/// # Panics
///
/// Where the family with its tests' sizes does not open.
fn with_sizes(stem: &str) -> Option<Program> {
    let (file, args) = catalog::spelled_program(stem)?;
    let entry = format!("{file}.poem");
    let source = sized_source(&entry)?;
    let models = catalog::models_dir();
    let importers = models.parent().map_or_else(
        || std::path::PathBuf::from("importers"),
        |dir| dir.join("importers"),
    );
    Some(
        Program::open_with_importers(&source, &entry, &args, std::slice::from_ref(&importers))
            .unwrap_or_else(|why| panic!("`{stem}` does not open: {why:#}")),
    )
}

/// `name` with deploy `words` (`-tp2`, `-l1`) after its own, before the
/// weights a mix states.
#[must_use]
pub fn with(name: &str, words: &str) -> String {
    match name.split_once('@') {
        Some((named, groups)) => format!("{named}{words}@{groups}"),
        None => format!("{name}{words}"),
    }
}

/// The mix `name` spells (`{deployment}@{weights}={dtype},...`), named
/// as the deployment before the `@`; `None` where it states none.
///
/// # Panics
///
/// Where the deployment before the `@` is spelled by no program, a mix
/// is not `weights=dtype`, or its program does not serve it.
#[must_use]
pub fn mixed(name: &str) -> Option<Deployment> {
    let (name, mix) = name.split_once('@')?;
    let mix: Vec<(&str, &str)> = mix
        .split(',')
        .map(|stated| {
            stated
                .split_once('=')
                .unwrap_or_else(|| panic!("`{stated}` of `{name}` is no `weights=dtype`"))
        })
        .collect();
    let (entry, rest) = name
        .split_once('-')
        .unwrap_or_else(|| panic!("`{name}` spells no deployment"));
    let deploy = catalog::spelled_deploy(entry, rest)
        .or_else(|why| {
            let sized = || {
                let program = Arc::new(with_sizes(entry)?);
                let plain =
                    Deployment::of_target(program, catalog::one_rank(Dtype::Bf16, Dtype::Bf16));
                plain.ok()?.model.parse(rest)
            };
            sized().ok_or(why)
        })
        .unwrap_or_else(|why| panic!("`{name}` spells no deployment of `{entry}`: {}", why.0));
    Some(of_mix(name, entry, deploy, &mix))
}

/// The repository's program `entry` served as `deploy` states under `name`,
/// the weights each of `mix` names stored at its dtype.
fn of_mix(name: &str, entry: &str, deploy: Deploy, mix: &[(&str, &str)]) -> Deployment {
    let (stem, args) =
        catalog::spelled_program(entry).unwrap_or_else(|| panic!("`{entry}` spells no program"));
    let program = with_sizes(entry).unwrap_or_else(|| {
        Program::open_with_args(
            &Source::dir(catalog::models_dir()),
            &format!("{stem}.poem"),
            &args,
        )
        .unwrap_or_else(|why| panic!("`{entry}` does not open: {why:#}"))
    });
    let mut knobs = Knobs {
        kv: Some(deploy.kv),
        compute: Some(Dtype::Bf16),
        parts: Some((deploy.parts.iter().chain(&deploy.drafter).cloned()).collect()),
        layers: deploy.layers,
        yarn: deploy.yarn,
        ..Knobs::default()
    };
    knobs.precisions = program
        .laid(deploy.weights[0].dtype, &knobs)
        .unwrap_or_else(|why| panic!("`{name}`: {why:#}"));
    for (weights, word) in mix {
        let stored = dtype_of(word).unwrap_or_else(|| panic!("no dtype is spelled `{word}`"));
        let mut held = 0;
        for weight in program.named(weights) {
            knobs.precisions.insert(weight, Precision::of(stored));
            held += 1;
        }
        assert!(held > 0, "`{entry}` has no weight `{weights}`");
    }
    let digest = program
        .digest()
        .unwrap_or_else(|why| panic!("`{entry}` has no digest: {why:#}"));
    Deployment::of_served(Arc::new(program), name, knobs, deploy, digest)
        .unwrap_or_else(|why| panic!("`{name}` is not served: {}", why.0))
}

/// Each of [`catalog::entries`] imported to each of `formats` (its weights' one dtype
/// and its kv), one rank and no part, under its test spelling
/// ([`catalog::deployment`]): what a sweep checks of the programs, which no catalog
/// row lists. A format a program refuses is left out, its reason printed; a
/// program that admits none of them panics, since the sweep would pass over
/// it unseen.
pub fn targets(formats: &[(Dtype, Dtype)]) -> impl Iterator<Item = &'static Deployment> + use<> {
    let entries = catalog::entries();
    let slots: Vec<std::sync::Mutex<Vec<&'static Deployment>>> = entries
        .iter()
        .map(|_| std::sync::Mutex::default())
        .collect();
    let refused = std::sync::Mutex::new(Vec::new());
    let next = std::sync::atomic::AtomicUsize::new(0);
    on_threads(entries.len(), || {
        loop {
            let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(stem) = entries.get(at) else { break };
            let mut admitted = Vec::new();
            for &(weights, kv) in formats {
                let deploy = catalog::one_rank(weights, kv);
                let name = format!("{stem}-{deploy}");
                match catalog::spelled_target(&name, stem, deploy) {
                    Ok(d) => admitted.push(d),
                    Err(why) => eprintln!("no target `{name}`: {}", why.0),
                }
            }
            if admitted.is_empty() {
                refused
                    .lock()
                    .expect("the refusals' lock is poisoned")
                    .push(stem.as_str());
            }
            *slots[at].lock().expect("target slot") = admitted;
        }
    });
    let refused = refused
        .into_inner()
        .expect("the refusals' lock is poisoned");
    assert!(
        refused.is_empty(),
        "these programs admit none of {formats:?}, so a sweep passes over them: {refused:?}"
    );
    slots
        .into_iter()
        .flat_map(|slot| slot.into_inner().expect("target slot"))
}

/// The programs' targets `names` spell ([`catalog::deployment`]): a sweep's rows past
/// its formats, as a split, a part or a drafter. A target its program
/// refuses is left out, its reason printed; a name that spells none panics.
pub fn rows<'a>(names: &'a [&'a str]) -> impl Iterator<Item = &'static Deployment> + use<'a> {
    names.iter().filter_map(|name| {
        let (stem, rest) = name
            .split_once('-')
            .unwrap_or_else(|| panic!("`{name}` spells no target of a program"));
        let deploy = catalog::spelled_deploy(stem, rest)
            .unwrap_or_else(|why| panic!("`{name}` spells no target of a program: {}", why.0));
        catalog::spelled_target(name, stem, deploy)
            .inspect_err(|why| eprintln!("no target `{name}`: {}", why.0))
            .ok()
    })
}

/// `row` serving every part its model has: a sweep over the plain target
/// passes over what only a part reads, as a vision tower's pixels.
fn whole(row: &'static Deployment) -> &'static Deployment {
    if row.model.parts.is_empty() {
        return row;
    }
    let mut deploy = row.deploy.clone();
    deploy.parts.clone_from(&row.model.parts);
    let name = format!("{}-{deploy}", row.model.id);
    catalog::spelled_target(&name, &row.model.id, deploy)
        .unwrap_or_else(|why| panic!("no target `{name}`: {}", why.0))
}

/// Each of [`targets`] in `formats`, serving every part its model has
/// ([`whole`]), with its trace on `platform`, traced once a process: a test
/// binary's catalog sweeps share what the first of them traces, and only it
/// pays for the tracing.
pub fn traced(
    formats: &[(Dtype, Dtype)],
    platform: Platform,
) -> &'static [(&'static Deployment, Trace)] {
    type Traced = &'static [(&'static Deployment, Trace)];
    // (by the formats and the platform traced)
    type Key = (Vec<(Dtype, Dtype)>, Platform);
    static TRACED: LazyLock<Mutex<Vec<(Key, Traced)>>> = LazyLock::new(Default::default);
    // (held while the first traces: another sweep asking waits for it, not
    // tracing the catalog beside it)
    let mut held = TRACED.lock().expect("the traced lock");
    if let Some((_, traced)) = held
        .iter()
        .find(|(key, _)| key.0 == formats && key.1 == platform)
    {
        return traced;
    }
    let rows: Vec<&'static Deployment> = targets(formats).map(whole).collect();
    let slots: Vec<Mutex<Option<Trace>>> = rows.iter().map(|_| Mutex::new(None)).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    on_threads(rows.len(), || {
        loop {
            let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(row) = rows.get(at) else {
                break;
            };
            *slots[at].lock().expect("sweep slot") = Some(row.trace(platform));
        }
    });
    let traced: Traced = Vec::leak(
        (rows.into_iter().zip(slots))
            .filter_map(|(row, slot)| Some((row, slot.into_inner().expect("sweep slot")?)))
            .collect(),
    );
    held.push(((formats.to_vec(), platform), traced));
    traced
}

/// `f` over each of [`traced`]'s programs, on up to 32 threads; the results
/// in the order [`targets`] lists them.
pub fn over_traced<T: Send>(
    formats: &[(Dtype, Dtype)],
    platform: Platform,
    f: impl Fn(&Deployment, &Trace) -> T + Sync,
) -> Vec<T> {
    let traced = traced(formats, platform);
    let slots: Vec<Mutex<Option<T>>> = traced.iter().map(|_| Mutex::new(None)).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    on_threads(traced.len(), || {
        loop {
            let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some((row, trace)) = traced.get(at) else {
                break;
            };
            *slots[at].lock().expect("sweep slot") = Some(f(row, trace));
        }
    });
    slots
        .into_iter()
        .filter_map(|slot| slot.into_inner().expect("sweep slot"))
        .collect()
}

/// The sizes of a program that ask an op in a form no program's own default
/// size does, by what [`refused`] of every size finds past the defaults.
const OF_THEIR_OWN: &[&str] = &[
    "apertus(size=8b)",
    "deepseek4(size=v4p1_flash)",
    "flito(size=4step_dmdinit)",
    "glm5(size=v5p4)",
    "hunyuan4(size=v4p1_flash)",
    "mistral3(size=ministral3_3b)",
    "nomic_embed(size=gte_multilingual_base)",
    "phi4(size=mini_3p8b)",
    "qwen36_bonsai(size=27b_loyal)",
    "t5(size=flan_large)",
    "wav2vec2(size=wavlm_large)",
];

/// What `refuses` says of each program the repository ships, as `platform`
/// traces it with every part it has, its weights as it computes in them (an
/// import told nothing) and at four bits: a line for each it says anything
/// of, by the program's name. At its default size and the few of
/// [`OF_THEIR_OWN`]; at every size where `every_size`.
///
/// # Panics
///
/// Where a program does not open.
#[must_use]
pub fn refused(
    platform: Platform,
    every_size: bool,
    refuses: impl Fn(&Trace) -> Option<String> + Sync,
) -> Vec<String> {
    let mut stems: Vec<String> = catalog::entries().iter().map(ToString::to_string).collect();
    if every_size {
        let source = Source::dir(catalog::models_dir());
        let sized = stems.iter().flat_map(|stem| {
            let program = Program::open(&source, &format!("{stem}.poem"))
                .unwrap_or_else(|why| panic!("`{stem}` does not open: {why:#}"));
            let sizes = program.sizes();
            // (an entry of one size states none)
            if sizes.is_empty() {
                return vec![stem.clone()];
            }
            (sizes.iter())
                .map(|size| format!("{stem}(size={size})"))
                .collect()
        });
        stems = sized.collect();
    } else {
        stems.extend(OF_THEIR_OWN.iter().map(ToString::to_string));
    }
    let asked: Vec<(&String, bool)> = (stems.iter())
        .flat_map(|stem| [(stem, false), (stem, true)])
        .collect();
    let said = Mutex::new(Vec::new());
    let next = std::sync::atomic::AtomicUsize::new(0);
    on_threads(asked.len(), || {
        loop {
            let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(&(stem, coded)) = asked.get(at) else {
                break;
            };
            let held = |weights| {
                let deploy = catalog::one_rank(weights, Dtype::Bf16);
                catalog::spelled_target(&format!("{stem}-{deploy}"), stem, deploy)
            };
            // (a format its program refuses is none to ask of)
            let Ok(row) = held(if coded { Dtype::U4g64 } else { Dtype::Bf16 }) else {
                continue;
            };
            // Told nothing, an import stores the weights as they compute, but
            // for those the family's importer states in codes; and a platform
            // with no f16 kernels computes in bf16 what is f16 by default.
            let program = &row.served.program;
            let halves = catalog::f16_unstated(program, platform);
            let row = match program.compute() {
                _ if !halves.is_empty() => {
                    let args = (halves.iter()).fold(program.args().clone(), |args, name| {
                        args.with(name, poem::Arg::Str("bf16".into()))
                    });
                    let (entry, _) = stem.split_once('(').unwrap_or((stem.as_str(), ""));
                    let stem = catalog::program_spelling(entry, &args);
                    let name = format!("{stem}-{}", row.deploy);
                    catalog::spelled_target(&name, &stem, row.deploy.clone())
                        .unwrap_or_else(|why| panic!("`{stem}`: {}", why.0))
                }
                Some(computes) if !coded && computes != Dtype::Bf16 => {
                    held(computes).unwrap_or_else(|why| panic!("`{stem}`: {}", why.0))
                }
                _ => row,
            };
            let why = match whole(row).try_trace(platform) {
                Ok(trace) => refuses(&trace),
                Err(why) => Some(format!("no trace: {}", why.0)),
            };
            if let Some(why) = why {
                let at = if coded { " at u4g64" } else { "" };
                (said.lock().expect("the lines' lock")).push(format!("{stem}{at}: {why}"));
            }
        }
    });
    let mut said = said.into_inner().expect("the lines' lock");
    said.sort_unstable();
    said
}

/// `work` on as many threads as `items` and the machine allow, up to 32, each
/// taking items until none are left. On wasm32, which spawns no thread, the
/// caller's thread takes them all.
fn on_threads(items: usize, work: impl Fn() + Sync) {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = items;
        work();
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZero::get)
            .clamp(1, 32)
            .min(items.max(1));
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(&work);
            }
        });
    }
}

/// `f` over each of `rows` with its trace on `platform`, tracing each once, on
/// up to 32 threads. The results come back in the
/// order `rows` lists.
pub fn sweep_over<'a, T: Send>(
    rows: impl IntoIterator<Item = &'a Deployment>,
    platform: Platform,
    f: impl Fn(&Deployment, Trace) -> T + Sync,
) -> Vec<T> {
    let items: Vec<&Deployment> = rows.into_iter().collect();
    let slots: Vec<std::sync::Mutex<Option<T>>> =
        items.iter().map(|_| std::sync::Mutex::new(None)).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    on_threads(items.len(), || {
        loop {
            let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(item) = items.get(idx) else {
                break;
            };
            *slots[idx].lock().expect("sweep slot") = Some(f(item, item.trace(platform)));
        }
    });
    slots
        .into_iter()
        .filter_map(|slot| slot.into_inner().expect("sweep slot"))
        .collect()
}

/// The largest difference of `got` from `want`, values of one length. A
/// maximum passes a NaN over, so a value of either that is not finite
/// panics by its index.
///
/// # Panics
///
/// On values of unlike lengths, or one that is not finite.
#[must_use]
#[track_caller]
pub fn worst(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "values of one length");
    let mut worst = 0f32;
    for (at, (got, want)) in got.iter().zip(want).enumerate() {
        assert!(
            got.is_finite() && want.is_finite(),
            "value {at} is {got} against {want}"
        );
        worst = worst.max((got - want).abs());
    }
    worst
}

#[cfg(test)]
mod tests {
    #[test]
    #[should_panic(expected = "value 1 is NaN against 2")]
    fn a_nan_is_no_small_difference() {
        assert_eq!(super::worst(&[1.0, 2.5], &[1.0, 2.0]), 0.5);
        let _ = super::worst(&[1.0, f32::NAN], &[1.0, 2.0]);
    }
}
