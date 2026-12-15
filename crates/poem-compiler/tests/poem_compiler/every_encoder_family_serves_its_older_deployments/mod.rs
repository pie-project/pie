//! The vision encoder, dense prediction, video, 3D and time-series
//! families as programs: each older deployment of a family's package served
//! by the program of its size, gated over a fixture of its release.

use std::collections::BTreeMap;
use std::path::Path;

use crate::equivalence::vision_encoders::Stored;
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, knobs, models};
use poem::star::{Fit, Knobs, Program, Source, same_lanes};

mod chronos;
mod clip;
mod convnext;
mod depth_anything2;
mod dino2;
mod dino3;
mod sam2;
mod siglip2;
mod timesfm2;
mod vggt;
mod vit;
mod vjepa2;

/// How many of a family's older deployments each gate passed: `gate`
/// (weight by weight), `gate_by_target` (one dtype as the import's target)
/// and `gate_as_stored` (a bf16 checkpoint served as stored).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Passed {
    pub gate: usize,
    pub by_target: usize,
    pub as_stored: usize,
}

/// Every older deployment of the package `package` gated against the entry
/// `entries` names for its model id, over `fixture(id, dir, stored)`: the
/// release (f32) weight by weight and as its one dtype's target, and a bf16
/// repack as stored where the deployment serves bf16.
pub fn every_deployment(
    package: &str,
    entries: &[(&str, &str)],
    fixture: impl Fn(&str, &Path, Stored) -> ztensor::Source,
) -> Passed {
    let entries: BTreeMap<&str, &str> = entries.iter().copied().collect();
    let mut sources: BTreeMap<String, (Scratch, ztensor::Source, Scratch, ztensor::Source)> =
        BTreeMap::new();
    let mut passed = Passed::default();
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == package))
    {
        let id = d.model.id.as_str();
        let entry = entries
            .get(id)
            .unwrap_or_else(|| panic!("`{}`: no program serves `{id}`", d.name));
        let (_, release, _, repack) = sources.entry(id.to_string()).or_insert_with(|| {
            let (a, b) = (Scratch::new(package), Scratch::new(package));
            let release = fixture(id, a.path(), Stored::F32);
            let repack = fixture(id, b.path(), Stored::Bf16);
            // A server given no entry's name asks each whether it fits.
            let program =
                Program::open(&Source::dir(models()), entry).unwrap_or_else(|e| panic!("{e:#}"));
            for stored in [&release, &repack] {
                let fits = program.fits(stored);
                assert!(
                    matches!(fits, Fit::Likely),
                    "`{entry}` over its release: {fits:?}"
                );
            }
            (a, release, b, repack)
        });
        let alike = gate(&d.name, entry, Some(release), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        passed.gate += 1;
        if let [one] = d.deploy.weights[..] {
            gate_by_target(&d.name, entry, Some(release), None).unwrap_or_else(|e| panic!("{e}"));
            passed.by_target += 1;
            if one.dtype == poem::Dtype::Bf16 && one.act.is_none() {
                gate_as_stored(&d.name, entry, repack, None).unwrap_or_else(|e| panic!("{e}"));
                passed.as_stored += 1;
            }
        }
    }
    passed
}

/// The program whose entry is `text`, its loads read from the repository's
/// models directory: an entry no file holds, as a test states it.
pub fn program_of(text: &str) -> Result<poem::star::Program, String> {
    let mut files: Vec<(String, String)> = Vec::new();
    for dir in ["", "lib"] {
        for f in std::fs::read_dir(models().join(dir)).expect("the models directory is read") {
            let path = f.expect("an entry").path();
            if path.extension().is_some_and(|e| e == "poem") {
                let name = path.file_name().unwrap().to_string_lossy().to_string();
                let key = if dir.is_empty() {
                    name
                } else {
                    format!("{dir}/{name}")
                };
                files.push((
                    key,
                    std::fs::read_to_string(&path).expect("a model file is read"),
                ));
            }
        }
    }
    files.push(("stated.poem".to_string(), text.to_string()));
    let source = poem::star::Source::files(files).map_err(|e| format!("{e:#}"))?;
    poem::star::Program::open(&source, "stated.poem").map_err(|e| format!("{e:#}"))
}

/// Why the program whose entry is `text` is refused: where it opens, or
/// else where it traces under no knobs.
pub fn refusal(text: &str) -> String {
    match program_of(text) {
        Err(why) => why,
        Ok(program) => {
            match program.trace("m", poem::Platform::Cuda, &poem::star::Knobs::default()) {
                Err(why) => format!("{why:#}"),
                Ok(_) => panic!("the program is not refused"),
            }
        }
    }
}

/// A family's checkpoint of one size, stored at a dtype, its tensors edited.
pub type Fixture<'a> = &'a dyn Fn(
    &Path,
    Stored,
    &mut dyn FnMut(&mut Vec<crate::equivalence::Held>),
) -> ztensor::Source;

/// The negatives every family is held to, on one size of it.
pub struct Negatives<'a> {
    /// The size's entry, and another size's (or another width's).
    pub entry: &'a str,
    pub other: &'a str,
    /// The size's bf16 deployment and its quantized one.
    pub bf16: &'a str,
    pub quantized: &'a str,
    pub fixture: Fixture<'a>,
    /// A tensor the program reads, and an extent it is not stored at.
    pub tensor: &'a str,
    pub misshapen: &'a [u64],
    /// An edit of the entry's text the family refuses (what it states,
    /// what it is edited to) and why, where the older package refuses one.
    pub refused: Option<(&'a str, &'a str, &'a str)>,
}

/// The family's minimum negatives (PHASE3-PLAYBOOK §8) on `n`'s size:
/// another size's program; a checkpoint missing a weight, or storing one at
/// other extents; activations quantized otherwise than the deployment; a
/// checkpoint stored otherwise than a quantized deployment serves; and the refusal
/// the older package states, carried over.
pub fn negatives(n: &Negatives) {
    let why = gate(n.bf16, n.other, None, None).unwrap_err();
    assert!(why.contains("differs"), "another size: {why}");

    let dir = Scratch::new("missing");
    let src = (n.fixture)(dir.path(), Stored::F32, &mut |t| {
        t.retain(|t| t.0 != n.tensor)
    });
    let why = gate(n.bf16, n.entry, Some(&src), None).unwrap_err();
    assert!(why.contains("does not import"), "a missing weight: {why}");

    let dir = Scratch::new("misshapen");
    let src = (n.fixture)(dir.path(), Stored::F32, &mut |t| {
        let held = t
            .iter_mut()
            .find(|t| t.0 == n.tensor)
            .unwrap_or_else(|| panic!("the fixture holds `{}`", n.tensor));
        held.1 = n.misshapen.to_vec();
    });
    let why = gate(n.quantized, n.entry, Some(&src), None).unwrap_err();
    assert!(
        why.contains("does not import") || why.contains("does not plan"),
        "a misshapen weight: {why}"
    );

    // The quantized deployment's weights held at NVFP4, a dtype with a
    // product over quantized activations (its own has none, and reads its
    // activations as they are whatever its group states).
    let d = poem_compiler::catalog::deployment(n.quantized).expect("the catalog serves it");
    let mut plain = knobs(d).expect("its knobs");
    for p in plain.precisions.values_mut() {
        if d.deploy.weights.iter().any(|w| w.dtype == p.dtype) {
            *p = poem::Precision::of(poem::Dtype::Nvfp4);
        }
    }
    let mut acted = plain.clone();
    acted
        .act
        .insert("proj".to_string(), poem_ir::ActQuant::Nvfp4);
    let program = Program::open(&Source::dir(models()), n.entry).expect("the entry opens");
    let traced = |knobs: &Knobs| {
        program
            .trace("m", poem::Platform::Cuda, knobs)
            .unwrap_or_else(|e| panic!("`{}` at NVFP4: {e:#}", n.entry))
    };
    let (plain, acted) = (traced(&plain), traced(&acted));
    same_lanes(&plain, &plain).expect("a trace has its own lanes");
    same_lanes(&plain, &acted).expect_err("activations quantized otherwise are other lanes");

    let dir = Scratch::new("repack");
    let repack = (n.fixture)(dir.path(), Stored::Bf16, &mut |_| {});
    let why = gate_as_stored(n.quantized, n.entry, &repack, None).unwrap_err();
    assert!(why.contains(n.entry), "bf16 served as quantized: {why}");
    let dir = Scratch::new("release");
    let release = (n.fixture)(dir.path(), Stored::F32, &mut |_| {});
    // A release's f32 weights are read over to bf16 at load, so served as
    // stored it is the bf16 deployment, and no quantized one.
    gate_as_stored(n.bf16, n.entry, &release, None).unwrap_or_else(|e| panic!("{e}"));
    let why = gate_as_stored(n.quantized, n.entry, &release, None).unwrap_err();
    assert!(why.contains(n.entry), "f32 served as quantized: {why}");

    if let Some((stated, edited, because)) = n.refused {
        let text = std::fs::read_to_string(models().join(n.entry)).expect("the entry is read");
        assert!(text.contains(stated), "the entry states `{stated}`");
        let why = refusal(&text.replacen(stated, edited, 1));
        assert!(why.contains(because), "the refusal: {why}");
    }
}
