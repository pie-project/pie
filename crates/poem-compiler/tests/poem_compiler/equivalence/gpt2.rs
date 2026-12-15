//! GPT-2's fixture checkpoints: Hugging Face's safetensors, each Conv1D
//! projection stored `[in, out]`, under bare or `transformer.` names.

use std::path::Path;

use super::{Held, sparse_safetensors};

/// A GPT-2 model's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Gpt2 {
    pub layers: u64,
    pub vocab: u64,
    pub hidden: u64,
    pub inter: u64,
    pub max_position: u64,
}

/// How a checkpoint spells a GPT-2 model's tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gpt2Layout {
    /// `wte.weight`, `h.{l}.…`: as `openai-community/gpt2` ships it.
    Bare,
    /// The same under `transformer.`, as `GPT2LMHeadModel` saves it.
    Transformer,
}

/// A GPT-2 checkpoint of dimensions `c` spelled as `layout` does, its values
/// zero.
pub fn gpt2_checkpoint(dir: &Path, c: &Gpt2, layout: Gpt2Layout) -> ztensor::Source {
    gpt2_checkpoint_with(dir, c, layout, |_| {})
}

/// [`gpt2_checkpoint`], its tensors edited by `edit` before it is written.
pub fn gpt2_checkpoint_with(
    dir: &Path,
    c: &Gpt2,
    layout: Gpt2Layout,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let p = match layout {
        Gpt2Layout::Bare => "",
        Gpt2Layout::Transformer => "transformer.",
    };
    let h = c.hidden;
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    put(format!("{p}wte.weight"), vec![c.vocab, h]);
    put(format!("{p}wpe.weight"), vec![c.max_position, h]);
    put(format!("{p}ln_f.weight"), vec![h]);
    put(format!("{p}ln_f.bias"), vec![h]);
    for l in 0..c.layers {
        let n = |leaf: &str| format!("{p}h.{l}.{leaf}");
        for ln in ["ln_1", "ln_2"] {
            put(n(&format!("{ln}.weight")), vec![h]);
            put(n(&format!("{ln}.bias")), vec![h]);
        }
        // Conv1D: `[in, out]`.
        for (proj, i, o) in [
            ("attn.c_attn", h, 3 * h),
            ("attn.c_proj", h, h),
            ("mlp.c_fc", h, c.inter),
            ("mlp.c_proj", c.inter, h),
        ] {
            put(n(&format!("{proj}.weight")), vec![i, o]);
            put(n(&format!("{proj}.bias")), vec![o]);
        }
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// The program `entry` (a path under [`super::models`]) opened with its
/// entry's text edited, `from` replaced by `to` once: how a test sets a
/// program stating one wrong dimension against the deployment it replaces.
pub fn program_edited(entry: &str, from: &str, to: &str) -> poem::star::Program {
    let root = super::models();
    let text = std::fs::read_to_string(root.join(entry)).expect("the entry is read");
    assert_eq!(
        text.matches(from).count(),
        1,
        "`{entry}` states `{from}` once"
    );
    let mut files = vec![(entry.to_string(), text.replacen(from, to, 1))];
    for lib in std::fs::read_dir(root.join("lib")).expect("the library is listed") {
        let path = lib.expect("a library file").path();
        let name = format!("lib/{}", path.file_name().unwrap().to_string_lossy());
        files.push((
            name,
            std::fs::read_to_string(&path).expect("a library file is read"),
        ));
    }
    let source = poem::star::Source::files(files).expect("the files are held");
    poem::star::Program::open(&source, entry).unwrap_or_else(|e| panic!("{e:#}"))
}

/// Whether `program` traces, for the catalog's deployment `deployment`, the
/// graph that deployment does: the first difference, if not.
pub fn traced_difference(deployment: &str, program: &poem::star::Program) -> Option<String> {
    let d = poem_compiler::catalog::deployment(deployment).expect("the catalog serves it");
    let knobs = super::knobs(d).expect("the deployment's knobs");
    let platform = poem::Platform::Cuda;
    let old = d
        .package()
        .unwrap()
        .trace(&d.model.id, &d.deploy, &d.name, platform)
        .expect("the deployment traces");
    let new = match program.trace(&d.name, platform, &knobs) {
        Ok(t) => t,
        Err(e) => return Some(format!("{e:#}")),
    };
    if let Err(e) = poem::star::same_lanes(&old, &new) {
        return Some(e.to_string());
    }
    poem_ir::canon::difference(&old, &new)
}
