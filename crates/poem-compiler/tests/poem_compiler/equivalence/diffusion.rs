//! Fixture checkpoints of the diffusion families: their tensors spelled as
//! each layout the older packages read (diffusers pipelines, single-file
//! transformers), values zero.

use std::path::Path;

use poem::Platform;
use poem::star::{Program, Source};

use super::audio::Divergence;
use super::retired::{Older, listed, older_of};
use super::{Held, sparse_safetensors};

/// A fixture's tensors as they are put, each at its dtype.
#[derive(Default)]
pub struct Tensors(pub Vec<Held>);

impl Tensors {
    pub fn put_as(&mut self, name: impl Into<String>, shape: &[u64], dtype: &'static str) {
        self.0.push((name.into(), shape.to_vec(), dtype));
    }

    /// These without the tensor `name`, which they hold.
    pub fn without(mut self, name: &str) -> Self {
        let at = self.at(name);
        self.0.remove(at);
        self
    }

    /// These with the tensor `name`, which they hold, stored at `shape`
    /// as `dtype`.
    pub fn with(mut self, name: &str, shape: &[u64], dtype: &'static str) -> Self {
        let at = self.at(name);
        self.0[at] = (name.to_string(), shape.to_vec(), dtype);
        self
    }

    /// The shape of the tensor `name`, which these hold.
    pub fn shape(&self, name: &str) -> Vec<u64> {
        self.0[self.at(name)].1.clone()
    }

    fn at(&self, name: &str) -> usize {
        self.0
            .iter()
            .position(|(n, _, _)| n == name)
            .unwrap_or_else(|| panic!("the fixture holds no `{name}`"))
    }

    /// The safetensors file `model.safetensors` under `dir` of these.
    pub fn write(self, dir: &Path) -> ztensor::Source {
        sparse_safetensors(&dir.join("model.safetensors"), self.0)
    }
}

/// How many of a family's older deployments each gate served:
/// `(gate, gate_by_target, gate_as_stored)`.
pub type Served = (usize, usize, usize);

/// Gates every older deployment of the package `package` against the entry
/// `moved` names for its model id: `gate` and, for a single-dtype one,
/// `gate_by_target`, each over the fixture `fixture` writes for it (none
/// where it gives none); `gate_as_stored` over each fixture it gives. A
/// deployment of a model no entry serves panics: none is skipped.
pub fn serve_every(
    package: &str,
    moved: &[(&str, &str)],
    fixture: impl Fn(&Older, &Path) -> Option<ztensor::Source>,
) -> Served {
    let (served, diverged) = serve_every_diverging(package, moved, fixture, &[]);
    assert_eq!(diverged, 0);
    served
}

/// [`serve_every`], save the models `diverging` names: each of their
/// deployments is shown to differ from its program where the divergence
/// says (the reason recorded with it), and the program is shown to serve
/// the fixture alone, at the deployment's precisions and, for a
/// single-dtype one, imported to its one dtype. The counts gated each way,
/// and the deployments diverging.
pub fn serve_every_diverging(
    package: &str,
    moved: &[(&str, &str)],
    fixture: impl Fn(&Older, &Path) -> Option<ztensor::Source>,
    diverging: &[Divergence],
) -> (Served, usize) {
    let (mut weighed, mut targeted, mut stored, mut diverged) = (0, 0, 0, 0);
    for d in older_of(package) {
        let id = d.model.id.as_str();
        let entry = moved
            .iter()
            .find(|(m, _)| *m == id)
            .map(|(_, e)| *e)
            .unwrap_or_else(|| panic!("`{}`: no program serves `{id}`", d.name));
        let dir = super::Scratch::new(package);
        let src = fixture(&d, dir.path());
        if let Some(why) = diverging.iter().find(|v| v.model == id) {
            let differs = super::gate(&d.name, entry, src.as_ref(), None)
                .expect_err(&format!("{}: diverges ({})", d.name, why.why));
            assert!(
                differs.contains(why.shows),
                "{}: diverges ({}) where it names `{}`: {differs}",
                d.name,
                why.why,
                why.shows
            );
            let src = src.unwrap_or_else(|| panic!("{}: diverges with no fixture", d.name));
            served_alone(&d, entry, &src, false).unwrap_or_else(|e| panic!("{e}"));
            if d.deploy.weights.len() == 1 {
                served_alone(&d, entry, &src, true).unwrap_or_else(|e| panic!("{e}"));
            }
            diverged += 1;
            continue;
        }
        super::gate(&d.name, entry, src.as_ref(), None).unwrap_or_else(|e| panic!("{e}"));
        weighed += 1;
        if d.deploy.weights.len() == 1 {
            super::gate_by_target(&d.name, entry, src.as_ref(), None)
                .unwrap_or_else(|e| panic!("{e}"));
            targeted += 1;
        }
        // A fixture is a bf16 release: served as stored by the deployments
        // storing bf16 alone (one importing it to another dtype is gated
        // above, by `gate` and `gate_by_target`, over the same fixture).
        let bf16 = d
            .deploy
            .weights
            .iter()
            .all(|w| w.dtype == poem::Dtype::Bf16);
        if let (Some(src), true) = (&src, bf16) {
            super::gate_as_stored(&d.name, entry, src, None).unwrap_or_else(|e| panic!("{e}"));
            stored += 1;
        }
    }
    ((weighed, targeted, stored), diverged)
}

/// The program `entry` alone, at the older deployment `d`'s knobs (or
/// imported to its one dtype, `targeted`): it traces, imports the
/// checkpoint `src`, and plans its load of it.
fn served_alone(
    d: &Older,
    entry: &str,
    src: &ztensor::Source,
    targeted: bool,
) -> Result<(), String> {
    let program = Program::open(&Source::dir(super::models()), entry)
        .map_err(|e| format!("`{entry}` does not open: {e:#}"))?;
    let mut k = d.knobs()?;
    super::acts_by_group(&mut k, program.groups())?;
    if targeted {
        k.precisions.clear();
        k.weights = Some(d.deploy.weights[0].dtype);
    }
    program
        .trace(&d.name, Platform::Cuda, &k)
        .map_err(|e| format!("`{entry}` does not trace: {e:#}"))?;
    let is = program
        .import(src, Platform::Cuda, &k)
        .map_err(|e| format!("`{entry}` does not import the checkpoint: {e}"))?;
    let held = checkpoint::file::zt::describe(src)
        .map_err(|e| format!("the checkpoint is not described: {e}"))?;
    checkpoint::plan::build::build(&held, &is, checkpoint::plan::StorageTarget::default())
        .map_err(|e| format!("`{entry}` does not plan its load of the checkpoint: {e:#}"))?;
    Ok(())
}

/// The weights of an older deployment, by state path: each one's shape and
/// dtype as its trace declares them.
pub type Params = std::collections::BTreeMap<String, (Vec<u64>, poem::Dtype)>;

/// The name of the deployment of `d`'s model storing bf16 alone (or, a
/// model with none, `d`'s own): whose weights a fixture of its release is
/// spelled from.
pub fn bf16_twin(d: &Older) -> String {
    (older_of(d.package()).iter())
        .find(|t| {
            t.model.id == d.model.id
                && t.deploy
                    .weights
                    .iter()
                    .all(|w| w.dtype == poem::Dtype::Bf16)
        })
        .map_or_else(|| d.name.clone(), |t| t.name.clone())
}

/// The weights the catalog's deployment `deployment` traces, each at its
/// dense extent: traced with every weight at bf16, as a release stores them
/// (a quantized deployment's packed planes and their scales are its
/// import's, not its release's).
pub fn params_of(deployment: &str) -> Params {
    traced_dense(deployment, false)
}

/// [`params_of`], for a package that states a dense deployment as one
/// dtype (`alone`) and refuses the bf16 twice over.
fn traced_dense(deployment: &str, alone: bool) -> Params {
    let d = poem_compiler::catalog::repository()
        .deployment(deployment)
        .unwrap_or_else(|| panic!("the catalog serves no `{deployment}`"));
    let mut dense = d.deploy.clone();
    dense.weights.fill(poem::declare::Precision {
        dtype: poem::Dtype::Bf16,
        act: None,
    });
    if alone {
        dense.weights.truncate(1);
    }
    let trace = d
        .package()
        .expect("an older deployment is its package's")
        .trace(&d.model.id, &dense, &d.name, poem::Platform::Cuda)
        .unwrap_or_else(|e| panic!("`{deployment}` does not trace: {e:#}"));
    trace
        .params
        .iter()
        .map(|p| (p.name.clone(), (p.shape.clone(), p.dtype)))
        .collect()
}

/// A release's tensors spelled from a deployment's weights: `names` gives,
/// for each weight (its path and shape), the tensors the release stores it
/// in (none for a weight no checkpoint holds: a constant), each at its
/// shape; a tensor two weights read is written once. Each is stored f32
/// where its weight is, bf16 otherwise.
pub fn release(
    params: &Params,
    names: impl Fn(&Params, &str, &[u64]) -> Vec<(String, Vec<u64>)>,
) -> Tensors {
    let mut seen: std::collections::BTreeMap<String, Vec<u64>> = Default::default();
    let mut t = Tensors::default();
    for (path, (shape, dtype)) in params {
        for (name, at) in names(params, path, shape) {
            if let Some(was) = seen.get(&name) {
                assert_eq!(was, &at, "`{name}` is stored at two shapes");
                continue;
            }
            seen.insert(name.clone(), at.clone());
            let stored = if *dtype == poem::Dtype::F32 {
                "F32"
            } else {
                "BF16"
            };
            t.put_as(name, &at, stored);
        }
    }
    t
}

/// The shape of the weight at `path`.
pub fn shape<'a>(params: &'a Params, path: &str) -> &'a [u64] {
    &params
        .get(path)
        .unwrap_or_else(|| panic!("no weight `{path}`"))
        .0
}

/// `path` renamed by the first of `rules` (a weight's path pattern, the
/// release's name for it) whose pattern it matches: each `{}` in a pattern
/// matches one dot-separated segment of digits, and fills the next `{}` of
/// the name, in order.
pub fn renamed(path: &str, rules: &[(&str, &str)]) -> Option<String> {
    let segments: Vec<&str> = path.split('.').collect();
    'rule: for (pattern, name) in rules {
        let want: Vec<&str> = pattern.split('.').collect();
        if want.len() != segments.len() {
            continue;
        }
        let mut caught = Vec::new();
        for (w, s) in want.iter().zip(&segments) {
            if *w == "{}" {
                if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
                    continue 'rule;
                }
                caught.push(*s);
            } else if w != s {
                continue 'rule;
            }
        }
        let mut out = String::new();
        let mut rest = *name;
        for c in caught {
            let at = rest
                .find("{}")
                .expect("a name fills each `{}` its pattern catches");
            out.push_str(&rest[..at]);
            out.push_str(c);
            rest = &rest[at + 2..];
        }
        out.push_str(rest);
        return Some(out);
    }
    None
}

/// [`renamed`], each weight stored at its own shape; a weight no rule
/// names panics, so a fixture misses none.
pub fn by_rules<'r>(
    rules: &'r [(&'r str, &'r str)],
) -> impl Fn(&Params, &str, &[u64]) -> Vec<(String, Vec<u64>)> + 'r {
    move |_, path, shape| {
        let name = renamed(path, rules).unwrap_or_else(|| panic!("no rule names `{path}`"));
        if name.is_empty() {
            return Vec::new();
        }
        vec![(name, shape.to_vec())]
    }
}

/// A Qwen3 text encoder's weights under `te.`, as a Qwen3-VL release's
/// `text_encoder/` stores them (`te.model.language_model.`).
pub const QWEN3_TE: &[(&str, &str)] = &[
    ("te.embed", "te.model.language_model.embed_tokens.weight"),
    ("te.norm.w", "te.model.language_model.norm.weight"),
    (
        "te.layers.{}.attn_norm.w",
        "te.model.language_model.layers.{}.input_layernorm.weight",
    ),
    (
        "te.layers.{}.q",
        "te.model.language_model.layers.{}.self_attn.q_proj.weight",
    ),
    (
        "te.layers.{}.k",
        "te.model.language_model.layers.{}.self_attn.k_proj.weight",
    ),
    (
        "te.layers.{}.v",
        "te.model.language_model.layers.{}.self_attn.v_proj.weight",
    ),
    (
        "te.layers.{}.o",
        "te.model.language_model.layers.{}.self_attn.o_proj.weight",
    ),
    (
        "te.layers.{}.q_norm.w",
        "te.model.language_model.layers.{}.self_attn.q_norm.weight",
    ),
    (
        "te.layers.{}.k_norm.w",
        "te.model.language_model.layers.{}.self_attn.k_norm.weight",
    ),
    (
        "te.layers.{}.mlp_norm.w",
        "te.model.language_model.layers.{}.post_attention_layernorm.weight",
    ),
    (
        "te.layers.{}.mlp.gate",
        "te.model.language_model.layers.{}.mlp.gate_proj.weight",
    ),
    (
        "te.layers.{}.mlp.up",
        "te.model.language_model.layers.{}.mlp.up_proj.weight",
    ),
    (
        "te.layers.{}.mlp.down",
        "te.model.language_model.layers.{}.mlp.down_proj.weight",
    ),
];

/// A resnet's and a mid block's weights of a Wan-style VAE (`gamma` norms),
/// each pattern's stem `{a}` and the release's `{b}`.
fn wan_vae_blocks(rules: &mut Vec<(String, String)>, a: &str, b: &str, mid: bool) {
    if mid {
        resnet_rules(
            rules,
            &format!("{a}.res0"),
            &format!("{b}.resnets.0"),
            "norm1.gamma",
            "norm2.gamma",
        );
        resnet_rules(
            rules,
            &format!("{a}.res1"),
            &format!("{b}.resnets.1"),
            "norm1.gamma",
            "norm2.gamma",
        );
        rules.push((
            format!("{a}.norm.w"),
            format!("{b}.attentions.0.norm.gamma"),
        ));
        for leg in ["to_qkv", "proj"] {
            rules.push((
                format!("{a}.{leg}.w"),
                format!("{b}.attentions.0.{leg}.weight"),
            ));
            rules.push((
                format!("{a}.{leg}.bias"),
                format!("{b}.attentions.0.{leg}.bias"),
            ));
        }
    } else {
        resnet_rules(rules, a, b, "norm1.gamma", "norm2.gamma");
    }
}

/// A Wan VAE resnet's weights under `a`, the original code's under `b`
/// (`residual.{0,2,3,6}`, `shortcut`).
fn resnet_stems(
    exact: &mut Vec<(String, String)>,
    stems: &mut Vec<(String, String)>,
    a: &str,
    b: &str,
) {
    exact.push((format!("{a}.norm1.w"), format!("{b}.residual.0.gamma")));
    exact.push((format!("{a}.norm2.w"), format!("{b}.residual.3.gamma")));
    stems.push((format!("{a}.conv1"), format!("{b}.residual.2")));
    stems.push((format!("{a}.conv2"), format!("{b}.residual.6")));
    stems.push((format!("{a}.shortcut"), format!("{b}.shortcut")));
}

fn resnet_rules(rules: &mut Vec<(String, String)>, a: &str, b: &str, n1: &str, n2: &str) {
    rules.push((format!("{a}.norm1.w"), format!("{b}.{n1}")));
    rules.push((format!("{a}.norm2.w"), format!("{b}.{n2}")));
    for (leg, name) in [
        ("conv1", "conv1"),
        ("conv2", "conv2"),
        ("shortcut", "conv_shortcut"),
    ] {
        rules.push((format!("{a}.{leg}.w"), format!("{b}.{name}.weight")));
        rules.push((format!("{a}.{leg}.bias"), format!("{b}.{name}.bias")));
    }
}

/// Owned rules as the borrowed pairs [`by_rules`] reads.
pub fn borrowed(rules: &[(String, String)]) -> Vec<(&str, &str)> {
    rules
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect()
}

/// A Qwen-Image 2.1 diffusers pipeline (`dit.`, `te.`, `vae.`) of the
/// deployment `deployment`'s widths.
pub fn qwen_image_release(deployment: &str) -> Tensors {
    listed(deployment, || qwen_image_spelled(deployment))
}

fn qwen_image_spelled(deployment: &str) -> Tensors {
    let mut rules: Vec<(String, String)> = [
        ("dit.img_in", "dit.img_in.weight"),
        ("dit.txt_norm.w", "dit.txt_in.text_norm.weight"),
        ("dit.txt_in_1", "dit.txt_in.in_layer.weight"),
        ("dit.txt_in_2", "dit.txt_in.out_layer.weight"),
        (
            "dit.t_embed.linear_1",
            "dit.time_text_embed.timestep_embedder.linear_1.weight",
        ),
        (
            "dit.t_embed.linear_2",
            "dit.time_text_embed.timestep_embedder.linear_2.weight",
        ),
        ("dit.modulation", "dit.modulation.1.weight"),
        (
            "dit.blocks.{}.q",
            "dit.transformer_blocks.{}.attn.to_q.weight",
        ),
        (
            "dit.blocks.{}.k",
            "dit.transformer_blocks.{}.attn.to_k.weight",
        ),
        (
            "dit.blocks.{}.v",
            "dit.transformer_blocks.{}.attn.to_v.weight",
        ),
        (
            "dit.blocks.{}.q_norm.w",
            "dit.transformer_blocks.{}.attn.norm_q.weight",
        ),
        (
            "dit.blocks.{}.k_norm.w",
            "dit.transformer_blocks.{}.attn.norm_k.weight",
        ),
        (
            "dit.blocks.{}.out",
            "dit.transformer_blocks.{}.attn.to_out.0.weight",
        ),
        (
            "dit.blocks.{}.mlp_gate",
            "dit.transformer_blocks.{}.img_mlp.gate_layer.weight",
        ),
        (
            "dit.blocks.{}.mlp_up",
            "dit.transformer_blocks.{}.img_mlp.proj.weight",
        ),
        (
            "dit.blocks.{}.mlp_out",
            "dit.transformer_blocks.{}.img_mlp.out.weight",
        ),
        ("dit.norm_out", "dit.norm_out.linear.weight"),
        ("dit.proj_out", "dit.proj_out.weight"),
        ("vae.dec_in.w", "vae.decoder.conv_in.weight"),
        ("vae.dec_in.bias", "vae.decoder.conv_in.bias"),
        ("vae.dec_norm.w", "vae.decoder.norm_out.gamma"),
        ("vae.dec_out.w", "vae.decoder.conv_out.weight"),
        ("vae.dec_out.bias", "vae.decoder.conv_out.bias"),
        (
            "vae.dec_up_conv.{}.w",
            "vae.decoder.up_blocks.{}.upsampler.resample.1.weight",
        ),
        (
            "vae.dec_up_conv.{}.bias",
            "vae.decoder.up_blocks.{}.upsampler.resample.1.bias",
        ),
        ("vae.enc_in.w", "vae.encoder.conv_in.weight"),
        ("vae.enc_in.bias", "vae.encoder.conv_in.bias"),
        ("vae.enc_norm.w", "vae.encoder.norm_out.gamma"),
        ("vae.enc_out.w", "vae.encoder.conv_out.weight"),
        ("vae.enc_out.bias", "vae.encoder.conv_out.bias"),
        (
            "vae.enc_dn_conv.{}.w",
            "vae.encoder.down_blocks.{}.downsampler.resample.1.weight",
        ),
        (
            "vae.enc_dn_conv.{}.bias",
            "vae.encoder.down_blocks.{}.downsampler.resample.1.bias",
        ),
    ]
    .iter()
    .chain(QWEN3_TE)
    .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
    .collect();
    wan_vae_blocks(&mut rules, "vae.dec_mid", "vae.decoder.mid_block", true);
    wan_vae_blocks(&mut rules, "vae.enc_mid", "vae.encoder.mid_block", true);
    wan_vae_blocks(
        &mut rules,
        "vae.dec_up_res.{}.{}",
        "vae.decoder.up_blocks.{}.resnets.{}",
        false,
    );
    wan_vae_blocks(
        &mut rules,
        "vae.enc_dn_res.{}.{}",
        "vae.encoder.down_blocks.{}.resnets.{}",
        false,
    );
    let rules = borrowed(&rules);
    release(&params_of(deployment), kernels(by_rules(&rules), 2))
}

/// The release's name of the weight at `path` by `stems`, rules on a
/// module's path: a weight `stem.w` (or the bare `stem`, a projection with
/// no bias) is the release's `name.weight`, `stem.bias` its `name.bias`.
pub fn stemmed(path: &str, stems: &[(&str, &str)]) -> Option<String> {
    if let Some(name) = renamed(path, stems) {
        return Some(format!("{name}.weight"));
    }
    let (stem, leaf) = path.rsplit_once('.')?;
    let suffix = match leaf {
        "w" => "weight",
        "bias" => "bias",
        _ => return None,
    };
    renamed(stem, stems).map(|name| format!("{name}.{suffix}"))
}

/// Each weight named by `exact` (whole paths, the release's whole names;
/// an empty name for a weight no release holds) or else by `stems`
/// ([`stemmed`]), stored at its own shape; one neither names panics.
pub fn by_names<'r>(
    exact: &'r [(&'r str, &'r str)],
    stems: &'r [(&'r str, &'r str)],
) -> impl Fn(&Params, &str, &[u64]) -> Vec<(String, Vec<u64>)> + 'r {
    move |_, path, shape| {
        let name = renamed(path, exact)
            .or_else(|| stemmed(path, stems))
            .unwrap_or_else(|| panic!("no rule names `{path}`"));
        if name.is_empty() {
            return Vec::new();
        }
        vec![(name, shape.to_vec())]
    }
}

/// Stems of a diffusers AutoencoderKL (group-normed resnets, a mid block
/// attending with `to_q`/`to_k`/`to_v`/`to_out.0`) under `vae.`.
pub const VAE_KL: &[(&str, &str)] = &[
    ("vae.dec_in", "vae.decoder.conv_in"),
    ("vae.dec_norm", "vae.decoder.conv_norm_out"),
    ("vae.dec_out", "vae.decoder.conv_out"),
    (
        "vae.dec_up_conv.{}",
        "vae.decoder.up_blocks.{}.upsamplers.0.conv",
    ),
    (
        "vae.dec_up_res.{}.{}.norm1",
        "vae.decoder.up_blocks.{}.resnets.{}.norm1",
    ),
    (
        "vae.dec_up_res.{}.{}.norm2",
        "vae.decoder.up_blocks.{}.resnets.{}.norm2",
    ),
    (
        "vae.dec_up_res.{}.{}.conv1",
        "vae.decoder.up_blocks.{}.resnets.{}.conv1",
    ),
    (
        "vae.dec_up_res.{}.{}.conv2",
        "vae.decoder.up_blocks.{}.resnets.{}.conv2",
    ),
    (
        "vae.dec_up_res.{}.{}.shortcut",
        "vae.decoder.up_blocks.{}.resnets.{}.conv_shortcut",
    ),
    ("vae.enc_in", "vae.encoder.conv_in"),
    ("vae.enc_norm", "vae.encoder.conv_norm_out"),
    ("vae.enc_out", "vae.encoder.conv_out"),
    (
        "vae.enc_dn_conv.{}",
        "vae.encoder.down_blocks.{}.downsamplers.0.conv",
    ),
    (
        "vae.enc_dn_res.{}.{}.norm1",
        "vae.encoder.down_blocks.{}.resnets.{}.norm1",
    ),
    (
        "vae.enc_dn_res.{}.{}.norm2",
        "vae.encoder.down_blocks.{}.resnets.{}.norm2",
    ),
    (
        "vae.enc_dn_res.{}.{}.conv1",
        "vae.encoder.down_blocks.{}.resnets.{}.conv1",
    ),
    (
        "vae.enc_dn_res.{}.{}.conv2",
        "vae.encoder.down_blocks.{}.resnets.{}.conv2",
    ),
    (
        "vae.enc_dn_res.{}.{}.shortcut",
        "vae.encoder.down_blocks.{}.resnets.{}.conv_shortcut",
    ),
    (
        "vae.dec_mid.res0.norm1",
        "vae.decoder.mid_block.resnets.0.norm1",
    ),
    (
        "vae.dec_mid.res0.norm2",
        "vae.decoder.mid_block.resnets.0.norm2",
    ),
    (
        "vae.dec_mid.res0.conv1",
        "vae.decoder.mid_block.resnets.0.conv1",
    ),
    (
        "vae.dec_mid.res0.conv2",
        "vae.decoder.mid_block.resnets.0.conv2",
    ),
    (
        "vae.dec_mid.res1.norm1",
        "vae.decoder.mid_block.resnets.1.norm1",
    ),
    (
        "vae.dec_mid.res1.norm2",
        "vae.decoder.mid_block.resnets.1.norm2",
    ),
    (
        "vae.dec_mid.res1.conv1",
        "vae.decoder.mid_block.resnets.1.conv1",
    ),
    (
        "vae.dec_mid.res1.conv2",
        "vae.decoder.mid_block.resnets.1.conv2",
    ),
    (
        "vae.dec_mid.norm",
        "vae.decoder.mid_block.attentions.0.group_norm",
    ),
    ("vae.dec_mid.q", "vae.decoder.mid_block.attentions.0.to_q"),
    ("vae.dec_mid.k", "vae.decoder.mid_block.attentions.0.to_k"),
    ("vae.dec_mid.v", "vae.decoder.mid_block.attentions.0.to_v"),
    (
        "vae.dec_mid.out",
        "vae.decoder.mid_block.attentions.0.to_out.0",
    ),
    (
        "vae.enc_mid.res0.norm1",
        "vae.encoder.mid_block.resnets.0.norm1",
    ),
    (
        "vae.enc_mid.res0.norm2",
        "vae.encoder.mid_block.resnets.0.norm2",
    ),
    (
        "vae.enc_mid.res0.conv1",
        "vae.encoder.mid_block.resnets.0.conv1",
    ),
    (
        "vae.enc_mid.res0.conv2",
        "vae.encoder.mid_block.resnets.0.conv2",
    ),
    (
        "vae.enc_mid.res1.norm1",
        "vae.encoder.mid_block.resnets.1.norm1",
    ),
    (
        "vae.enc_mid.res1.norm2",
        "vae.encoder.mid_block.resnets.1.norm2",
    ),
    (
        "vae.enc_mid.res1.conv1",
        "vae.encoder.mid_block.resnets.1.conv1",
    ),
    (
        "vae.enc_mid.res1.conv2",
        "vae.encoder.mid_block.resnets.1.conv2",
    ),
    (
        "vae.enc_mid.norm",
        "vae.encoder.mid_block.attentions.0.group_norm",
    ),
    ("vae.enc_mid.q", "vae.encoder.mid_block.attentions.0.to_q"),
    ("vae.enc_mid.k", "vae.encoder.mid_block.attentions.0.to_k"),
    ("vae.enc_mid.v", "vae.encoder.mid_block.attentions.0.to_v"),
    (
        "vae.enc_mid.out",
        "vae.encoder.mid_block.attentions.0.to_out.0",
    ),
];

/// Stems of a CLIP text model under the state's `clip.` (or `field.`),
/// the release's `te.text_model.` (or `prefix`).
pub fn clip_stems(field: &str, prefix: &str) -> Vec<(String, String)> {
    let mut out = vec![
        (
            format!("{field}.embed"),
            format!("{prefix}embeddings.token_embedding"),
        ),
        (
            format!("{field}.pos_embed"),
            format!("{prefix}embeddings.position_embedding"),
        ),
        (
            format!("{field}.final_norm"),
            format!("{prefix}final_layer_norm"),
        ),
    ];
    for (a, b) in [
        ("norm1", "layer_norm1"),
        ("norm2", "layer_norm2"),
        ("q", "self_attn.q_proj"),
        ("k", "self_attn.k_proj"),
        ("v", "self_attn.v_proj"),
        ("o", "self_attn.out_proj"),
        ("fc1", "mlp.fc1"),
        ("fc2", "mlp.fc2"),
    ] {
        out.push((
            format!("{field}.layers.{{}}.{a}"),
            format!("{prefix}encoder.layers.{{}}.{b}"),
        ));
    }
    out
}

/// Stems of a T5 encoder under the state's `field.`, the release's `prefix`.
pub fn t5_stems(field: &str, prefix: &str) -> Vec<(String, String)> {
    let mut out = vec![
        (format!("{field}.embed"), format!("{prefix}shared")),
        (
            format!("{field}.rel_bias"),
            format!("{prefix}encoder.block.0.layer.0.SelfAttention.relative_attention_bias"),
        ),
        (
            format!("{field}.final_norm"),
            format!("{prefix}encoder.final_layer_norm"),
        ),
    ];
    for (a, b) in [
        ("attn_norm", "layer.0.layer_norm"),
        ("q", "layer.0.SelfAttention.q"),
        ("k", "layer.0.SelfAttention.k"),
        ("v", "layer.0.SelfAttention.v"),
        ("o", "layer.0.SelfAttention.o"),
        ("ffn_norm", "layer.1.layer_norm"),
        ("wi_0", "layer.1.DenseReluDense.wi_0"),
        ("wi_1", "layer.1.DenseReluDense.wi_1"),
        ("wo", "layer.1.DenseReluDense.wo"),
    ] {
        out.push((
            format!("{field}.layers.{{}}.{a}"),
            format!("{prefix}encoder.block.{{}}.{b}"),
        ));
    }
    out
}

/// Stems of FLUX.1's diffusers transformer under `dit.`.
const FLUX_DIT: &[(&str, &str)] = &[
    ("dit.x_embed", "dit.x_embedder"),
    ("dit.context_embed", "dit.context_embedder"),
    (
        "dit.t_embed.linear_1",
        "dit.time_text_embed.timestep_embedder.linear_1",
    ),
    (
        "dit.t_embed.linear_2",
        "dit.time_text_embed.timestep_embedder.linear_2",
    ),
    (
        "dit.vec_embed.linear_1",
        "dit.time_text_embed.text_embedder.linear_1",
    ),
    (
        "dit.vec_embed.linear_2",
        "dit.time_text_embed.text_embedder.linear_2",
    ),
    (
        "dit.g_embed.linear_1",
        "dit.time_text_embed.guidance_embedder.linear_1",
    ),
    (
        "dit.g_embed.linear_2",
        "dit.time_text_embed.guidance_embedder.linear_2",
    ),
    (
        "dit.double.{}.img.mod",
        "dit.transformer_blocks.{}.norm1.linear",
    ),
    ("dit.double.{}.img.q", "dit.transformer_blocks.{}.attn.to_q"),
    ("dit.double.{}.img.k", "dit.transformer_blocks.{}.attn.to_k"),
    ("dit.double.{}.img.v", "dit.transformer_blocks.{}.attn.to_v"),
    (
        "dit.double.{}.img.q_norm",
        "dit.transformer_blocks.{}.attn.norm_q",
    ),
    (
        "dit.double.{}.img.k_norm",
        "dit.transformer_blocks.{}.attn.norm_k",
    ),
    (
        "dit.double.{}.img.out",
        "dit.transformer_blocks.{}.attn.to_out.0",
    ),
    (
        "dit.double.{}.img.ff_in",
        "dit.transformer_blocks.{}.ff.net.0.proj",
    ),
    (
        "dit.double.{}.img.ff_out",
        "dit.transformer_blocks.{}.ff.net.2",
    ),
    (
        "dit.double.{}.txt.mod",
        "dit.transformer_blocks.{}.norm1_context.linear",
    ),
    (
        "dit.double.{}.txt.q",
        "dit.transformer_blocks.{}.attn.add_q_proj",
    ),
    (
        "dit.double.{}.txt.k",
        "dit.transformer_blocks.{}.attn.add_k_proj",
    ),
    (
        "dit.double.{}.txt.v",
        "dit.transformer_blocks.{}.attn.add_v_proj",
    ),
    (
        "dit.double.{}.txt.q_norm",
        "dit.transformer_blocks.{}.attn.norm_added_q",
    ),
    (
        "dit.double.{}.txt.k_norm",
        "dit.transformer_blocks.{}.attn.norm_added_k",
    ),
    (
        "dit.double.{}.txt.out",
        "dit.transformer_blocks.{}.attn.to_add_out",
    ),
    (
        "dit.double.{}.txt.ff_in",
        "dit.transformer_blocks.{}.ff_context.net.0.proj",
    ),
    (
        "dit.double.{}.txt.ff_out",
        "dit.transformer_blocks.{}.ff_context.net.2",
    ),
    (
        "dit.single.{}.mod",
        "dit.single_transformer_blocks.{}.norm.linear",
    ),
    (
        "dit.single.{}.q",
        "dit.single_transformer_blocks.{}.attn.to_q",
    ),
    (
        "dit.single.{}.k",
        "dit.single_transformer_blocks.{}.attn.to_k",
    ),
    (
        "dit.single.{}.v",
        "dit.single_transformer_blocks.{}.attn.to_v",
    ),
    (
        "dit.single.{}.q_norm",
        "dit.single_transformer_blocks.{}.attn.norm_q",
    ),
    (
        "dit.single.{}.k_norm",
        "dit.single_transformer_blocks.{}.attn.norm_k",
    ),
    (
        "dit.single.{}.mlp_in",
        "dit.single_transformer_blocks.{}.proj_mlp",
    ),
    ("dit.norm_out", "dit.norm_out.linear"),
    ("dit.proj_out", "dit.proj_out"),
];

/// A FLUX.1 diffusers pipeline (`dit.`, CLIP under `te.`, T5 under `te2.`,
/// `vae.`) of the deployment `deployment`'s widths. Each single block's
/// attention and MLP outputs read the halves of one `proj_out`.
pub fn flux_release(deployment: &str) -> Tensors {
    listed(deployment, || flux_spelled(deployment))
}

fn flux_spelled(deployment: &str) -> Tensors {
    let params = params_of(deployment);
    let mut stems: Vec<(String, String)> = FLUX_DIT
        .iter()
        .chain(VAE_KL)
        .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
        .collect();
    stems.extend(clip_stems("clip", "te.text_model."));
    stems.extend(t5_stems("te", "te2."));
    let stems = borrowed(&stems);
    let plain = by_names(&[], &stems);
    release(
        &params,
        kernels(
            |p, path, at| {
                single_proj_out(p, path, at, "dit.single", "dit.single_transformer_blocks")
                    .unwrap_or_else(|| plain(p, path, at))
            },
            2,
        ),
    )
}

/// A Kandinsky ImageSR 2.0 diffusers pipeline (`dit.`, `vae.`, FLUX.1's
/// AutoencoderKL) of the deployment `deployment`'s widths.
pub fn kandinsky_sr_release(deployment: &str) -> Tensors {
    listed(deployment, || kandinsky_sr_spelled(deployment))
}

fn kandinsky_sr_spelled(deployment: &str) -> Tensors {
    let exact = [
        ("dit.time_table", "dit.time_embed_table"),
        (
            "dit.blocks.{}.mod_table",
            "dit.visual_transformer_blocks.{}.visual_modulation_table",
        ),
        (
            "dit.blocks.{}.xattn_bias",
            "dit.visual_transformer_blocks.{}.xattn_bias_table",
        ),
    ];
    let mut stems: Vec<(&str, &str)> = vec![
        ("dit.vis_in", "dit.visual_embeddings.in_layer"),
        (
            "dit.blocks.{}.q",
            "dit.visual_transformer_blocks.{}.self_attention.to_query",
        ),
        (
            "dit.blocks.{}.k",
            "dit.visual_transformer_blocks.{}.self_attention.to_key",
        ),
        (
            "dit.blocks.{}.v",
            "dit.visual_transformer_blocks.{}.self_attention.to_value",
        ),
        (
            "dit.blocks.{}.q_norm",
            "dit.visual_transformer_blocks.{}.self_attention.query_norm",
        ),
        (
            "dit.blocks.{}.k_norm",
            "dit.visual_transformer_blocks.{}.self_attention.key_norm",
        ),
        (
            "dit.blocks.{}.out",
            "dit.visual_transformer_blocks.{}.self_attention.out_layer",
        ),
        (
            "dit.blocks.{}.ff_in",
            "dit.visual_transformer_blocks.{}.feed_forward.in_layer",
        ),
        (
            "dit.blocks.{}.ff_out",
            "dit.visual_transformer_blocks.{}.feed_forward.out_layer",
        ),
        ("dit.out_mod", "dit.out_layer.modulation.out_layer"),
        ("dit.out_proj", "dit.out_layer.out_layer"),
    ];
    stems.extend_from_slice(VAE_KL);
    release(&params_of(deployment), kernels(by_names(&exact, &stems), 2))
}

/// The flat index the Wan-style VAE of `params` stores the stage `stage`'s
/// `block` under (`vae.{side}.{list}.{index}`): each stage's resnets, then
/// its resampler if it has one, numbered on (`res` its resnets' state
/// field, `conv` its resamplers').
fn flat_index(params: &Params, res: &str, conv: &str, stage: usize, block: Option<usize>) -> usize {
    let blocks = |s: usize| {
        (0..)
            .take_while(|b| params.contains_key(&format!("vae.{res}.{s}.{b}.conv1.w")))
            .count()
    };
    let resampled = |s: usize| params.contains_key(&format!("vae.{conv}.{s}.w"));
    let before: usize = (0..stage)
        .map(|s| blocks(s) + usize::from(resampled(s)))
        .sum();
    before + block.unwrap_or_else(|| blocks(stage))
}

/// A Krea 2 release (`dit.`, a Qwen3-VL text encoder under `te.`, its Wan
/// VAE under `vae.` as the original code names it) of the deployment
/// `deployment`'s widths: the text projector one `[taps]` vector, the VAE's
/// `conv1` head storing the mean and log-variance rows both.
pub fn krea2_release(deployment: &str) -> Tensors {
    listed(deployment, || krea2_spelled(deployment))
}

fn krea2_spelled(deployment: &str) -> Tensors {
    let params = params_of(deployment);
    let fusion = |a: &str, b: &str| -> Vec<(String, String)> {
        [
            ("prenorm.w", "prenorm.scale"),
            ("wq", "attn.wq.weight"),
            ("wk", "attn.wk.weight"),
            ("wv", "attn.wv.weight"),
            ("q_norm.w", "attn.qknorm.qnorm.scale"),
            ("k_norm.w", "attn.qknorm.knorm.scale"),
            ("gate", "attn.gate.weight"),
            ("wo", "attn.wo.weight"),
            ("postnorm.w", "postnorm.scale"),
            ("mlp.gate", "mlp.gate.weight"),
            ("mlp.up", "mlp.up.weight"),
            ("mlp.down", "mlp.down.weight"),
        ]
        .iter()
        .map(|(x, y)| (format!("{a}.{x}"), format!("{b}.{y}")))
        .collect()
    };
    let mut exact: Vec<(String, String)> = [
        ("dit.blocks.{}.mod_lin", "dit.blocks.{}.mod.lin"),
        ("dit.txtfusion.txt_norm.w", "dit.txtmlp.0.scale"),
        ("dit.last_norm.w", "dit.last.norm.scale"),
        ("dit.last_mod", "dit.last.modulation.lin"),
        ("vae.denorm_bias", ""),
        ("vae.denorm_scale", ""),
        ("vae.z_mean", ""),
        ("vae.z_rstd", ""),
    ]
    .iter()
    .chain(QWEN3_TE)
    .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
    .collect();
    exact.extend(fusion("dit.blocks.{}", "dit.blocks.{}"));
    exact.extend(fusion(
        "dit.txtfusion.layerwise.{}",
        "dit.txtfusion.layerwise_blocks.{}",
    ));
    exact.extend(fusion(
        "dit.txtfusion.refiners.{}",
        "dit.txtfusion.refiner_blocks.{}",
    ));
    let mut stems: Vec<(String, String)> = [
        ("dit.first", "dit.first"),
        ("dit.tmlp_0", "dit.tmlp.0"),
        ("dit.tmlp_2", "dit.tmlp.2"),
        ("dit.tproj", "dit.tproj.1"),
        ("dit.txtfusion.txt_fc1", "dit.txtmlp.1"),
        ("dit.txtfusion.txt_fc2", "dit.txtmlp.3"),
        ("dit.last_linear", "dit.last.linear"),
        ("vae.post_quant_conv", "vae.conv2"),
        ("vae.dec_in", "vae.decoder.conv1"),
        ("vae.dec_out", "vae.decoder.head.2"),
        ("vae.enc_in", "vae.encoder.conv1"),
        ("vae.enc_out", "vae.encoder.head.2"),
    ]
    .iter()
    .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
    .collect();
    for (side, name) in [("dec", "decoder"), ("enc", "encoder")] {
        exact.push((
            format!("vae.{side}_norm.w"),
            format!("vae.{name}.head.0.gamma"),
        ));
        exact.push((
            format!("vae.{side}_mid.norm.w"),
            format!("vae.{name}.middle.1.norm.gamma"),
        ));
        stems.push((
            format!("vae.{side}_mid.to_qkv"),
            format!("vae.{name}.middle.1.to_qkv"),
        ));
        stems.push((
            format!("vae.{side}_mid.proj"),
            format!("vae.{name}.middle.1.proj"),
        ));
        for (r, at) in [("res0", 0), ("res1", 2)] {
            resnet_stems(
                &mut exact,
                &mut stems,
                &format!("vae.{side}_mid.{r}"),
                &format!("vae.{name}.middle.{at}"),
            );
        }
    }
    let exact_b = borrowed(&exact);
    let stems_b = borrowed(&stems);
    let plain = by_names(&exact_b, &stems_b);
    let n_taps = (0..)
        .take_while(|i| params.contains_key(&format!("dit.txtfusion.proj_w.{i}")))
        .count() as u64;
    release(
        &params,
        kernels(
            |p, path, shape_| {
                if path.starts_with("dit.txtfusion.proj_w.") {
                    return vec![(
                        "dit.txtfusion.projector.weight".to_string(),
                        vec![1, n_taps],
                    )];
                }
                if path == "dit.last_mod" {
                    return vec![(
                        "dit.last.modulation.lin".to_string(),
                        vec![1, 2, shape_[0] / 2],
                    )];
                }
                if let Some(leg) = path.strip_prefix("vae.quant_conv.") {
                    let w = shape(p, "vae.quant_conv.w");
                    let rows = 2 * w[0];
                    return match leg {
                        "w" => vec![(
                            "vae.conv1.weight".to_string(),
                            [&[rows][..], &w[1..]].concat(),
                        )],
                        _ => vec![("vae.conv1.bias".to_string(), vec![rows])],
                    };
                }
                // A Wan VAE's resnets and resamplers, numbered on flat.
                for (name, res, conv, sampler) in [
                    ("decoder", "dec_up_res", "dec_up_conv", "upsamples"),
                    ("encoder", "enc_dn_res", "enc_dn_conv", "downsamples"),
                ] {
                    let segs: Vec<&str> = path.split('.').collect();
                    if segs.len() > 4 && segs[1] == res {
                        let (s, b): (usize, usize) =
                            (segs[2].parse().unwrap(), segs[3].parse().unwrap());
                        let i = flat_index(p, res, conv, s, Some(b));
                        let leaf = match segs[4..].join(".").as_str() {
                            "norm1.w" => "residual.0.gamma",
                            "conv1.w" => "residual.2.weight",
                            "conv1.bias" => "residual.2.bias",
                            "norm2.w" => "residual.3.gamma",
                            "conv2.w" => "residual.6.weight",
                            "conv2.bias" => "residual.6.bias",
                            "shortcut.w" => "shortcut.weight",
                            "shortcut.bias" => "shortcut.bias",
                            _ => panic!("no rule names `{path}`"),
                        };
                        return vec![(format!("vae.{name}.{sampler}.{i}.{leaf}"), shape_.to_vec())];
                    }
                    if segs.len() == 4 && segs[1] == conv {
                        let s: usize = segs[2].parse().unwrap();
                        let i = flat_index(p, res, conv, s, None);
                        let suffix = if segs[3] == "w" { "weight" } else { "bias" };
                        return vec![(
                            format!("vae.{name}.{sampler}.{i}.resample.1.{suffix}"),
                            shape_.to_vec(),
                        )];
                    }
                }
                plain(p, path, shape_)
            },
            3,
        ),
    )
}

/// Stems of a diffusers AutoencoderKL whose state nests each stage
/// (`dec_up.{i}.resnets.{r}`, `.upsample`; `enc_down.{i}...`) and names
/// its mid block's attention `attn`, under `vae.`.
pub fn vae_kl_nested() -> Vec<(String, String)> {
    VAE_KL
        .iter()
        .map(|(a, b)| {
            let a = a
                .replace("vae.dec_up_res.{}.{}.", "vae.dec_up.{}.resnets.{}.")
                .replace("vae.enc_dn_res.{}.{}.", "vae.enc_down.{}.resnets.{}.")
                .replace("vae.dec_up_conv.{}", "vae.dec_up.{}.upsample")
                .replace("vae.enc_dn_conv.{}", "vae.enc_down.{}.downsample");
            let a = ["norm", "q", "k", "v", "out"].iter().fold(a, |a, leg| {
                a.replace(&format!("_mid.{leg}"), &format!("_mid.attn.{leg}"))
            });
            (a, (*b).to_string())
        })
        .collect()
}

/// A FLUX.3 Klein diffusers pipeline (`dit.`, a Qwen3-VL text encoder under
/// `te.`, its batch-normed AutoencoderKL under `vae.`) of the deployment
/// `deployment`'s widths: the VAE's `quant_conv` storing the mean and
/// log-variance rows both, its batch norm its running statistics.
pub fn flux3_release(deployment: &str) -> Tensors {
    listed(deployment, || flux3_spelled(deployment))
}

fn flux3_spelled(deployment: &str) -> Tensors {
    let params = params_of(deployment);
    let mut exact: Vec<(String, String)> = [
        ("dit.reference_shift", ""),
        ("vae.bn_mean", "vae.bn.running_mean"),
        ("vae.bn_scale", "vae.bn.running_var"),
        ("vae.bn_rscale", "vae.bn.running_var"),
        ("vae.bn_zero", ""),
    ]
    .iter()
    .chain(QWEN3_TE)
    .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
    .collect();
    for (field, name) in [("img", "image"), ("cond", "image_cond"), ("txt", "txt")] {
        for side in ["early", "single"] {
            exact.push((
                format!("dit.{side}_mod_{field}"),
                format!("dit.{side}_stream_modulations.{name}.linear.weight"),
            ));
        }
    }
    let stream = |a: &str, b: &str| -> Vec<(String, String)> {
        [
            ("q", "attn.to_q.weight"),
            ("k", "attn.to_k.weight"),
            ("v", "attn.to_v.weight"),
            ("q_norm.w", "attn.norm_q.weight"),
            ("k_norm.w", "attn.norm_k.weight"),
            ("out", "attn.to_out.0.weight"),
            ("ff_in", "ff.linear_in.weight"),
            ("ff_out", "ff.linear_out.weight"),
        ]
        .iter()
        .map(|(x, y)| (format!("{a}.{x}"), format!("{b}.{y}")))
        .collect()
    };
    exact.extend(stream("dit.early.{}.img", "dit.mode_blocks.image.{}"));
    exact.extend(stream("dit.early.{}.cond", "dit.mode_blocks.image_cond.{}"));
    exact.extend(stream("dit.early.{}.txt", "dit.txt_mode_blocks.{}"));
    exact.extend(stream("dit.single.{}", "dit.single_transformer_blocks.{}"));
    let mut stems: Vec<(String, String)> = [
        ("dit.x_embed_img", "dit.x_embedders.image"),
        ("dit.x_embed_cond", "dit.x_embedders.image_cond"),
        ("dit.context_embed", "dit.context_embedder"),
        ("dit.t_embed.linear_1", "dit.timestep_embedder.linear_1"),
        ("dit.t_embed.linear_2", "dit.timestep_embedder.linear_2"),
        (
            "dit.t_target_embed.linear_1",
            "dit.target_timestep_embedder.linear_1",
        ),
        (
            "dit.t_target_embed.linear_2",
            "dit.target_timestep_embedder.linear_2",
        ),
        ("dit.norm_out", "dit.norm_out.linear"),
        ("dit.proj_out", "dit.proj_out"),
        ("vae.post_quant_conv", "vae.post_quant_conv"),
    ]
    .iter()
    .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
    .collect();
    stems.extend(vae_kl_nested());
    let exact_b = borrowed(&exact);
    let stems_b = borrowed(&stems);
    let plain = by_names(&exact_b, &stems_b);
    release(
        &params,
        kernels(
            |p, path, at| match path {
                "vae.quant_conv.w" => vec![(
                    "vae.quant_conv.weight".to_string(),
                    [&[2 * at[0]][..], &at[1..]].concat(),
                )],
                "vae.quant_conv.bias" => vec![("vae.quant_conv.bias".to_string(), vec![2 * at[0]])],
                _ => plain(p, path, at),
            },
            2,
        ),
    )
}

/// A FLUX.2 diffusers pipeline (`dit.`, a Qwen3 or Mistral text encoder under
/// `te.model.`, its batch-normed AutoencoderKL under `vae.`) of the deployment
/// `deployment`'s widths: the single blocks' attention and feed-forward
/// outputs one tensor, as the text encoder's projections into the context
/// are, its taps side by side.
pub fn flux2_release(deployment: &str) -> Tensors {
    listed(deployment, || flux2_spelled(deployment))
}

fn flux2_spelled(deployment: &str) -> Tensors {
    let params = params_of(deployment);
    let mut exact: Vec<(String, String)> = [
        ("dit.reference_shift", ""),
        ("dit.x_embed", "dit.x_embedder.weight"),
        ("dit.context_embed", "dit.context_embedder.weight"),
        (
            "dit.mod_img",
            "dit.double_stream_modulation_img.linear.weight",
        ),
        (
            "dit.mod_txt",
            "dit.double_stream_modulation_txt.linear.weight",
        ),
        (
            "dit.mod_single",
            "dit.single_stream_modulation.linear.weight",
        ),
        ("dit.norm_out", "dit.norm_out.linear.weight"),
        ("dit.proj_out", "dit.proj_out.weight"),
        ("vae.bn_mean", "vae.bn.running_mean"),
        ("vae.bn_scale", "vae.bn.running_var"),
        ("vae.bn_rscale", "vae.bn.running_var"),
        ("vae.bn_zero", ""),
    ]
    .iter()
    .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
    .collect();
    exact.extend(QWEN3_TE.iter().map(|(a, b)| {
        let bare = b.replacen("te.model.language_model.", "te.model.", 1);
        ((*a).to_string(), bare)
    }));
    for (field, name) in [("t_embed", "timestep"), ("g_embed", "guidance")] {
        for l in ["linear_1", "linear_2"] {
            exact.push((
                format!("dit.{field}.{l}"),
                format!("dit.time_guidance_embed.{name}_embedder.{l}.weight"),
            ));
        }
    }
    for (side, names, ff) in [
        (
            "img",
            ["to_q", "to_k", "to_v", "norm_q", "norm_k", "to_out.0"],
            "ff",
        ),
        (
            "txt",
            [
                "add_q_proj",
                "add_k_proj",
                "add_v_proj",
                "norm_added_q",
                "norm_added_k",
                "to_add_out",
            ],
            "ff_context",
        ),
    ] {
        let (a, b) = (
            format!("dit.double.{{}}.{side}"),
            "dit.transformer_blocks.{}",
        );
        for (leg, name) in ["q", "k", "v", "q_norm.w", "k_norm.w", "out"]
            .iter()
            .zip(names)
        {
            exact.push((format!("{a}.attn.{leg}"), format!("{b}.attn.{name}.weight")));
        }
        for l in ["linear_in", "linear_out"] {
            exact.push((format!("{a}.ff.{l}"), format!("{b}.{ff}.{l}.weight")));
        }
    }
    for (leg, name) in [
        ("in_proj", "to_qkv_mlp_proj"),
        ("q_norm.w", "norm_q"),
        ("k_norm.w", "norm_k"),
    ] {
        exact.push((
            format!("dit.single.{{}}.{leg}"),
            format!("dit.single_transformer_blocks.{{}}.attn.{name}.weight"),
        ));
    }
    let mut stems = vec![(
        "vae.post_quant_conv".to_string(),
        "vae.post_quant_conv".to_string(),
    )];
    // Its decoder and encoder are modules of their own.
    stems.extend(vae_kl_nested().into_iter().map(|(a, b)| {
        let a = [
            ("vae.dec_in", "vae.decoder.conv_in"),
            ("vae.dec_norm", "vae.decoder.norm_out"),
            ("vae.dec_", "vae.decoder."),
            ("vae.decoder.out", "vae.decoder.conv_out"),
            ("vae.enc_in", "vae.encoder.conv_in"),
            ("vae.enc_norm", "vae.encoder.norm_out"),
            ("vae.enc_", "vae.encoder."),
            ("vae.encoder.out", "vae.encoder.conv_out"),
        ]
        .iter()
        .fold(a, |a, (from, to)| a.replacen(from, to, 1));
        (a, b)
    }));
    let exact_b = borrowed(&exact);
    let stems_b = borrowed(&stems);
    let plain = by_names(&exact_b, &stems_b);
    let taps = params.keys().filter(|p| p.starts_with("te.proj.")).count() as u64;
    release(
        &params,
        kernels(
            |p, path, at| {
                if path.starts_with("te.proj.") {
                    return vec![(
                        "dit.context_embedder.weight".to_string(),
                        vec![at[0], taps * at[1]],
                    )];
                }
                let halves = path
                    .strip_suffix(".out_attn")
                    .or(path.strip_suffix(".out_mlp"));
                if let Some(block) = halves {
                    let wide = |half: &str| shape(p, &format!("{block}.{half}"))[1];
                    let stored = block.replacen("dit.single.", "dit.single_transformer_blocks.", 1);
                    return vec![(
                        format!("{stored}.attn.to_out.weight"),
                        vec![at[0], wide("out_attn") + wide("out_mlp")],
                    )];
                }
                match path {
                    "vae.quant_conv.w" => vec![(
                        "vae.quant_conv.weight".to_string(),
                        [&[2 * at[0]][..], &at[1..]].concat(),
                    )],
                    "vae.quant_conv.bias" => {
                        vec![("vae.quant_conv.bias".to_string(), vec![2 * at[0]])]
                    }
                    _ => plain(p, path, at),
                }
            },
            2,
        ),
    )
}

/// An SD3.5 diffusers pipeline (`dit.`, CLIP-L under `te.`, CLIP-G under
/// `te2.`, T5 under `text_encoder_3.`, `vae.`) of the deployment
/// `deployment`'s widths.
pub fn sd35_release(deployment: &str) -> Tensors {
    listed(deployment, || sd35_spelled(deployment))
}

/// [`sd35_release`] with CLIP-L's projection, which the release holds and
/// the program reads: the older package did not, so neither its trace nor
/// the list taken of it has it, and the pins hold the checkpoint without
/// it.
pub fn sd35_release_with_projection(deployment: &str) -> Tensors {
    let mut tensors = sd35_release(deployment);
    let width = tensors.shape("te.text_model.final_layer_norm.weight")[0];
    tensors.put_as("te.text_projection.weight", &[width, width], "BF16");
    tensors
}

fn sd35_spelled(deployment: &str) -> Tensors {
    let exact: &[(&str, &str)] = &[("te2.text_proj", "te2.text_projection.weight")];
    let block: &[(&str, &str)] = &[
        ("img_mod", "norm1.linear"),
        ("img_q", "attn.to_q"),
        ("img_k", "attn.to_k"),
        ("img_v", "attn.to_v"),
        ("img_q_norm", "attn.norm_q"),
        ("img_k_norm", "attn.norm_k"),
        ("img_out", "attn.to_out.0"),
        ("dual.q", "attn2.to_q"),
        ("dual.k", "attn2.to_k"),
        ("dual.v", "attn2.to_v"),
        ("dual.q_norm", "attn2.norm_q"),
        ("dual.k_norm", "attn2.norm_k"),
        ("dual.out", "attn2.to_out.0"),
        ("img_ff_in", "ff.net.0.proj"),
        ("img_ff_out", "ff.net.2"),
        ("txt_mod", "norm1_context.linear"),
        ("txt_q", "attn.add_q_proj"),
        ("txt_k", "attn.add_k_proj"),
        ("txt_v", "attn.add_v_proj"),
        ("txt_q_norm", "attn.norm_added_q"),
        ("txt_k_norm", "attn.norm_added_k"),
        ("txt_out", "attn.to_add_out"),
        ("txt_ff_in", "ff_context.net.0.proj"),
        ("txt_ff_out", "ff_context.net.2"),
    ];
    let mut stems: Vec<(String, String)> = [
        ("dit.x_embed", "dit.pos_embed.proj"),
        ("dit.context_embed", "dit.context_embedder"),
        (
            "dit.t_embed.linear_1",
            "dit.time_text_embed.timestep_embedder.linear_1",
        ),
        (
            "dit.t_embed.linear_2",
            "dit.time_text_embed.timestep_embedder.linear_2",
        ),
        (
            "dit.y_embed.linear_1",
            "dit.time_text_embed.text_embedder.linear_1",
        ),
        (
            "dit.y_embed.linear_2",
            "dit.time_text_embed.text_embedder.linear_2",
        ),
        ("dit.norm_out", "dit.norm_out.linear"),
        ("dit.proj_out", "dit.proj_out"),
    ]
    .iter()
    .chain(VAE_KL)
    .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
    .collect();
    stems.extend(block.iter().map(|(a, b)| {
        (
            format!("dit.blocks.{{}}.{a}"),
            format!("dit.transformer_blocks.{{}}.{b}"),
        )
    }));
    stems.extend(clip_stems("te1", "te.text_model."));
    stems.extend(clip_stems("te2", "te2.text_model."));
    stems.extend(t5_stems("te3", "text_encoder_3."));
    let stems = borrowed(&stems);
    let plain = kernels(by_names(exact, &stems), 2);
    let params = params_of(deployment);
    let patch = (shape(&params, "dit.x_embed.w")[1] / 16) as f64;
    let patch = patch.sqrt() as u64;
    release(&params, |p, path, at| match path {
        // The patch embedding a 16-channel latent's `patch`² convolution,
        // the position table one `[1, positions, dim]` batch.
        "dit.x_embed.w" => vec![(
            "dit.pos_embed.proj.weight".to_string(),
            vec![at[0], 16, patch, patch],
        )],
        "dit.pos_embed" => vec![("dit.pos_embed.pos_embed".to_string(), vec![1, at[0], at[1]])],
        _ => plain(p, path, at),
    })
}

/// A VAE weight's shape as its release stores it, from the flattened shape
/// the state holds it at: a convolution's kernel `[out, in, k..]` (`dims`
/// spatial axes, `3` wide but for a shortcut's, a quant conv's, a Wan
/// attention's and a Wan VAE's top-level `conv1`/`conv2`, which are `1`
/// wide; a Wan resampler's `resample.1` is 2D), a Wan RMS norm's `gamma`
/// `[c, 1, ..]`. Any other tensor (a linear, a group norm's) as it is.
pub fn natural(name: &str, at: &[u64], dims: usize) -> Vec<u64> {
    if dims == 0 || !name.starts_with("vae.") {
        return at.to_vec();
    }
    let attention = name.contains("middle.1.") || name.contains(".attentions.");
    if name.ends_with(".gamma") {
        let ones = if attention { 2 } else { dims };
        return [&at[..1], &vec![1; ones][..]].concat();
    }
    let linear = [
        "to_q.",
        "to_k.",
        "to_v.",
        "to_out.",
        ".transformer_blocks.",
        ".proj_in.",
        ".proj_out.",
    ]
    .iter()
    .any(|l| name.contains(l));
    if !name.ends_with(".weight") || at.len() != 2 || linear {
        return at.to_vec();
    }
    if name.contains(".time_conv.") {
        // A Wan resampler's temporal convolution, `[3, 1, 1]`.
        assert_eq!(at[1] % 3, 0, "`{name}` {at:?} is no temporal kernel");
        return vec![at[0], at[1] / 3, 3, 1, 1];
    }
    let pointwise = name.contains("shortcut")
        || name.contains("quant_conv")
        || name.contains("to_qkv")
        || name.contains(".proj.")
        || matches!(name, "vae.conv1.weight" | "vae.conv2.weight");
    let dims = if attention || name.contains("resample.") {
        2
    } else {
        dims
    };
    let k: u64 = if pointwise { 1 } else { 3 };
    let window = k.pow(dims as u32);
    assert_eq!(
        at[1] % window,
        0,
        "`{name}` {at:?} is no {dims}D kernel {k} wide"
    );
    [&[at[0], at[1] / window][..], &vec![k; dims][..]].concat()
}

/// `names` with each VAE weight stored at its [`natural`] shape.
pub fn kernels<'n>(
    names: impl Fn(&Params, &str, &[u64]) -> Vec<(String, Vec<u64>)> + 'n,
    dims: usize,
) -> impl Fn(&Params, &str, &[u64]) -> Vec<(String, Vec<u64>)> + 'n {
    move |p, path, at| {
        names(p, path, at)
            .into_iter()
            .map(|(name, at)| {
                let at = natural(&name, &at, dims);
                (name, at)
            })
            .collect()
    }
}

/// A single-stream block's attention and MLP output projections as the one
/// `proj_out` a diffusers release stores (`[dim, dim + inter]`, the
/// attention's columns first, its bias the attention's), for the state's
/// `{field}.{i}.out_attn` and `.out_mlp`, the release's `{block}.{i}.`.
fn single_proj_out(
    params: &Params,
    path: &str,
    at: &[u64],
    field: &str,
    block: &str,
) -> Option<Vec<(String, Vec<u64>)>> {
    let rest = path.strip_prefix(field)?.strip_prefix('.')?;
    let (i, tail) = rest.split_once('.')?;
    let name = |leaf: &str| format!("{block}.{i}.proj_out.{leaf}");
    match tail {
        "out_attn.w" | "out_mlp" => {
            let attn = shape(params, &format!("{field}.{i}.out_attn.w"));
            let mlp = shape(params, &format!("{field}.{i}.out_mlp"));
            Some(vec![(name("weight"), vec![attn[0], attn[1] + mlp[1]])])
        }
        "out_attn.bias" => Some(vec![(name("bias"), at.to_vec())]),
        _ => None,
    }
}

/// A Llama text model's weights under the state's `field.` (attention legs
/// under `attn.` where `nested`), the release's `prefix`.
pub fn llama_names(field: &str, prefix: &str, nested: bool) -> Vec<(String, String)> {
    let a = if nested { "attn." } else { "" };
    let mut out = vec![
        (
            format!("{field}.embed"),
            format!("{prefix}embed_tokens.weight"),
        ),
        (
            format!("{field}.final_norm.w"),
            format!("{prefix}norm.weight"),
        ),
        (format!("{field}.norm.w"), format!("{prefix}norm.weight")),
    ];
    for (x, y) in [
        ("attn_norm.w", "input_layernorm.weight"),
        ("mlp_norm.w", "post_attention_layernorm.weight"),
        ("mlp.gate", "mlp.gate_proj.weight"),
        ("mlp.up", "mlp.up_proj.weight"),
        ("mlp.down", "mlp.down_proj.weight"),
    ] {
        out.push((
            format!("{field}.layers.{{}}.{x}"),
            format!("{prefix}layers.{{}}.{y}"),
        ));
    }
    for (x, y) in [
        ("q", "q_proj"),
        ("k", "k_proj"),
        ("v", "v_proj"),
        ("o", "o_proj"),
    ] {
        out.push((
            format!("{field}.layers.{{}}.{a}{x}"),
            format!("{prefix}layers.{{}}.self_attn.{y}.weight"),
        ));
    }
    out
}

/// A HunyuanVideo diffusers pipeline (`dit.`, its Llama encoder under
/// `te.`, CLIP-L under `te2.`, its causal 3D VAE under `vae.`) of the
/// deployment `deployment`'s widths.
pub fn hunyuan_video_release(deployment: &str) -> Tensors {
    listed(deployment, || hunyuan_video_spelled(deployment))
}

fn hunyuan_video_spelled(deployment: &str) -> Tensors {
    let params = params_of(deployment);
    let exact = llama_names("te", "te.", true);
    let stream = |a: &str, b: &str, txt: bool| -> Vec<(String, String)> {
        let legs: &[(&str, &str, &str)] = &[
            ("mod", "norm1.linear", "norm1_context.linear"),
            ("q", "attn.to_q", "attn.add_q_proj"),
            ("k", "attn.to_k", "attn.add_k_proj"),
            ("v", "attn.to_v", "attn.add_v_proj"),
            ("q_norm", "attn.norm_q", "attn.norm_added_q"),
            ("k_norm", "attn.norm_k", "attn.norm_added_k"),
            ("out", "attn.to_out.0", "attn.to_add_out"),
            ("ff_in", "ff.net.0.proj", "ff_context.net.0.proj"),
            ("ff_out", "ff.net.2", "ff_context.net.2"),
        ];
        legs.iter()
            .map(|(x, v, t)| {
                (
                    format!("{a}.{x}"),
                    format!("{b}.{}", if txt { t } else { v }),
                )
            })
            .collect()
    };
    let mut stems: Vec<(String, String)> = [
        ("dit.x_embed", "dit.x_embedder.proj"),
        ("dit.context_proj", "dit.context_embedder.proj_in"),
        (
            "dit.ref_t_embed.linear_1",
            "dit.context_embedder.time_text_embed.timestep_embedder.linear_1",
        ),
        (
            "dit.ref_t_embed.linear_2",
            "dit.context_embedder.time_text_embed.timestep_embedder.linear_2",
        ),
        (
            "dit.ref_vec_embed.linear_1",
            "dit.context_embedder.time_text_embed.text_embedder.linear_1",
        ),
        (
            "dit.ref_vec_embed.linear_2",
            "dit.context_embedder.time_text_embed.text_embedder.linear_2",
        ),
        (
            "dit.t_embed.linear_1",
            "dit.time_text_embed.timestep_embedder.linear_1",
        ),
        (
            "dit.t_embed.linear_2",
            "dit.time_text_embed.timestep_embedder.linear_2",
        ),
        (
            "dit.vec_embed.linear_1",
            "dit.time_text_embed.text_embedder.linear_1",
        ),
        (
            "dit.vec_embed.linear_2",
            "dit.time_text_embed.text_embedder.linear_2",
        ),
        (
            "dit.g_embed.linear_1",
            "dit.time_text_embed.guidance_embedder.linear_1",
        ),
        (
            "dit.g_embed.linear_2",
            "dit.time_text_embed.guidance_embedder.linear_2",
        ),
        (
            "dit.single.{}.mod",
            "dit.single_transformer_blocks.{}.norm.linear",
        ),
        (
            "dit.single.{}.q",
            "dit.single_transformer_blocks.{}.attn.to_q",
        ),
        (
            "dit.single.{}.k",
            "dit.single_transformer_blocks.{}.attn.to_k",
        ),
        (
            "dit.single.{}.v",
            "dit.single_transformer_blocks.{}.attn.to_v",
        ),
        (
            "dit.single.{}.q_norm",
            "dit.single_transformer_blocks.{}.attn.norm_q",
        ),
        (
            "dit.single.{}.k_norm",
            "dit.single_transformer_blocks.{}.attn.norm_k",
        ),
        (
            "dit.single.{}.mlp_in",
            "dit.single_transformer_blocks.{}.proj_mlp",
        ),
        ("dit.norm_out", "dit.norm_out.linear"),
        ("dit.proj_out", "dit.proj_out"),
        ("vae.post_quant_conv", "vae.post_quant_conv"),
        ("vae.quant_conv", "vae.quant_conv"),
    ]
    .iter()
    .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
    .collect();
    for (x, y) in [
        ("norm1", "norm1"),
        ("q", "attn.to_q"),
        ("k", "attn.to_k"),
        ("v", "attn.to_v"),
        ("out", "attn.to_out.0"),
        ("norm2", "norm2"),
        ("ff_in", "ff.net.0.proj"),
        ("ff_out", "ff.net.2"),
        ("norm_out", "norm_out.linear"),
    ] {
        stems.push((
            format!("dit.refiner.{{}}.{x}"),
            format!("dit.context_embedder.token_refiner.refiner_blocks.{{}}.{y}"),
        ));
    }
    stems.extend(stream(
        "dit.double.{}.vid",
        "dit.transformer_blocks.{}",
        false,
    ));
    stems.extend(stream(
        "dit.double.{}.txt",
        "dit.transformer_blocks.{}",
        true,
    ));
    stems.extend(clip_stems("clip", "te2.text_model."));
    // The VAE's convolutions are each a `CausalConv3d` holding its `conv`.
    stems.extend(VAE_KL.iter().map(|(a, b)| {
        let conv = [
            "conv_in",
            "conv_out",
            "conv1",
            "conv2",
            "conv_shortcut",
            "upsamplers.0.conv",
            "downsamplers.0.conv",
        ]
        .iter()
        .any(|c| b.ends_with(c));
        (
            (*a).to_string(),
            if conv {
                format!("{b}.conv")
            } else {
                (*b).to_string()
            },
        )
    }));
    let exact_b = borrowed(&exact);
    let stems_b = borrowed(&stems);
    let plain = by_names(&exact_b, &stems_b);
    let patch = shape(&params, "dit.x_embed.w")[1] / 16;
    let patch = (patch as f64).sqrt() as u64;
    let quant_rows = 2 * shape(&params, "vae.quant_conv.w")[0];
    release(
        &params,
        kernels(
            |p, path, at| {
                if let Some(out) =
                    single_proj_out(p, path, at, "dit.single", "dit.single_transformer_blocks")
                {
                    return out;
                }
                match path {
                    // A 16-channel latent's `[1, patch, patch]` patches.
                    "dit.x_embed.w" => vec![(
                        "dit.x_embedder.proj.weight".to_string(),
                        vec![at[0], 16, 1, patch, patch],
                    )],
                    "vae.quant_conv.w" => {
                        vec![("vae.quant_conv.weight".to_string(), vec![quant_rows, at[1]])]
                    }
                    "vae.quant_conv.bias" => {
                        vec![("vae.quant_conv.bias".to_string(), vec![quant_rows])]
                    }
                    _ => plain(p, path, at),
                }
            },
            3,
        ),
    )
}

/// A P-Image diffusers pipeline (`dit.`, a Qwen3 encoder under `te.` and
/// its connector under `text_connector.`, its transformer-decoder VAE under
/// `vae.`) of the deployment `deployment`'s widths: each block's image and
/// text modulations the halves of one `adaln_proj.linear`.
pub fn p_image_release(deployment: &str) -> Tensors {
    listed(deployment, || p_image_spelled(deployment))
}

fn p_image_spelled(deployment: &str) -> Tensors {
    let params = params_of(deployment);
    let mut exact: Vec<(String, String)> = [
        ("dit.refine_norm.w", "dit.token_refiner.final_norm.weight"),
        ("dit.final_norm.w", "dit.norm_out.norm.weight"),
        ("dit.rope_pos.centre", ""),
        ("dit.rope_pos.five", ""),
        ("dit.rope_pos.four", ""),
        ("dit.rope_pos.minus_four", ""),
        ("dit.rope_pos.minus_span", ""),
        ("te.tc_in_mean", "text_connector.input_mean"),
        ("te.tc_in_rstd", "text_connector.input_std"),
        ("te.tc_out_mean", "text_connector.output_mean"),
        ("te.tc_out_std", "text_connector.output_std"),
        ("te.tc_sink", "text_connector.sink_embedding"),
        ("te.tc_proj", "text_connector.proj.weight"),
        (
            "vae.dec_blocks.{}.scale1",
            "vae.decoder.transformer_blocks.{}.scale1",
        ),
        (
            "vae.dec_blocks.{}.scale2",
            "vae.decoder.transformer_blocks.{}.scale2",
        ),
        (
            "vae.dec_blocks.{}.norm1.w",
            "vae.decoder.transformer_blocks.{}.norm1.weight",
        ),
        (
            "vae.dec_blocks.{}.norm2.w",
            "vae.decoder.transformer_blocks.{}.norm2.weight",
        ),
    ]
    .iter()
    .chain(QWEN3_TE)
    .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
    .collect();
    // The VAE's latent and pixel normalizations are constants of the spec.
    for c in [
        "z_mean",
        "z_rstd",
        "z_std",
        "z_zero",
        "img_bias",
        "img_rscale",
        "img_scale",
        "img_zero",
    ] {
        exact.push((format!("vae.{c}"), String::new()));
    }
    for (field, block) in [
        ("dit.refine.{}", "dit.token_refiner.refiner_blocks.{}"),
        ("dit.blocks.{}", "dit.transformer_blocks.{}"),
    ] {
        for (x, y) in [
            ("norm1.w", "norm1.weight"),
            ("norm2.w", "norm2.weight"),
            ("attn.q", "attn.to_q.weight"),
            ("attn.k", "attn.to_k.weight"),
            ("attn.v", "attn.to_v.weight"),
            ("attn.q_norm.w", "attn.norm_q.weight"),
            ("attn.k_norm.w", "attn.norm_k.weight"),
            ("attn.out", "attn.to_out.0.weight"),
            ("mlp.fc1", "ff.net.0.proj.weight"),
            ("mlp.fc2", "ff.net.2.weight"),
        ] {
            exact.push((format!("{field}.{x}"), format!("{block}.{y}")));
        }
    }
    let stems: Vec<(String, String)> = [
        ("dit.proj_in", "dit.proj_in"),
        ("dit.condition", "dit.context_embedder"),
        ("dit.t_in", "dit.time_embedder.linear_1"),
        ("dit.t_out", "dit.time_embedder.linear_2"),
        ("dit.final_adaln", "dit.norm_out.linear"),
        ("dit.proj_out", "dit.proj_out"),
        ("vae.post_quant_conv", "vae.post_quant_conv"),
        ("vae.dec_proj_in", "vae.decoder.proj_in"),
        ("vae.dec_norm_out", "vae.decoder.norm_out"),
        ("vae.dec_proj_out", "vae.decoder.proj_out"),
        (
            "vae.dec_blocks.{}.q",
            "vae.decoder.transformer_blocks.{}.attn.to_q",
        ),
        (
            "vae.dec_blocks.{}.k",
            "vae.decoder.transformer_blocks.{}.attn.to_k",
        ),
        (
            "vae.dec_blocks.{}.v",
            "vae.decoder.transformer_blocks.{}.attn.to_v",
        ),
        (
            "vae.dec_blocks.{}.out",
            "vae.decoder.transformer_blocks.{}.attn.to_out.0",
        ),
        (
            "vae.dec_blocks.{}.ff_in",
            "vae.decoder.transformer_blocks.{}.ff.net.0.proj",
        ),
        (
            "vae.dec_blocks.{}.ff_out",
            "vae.decoder.transformer_blocks.{}.ff.net.2",
        ),
        ("vae.enc_norm", "vae.encoder.norm_out"),
    ]
    .iter()
    .chain(
        VAE_KL
            .iter()
            .filter(|(a, _)| a.starts_with("vae.enc_") && *a != "vae.enc_norm"),
    )
    .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
    .collect();
    let exact_b = borrowed(&exact);
    let stems_b = borrowed(&stems);
    let plain = by_names(&exact_b, &stems_b);
    let quant_rows = 2 * shape(&params, "vae.quant_conv.w")[0];
    release(
        &params,
        kernels(
            |p, path, at| {
                let adaln = path
                    .strip_prefix("dit.blocks.")
                    .and_then(|r| r.split_once('.'));
                if let Some((
                    i,
                    leg @ ("adaln_img.w" | "adaln_img.bias" | "adaln_txt.w" | "adaln_txt.bias"),
                )) = adaln
                {
                    let leaf = if leg.ends_with(".w") {
                        "weight"
                    } else {
                        "bias"
                    };
                    let mut both = at.to_vec();
                    both[0] *= 2;
                    return vec![(
                        format!("dit.transformer_blocks.{i}.adaln_proj.linear.{leaf}"),
                        both,
                    )];
                }
                match path {
                    "vae.quant_conv.w" => {
                        vec![("vae.quant_conv.weight".to_string(), vec![quant_rows, at[1]])]
                    }
                    "vae.quant_conv.bias" => {
                        vec![("vae.quant_conv.bias".to_string(), vec![quant_rows])]
                    }
                    _ => plain(p, path, at),
                }
            },
            2,
        ),
    )
}

/// A Z-Image diffusers pipeline (`dit.`, a Qwen3 encoder under `te.`, an
/// AutoencoderKL under `vae.`) of the deployment `deployment`'s widths:
/// each pad token one `[1, dim]` row, the encoder's `conv_out` storing the
/// mean and log-variance rows both.
pub fn z_image_release(deployment: &str) -> Tensors {
    listed(deployment, || z_image_spelled(deployment))
}

fn z_image_spelled(deployment: &str) -> Tensors {
    let params = params_of(deployment);
    let mut exact: Vec<(String, String)> = [
        ("dit.one", ""),
        ("dit.origin", ""),
        ("dit.t_flip", ""),
        ("vae.decoder.shift", ""),
        ("vae.encoder.scale", ""),
        ("dit.cap_norm.w", "dit.cap_embedder.0.weight"),
    ]
    .iter()
    .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
    .collect();
    exact.extend(QWEN3_TE.iter().map(|(a, b)| {
        (
            (*a).to_string(),
            b.replace("te.model.language_model.", "te.model."),
        )
    }));
    for stem in ["noise_refiner", "context_refiner", "layers"] {
        for (x, y) in [
            ("attn_norm1.w", "attention_norm1.weight"),
            ("attn_norm2.w", "attention_norm2.weight"),
            ("ffn_norm1.w", "ffn_norm1.weight"),
            ("ffn_norm2.w", "ffn_norm2.weight"),
            ("attn.q", "attention.to_q.weight"),
            ("attn.k", "attention.to_k.weight"),
            ("attn.v", "attention.to_v.weight"),
            ("attn.q_norm.w", "attention.norm_q.weight"),
            ("attn.k_norm.w", "attention.norm_k.weight"),
            ("attn.out", "attention.to_out.0.weight"),
            ("mlp.gate", "feed_forward.w1.weight"),
            ("mlp.up", "feed_forward.w3.weight"),
            ("mlp.down", "feed_forward.w2.weight"),
            ("ada.w", "adaLN_modulation.0.weight"),
            ("ada.bias", "adaLN_modulation.0.bias"),
        ] {
            exact.push((
                format!("dit.{stem}.{{}}.{x}"),
                format!("dit.{stem}.{{}}.{y}"),
            ));
        }
    }
    let mut stems: Vec<(String, String)> = [
        ("dit.x_embed", "dit.all_x_embedder.2-1"),
        ("dit.cap_embed", "dit.cap_embedder.1"),
        ("dit.t_mlp0", "dit.t_embedder.mlp.0"),
        ("dit.t_mlp1", "dit.t_embedder.mlp.2"),
        (
            "dit.final_ada",
            "dit.all_final_layer.2-1.adaLN_modulation.1",
        ),
        ("dit.final_linear", "dit.all_final_layer.2-1.linear"),
    ]
    .iter()
    .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
    .collect();
    for (side, list, leg, sampler) in [
        ("decoder", "up", "up_blocks", "upsample"),
        ("encoder", "down", "down_blocks", "downsample"),
    ] {
        let a = |s: &str| format!("vae.{side}.{s}");
        let b = |s: &str| format!("vae.{side}.{s}");
        for s in ["conv_in", "conv_out"] {
            stems.push((a(s), b(s)));
        }
        stems.push((a("norm_out"), b("conv_norm_out")));
        stems.push((
            a(&format!("{list}.{{}}.{sampler}")),
            b(&format!("{leg}.{{}}.{sampler}rs.0.conv")),
        ));
        let resnet = |a_: String, b_: String, stems: &mut Vec<(String, String)>| {
            for (x, y) in [
                ("norm1", "norm1"),
                ("norm2", "norm2"),
                ("conv1", "conv1"),
                ("conv2", "conv2"),
                ("shortcut", "conv_shortcut"),
            ] {
                stems.push((format!("{a_}.{x}"), format!("{b_}.{y}")));
            }
        };
        resnet(
            a(&format!("{list}.{{}}.resnets.{{}}")),
            b(&format!("{leg}.{{}}.resnets.{{}}")),
            &mut stems,
        );
        resnet(a("mid.res0"), b("mid_block.resnets.0"), &mut stems);
        resnet(a("mid.res1"), b("mid_block.resnets.1"), &mut stems);
        for (x, y) in [
            ("norm", "group_norm"),
            ("q", "to_q"),
            ("k", "to_k"),
            ("v", "to_v"),
            ("out", "to_out.0"),
        ] {
            stems.push((
                a(&format!("mid.attn.{x}")),
                b(&format!("mid_block.attentions.0.{y}")),
            ));
        }
    }
    let exact_b = borrowed(&exact);
    let stems_b = borrowed(&stems);
    let plain = by_names(&exact_b, &stems_b);
    release(
        &params,
        kernels(
            |p, path, at| match path {
                "dit.cap_pad_mod" => vec![("dit.cap_pad_token".to_string(), vec![1, at[0] / 2])],
                "dit.x_pad_mod" => vec![("dit.x_pad_token".to_string(), vec![1, at[0] / 2])],
                "vae.encoder.conv_out.w" => {
                    vec![(
                        "vae.encoder.conv_out.weight".to_string(),
                        vec![2 * at[0], at[1]],
                    )]
                }
                "vae.encoder.conv_out.bias" => {
                    vec![("vae.encoder.conv_out.bias".to_string(), vec![2 * at[0]])]
                }
                _ => plain(p, path, at),
            },
            2,
        ),
    )
}

/// A Stable Diffusion UNet's weight at its release's shape: each
/// convolution's `[out, in, k, k]` (`conv_shortcut`'s, and SD 1.5's
/// `proj_in`/`proj_out`, 1 wide; `convs` 3 wide), any other as it is.
fn unet_natural(name: &str, at: &[u64], pointwise_proj: bool) -> Vec<u64> {
    let Some(stem) = name
        .strip_prefix("unet.")
        .and_then(|n| n.strip_suffix(".weight"))
    else {
        return at.to_vec();
    };
    let leaf = stem.rsplit('.').next().unwrap_or(stem);
    let k = match leaf {
        "conv_in" | "conv_out" | "conv1" | "conv2" | "conv" => 3,
        "conv_shortcut" => 1,
        "proj_in" | "proj_out" if pointwise_proj => 1,
        _ => return at.to_vec(),
    };
    assert_eq!(at.len(), 2, "`{name}` {at:?} is no flattened kernel");
    [at[0], at[1] / (k * k), k, k].to_vec()
}

/// An SD 1.5 (or, `xl`, SDXL) diffusers pipeline (`unet.`, CLIP under `te.`
/// (`te1.` and `te2.`), `vae.`) of the deployment `deployment`'s widths.
pub fn unet_release(deployment: &str, xl: bool) -> Tensors {
    listed(deployment, || unet_spelled(deployment, xl))
}

fn unet_spelled(deployment: &str, xl: bool) -> Tensors {
    let params = params_of(deployment);
    let mut exact: Vec<(String, String)> =
        vec![("te2.text_proj".into(), "te2.text_projection.weight".into())];
    let mut stems: Vec<(String, String)> = [
        ("unet.time_embed.linear_1", "unet.time_embedding.linear_1"),
        ("unet.time_embed.linear_2", "unet.time_embedding.linear_2"),
        ("unet.add_embed.linear_1", "unet.add_embedding.linear_1"),
        ("unet.add_embed.linear_2", "unet.add_embedding.linear_2"),
        ("unet.conv_in", "unet.conv_in"),
        ("unet.conv_out", "unet.conv_out"),
        ("unet.conv_norm_out", "unet.conv_norm_out"),
        (
            "unet.down_conv.{}",
            "unet.down_blocks.{}.downsamplers.0.conv",
        ),
        ("unet.up_conv.{}", "unet.up_blocks.{}.upsamplers.0.conv"),
        ("vae.quant_conv", "vae.quant_conv"),
        ("vae.post_quant_conv", "vae.post_quant_conv"),
    ]
    .iter()
    .chain(VAE_KL)
    .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
    .collect();
    let resnet = |a: &str, b: &str, stems: &mut Vec<(String, String)>| {
        for (x, y) in [
            ("norm1", "norm1"),
            ("conv1", "conv1"),
            ("time_proj", "time_emb_proj"),
            ("norm2", "norm2"),
            ("conv2", "conv2"),
            ("shortcut", "conv_shortcut"),
        ] {
            stems.push((format!("{a}.{x}"), format!("{b}.{y}")));
        }
    };
    let attention =
        |a: &str, b: &str, stems: &mut Vec<(String, String)>, exact: &mut Vec<(String, String)>| {
            for x in ["norm", "proj_in", "proj_out"] {
                stems.push((format!("{a}.{x}"), format!("{b}.{x}")));
            }
            let (a, b) = (
                format!("{a}.blocks.{{}}"),
                format!("{b}.transformer_blocks.{{}}"),
            );
            for (x, y) in [
                ("norm1", "norm1"),
                ("norm2", "norm2"),
                ("norm3", "norm3"),
                ("attn1_out", "attn1.to_out.0"),
                ("attn2_out", "attn2.to_out.0"),
                ("ff_in", "ff.net.0.proj"),
                ("ff_out", "ff.net.2"),
            ] {
                stems.push((format!("{a}.{x}"), format!("{b}.{y}")));
            }
            for n in ["1", "2"] {
                for leg in ["q", "k", "v"] {
                    exact.push((
                        format!("{a}.attn{n}_{leg}"),
                        format!("{b}.attn{n}.to_{leg}.weight"),
                    ));
                }
            }
        };
    for (side, blocks) in [("down", "down_blocks"), ("up", "up_blocks")] {
        resnet(
            &format!("unet.{side}_res.{{}}.{{}}"),
            &format!("unet.{blocks}.{{}}.resnets.{{}}"),
            &mut stems,
        );
        attention(
            &format!("unet.{side}_attn.{{}}.{{}}"),
            &format!("unet.{blocks}.{{}}.attentions.{{}}"),
            &mut stems,
            &mut exact,
        );
    }
    resnet("unet.mid_res0", "unet.mid_block.resnets.0", &mut stems);
    resnet("unet.mid_res1", "unet.mid_block.resnets.1", &mut stems);
    attention(
        "unet.mid_attn",
        "unet.mid_block.attentions.0",
        &mut stems,
        &mut exact,
    );
    if xl {
        stems.extend(clip_stems("te1", "te.text_model."));
        stems.extend(clip_stems("te2", "te2.text_model."));
    } else {
        stems.extend(clip_stems("te", "te.text_model."));
    }
    let exact_b = borrowed(&exact);
    let stems_b = borrowed(&stems);
    let plain = kernels(by_names(&exact_b, &stems_b), 2);
    let quant_rows = 2 * shape(&params, "vae.quant_conv.w")[0];
    release(&params, |p, path, at| {
        let named = match path {
            "vae.quant_conv.w" => vec![(
                "vae.quant_conv.weight".to_string(),
                vec![quant_rows, at[1], 1, 1],
            )],
            "vae.quant_conv.bias" => vec![("vae.quant_conv.bias".to_string(), vec![quant_rows])],
            _ => plain(p, path, at),
        };
        named
            .into_iter()
            .map(|(name, at)| {
                let at = unet_natural(&name, &at, !xl);
                (name, at)
            })
            .collect()
    })
}

/// A Wan diffusers pipeline (`dit.`, UMT5 under `te.`, its Wan VAE under
/// `vae.`) of the deployment `deployment`'s widths: each block's and the
/// head's `scale_shift_table` one `[1, n, dim]` batch, the head's doubled
/// time projection the time embedder's own `linear_2`, the encoder's
/// `quant_conv` storing the mean and log-variance rows both; the Wan 2.2
/// VAE's stages nested (`upsampler`, `downsampler`), the Wan 2.1 VAE's
/// encoder numbered on flat.
pub fn wan_release(deployment: &str) -> Tensors {
    listed(deployment, || wan_spelled(deployment))
}

fn wan_spelled(deployment: &str) -> Tensors {
    let params = params_of(deployment);
    let dim = shape(&params, "dit.patch_embed.w")[0];
    let mut exact: Vec<(String, String)> = [
        ("te.embed", "te.shared.weight"),
        ("te.final_norm.w", "te.encoder.final_layer_norm.weight"),
        ("vae.dec.denorm_bias", ""),
        ("vae.dec.denorm_scale", ""),
        ("vae.enc.norm_bias", ""),
        ("vae.enc.norm_scale", ""),
        ("vae.dec.norm_out.w", "vae.decoder.norm_out.gamma"),
        ("vae.enc.norm_out.w", "vae.encoder.norm_out.gamma"),
        (
            "dit.blocks.{}.self_attn.norm_q.w",
            "dit.blocks.{}.attn1.norm_q.weight",
        ),
        (
            "dit.blocks.{}.self_attn.norm_k.w",
            "dit.blocks.{}.attn1.norm_k.weight",
        ),
        (
            "dit.blocks.{}.cross.norm_q.w",
            "dit.blocks.{}.attn2.norm_q.weight",
        ),
        (
            "dit.blocks.{}.cross.norm_k.w",
            "dit.blocks.{}.attn2.norm_k.weight",
        ),
    ]
    .iter()
    .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
    .collect();
    for (x, y) in [
        ("attn_norm.w", "layer.0.layer_norm.weight"),
        ("q", "layer.0.SelfAttention.q.weight"),
        ("k", "layer.0.SelfAttention.k.weight"),
        ("v", "layer.0.SelfAttention.v.weight"),
        ("o", "layer.0.SelfAttention.o.weight"),
        (
            "rel_bias",
            "layer.0.SelfAttention.relative_attention_bias.weight",
        ),
        ("ffn_norm.w", "layer.1.layer_norm.weight"),
        ("wi_0", "layer.1.DenseReluDense.wi_0.weight"),
        ("wi_1", "layer.1.DenseReluDense.wi_1.weight"),
        ("wo", "layer.1.DenseReluDense.wo.weight"),
    ] {
        exact.push((
            format!("te.layers.{{}}.{x}"),
            format!("te.encoder.block.{{}}.{y}"),
        ));
    }
    let mut stems: Vec<(String, String)> = [
        ("dit.patch_embed", "dit.patch_embedding"),
        (
            "dit.text_embed.linear_1",
            "dit.condition_embedder.text_embedder.linear_1",
        ),
        (
            "dit.text_embed.linear_2",
            "dit.condition_embedder.text_embedder.linear_2",
        ),
        (
            "dit.time_embed.linear_1",
            "dit.condition_embedder.time_embedder.linear_1",
        ),
        (
            "dit.time_embed.linear_2",
            "dit.condition_embedder.time_embedder.linear_2",
        ),
        ("dit.time_proj", "dit.condition_embedder.time_proj"),
        ("dit.proj_out", "dit.proj_out"),
        ("dit.blocks.{}.self_attn.q", "dit.blocks.{}.attn1.to_q"),
        ("dit.blocks.{}.self_attn.k", "dit.blocks.{}.attn1.to_k"),
        ("dit.blocks.{}.self_attn.v", "dit.blocks.{}.attn1.to_v"),
        (
            "dit.blocks.{}.self_attn.out",
            "dit.blocks.{}.attn1.to_out.0",
        ),
        ("dit.blocks.{}.cross.q", "dit.blocks.{}.attn2.to_q"),
        ("dit.blocks.{}.cross.k", "dit.blocks.{}.attn2.to_k"),
        ("dit.blocks.{}.cross.v", "dit.blocks.{}.attn2.to_v"),
        ("dit.blocks.{}.cross.out", "dit.blocks.{}.attn2.to_out.0"),
        ("dit.blocks.{}.norm2", "dit.blocks.{}.norm2"),
        ("dit.blocks.{}.ffn.up", "dit.blocks.{}.ffn.net.0.proj"),
        ("dit.blocks.{}.ffn.down", "dit.blocks.{}.ffn.net.2"),
        ("vae.dec.post_quant", "vae.post_quant_conv"),
        ("vae.dec.conv_in", "vae.decoder.conv_in"),
        ("vae.dec.conv_out", "vae.decoder.conv_out"),
        ("vae.enc.conv_in", "vae.encoder.conv_in"),
        ("vae.enc.conv_out", "vae.encoder.conv_out"),
    ]
    .iter()
    .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
    .collect();
    for (side, name) in [("dec", "decoder"), ("enc", "encoder")] {
        exact.push((
            format!("vae.{side}.mid_attn.norm.w"),
            format!("vae.{name}.mid_block.attentions.0.norm.gamma"),
        ));
        stems.push((
            format!("vae.{side}.mid_attn.qkv"),
            format!("vae.{name}.mid_block.attentions.0.to_qkv"),
        ));
        stems.push((
            format!("vae.{side}.mid_attn.proj"),
            format!("vae.{name}.mid_block.attentions.0.proj"),
        ));
        for r in ["0", "1"] {
            wan_resnet(
                &mut exact,
                &mut stems,
                &format!("vae.{side}.mid_res{r}"),
                &format!("vae.{name}.mid_block.resnets.{r}"),
            );
        }
    }
    let residual = params
        .get("vae.dec.conv_out.w")
        .is_some_and(|(at, _)| at[0] == 12);
    wan_resnet(
        &mut exact,
        &mut stems,
        "vae.dec.up.{}.resnets.{}",
        "vae.decoder.up_blocks.{}.resnets.{}",
    );
    let sampler = if residual {
        "upsampler"
    } else {
        "upsamplers.0"
    };
    stems.push((
        "vae.dec.up.{}.resample".into(),
        format!("vae.decoder.up_blocks.{{}}.{sampler}.resample.1"),
    ));
    stems.push((
        "vae.dec.up.{}.time_conv".into(),
        format!("vae.decoder.up_blocks.{{}}.{sampler}.time_conv"),
    ));
    if residual {
        wan_resnet(
            &mut exact,
            &mut stems,
            "vae.enc.down.{}.resnets.{}",
            "vae.encoder.down_blocks.{}.resnets.{}",
        );
        stems.push((
            "vae.enc.down.{}.resample".into(),
            "vae.encoder.down_blocks.{}.downsampler.resample.1".into(),
        ));
        stems.push((
            "vae.enc.down.{}.time_conv".into(),
            "vae.encoder.down_blocks.{}.downsampler.time_conv".into(),
        ));
    }
    let exact_b = borrowed(&exact);
    let stems_b = borrowed(&stems);
    let plain = by_names(&exact_b, &stems_b);
    // The Wan 2.1 encoder's stages numbered on flat: each one's resnets, then
    // its resampler (and its time conv) under the next index.
    let flat = |p: &Params, s: usize, block: Option<usize>| -> usize {
        let blocks = |s: usize| {
            (0..)
                .take_while(|b| p.contains_key(&format!("vae.enc.down.{s}.resnets.{b}.conv1.w")))
                .count()
        };
        let resampled = |s: usize| p.contains_key(&format!("vae.enc.down.{s}.resample.w"));
        let before: usize = (0..s).map(|s| blocks(s) + usize::from(resampled(s))).sum();
        before + block.unwrap_or_else(|| blocks(s))
    };
    let names = kernels(
        |p, path, at| {
            let segs: Vec<&str> = path.split('.').collect();
            if !residual && segs.len() > 4 && segs[..3] == ["vae", "enc", "down"] {
                let s: usize = segs[3].parse().unwrap();
                let (i, leaf) = if segs[4] == "resnets" {
                    let b: usize = segs[5].parse().unwrap();
                    (flat(p, s, Some(b)), segs[6..].join("."))
                } else {
                    (flat(p, s, None), segs[4..].join("."))
                };
                let leaf = match leaf.as_str() {
                    "norm1.w" => "norm1.gamma",
                    "norm2.w" => "norm2.gamma",
                    "conv1.w" => "conv1.weight",
                    "conv1.bias" => "conv1.bias",
                    "conv2.w" => "conv2.weight",
                    "conv2.bias" => "conv2.bias",
                    "shortcut.w" => "conv_shortcut.weight",
                    "shortcut.bias" => "conv_shortcut.bias",
                    "resample.w" => "resample.1.weight",
                    "resample.bias" => "resample.1.bias",
                    "time_conv.w" => "time_conv.weight",
                    "time_conv.bias" => "time_conv.bias",
                    other => panic!("no rule names `{path}` ({other})"),
                };
                return vec![(format!("vae.encoder.down_blocks.{i}.{leaf}"), at.to_vec())];
            }
            match path {
                "dit.head_proj.w" => vec![(
                    "dit.condition_embedder.time_embedder.linear_2.weight".to_string(),
                    vec![at[0] / 2, at[1]],
                )],
                "dit.head_proj.bias" => vec![(
                    "dit.condition_embedder.time_embedder.linear_2.bias".to_string(),
                    vec![at[0] / 2],
                )],
                "dit.head_table" => {
                    vec![("dit.scale_shift_table".to_string(), vec![1, 2, dim])]
                }
                "vae.enc.quant.w" => {
                    vec![("vae.quant_conv.weight".to_string(), vec![2 * at[0], at[1]])]
                }
                "vae.enc.quant.bias" => {
                    vec![("vae.quant_conv.bias".to_string(), vec![2 * at[0]])]
                }
                // A 16- or 48-channel latent's `[1, 2, 2]` patches.
                "dit.patch_embed.w" => vec![(
                    "dit.patch_embedding.weight".to_string(),
                    vec![at[0], at[1] / 4, 1, 2, 2],
                )],
                _ if segs.len() == 4 && segs[1] == "blocks" && segs[3] == "table" => {
                    vec![(
                        format!("dit.blocks.{}.scale_shift_table", segs[2]),
                        vec![1, 6, dim],
                    )]
                }
                _ => plain(p, path, at),
            }
        },
        3,
    );
    release(&params, |p, path, at| match path.strip_prefix("dit2.") {
        // The low-noise expert (`transformer_2`): the high-noise one's
        // names, under `dit2.`.
        Some(rest) => names(p, &format!("dit.{rest}"), at)
            .into_iter()
            .map(|(name, at)| {
                (
                    format!("dit2.{}", name.strip_prefix("dit.").unwrap_or(&name)),
                    at,
                )
            })
            .collect(),
        None => names(p, path, at),
    })
}

/// A Wan VAE resnet's weights under `a`, the diffusers release's under `b`
/// (`gamma` norms, `conv_shortcut`).
fn wan_resnet(
    exact: &mut Vec<(String, String)>,
    stems: &mut Vec<(String, String)>,
    a: &str,
    b: &str,
) {
    exact.push((format!("{a}.norm1.w"), format!("{b}.norm1.gamma")));
    exact.push((format!("{a}.norm2.w"), format!("{b}.norm2.gamma")));
    stems.push((format!("{a}.conv1"), format!("{b}.conv1")));
    stems.push((format!("{a}.conv2"), format!("{b}.conv2")));
    stems.push((format!("{a}.shortcut"), format!("{b}.conv_shortcut")));
}

/// An LTX-2 diffusers pipeline (`dit.`, its connectors under
/// `connectors.`, Gemma 3 under `te.`, its video VAE under `vae.`) of the
/// deployment `deployment`'s widths: each modulation table one `[n, dim]`
/// stack (a block's audio-video one holding the scale-shift rows and the
/// gate's both), each head's doubled time projection its time embedder's
/// own `linear_2`, each connector's registers one eighth of the rows.
pub fn ltx2_release(deployment: &str) -> Tensors {
    listed(deployment, || ltx2_spelled(deployment))
}

fn ltx2_spelled(deployment: &str) -> Tensors {
    let params = params_of(deployment);
    let mut exact: Vec<(String, String)> = [
        ("dit.video_start", ""),
        ("dit.video_end", ""),
        ("dit.audio_start", ""),
        ("dit.audio_end", ""),
        ("dit.minus_half_pi", ""),
        ("dit.hw_bias", ""),
        ("dit.one", ""),
        ("vae.zero", ""),
        ("vae.latents_mean", "vae.latents_mean"),
        ("vae.latents_std", "vae.latents_std"),
        ("te.embed", "te.model.language_model.embed_tokens.weight"),
        ("te.final_norm.w", "te.model.language_model.norm.weight"),
    ]
    .iter()
    .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
    .collect();
    for (x, y) in [
        ("attn_norm.w", "input_layernorm.weight"),
        ("post_attn_norm.w", "post_attention_layernorm.weight"),
        ("pre_ffw_norm.w", "pre_feedforward_layernorm.weight"),
        ("post_ffw_norm.w", "post_feedforward_layernorm.weight"),
        ("q", "self_attn.q_proj.weight"),
        ("k", "self_attn.k_proj.weight"),
        ("v", "self_attn.v_proj.weight"),
        ("o", "self_attn.o_proj.weight"),
        ("q_norm.w", "self_attn.q_norm.weight"),
        ("k_norm.w", "self_attn.k_norm.weight"),
        ("gate", "mlp.gate_proj.weight"),
        ("up", "mlp.up_proj.weight"),
        ("down", "mlp.down_proj.weight"),
        ("scalar", "layer_scalar"),
    ] {
        exact.push((
            format!("te.layers.{{}}.{x}"),
            format!("te.model.language_model.layers.{{}}.{y}"),
        ));
    }
    let mut stems: Vec<(String, String)> = Vec::new();
    let attention = |a: &str, b: &str, stems: &mut Vec<(String, String)>| {
        for (x, y) in [
            ("q", "to_q"),
            ("k", "to_k"),
            ("v", "to_v"),
            ("q_norm", "norm_q"),
            ("k_norm", "norm_k"),
            ("gate", "to_gate_logits"),
            ("out", "to_out.0"),
        ] {
            stems.push((format!("{a}.{x}"), format!("{b}.{y}")));
        }
    };
    let ffn = |a: &str, b: &str, stems: &mut Vec<(String, String)>| {
        stems.push((format!("{a}.up"), format!("{b}.net.0.proj")));
        stems.push((format!("{a}.down"), format!("{b}.net.2")));
    };
    let adaln = |a: &str, b: &str, stems: &mut Vec<(String, String)>| {
        stems.push((
            format!("{a}.embed.linear_1"),
            format!("{b}.emb.timestep_embedder.linear_1"),
        ));
        stems.push((
            format!("{a}.embed.linear_2"),
            format!("{b}.emb.timestep_embedder.linear_2"),
        ));
        stems.push((format!("{a}.proj"), format!("{b}.linear")));
    };
    for (stream, pre, time) in [
        ("video", "", "time_embed"),
        ("audio", "audio_", "audio_time_embed"),
    ] {
        stems.push((
            format!("dit.{stream}.patchify"),
            format!("dit.{pre}proj_in"),
        ));
        stems.push((
            format!("dit.{stream}.proj_out"),
            format!("dit.{pre}proj_out"),
        ));
        adaln(
            &format!("dit.{stream}.adaln"),
            &format!("dit.{time}"),
            &mut stems,
        );
        let av = format!("dit.av_cross_attn_{stream}");
        adaln(
            &format!("dit.{stream}.av_ss"),
            &format!("{av}_scale_shift"),
            &mut stems,
        );
        let gate = if stream == "video" { "a2v" } else { "v2a" };
        adaln(
            &format!("dit.{stream}.av_gate"),
            &format!("{av}_{gate}_gate"),
            &mut stems,
        );
        let side = format!("dit.blocks.{{}}.{stream}");
        let block = format!("dit.transformer_blocks.{{}}.{pre}");
        attention(
            &format!("{side}.self_attn"),
            &format!("{block}attn1"),
            &mut stems,
        );
        attention(
            &format!("{side}.cross"),
            &format!("{block}attn2"),
            &mut stems,
        );
        ffn(&format!("{side}.ffn"), &format!("{block}ff"), &mut stems);
        attention(
            &format!("dit.{stream}_conn.blocks.{{}}.attn"),
            &format!("connectors.{stream}_connector.transformer_blocks.{{}}.attn1"),
            &mut stems,
        );
        ffn(
            &format!("dit.{stream}_conn.blocks.{{}}.ffn"),
            &format!("connectors.{stream}_connector.transformer_blocks.{{}}.ff"),
            &mut stems,
        );
    }
    adaln("dit.prompt", "dit.prompt_adaln", &mut stems);
    adaln("dit.audio_prompt", "dit.audio_prompt_adaln", &mut stems);
    attention(
        "dit.blocks.{}.a2v",
        "dit.transformer_blocks.{}.audio_to_video_attn",
        &mut stems,
    );
    attention(
        "dit.blocks.{}.v2a",
        "dit.transformer_blocks.{}.video_to_audio_attn",
        &mut stems,
    );
    stems.push(("te.proj.0".into(), "connectors.video_text_proj_in".into()));
    stems.push(("te.proj.1".into(), "connectors.audio_text_proj_in".into()));
    // The VAE's convolutions are each a causal conv holding its `conv`.
    for (a, b) in [
        ("vae.conv_in", "vae.decoder.conv_in"),
        ("vae.conv_out", "vae.decoder.conv_out"),
        ("vae.mid.{}.conv1", "vae.decoder.mid_block.resnets.{}.conv1"),
        ("vae.mid.{}.conv2", "vae.decoder.mid_block.resnets.{}.conv2"),
        (
            "vae.up.{}.upsampler",
            "vae.decoder.up_blocks.{}.upsamplers.0.conv",
        ),
        (
            "vae.up.{}.resnets.{}.conv1",
            "vae.decoder.up_blocks.{}.resnets.{}.conv1",
        ),
        (
            "vae.up.{}.resnets.{}.conv2",
            "vae.decoder.up_blocks.{}.resnets.{}.conv2",
        ),
    ] {
        stems.push((a.to_string(), format!("{b}.conv")));
    }
    let exact_b = borrowed(&exact);
    let stems_b = borrowed(&stems);
    let plain = by_names(&exact_b, &stems_b);
    let width = |stream: &str| shape(&params, &format!("dit.{stream}.proj_out.w"))[1];
    let tables = |stream: &str, n: u64| vec![n, width(stream)];
    release(
        &params,
        kernels(
            |p, path, at| {
                let segs: Vec<&str> = path.split('.').collect();
                if segs.len() == 5 && segs[1] == "blocks" {
                    let (i, stream, leaf) = (segs[2], segs[3], segs[4]);
                    let pre = if stream == "video" { "" } else { "audio_" };
                    let block = format!("dit.transformer_blocks.{i}");
                    match leaf {
                        "table" => {
                            return vec![(
                                format!("{block}.{pre}scale_shift_table"),
                                tables(stream, 9),
                            )];
                        }
                        "prompt_table" => {
                            return vec![(
                                format!("{block}.{pre}prompt_scale_shift_table"),
                                tables(stream, 2),
                            )];
                        }
                        "av_ss_table" | "av_gate_table" => {
                            return vec![(
                                format!("{block}.{stream}_a2v_cross_attn_scale_shift_table"),
                                tables(stream, 5),
                            )];
                        }
                        _ => {}
                    }
                }
                if segs.len() == 3 && segs[0] == "dit" && segs[2] == "head_table" {
                    let pre = if segs[1] == "video" { "" } else { "audio_" };
                    return vec![(format!("dit.{pre}scale_shift_table"), tables(segs[1], 2))];
                }
                if let Some(rest) = path.strip_prefix("dit.") {
                    if let Some((stream, leaf)) = rest.split_once(".head_proj.") {
                        let pre = if stream == "video" { "" } else { "audio_" };
                        let name = format!("dit.{pre}time_embed.emb.timestep_embedder.linear_2");
                        return match leaf {
                            "w" => vec![(format!("{name}.weight"), vec![at[0] / 2, at[1]])],
                            _ => vec![(format!("{name}.bias"), vec![at[0] / 2])],
                        };
                    }
                    if let Some(stream) = rest.strip_suffix("_conn.registers") {
                        let name = format!("connectors.{stream}_connector.learnable_registers");
                        return vec![(name, vec![at[0] / 8, at[1]])];
                    }
                }
                plain(p, path, at)
            },
            3,
        ),
    )
}

/// A HunyuanImage 3.0 release (its trunk under `model.`, the image heads
/// and time embedders at the top) of the deployment `deployment`'s widths:
/// each layer's shared expert's gate and up rows one `gate_and_up_proj`,
/// each routed expert's own `gate_and_up_proj` and `down_proj`, the canvas
/// time embedding's doubled output the release's `timestep_emb.mlp.2`.
pub fn hunyuan3_image_release(deployment: &str) -> Tensors {
    listed(deployment, || hunyuan3_image_spelled(deployment))
}

fn hunyuan3_image_spelled(deployment: &str) -> Tensors {
    let params = params_of(deployment);
    let exact: Vec<(String, String)> = [
        ("trunk.embed", "model.wte.weight"),
        ("trunk.head", "lm_head.weight"),
        ("trunk.final_norm.w", "model.ln_f.weight"),
        ("trunk.canvas.ones", ""),
        (
            "trunk.layers.{}.attn_norm.w",
            "model.layers.{}.input_layernorm.weight",
        ),
        (
            "trunk.layers.{}.mlp_norm.w",
            "model.layers.{}.post_attention_layernorm.weight",
        ),
        (
            "trunk.layers.{}.qkv",
            "model.layers.{}.self_attn.qkv_proj.weight",
        ),
        (
            "trunk.layers.{}.q_norm.w",
            "model.layers.{}.self_attn.query_layernorm.weight",
        ),
        (
            "trunk.layers.{}.k_norm.w",
            "model.layers.{}.self_attn.key_layernorm.weight",
        ),
        (
            "trunk.layers.{}.o_proj",
            "model.layers.{}.self_attn.o_proj.weight",
        ),
        (
            "trunk.layers.{}.mlp.router",
            "model.layers.{}.mlp.gate.wg.weight",
        ),
        (
            "trunk.layers.{}.mlp.shared.down",
            "model.layers.{}.mlp.shared_mlp.down_proj.weight",
        ),
    ]
    .iter()
    .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
    .collect();
    let stems: Vec<(String, String)> = [
        ("trunk.canvas.timestep_emb.mlp_in", "timestep_emb.mlp.0"),
        ("image_in.time_embed.mlp_in", "time_embed.mlp.0"),
        ("image_in.time_embed.mlp_out", "time_embed.mlp.2"),
        ("image_out.time_embed.mlp_in", "time_embed_2.mlp.0"),
        ("image_out.time_embed.mlp_out", "time_embed_2.mlp.2"),
        ("image_in.conv_in", "patch_embed.model.0"),
        ("image_in.res.norm_in", "patch_embed.model.1.in_layers.0"),
        ("image_in.res.conv_in", "patch_embed.model.1.in_layers.2"),
        ("image_in.res.emb", "patch_embed.model.1.emb_layers.1"),
        ("image_in.res.norm_out", "patch_embed.model.1.out_layers.0"),
        ("image_in.res.conv_out", "patch_embed.model.1.out_layers.3"),
        ("image_in.res.skip", "patch_embed.model.1.skip_connection"),
        ("image_out.res.norm_in", "final_layer.model.0.in_layers.0"),
        ("image_out.res.conv_in", "final_layer.model.0.in_layers.2"),
        ("image_out.res.emb", "final_layer.model.0.emb_layers.1"),
        ("image_out.res.norm_out", "final_layer.model.0.out_layers.0"),
        ("image_out.res.conv_out", "final_layer.model.0.out_layers.3"),
        ("image_out.res.skip", "final_layer.model.0.skip_connection"),
        ("image_out.norm_out", "final_layer.model.1.0"),
        ("image_out.conv_out", "final_layer.model.1.2"),
    ]
    .iter()
    .map(|(a, b)| ((*a).to_string(), (*b).to_string()))
    .collect();
    let exact_b = borrowed(&exact);
    let stems_b = borrowed(&stems);
    let plain = by_names(&exact_b, &stems_b);
    release(&params, |p, path, at| {
        let segs: Vec<&str> = path.split('.').collect();
        if segs.len() >= 4 && segs[..2] == ["trunk", "layers"] {
            let l = segs[2];
            let layer = format!("model.layers.{l}.mlp");
            match segs[3..].join(".").as_str() {
                "mlp.shared.gate" | "mlp.shared.up" => {
                    return vec![(
                        format!("{layer}.shared_mlp.gate_and_up_proj.weight"),
                        vec![2 * at[0], at[1]],
                    )];
                }
                "mlp.experts_gate_up" => {
                    return (0..at[0])
                        .map(|e| {
                            (
                                format!("{layer}.experts.{e}.gate_and_up_proj.weight"),
                                at[1..].to_vec(),
                            )
                        })
                        .collect();
                }
                "mlp.experts_down" => {
                    return (0..at[0])
                        .map(|e| {
                            (
                                format!("{layer}.experts.{e}.down_proj.weight"),
                                at[1..].to_vec(),
                            )
                        })
                        .collect();
                }
                _ => {}
            }
        }
        let named = match path {
            "trunk.canvas.timestep_emb.mlp_out.w" => {
                vec![(
                    "timestep_emb.mlp.2.weight".to_string(),
                    vec![at[0] / 2, at[1]],
                )]
            }
            "trunk.canvas.timestep_emb.mlp_out.bias" => {
                vec![("timestep_emb.mlp.2.bias".to_string(), vec![at[0] / 2])]
            }
            _ => plain(p, path, at),
        };
        // The image heads' convolutions, 3 wide but for the 1-wide skips.
        named
            .into_iter()
            .map(|(name, at)| {
                let conv = path.starts_with("image_")
                    && path.ends_with(".w")
                    && at.len() == 2
                    && ["conv_in", "conv_out", "skip"]
                        .iter()
                        .any(|c| path.ends_with(&format!(".{c}.w")));
                if !conv {
                    return (name, at);
                }
                let k = if path.ends_with(".skip.w") { 1 } else { 3 };
                let at = vec![at[0], at[1] / (k * k), k, k];
                (name, at)
            })
            .collect()
    })
}

/// A Muse Spark transformers release (its text model under
/// `model.language_model.`) of the deployment `deployment`'s widths: each
/// layer's routed experts' gate and up banks one `gate_up_proj` (rows
/// joined), their down bank one `down_proj`.
pub fn muse_spark_release(deployment: &str) -> Tensors {
    let params = traced_dense(deployment, true);
    let t = "model.language_model.";
    let mut exact: Vec<(String, String)> = vec![
        ("embed".into(), format!("{t}embed_tokens.weight")),
        ("final_norm.w".into(), format!("{t}norm.weight")),
        ("lm_head".into(), "lm_head.weight".into()),
    ];
    for (x, y) in [
        ("attn_norm.w", "input_layernorm.weight"),
        ("q", "self_attn.q_proj.weight"),
        ("k", "self_attn.k_proj.weight"),
        ("v", "self_attn.v_proj.weight"),
        ("g", "self_attn.gate_proj.weight"),
        ("o_proj", "self_attn.o_proj.weight"),
        ("attn_gate", "post_attention_residual_gate.gate"),
        ("pre_ffw_norm.w", "pre_feedforward_layernorm.weight"),
        ("post_ffw_scale", "post_feedforward_layernorm.weight"),
        ("ffw_gate", "post_feedforward_residual_gate.gate"),
        ("mlp.router", "mlp.gate.weight"),
        ("mlp.router_bias", "mlp.gate.e_score_correction_bias"),
        ("mlp.pool", "mlp.pre_expert_proj.weight"),
        ("mlp.pool_norm.w", "mlp.pre_expert_norm.weight"),
        ("mlp.expert_scale", "mlp.experts.post_expert_norm.weight"),
        ("mlp.unpool", "mlp.post_expert_proj.weight"),
        ("mlp.down", "mlp.experts.down_proj"),
    ] {
        exact.push((format!("layers.{{}}.{x}"), format!("{t}layers.{{}}.{y}")));
    }
    let exact_b = borrowed(&exact);
    let plain = by_names(&exact_b, &[]);
    release(&params, |p, path, at| {
        let segs: Vec<&str> = path.split('.').collect();
        if segs.len() == 4
            && segs[0] == "layers"
            && segs[2] == "mlp"
            && (segs[3] == "gate" || segs[3] == "up")
        {
            let name = format!("{t}layers.{}.mlp.experts.gate_up_proj", segs[1]);
            return vec![(name, vec![at[0], 2 * at[1], at[2]])];
        }
        plain(p, path, at)
    })
}

/// What a family's minimum faults (the playbook's §8) are set against.
pub struct Faults {
    /// A deployment storing bf16 alone and the entry serving it, whose
    /// release [`Faults::release`] spells.
    pub bf16: (&'static str, &'static str),
    /// A deployment of another size: the bf16 entry's widths are not its.
    pub other_size: &'static str,
    /// A deployment storing 4-bit codes and the entry serving it, served
    /// the bf16 deployment's release of its size.
    pub u4: Option<(&'static str, &'static str, &'static str)>,
    /// The tensors of the release a deployment's weights spell.
    pub release: fn(&str) -> Tensors,
    /// A tensor the release stores, `[rows, ..]` with rows above one.
    pub weight: &'static str,
}

/// Each minimum fault of a family is caught: a wrong width in the entry
/// (the gate names the entry), a release missing a weight and one storing
/// a weight at another extent (each named), a bf16 release served as a
/// 4-bit deployment stores it, and a weight quantizing activations the
/// deployment does not.
pub fn each_fault_is_caught(f: &Faults) {
    let (deployment, entry) = f.bf16;
    let why = super::gate(f.other_size, entry, None, None).expect_err("a wrong width is served");
    assert!(why.contains(entry), "{why}");

    let dir = super::Scratch::new("fault-missing");
    let src = (f.release)(deployment).without(f.weight).write(dir.path());
    let why =
        super::gate(deployment, entry, Some(&src), None).expect_err("a missing weight is read");
    assert!(why.contains(f.weight), "{why}");

    let dir = super::Scratch::new("fault-extent");
    let tensors = (f.release)(deployment);
    let mut narrow = tensors.shape(f.weight);
    narrow[0] -= 1;
    let src = tensors.with(f.weight, &narrow, "BF16").write(dir.path());
    let why =
        super::gate(deployment, entry, Some(&src), None).expect_err("a narrowed weight is read");
    assert!(why.contains(f.weight), "{why}");

    if let Some((u4, u4_entry, of)) = f.u4 {
        let dir = super::Scratch::new("fault-bf16-as-u4");
        let src = (f.release)(of).write(dir.path());
        let why = super::gate_as_stored(u4, u4_entry, &src, None)
            .expect_err("bf16 is served as 4-bit codes");
        assert!(why.contains(u4_entry), "{why}");
    }

    let why = super::gate_with(deployment, entry, None, None, acts_quantized)
        .expect_err("activations the deployment keeps are quantized");
    assert!(why.contains(entry), "{why}");
}

/// [`each_fault_is_caught`] for a family diverging from its older
/// deployments, which the gate refuses whatever the fault: each fault is
/// caught by the program serving the release alone at the deployment's
/// knobs. A wrong width refuses the other size's release; a missing weight
/// and one at another extent are each named. Its 4-bit and activation
/// faults stand on the gate, which names the divergence first.
pub fn each_fault_is_caught_diverging(f: &Faults) {
    let (deployment, entry) = f.bf16;
    let older = |name: &str| super::retired::older(name).unwrap_or_else(|why| panic!("{why}"));

    let other = older(f.other_size);
    let dir = super::Scratch::new("fault-width");
    let src = (f.release)(&bf16_twin(&other)).write(dir.path());
    served_alone(&other, entry, &src, false).expect_err("a wrong width is served");

    let d = older(deployment);
    let dir = super::Scratch::new("fault-missing");
    let src = (f.release)(deployment).without(f.weight).write(dir.path());
    let why = served_alone(&d, entry, &src, false).expect_err("a missing weight is read");
    assert!(why.contains(f.weight), "{why}");

    let dir = super::Scratch::new("fault-extent");
    let tensors = (f.release)(deployment);
    let mut narrow = tensors.shape(f.weight);
    narrow[0] -= 1;
    let src = tensors.with(f.weight, &narrow, "BF16").write(dir.path());
    let why = served_alone(&d, entry, &src, false).expect_err("a narrowed weight is read");
    assert!(why.contains(f.weight), "{why}");
}

/// Each weight quantizing its activations, stated by the weight: a group's
/// `act` leaves a bf16 member's as they are.
pub fn acts_quantized(knobs: &mut poem::star::Knobs) {
    assert!(!knobs.precisions.is_empty(), "no weight to quantize by");
    for precision in knobs.precisions.values_mut() {
        precision.act = Some(poem_ir::ActQuant::Nvfp4);
    }
}
