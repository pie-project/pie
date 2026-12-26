//! A diffusion family (FLUX, as a diffusers pipeline): read whole from a
//! release of its smallest size, its tensors spelled as its published
//! release names them, each at the shape its weight is declared at, values
//! zero.

use poem::star::Knobs;

use crate::common::{Dtype, Release, reads_whole};

/// A program's weights, by their canonical names: each one's shape and
/// dtype as the program declares them.
pub type Params = std::collections::BTreeMap<String, (Vec<u64>, poem::Dtype)>;

/// The weights the program `models/<arch>` makes of `args` declares.
fn params_of(arch: &str, args: &[&str]) -> Params {
    crate::common::program(arch, args)
        .declared_weights(&Knobs::default(), &[])
        .unwrap_or_else(|why| panic!("{arch} {args:?} declares its weights: {why}"))
        .into_iter()
        .map(|w| (w.name, (w.shape, w.dtype)))
        .collect()
}

/// A release's tensors as they are spelled, each at its dtype.
#[derive(Default)]
pub struct Tensors(pub Vec<(String, Vec<u64>, &'static str)>);

impl Tensors {
    pub fn put_as(&mut self, name: impl Into<String>, shape: &[u64], dtype: &'static str) {
        self.0.push((name.into(), shape.to_vec(), dtype));
    }

    /// These, zero-valued, as a release on disk.
    pub fn written(self) -> Release {
        let mut held = crate::common::Tensors::new("");
        for (name, shape, dtype) in self.0 {
            let dtype = match dtype {
                "F32" => Dtype::F32,
                "BF16" => Dtype::BF16,
                other => panic!("`{name}` is stored at {other}"),
            };
            let shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            held.put_as(name, &shape, dtype);
        }
        held.release()
    }
}

/// The program `models/<arch>` of `args` reads the release `spelled`
/// spells of its weights whole.
fn reads_spelled(arch: &str, args: &[&str], spelled: impl Fn(&Params) -> Tensors) {
    let release = spelled(&params_of(arch, args)).written();
    reads_whole(arch, args, &release);
}

#[test]
fn flux() {
    reads_spelled("flux.poem", &["size=dev"], flux_spelled);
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

/// Owned rules as borrowed pairs.
pub fn borrowed(rules: &[(String, String)]) -> Vec<(&str, &str)> {
    rules
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect()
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

pub fn flux_spelled(params: &Params) -> Tensors {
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
        params,
        kernels(
            |p, path, at| {
                single_proj_out(p, path, at, "dit.single", "dit.single_transformer_blocks")
                    .unwrap_or_else(|| plain(p, path, at))
            },
            2,
        ),
    )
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
