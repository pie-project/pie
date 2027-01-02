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

/// An import to 4 bits lays the layers of a text encoder over 2 GiB at 8 bits,
/// and codes none of its embedding, its norms and what stands once; one to
/// bf16 codes nothing.
#[test]
fn a_text_encoder_s_layers_lie_at_8_bits() {
    use poem::Dtype::{Bf16, U4g64, U8g64};
    for (arch, size, encoder, layers) in [
        ("wan2.poem", "size=t2v_1p3b", "te", 24),
        ("wan2.poem", "size=t2v_a14b", "te", 24),
        ("flux2.poem", "size=klein_4b", "te", 27),
        ("flux2.poem", "size=klein_9b", "te", 27),
        ("hunyuan_video.poem", "size=13b", "te", 30),
        ("sd35.poem", "size=large", "te3", 24),
        ("sd35.poem", "size=medium", "te3", 24),
        ("qwen_image.poem", "size=2p1", "te", 36),
        ("krea2.poem", "size=12b", "te", 35),
        ("flux.poem", "size=dev", "te", 24),
        ("flux.poem", "size=schnell", "te", 24),
    ] {
        let program = crate::common::program(arch, &[size]);
        let laid = |target| {
            let laid = program.laid(target, &Knobs::default());
            let mut laid = laid.unwrap_or_else(|why| panic!("{arch} {size}: {why:#}"));
            laid.retain(|path, _| path.starts_with(&format!("{encoder}.")));
            laid
        };
        let coded = laid(U4g64);
        // Its attention's four and its gated FFN's three.
        assert_eq!(coded.len(), 7 * layers, "{arch} {size}: {:?}", coded.keys());
        for (path, at) in &coded {
            assert_eq!(at.dtype, U8g64, "{arch}: {path}");
            assert!(
                path.starts_with(&format!("{encoder}.layers.")),
                "{arch}: {path}"
            );
            assert!(
                !path.contains("norm") && !path.contains("rel_bias"),
                "{arch}: {path}"
            );
        }
        assert!(laid(Bf16).is_empty(), "{arch} {size}");
    }
}

/// Wan 2.1's 1.3B codes nothing of its denoiser, whatever codes it is asked
/// for, and the import is told its weight; the larger sizes take the target.
#[test]
fn wan_2_1_s_1p3b_denoiser_lies_in_bf16() {
    use poem::Dtype::{Bf16, U4g64, U8g64};
    let denoiser = |size: &str, target| {
        let program = crate::common::program("wan2.poem", &[size]);
        let laid = program.laid(target, &Knobs::default());
        let laid = laid.unwrap_or_else(|why| panic!("{size}: {why:#}"));
        let mut coded = laid.clone();
        coded.retain(|path, at| {
            path.starts_with("dit") && poem::compute_dtype(at.dtype) != Some(at.dtype)
        });
        let knobs = Knobs {
            precisions: laid,
            ..Knobs::default()
        };
        (coded, program.plain_denoiser(target, &knobs).unwrap())
    };
    for target in [U4g64, U8g64] {
        let (coded, kept) = denoiser("size=t2v_1p3b", target);
        assert!(coded.is_empty(), "{:?}", coded.keys());
        let (at, bytes) = kept.expect("its denoiser is kept in floats");
        assert_eq!(at, Bf16);
        // Its 1.42 billion weights, at two bytes and few at four.
        assert!((2_830_000_000..2_870_000_000).contains(&bytes), "{bytes}");
        for size in ["size=t2v_a14b", "size=ti2v_5b"] {
            let (coded, kept) = denoiser(size, target);
            assert!(!coded.is_empty(), "{size}");
            assert!(coded.values().all(|at| at.dtype == target), "{size}");
            assert_eq!(kept, None, "{size}");
        }
    }
    assert_eq!(denoiser("size=t2v_1p3b", Bf16).1, None);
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

#[test]
fn sdxl() {
    reads_spelled("sdxl.poem", &[], |params| sdxl_spelled(params, false));
}

/// Stability's one file of it: its U-Net's blocks counted in two runs, its
/// second encoder as OpenCLIP names it, its VAE as the code it was trained
/// by does.
#[test]
fn sdxl_single_file() {
    reads_spelled("sdxl.poem", &[], |params| sdxl_spelled(params, true));
}

/// The one file holds no tokenizer: an import that may fetch nothing says
/// which release holds it, and how it is laid beside the file.
#[test]
fn a_single_file_names_the_release_its_tokenizer_is_read_from() {
    let release = sdxl_spelled(&params_of("sdxl.poem", &[]), true).written();
    let cache = tempfile::tempdir().expect("an empty cache");
    let import = std::process::Command::new(env!("CARGO_BIN_EXE_ztensor"))
        .arg("--models-dir")
        .arg(crate::common::models())
        .args(["import", "--offline", "--dry-run", "--arch", "sdxl.poem"])
        .arg(release.path().join("model.safetensors"))
        .env("HF_HUB_CACHE", cache.path())
        .output()
        .expect("it runs");
    let said = String::from_utf8_lossy(&import.stderr);
    assert!(!import.status.success(), "{said}");
    let fetch = "hf download openai/clip-vit-large-patch14 vocab.json merges.txt --revision";
    assert!(said.contains(fetch), "{said}");
    for path in ["tokenizer/vocab.json", "tokenizer_2/vocab.json"] {
        assert!(said.contains(path), "{said}");
    }
}

/// A tune that predicts velocity holds SDXL Base's weights and says what it
/// is by one more tensor, named for it: it is refused, not read as Base.
#[test]
#[should_panic(expected = "predicts velocity")]
fn sdxl_single_file_of_another_schedule_is_refused() {
    reads_spelled("sdxl.poem", &[], |params| {
        let mut held = sdxl_spelled(params, true);
        held.put_as("v_pred", &[0], "F32");
        held
    });
}

/// SD 1.5's pipeline.
#[test]
fn sd15() {
    reads_spelled("sd15.poem", &[], |params| {
        sd15_as(params, false, "text_model.")
    });
}

/// Stability's one file of it, its text encoder with and without the level
/// some of its writers leave out.
#[test]
fn sd15_single_file() {
    for te in ["text_model.", ""] {
        reads_spelled("sd15.poem", &[], |params| sd15_as(params, true, te));
    }
}

/// The pipeline as transformers 5 writes its text encoder.
#[test]
fn sd15_with_a_text_encoder_of_transformers_5() {
    reads_spelled("sd15.poem", &[], |params| sd15_as(params, false, ""));
}

/// An inpainting model's U-Net reads the masked picture and its mask beside
/// the latents: it is refused by what it is.
#[test]
#[should_panic(expected = "reads 9 channels")]
fn sd15_inpainting_single_file_is_refused() {
    reads_spelled("sd15.poem", &[], |params| {
        let mut held = sd15_as(params, true, "text_model.");
        let first = "model.diffusion_model.input_blocks.0.0.weight";
        let first = held.0.iter_mut().find(|(name, ..)| name == first);
        first.expect("the file holds its first convolution").1[1] = 9;
        held
    });
}

/// SD 1.5's release as a diffusers pipeline or (`single_file`) as the one
/// file Stability's code writes, its text encoder's layers under `te`.
fn sd15_as(params: &Params, single_file: bool, te: &str) -> Tensors {
    let mut stems = sd15_unet_stems(single_file);
    if single_file {
        let at = format!("cond_stage_model.transformer.{te}");
        stems.extend(clip_stems("te", &at));
        stems.extend(sdxl_vae_stems());
    } else {
        stems.extend(clip_stems("te", &format!("te.{te}")));
        for (field, name) in VAE_KL {
            stems.push((field.to_string(), name.to_string()));
        }
        for conv in ["vae.quant_conv", "vae.post_quant_conv"] {
            stems.push((conv.to_string(), conv.to_string()));
        }
    }
    let stems = borrowed(&stems);
    let plain = by_names(&[], &stems);
    release(params, |p, path, at| {
        (plain(p, path, at).into_iter())
            .map(|(name, at)| {
                let mut at = sdxl_stored(&name, &at);
                // (its transformers' projections are convolutions of one pixel)
                if name.ends_with(".proj_in.weight") || name.ends_with(".proj_out.weight") {
                    at.extend([1, 1]);
                }
                (name, at)
            })
            .collect()
    })
}

/// The modules of a U-Net's transformer block, as the program and as every
/// release names them.
const TRANSFORMER_BLOCK: [(&str, &str); 13] = [
    ("norm1", "norm1"),
    ("attn1_q", "attn1.to_q"),
    ("attn1_k", "attn1.to_k"),
    ("attn1_v", "attn1.to_v"),
    ("attn1_out", "attn1.to_out.0"),
    ("norm2", "norm2"),
    ("attn2_q", "attn2.to_q"),
    ("attn2_k", "attn2.to_k"),
    ("attn2_v", "attn2.to_v"),
    ("attn2_out", "attn2.to_out.0"),
    ("norm3", "norm3"),
    ("ff_in", "ff.net.0.proj"),
    ("ff_out", "ff.net.2"),
];

/// SDXL Base's release: a diffusers pipeline's components under their
/// prefixes, or (`single_file`) the one file Stability's code writes.
fn sdxl_spelled(params: &Params, single_file: bool) -> Tensors {
    let mut stems = sdxl_unet_stems(single_file);
    let mut exact: Vec<(String, String)> = Vec::new();
    if single_file {
        const TE2: &str = "conditioner.embedders.1.model.";
        stems.extend(clip_stems(
            "te1",
            "conditioner.embedders.0.transformer.text_model.",
        ));
        stems.extend(sdxl_vae_stems());
        stems.push(("te2.embed".into(), format!("{TE2}token_embedding")));
        stems.push(("te2.final_norm".into(), format!("{TE2}ln_final")));
        for (field, name) in [
            ("norm1", "ln_1"),
            ("norm2", "ln_2"),
            ("o", "attn.out_proj"),
            ("fc1", "mlp.c_fc"),
            ("fc2", "mlp.c_proj"),
        ] {
            stems.push((
                format!("te2.layers.{{}}.{field}"),
                format!("{TE2}transformer.resblocks.{{}}.{name}"),
            ));
        }
        exact.push(("te2.pos_embed".into(), format!("{TE2}positional_embedding")));
        exact.push(("te2.text_proj".into(), format!("{TE2}text_projection")));
    } else {
        stems.extend(clip_stems("te1", "te.text_model."));
        stems.extend(clip_stems("te2", "te2.text_model."));
        stems.extend(
            VAE_KL
                .iter()
                .map(|(a, b)| ((*a).to_string(), (*b).to_string())),
        );
        for conv in ["quant_conv", "post_quant_conv"] {
            stems.push((format!("vae.{conv}"), format!("vae.{conv}")));
        }
        exact.push(("te2.text_proj".into(), "te2.text_projection.weight".into()));
    }
    let (stems, exact) = (borrowed(&stems), borrowed(&exact));
    let plain = by_names(&exact, &stems);
    release(params, |p, path, at| {
        let named = match open_clip_in_proj(path, at).filter(|_| single_file) {
            Some(joined) => vec![joined],
            None => plain(p, path, at),
        };
        (named.into_iter())
            .map(|(name, at)| {
                let at = sdxl_stored(&name, &at);
                (name, at)
            })
            .collect()
    })
}

/// A layer's query, key or value projection of SDXL's second encoder as
/// OpenCLIP stores the three: one `in_proj_weight` and one `in_proj_bias`,
/// three times as tall.
fn open_clip_in_proj(path: &str, at: &[u64]) -> Option<(String, Vec<u64>)> {
    let (layer, leaf) = path.strip_prefix("te2.layers.")?.split_once('.')?;
    let leaf = match leaf {
        "q.w" | "k.w" | "v.w" => "weight",
        "q.bias" | "k.bias" | "v.bias" => "bias",
        _ => return None,
    };
    let mut tall = at.to_vec();
    tall[0] *= 3;
    Some((
        format!("conditioner.embedders.1.model.transformer.resblocks.{layer}.attn.in_proj_{leaf}"),
        tall,
    ))
}

/// SDXL Base's: three stages, attention in the two deeper ones.
fn sdxl_unet_stems(single_file: bool) -> Vec<(String, String)> {
    let mut out = unet_stems(&[false, true, true], single_file);
    for (linear, diffusers, stability) in [
        ("linear_1", "unet.add_embedding.linear_1", "label_emb.0.0"),
        ("linear_2", "unet.add_embedding.linear_2", "label_emb.0.2"),
    ] {
        let name = if single_file {
            format!("model.diffusion_model.{stability}")
        } else {
            diffusers.to_string()
        };
        out.push((format!("unet.add_embed.{linear}"), name));
    }
    out
}

/// SD 1.5's: four stages, attention in all but the deepest.
fn sd15_unet_stems(single_file: bool) -> Vec<(String, String)> {
    unet_stems(&[true, true, true, false], single_file)
}

/// The module stems of a U-Net of a stage (two resnets down, three up) for
/// each of `attends`, which says whether it has attention, as diffusers
/// names its blocks under `unet.`, or as Stability's code counts them
/// under `model.diffusion_model.`: `input_blocks` from its `conv_in`, a
/// downsampler a block of its own, and `output_blocks`, an upsampler the
/// last module of its stage's last block.
fn unet_stems(attends: &[bool], single_file: bool) -> Vec<(String, String)> {
    let stages = attends.len();
    let p = if single_file {
        "model.diffusion_model."
    } else {
        "unet."
    };
    let resnet = |out: &mut Vec<(String, String)>, field: String, stem: String| {
        for (leaf, diffusers, stability) in [
            ("norm1", "norm1", "in_layers.0"),
            ("conv1", "conv1", "in_layers.2"),
            ("time_proj", "time_emb_proj", "emb_layers.1"),
            ("norm2", "norm2", "out_layers.0"),
            ("conv2", "conv2", "out_layers.3"),
            ("shortcut", "conv_shortcut", "skip_connection"),
        ] {
            let name = if single_file { stability } else { diffusers };
            out.push((format!("{field}.{leaf}"), format!("{p}{stem}.{name}")));
        }
    };
    let attention = |out: &mut Vec<(String, String)>, field: String, stem: String| {
        for leaf in ["norm", "proj_in", "proj_out"] {
            out.push((format!("{field}.{leaf}"), format!("{p}{stem}.{leaf}")));
        }
        for (leaf, name) in TRANSFORMER_BLOCK {
            out.push((
                format!("{field}.blocks.{{}}.{leaf}"),
                format!("{p}{stem}.transformer_blocks.{{}}.{name}"),
            ));
        }
    };
    let pick = |diffusers: &str, stability: &str| {
        let name = if single_file { stability } else { diffusers };
        format!("{p}{name}")
    };
    let mut out = vec![
        (
            "unet.time_embed.linear_1".to_string(),
            pick("time_embedding.linear_1", "time_embed.0"),
        ),
        (
            "unet.time_embed.linear_2".to_string(),
            pick("time_embedding.linear_2", "time_embed.2"),
        ),
        (
            "unet.conv_in".to_string(),
            pick("conv_in", "input_blocks.0.0"),
        ),
        (
            "unet.conv_norm_out".to_string(),
            pick("conv_norm_out", "out.0"),
        ),
        ("unet.conv_out".to_string(), pick("conv_out", "out.2")),
    ];
    let mut block = 1;
    for (stage, &attends) in attends.iter().enumerate() {
        for r in 0..2 {
            let (res, attn) = if single_file {
                (
                    format!("input_blocks.{block}.0"),
                    format!("input_blocks.{block}.1"),
                )
            } else {
                (
                    format!("down_blocks.{stage}.resnets.{r}"),
                    format!("down_blocks.{stage}.attentions.{r}"),
                )
            };
            resnet(&mut out, format!("unet.down_res.{stage}.{r}"), res);
            if attends {
                attention(&mut out, format!("unet.down_attn.{stage}.{r}"), attn);
            }
            block += 1;
        }
        if stage + 1 < stages {
            let conv = if single_file {
                format!("input_blocks.{block}.0.op")
            } else {
                format!("down_blocks.{stage}.downsamplers.0.conv")
            };
            out.push((format!("unet.down_conv.{stage}"), format!("{p}{conv}")));
            block += 1;
        }
    }
    for (field, diffusers, stability) in [
        ("mid_res0", "mid_block.resnets.0", "middle_block.0"),
        ("mid_res1", "mid_block.resnets.1", "middle_block.2"),
    ] {
        let stem = if single_file { stability } else { diffusers };
        resnet(&mut out, format!("unet.{field}"), stem.to_string());
    }
    let mid = if single_file {
        "middle_block.1"
    } else {
        "mid_block.attentions.0"
    };
    attention(&mut out, "unet.mid_attn".to_string(), mid.to_string());
    for (stage, &attends) in attends.iter().rev().enumerate() {
        for r in 0..3 {
            let block = 3 * stage + r;
            let (res, attn) = if single_file {
                (
                    format!("output_blocks.{block}.0"),
                    format!("output_blocks.{block}.1"),
                )
            } else {
                (
                    format!("up_blocks.{stage}.resnets.{r}"),
                    format!("up_blocks.{stage}.attentions.{r}"),
                )
            };
            resnet(&mut out, format!("unet.up_res.{stage}.{r}"), res);
            if attends {
                attention(&mut out, format!("unet.up_attn.{stage}.{r}"), attn);
            }
        }
        if stage + 1 < stages {
            let conv = if single_file {
                format!(
                    "output_blocks.{}.{}.conv",
                    3 * stage + 2,
                    1 + u8::from(attends)
                )
            } else {
                format!("up_blocks.{stage}.upsamplers.0.conv")
            };
            out.push((format!("unet.up_conv.{stage}"), format!("{p}{conv}")));
        }
    }
    out
}

/// The module stems of SDXL's and SD 1.5's VAE under `first_stage_model.`, as the code
/// it was trained by names them: its decoder's stages counted from the
/// widest picture back, a mid block's attention `attn_1`.
fn sdxl_vae_stems() -> Vec<(String, String)> {
    const P: &str = "first_stage_model.";
    let mut out = Vec::new();
    for conv in ["quant_conv", "post_quant_conv"] {
        out.push((format!("vae.{conv}"), format!("{P}{conv}")));
    }
    for (side, coder) in [("dec", "decoder"), ("enc", "encoder")] {
        for (field, name) in [("in", "conv_in"), ("norm", "norm_out"), ("out", "conv_out")] {
            out.push((format!("vae.{side}_{field}"), format!("{P}{coder}.{name}")));
        }
        let mid = format!("vae.{side}_mid");
        for (field, name) in [
            ("norm", "attn_1.norm"),
            ("q", "attn_1.q"),
            ("k", "attn_1.k"),
            ("v", "attn_1.v"),
            ("out", "attn_1.proj_out"),
        ] {
            out.push((format!("{mid}.{field}"), format!("{P}{coder}.mid.{name}")));
        }
        for (res, block) in [("res0", "block_1"), ("res1", "block_2")] {
            for leaf in ["norm1", "conv1", "norm2", "conv2"] {
                out.push((
                    format!("{mid}.{res}.{leaf}"),
                    format!("{P}{coder}.mid.{block}.{leaf}"),
                ));
            }
        }
    }
    for (leaf, name) in [
        ("norm1", "norm1"),
        ("conv1", "conv1"),
        ("norm2", "norm2"),
        ("conv2", "conv2"),
        ("shortcut", "nin_shortcut"),
    ] {
        out.push((
            format!("vae.enc_dn_res.{{}}.{{}}.{leaf}"),
            format!("{P}encoder.down.{{}}.block.{{}}.{name}"),
        ));
        for stage in 0..4 {
            out.push((
                format!("vae.dec_up_res.{stage}.{{}}.{leaf}"),
                format!("{P}decoder.up.{}.block.{{}}.{name}", 3 - stage),
            ));
        }
    }
    out.push((
        "vae.enc_dn_conv.{}".to_string(),
        format!("{P}encoder.down.{{}}.downsample.conv"),
    ));
    for stage in 0..4 {
        out.push((
            format!("vae.dec_up_conv.{stage}"),
            format!("{P}decoder.up.{}.upsample.conv", 3 - stage),
        ));
    }
    out
}

/// The shape a release of SDXL stores the tensor `name` at, from the shape
/// `at` the state holds its weight at: a convolution's kernel
/// `[out, in, k, k]` (3 wide; a shortcut's, a quant conv's and the
/// original VAE's attention are 1 wide), and the VAE's `quant_conv`
/// twice as tall as the rows read of it (a mean and a variance).
fn sdxl_stored(name: &str, at: &[u64]) -> Vec<u64> {
    let has = |parts: &[&str]| parts.iter().any(|part| name.contains(part));
    let mut at = at.to_vec();
    if has(&[".quant_conv."]) {
        at[0] *= 2;
    }
    if !name.ends_with(".weight") || at.len() != 2 {
        return at;
    }
    let attention = has(&[".attn_1."]) && !has(&[".norm."]);
    let k: u64 = if has(&["shortcut", "skip_connection", "quant_conv"]) || attention {
        1
    } else if has(&[
        "conv_in.",
        "conv_out.",
        ".conv1.",
        ".conv2.",
        ".conv.",
        ".op.",
        ".in_layers.2.",
        ".out_layers.3.",
        ".input_blocks.0.0.",
        ".out.2.",
    ]) {
        3
    } else {
        return at;
    };
    assert_eq!(at[1] % (k * k), 0, "`{name}` {at:?} is no kernel {k} wide");
    vec![at[0], at[1] / (k * k), k, k]
}
