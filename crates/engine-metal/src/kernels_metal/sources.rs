macro_rules! source_root {
    () => {
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../kernels/metal")
    };
}
pub const SOURCES: &[(&str, &str)] = &[
    (
        "attn/dense.metal",
        include_str!(concat!(source_root!(), "/attn/dense.metal")),
    ),
    (
        "attn/index.metal",
        include_str!(concat!(source_root!(), "/attn/index.metal")),
    ),
    (
        "attn/kv_codec.metal",
        include_str!(concat!(source_root!(), "/attn/kv_codec.metal")),
    ),
    (
        "attn/kv_write.metal",
        include_str!(concat!(source_root!(), "/attn/kv_write.metal")),
    ),
    (
        "attn/logit_softcap.metal",
        include_str!(concat!(source_root!(), "/attn/logit_softcap.metal")),
    ),
    (
        "attn/merge.metal",
        include_str!(concat!(source_root!(), "/attn/merge.metal")),
    ),
    (
        "attn/mla.metal",
        include_str!(concat!(source_root!(), "/attn/mla.metal")),
    ),
    (
        "attn/pool.metal",
        include_str!(concat!(source_root!(), "/attn/pool.metal")),
    ),
    (
        "attn/q8_decode.metal",
        include_str!(concat!(source_root!(), "/attn/q8_decode.metal")),
    ),
    (
        "attn/q8_mpp.metal",
        include_str!(concat!(source_root!(), "/attn/q8_mpp.metal")),
    ),
    (
        "attn/q8_split.metal",
        include_str!(concat!(source_root!(), "/attn/q8_split.metal")),
    ),
    (
        "attn/q8_write.metal",
        include_str!(concat!(source_root!(), "/attn/q8_write.metal")),
    ),
    (
        "attn/ragged.metal",
        include_str!(concat!(source_root!(), "/attn/ragged.metal")),
    ),
    (
        "attn/score.metal",
        include_str!(concat!(source_root!(), "/attn/score.metal")),
    ),
    (
        "attn/sdpa_paged.metal",
        include_str!(concat!(source_root!(), "/attn/sdpa_paged.metal")),
    ),
    (
        "attn/sdpa_paged_mma.metal",
        include_str!(concat!(source_root!(), "/attn/sdpa_paged_mma.metal")),
    ),
    (
        "attn/sink.metal",
        include_str!(concat!(source_root!(), "/attn/sink.metal")),
    ),
    (
        "attn/voxel.metal",
        include_str!(concat!(source_root!(), "/attn/voxel.metal")),
    ),
    (
        "conv/conv3d.metal",
        include_str!(concat!(source_root!(), "/conv/conv3d.metal")),
    ),
    (
        "conv/grid.h",
        include_str!(concat!(source_root!(), "/conv/grid.h")),
    ),
    (
        "conv/group_norm.metal",
        include_str!(concat!(source_root!(), "/conv/group_norm.metal")),
    ),
    (
        "conv/resample.metal",
        include_str!(concat!(source_root!(), "/conv/resample.metal")),
    ),
    (
        "conv/rule.metal",
        include_str!(concat!(source_root!(), "/conv/rule.metal")),
    ),
    (
        "elemwise/gate.metal",
        include_str!(concat!(source_root!(), "/elemwise/gate.metal")),
    ),
    (
        "elemwise/hc.metal",
        include_str!(concat!(source_root!(), "/elemwise/hc.metal")),
    ),
    (
        "elemwise/modulate.metal",
        include_str!(concat!(source_root!(), "/elemwise/modulate.metal")),
    ),
    (
        "elemwise/inkling.metal",
        include_str!(concat!(source_root!(), "/elemwise/inkling.metal")),
    ),
    (
        "elemwise/norm.metal",
        include_str!(concat!(source_root!(), "/elemwise/norm.metal")),
    ),
    (
        "elemwise/pointwise.metal",
        include_str!(concat!(source_root!(), "/elemwise/pointwise.metal")),
    ),
    (
        "elemwise/res_blend.metal",
        include_str!(concat!(source_root!(), "/elemwise/res_blend.metal")),
    ),
    (
        "elemwise/rope_axes.metal",
        include_str!(concat!(source_root!(), "/elemwise/rope_axes.metal")),
    ),
    (
        "elemwise/rope_mrope.metal",
        include_str!(concat!(source_root!(), "/elemwise/rope_mrope.metal")),
    ),
    (
        "elemwise/rope_neox.metal",
        include_str!(concat!(source_root!(), "/elemwise/rope_neox.metal")),
    ),
    (
        "elemwise/sinusoid.metal",
        include_str!(concat!(source_root!(), "/elemwise/sinusoid.metal")),
    ),
    (
        "gather/deinterleave.metal",
        include_str!(concat!(source_root!(), "/gather/deinterleave.metal")),
    ),
    (
        "gather/embed.metal",
        include_str!(concat!(source_root!(), "/gather/embed.metal")),
    ),
    (
        "gather/embed_gather.metal",
        include_str!(concat!(source_root!(), "/gather/embed_gather.metal")),
    ),
    (
        "gather/embed_weighted.metal",
        include_str!(concat!(source_root!(), "/gather/embed_weighted.metal")),
    ),
    (
        "gather/fold.metal",
        include_str!(concat!(source_root!(), "/gather/fold.metal")),
    ),
    (
        "gather/grid_taps.metal",
        include_str!(concat!(source_root!(), "/gather/grid_taps.metal")),
    ),
    (
        "gather/ngram.metal",
        include_str!(concat!(source_root!(), "/gather/ngram.metal")),
    ),
    (
        "gather/pixels.metal",
        include_str!(concat!(source_root!(), "/gather/pixels.metal")),
    ),
    (
        "gather/rows.metal",
        include_str!(concat!(source_root!(), "/gather/rows.metal")),
    ),
    (
        "gather/split_qkv.metal",
        include_str!(concat!(source_root!(), "/gather/split_qkv.metal")),
    ),
    (
        "linear/rel_bias.metal",
        include_str!(concat!(source_root!(), "/linear/rel_bias.metal")),
    ),
    (
        "linear/ane.metal",
        include_str!(concat!(source_root!(), "/linear/ane.metal")),
    ),
    (
        "linear/dequant.h",
        include_str!(concat!(source_root!(), "/linear/dequant.h")),
    ),
    (
        "linear/gemm.metal",
        include_str!(concat!(source_root!(), "/linear/gemm.metal")),
    ),
    (
        "linear/gemm_mpp.metal",
        include_str!(concat!(source_root!(), "/linear/gemm_mpp.metal")),
    ),
    (
        "linear/glu_packed.metal",
        include_str!(concat!(source_root!(), "/linear/glu_packed.metal")),
    ),
    (
        "linear/glu_split.metal",
        include_str!(concat!(source_root!(), "/linear/glu_split.metal")),
    ),
    (
        "linear/lane_gemm.metal",
        include_str!(concat!(source_root!(), "/linear/lane_gemm.metal")),
    ),
    (
        "linear/lora.metal",
        include_str!(concat!(source_root!(), "/linear/lora.metal")),
    ),
    (
        "linear/moe/expert_at.h",
        include_str!(concat!(source_root!(), "/linear/moe/expert_at.h")),
    ),
    (
        "linear/moe/route.metal",
        include_str!(concat!(source_root!(), "/linear/moe/route.metal")),
    ),
    (
        "linear/moe/select.metal",
        include_str!(concat!(source_root!(), "/linear/moe/select.metal")),
    ),
    (
        "linear/moe/select_sg.metal",
        include_str!(concat!(source_root!(), "/linear/moe/select_sg.metal")),
    ),
    (
        "linear/qmm_mpp.metal",
        include_str!(concat!(source_root!(), "/linear/qmm_mpp.metal")),
    ),
    (
        "linear/qmm_sg.metal",
        include_str!(concat!(source_root!(), "/linear/qmm_sg.metal")),
    ),
    (
        "linear/qmm_staged.metal",
        include_str!(concat!(source_root!(), "/linear/qmm_staged.metal")),
    ),
    (
        "linear/qmm_t.metal",
        include_str!(concat!(source_root!(), "/linear/qmm_t.metal")),
    ),
    (
        "linear/qmv.metal",
        include_str!(concat!(source_root!(), "/linear/qmv.metal")),
    ),
    (
        "linear/qmv_ptq1_0.metal",
        include_str!(concat!(source_root!(), "/linear/qmv_ptq1_0.metal")),
    ),
    (
        "linear/qmv_rows.metal",
        include_str!(concat!(source_root!(), "/linear/qmv_rows.metal")),
    ),
    (
        "linear/register_mma.h",
        include_str!(concat!(source_root!(), "/linear/register_mma.h")),
    ),
    (
        "prim/gemm_loader.h",
        include_str!(concat!(source_root!(), "/prim/gemm_loader.h")),
    ),
    (
        "prim/gemm_mma.h",
        include_str!(concat!(source_root!(), "/prim/gemm_mma.h")),
    ),
    (
        "prim/gemm_traits.h",
        include_str!(concat!(source_root!(), "/prim/gemm_traits.h")),
    ),
    (
        "prim/gemm_transforms.h",
        include_str!(concat!(source_root!(), "/prim/gemm_transforms.h")),
    ),
    (
        "prim/kv_page.h",
        include_str!(concat!(source_root!(), "/prim/kv_page.h")),
    ),
    (
        "prim/mpp.h",
        include_str!(concat!(source_root!(), "/prim/mpp.h")),
    ),
    (
        "prim/register_table.h",
        include_str!(concat!(source_root!(), "/prim/register_table.h")),
    ),
    (
        "prim/state_map.h",
        include_str!(concat!(source_root!(), "/prim/state_map.h")),
    ),
    (
        "runtime/beam.metal",
        include_str!(concat!(source_root!(), "/runtime/beam.metal")),
    ),
    (
        "runtime/blit.metal",
        include_str!(concat!(source_root!(), "/runtime/blit.metal")),
    ),
    (
        "runtime/keepalive.metal",
        include_str!(concat!(source_root!(), "/runtime/keepalive.metal")),
    ),
    (
        "runtime/resident.metal",
        include_str!(concat!(source_root!(), "/runtime/resident.metal")),
    ),
    (
        "runtime/nan_check.metal",
        include_str!(concat!(source_root!(), "/runtime/nan_check.metal")),
    ),
    (
        "sampling/argmax_rows.metal",
        include_str!(concat!(source_root!(), "/sampling/argmax_rows.metal")),
    ),
    (
        "sampling/selector_walk.metal",
        include_str!(concat!(source_root!(), "/sampling/selector_walk.metal")),
    ),
    (
        "sampling/topk.metal",
        include_str!(concat!(source_root!(), "/sampling/topk.metal")),
    ),
    (
        "ssm/conv1d.metal",
        include_str!(concat!(source_root!(), "/ssm/conv1d.metal")),
    ),
    (
        "ssm/short_conv.metal",
        include_str!(concat!(source_root!(), "/ssm/short_conv.metal")),
    ),
    (
        "ssm/dyn_conv.metal",
        include_str!(concat!(source_root!(), "/ssm/dyn_conv.metal")),
    ),
    (
        "ssm/gated_delta.metal",
        include_str!(concat!(source_root!(), "/ssm/gated_delta.metal")),
    ),
    (
        "ssm/gdn_prep.metal",
        include_str!(concat!(source_root!(), "/ssm/gdn_prep.metal")),
    ),
    (
        "ssm/gdn_scan.metal",
        include_str!(concat!(source_root!(), "/ssm/gdn_scan.metal")),
    ),
    (
        "ssm/gdn_staged.metal",
        include_str!(concat!(source_root!(), "/ssm/gdn_staged.metal")),
    ),
    (
        "ssm/kda.metal",
        include_str!(concat!(source_root!(), "/ssm/kda.metal")),
    ),
    (
        "ssm/mamba2.metal",
        include_str!(concat!(source_root!(), "/ssm/mamba2.metal")),
    ),
];

#[must_use]
pub fn source(file: &str) -> Option<&'static str> {
    SOURCES
        .iter()
        .find(|(name, _)| *name == file)
        .map(|(_, text)| *text)
}

pub fn resolve(file: &str) -> Result<String, String> {
    let mut out = String::new();
    let mut seen = Vec::new();
    expand(qualified(file).unwrap_or(file), &mut out, &mut seen)?;
    Ok(out)
}

/// The shipped path of `file`: itself where shipped under that name, else
/// the one shipped file it names from a manifest's directory (a manifest's
/// launch names its source as its own directory reaches it: `norm.metal`
/// beside `elemwise/elemwise.poem`, `../linear/glu_packed.metal` from
/// there); none where no file or several end so.
fn qualified(file: &str) -> Option<&'static str> {
    if let Some((name, _)) = SOURCES.iter().find(|(name, _)| *name == file) {
        return Some(name);
    }
    let mut rest = file;
    while let Some(up) = rest.strip_prefix("../").or_else(|| rest.strip_prefix("./")) {
        rest = up;
    }
    if let Some((name, _)) = SOURCES.iter().find(|(name, _)| *name == rest) {
        return Some(name);
    }
    let tail = format!("/{rest}");
    let mut named = SOURCES.iter().map(|(name, _)| *name).filter(|name| name.ends_with(&tail));
    let one = named.next()?;
    named.next().is_none().then_some(one)
}

fn expand(file: &str, out: &mut String, seen: &mut Vec<String>) -> Result<(), String> {
    if seen.iter().any(|s| s == file) {
        return Ok(());
    }
    seen.push(file.to_string());
    let text = source(file).ok_or_else(|| file.to_string())?;
    let dir = file.rsplit_once('/').map_or("", |(d, _)| d);
    for line in text.lines() {
        match quoted_include(line) {
            Some(target) => expand(&join(dir, target), out, seen)?,
            None => {
                out.push_str(line);
                out.push('\n');
            }
        }
    }
    Ok(())
}

fn quoted_include(line: &str) -> Option<&str> {
    let rest = line.trim_start().strip_prefix("#include")?.trim_start();
    let rest = rest.strip_prefix('"')?;
    rest.split_once('"').map(|(target, _)| target)
}

fn join(dir: &str, target: &str) -> String {
    let mut parts: Vec<&str> = if dir.is_empty() {
        Vec::new()
    } else {
        dir.split('/').collect()
    };
    for step in target.split('/') {
        match step {
            "." | "" => {}
            ".." => {
                parts.pop();
            }
            name => parts.push(name),
        }
    }
    parts.join("/")
}

