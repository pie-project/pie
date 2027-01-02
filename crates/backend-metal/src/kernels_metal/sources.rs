macro_rules! source_root {
    () => {
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../kernels/metal")
    };
}
pub const SOURCES: &[(&str, &str)] = &[
    (
        "attn/index.metal",
        include_str!(concat!(source_root!(), "/attn/index.metal")),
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
        "attn/ragged_mpp.metal",
        include_str!(concat!(source_root!(), "/attn/ragged_mpp.metal")),
    ),
    (
        "attn/ragged_span.h",
        include_str!(concat!(source_root!(), "/attn/ragged_span.h")),
    ),
    (
        "attn/sdpa_nax.metal",
        include_str!(concat!(source_root!(), "/attn/sdpa_nax.metal")),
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
        "attn/channel.metal",
        include_str!(concat!(source_root!(), "/attn/channel.metal")),
    ),
    (
        "attn/rel_pos.metal",
        include_str!(concat!(source_root!(), "/attn/rel_pos.metal")),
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
        "attn/voxel_window.h",
        include_str!(concat!(source_root!(), "/attn/voxel_window.h")),
    ),
    (
        "attn/voxel_window.metal",
        include_str!(concat!(source_root!(), "/attn/voxel_window.metal")),
    ),
    (
        "attn/voxel_window_mpp.metal",
        include_str!(concat!(source_root!(), "/attn/voxel_window_mpp.metal")),
    ),
    (
        "conv/conv3d.metal",
        include_str!(concat!(source_root!(), "/conv/conv3d.metal")),
    ),
    (
        "conv/conv3d_mma.metal",
        include_str!(concat!(source_root!(), "/conv/conv3d_mma.metal")),
    ),
    (
        "conv/conv3d_mpp.metal",
        include_str!(concat!(source_root!(), "/conv/conv3d_mpp.metal")),
    ),
    (
        "conv/conv_tap.h",
        include_str!(concat!(source_root!(), "/conv/conv_tap.h")),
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
        "elemwise/composite.metal",
        include_str!(concat!(source_root!(), "/elemwise/composite.metal")),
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
        "gather/embed_ptq1_0.metal",
        include_str!(concat!(source_root!(), "/gather/embed_ptq1_0.metal")),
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
        "linear/fp_codes.h",
        include_str!(concat!(source_root!(), "/linear/fp_codes.h")),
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
        "linear/gemm_glu.metal",
        include_str!(concat!(source_root!(), "/linear/gemm_glu.metal")),
    ),
    (
        "linear/gemm_glu_mpp.metal",
        include_str!(concat!(source_root!(), "/linear/gemm_glu_mpp.metal")),
    ),
    (
        "linear/glu_unit.h",
        include_str!(concat!(source_root!(), "/linear/glu_unit.h")),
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
        "linear/lora_mpp.metal",
        include_str!(concat!(source_root!(), "/linear/lora_mpp.metal")),
    ),
    (
        "linear/lora_row.h",
        include_str!(concat!(source_root!(), "/linear/lora_row.h")),
    ),
    (
        "linear/mix_heads.metal",
        include_str!(concat!(source_root!(), "/linear/mix_heads.metal")),
    ),
    (
        "linear/moe/expert_at.h",
        include_str!(concat!(source_root!(), "/linear/moe/expert_at.h")),
    ),
    (
        "linear/moe/qmm_nax.metal",
        include_str!(concat!(source_root!(), "/linear/moe/qmm_nax.metal")),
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
        "linear/qmm_block.metal",
        include_str!(concat!(source_root!(), "/linear/qmm_block.metal")),
    ),
    (
        "linear/qmm_mpp.metal",
        include_str!(concat!(source_root!(), "/linear/qmm_mpp.metal")),
    ),
    (
        "linear/qmm_nax.metal",
        include_str!(concat!(source_root!(), "/linear/qmm_nax.metal")),
    ),
    (
        "linear/qmm_ptq1_0.metal",
        include_str!(concat!(source_root!(), "/linear/qmm_ptq1_0.metal")),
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
        "prim/nax_frag.h",
        include_str!(concat!(source_root!(), "/prim/nax_frag.h")),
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
        "sampling/markov_walk.metal",
        include_str!(concat!(source_root!(), "/sampling/markov_walk.metal")),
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
        "ssm/gdn_chunk.metal",
        include_str!(concat!(source_root!(), "/ssm/gdn_chunk.metal")),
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
    (
        "tp/exchange.metal",
        include_str!(concat!(source_root!(), "/tp/exchange.metal")),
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
    expand(file, &mut out, &mut seen)?;
    Ok(out)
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
