//! Hy4-preview-FP8 imported with `--weights bf16`: modelopt's MXFP8 stores
//! each projection and expert e4m3 beside one byte exponent a 1x32 block of
//! each row (`.weight_scale`, or `_scale` beside a stacked bank), which the
//! importer's own read of the codes leaves behind. Each weight must land as
//! its codes times two to its block's exponent less 127, a row gather taking
//! each row's exponents with it. Checked on the miniature's first two layers
//! (the dense one, the first routed one), every value of a projection, a
//! gathered projection, `kv_b_proj`, the dense MLP's, a shared expert's and
//! a routed bank given values.

use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};

const VOCAB: u64 = 120_832;
const HIDDEN: u64 = 6144;
const HEADS: u64 = 64;
const Q_LORA: u64 = 2048;
const KV_LORA: u64 = 512;
const QK_NOPE: u64 = 192;
const QK_ROPE: u64 = 64;
const V_HEAD: u64 = 256;
const INDEX_HEADS: u64 = 32;
const INDEX_HEAD: u64 = 128;
const STREAMS: u64 = 4;
const DENSE_INTER: u64 = 18432;
const EXPERTS: u64 = 16;
const MOE_INTER: u64 = 2048;
const SHARED_INTER: u64 = 2048;

/// A directory of its own, removed when dropped.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The header of Hy4-preview-FP8's first two layers at the miniature's
/// widths: name, shape, dtype.
fn release() -> Vec<(String, Vec<u64>, &'static str)> {
    let mut t = Vec::new();
    let h = HIDDEN;
    let mut put = |name: String, shape: Vec<u64>, dtype: &'static str, mx: bool| {
        if mx {
            let mut scales = shape.clone();
            *scales.last_mut().unwrap() /= 32;
            t.push((format!("{name}_scale"), scales, "U8"));
            t.push((name, shape, "F8_E4M3"));
        } else {
            t.push((name, shape, dtype));
        }
    };
    put(
        "model.embed_tokens.weight".into(),
        vec![VOCAB, h],
        "BF16",
        false,
    );
    put("model.norm.weight".into(), vec![h], "BF16", false);
    put("lm_head.weight".into(), vec![VOCAB, h], "BF16", false);
    put(
        "model.hc_head.hc_head_fn".into(),
        vec![STREAMS, STREAMS * h],
        "F32",
        false,
    );
    put("model.hc_head.hc_head_scale".into(), vec![1], "F32", false);
    put(
        "model.hc_head.hc_head_base".into(),
        vec![STREAMS],
        "F32",
        false,
    );
    for l in 0..2 {
        let at = |leaf: &str| format!("model.layers.{l}.{leaf}");
        for hc in ["hc_attn_layer", "hc_mlp_layer"] {
            put(
                at(&format!("{hc}.hc_pre.hc_fn")),
                vec![2 * STREAMS, STREAMS * h],
                "F32",
                false,
            );
            put(at(&format!("{hc}.hc_pre.hc_scale")), vec![2], "F32", false);
            put(
                at(&format!("{hc}.hc_pre.hc_base")),
                vec![2 * STREAMS],
                "F32",
                false,
            );
        }
        put(at("input_layernorm.weight"), vec![h], "BF16", false);
        put(
            at("post_attention_layernorm.weight"),
            vec![h],
            "BF16",
            false,
        );
        let s = |leaf: &str| at(&format!("self_attn.{leaf}"));
        put(s("q_a_proj.weight"), vec![Q_LORA, h], "", true);
        put(s("q_a_layernorm.weight"), vec![Q_LORA], "BF16", false);
        put(
            s("q_b_proj.weight"),
            vec![HEADS * (QK_NOPE + QK_ROPE), Q_LORA],
            "",
            true,
        );
        put(
            s("kv_a_proj_with_mqa.weight"),
            vec![KV_LORA + QK_ROPE, h],
            "",
            true,
        );
        put(s("kv_a_layernorm.weight"), vec![KV_LORA], "BF16", false);
        put(
            s("kv_b_proj.weight"),
            vec![HEADS * (QK_NOPE + V_HEAD), KV_LORA],
            "",
            true,
        );
        put(
            s("linear_gate.weight"),
            vec![HEADS * V_HEAD, h],
            "BF16",
            false,
        );
        put(s("o_proj.weight"), vec![h, HEADS * V_HEAD], "", true);
        put(s("learnable_sink_param"), vec![HEADS], "F32", false);
        // Both layers rank keys.
        put(
            s("indexer.wq_b.weight"),
            vec![INDEX_HEADS * INDEX_HEAD, Q_LORA],
            "",
            true,
        );
        put(s("indexer.wk.weight"), vec![INDEX_HEAD, h], "", true);
        put(
            s("indexer.weights_proj.weight"),
            vec![INDEX_HEADS, h],
            "BF16",
            false,
        );
        put(s("indexer.k_norm.weight"), vec![INDEX_HEAD], "BF16", false);
        put(s("indexer.k_norm.bias"), vec![INDEX_HEAD], "BF16", false);
        if l == 0 {
            put(at("mlp.gate_proj.weight"), vec![DENSE_INTER, h], "", true);
            put(at("mlp.up_proj.weight"), vec![DENSE_INTER, h], "", true);
            put(at("mlp.down_proj.weight"), vec![h, DENSE_INTER], "", true);
        } else {
            put(at("mlp.gate.weight"), vec![EXPERTS, h], "BF16", false);
            put(
                at("mlp.gate.e_score_correction_bias"),
                vec![EXPERTS],
                "F32",
                false,
            );
            put(
                at("mlp.experts.gate_up_proj"),
                vec![EXPERTS, 2 * MOE_INTER, h],
                "",
                true,
            );
            put(
                at("mlp.experts.down_proj"),
                vec![EXPERTS, h, MOE_INTER],
                "",
                true,
            );
            for (leg, shape) in [
                ("gate", vec![SHARED_INTER, h]),
                ("up", vec![SHARED_INTER, h]),
                ("down", vec![h, SHARED_INTER]),
            ] {
                put(
                    at(&format!("mlp.shared_experts.{leg}_proj.weight")),
                    shape,
                    "",
                    true,
                );
            }
        }
    }
    t
}

/// A safetensors file of `tensors` at `path`, each zero (its data a hole).
fn write_sparse(path: &Path, tensors: &[(String, Vec<u64>, &'static str)]) {
    let mut header = serde_json::Map::new();
    let mut at = 0u64;
    for (name, shape, dtype) in tensors {
        let width = match *dtype {
            "F32" => 4,
            "U8" | "F8_E4M3" => 1,
            _ => 2,
        };
        let end = at + shape.iter().product::<u64>() * width;
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [at, end]}),
        );
        at = end;
    }
    let mut text = serde_json::to_string(&header).unwrap();
    while !text.len().is_multiple_of(8) {
        text.push(' ');
    }
    let mut file = std::fs::File::create(path).unwrap();
    file.write_all(&(text.len() as u64).to_le_bytes()).unwrap();
    file.write_all(text.as_bytes()).unwrap();
    file.set_len(8 + text.len() as u64 + at).unwrap();
}

#[test]
fn hunyuan4_s_fp8_release_at_bf16_widens_each_block_by_its_exponent() {
    let dir = std::env::temp_dir().join(format!("hy4-fp8-at-bf16-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let dir = Scratch(dir);
    let file = dir.0.join("model.safetensors");
    write_sparse(&file, &release());
    let seeded = [
        (
            "model.layers.0.self_attn.q_a_proj.weight",
            None,
            "attn.q_a_proj",
        ),
        (
            "model.layers.0.self_attn.kv_b_proj.weight",
            None,
            "attn.kv_b_proj",
        ),
        (
            "model.layers.0.self_attn.q_b_proj.weight",
            Some(q_b_rows()),
            "attn.q_b_proj",
        ),
        ("model.layers.0.mlp.down_proj.weight", None, "mlp.down"),
        (
            "model.layers.1.mlp.shared_experts.down_proj.weight",
            None,
            "mlp.shared.down",
        ),
        ("model.layers.1.mlp.experts.down_proj", None, "mlp.down"),
    ];
    for (name, _, _) in &seeded {
        seed(&file, name, |i| {
            // Every e4m3 code but the NaNs, both signs.
            let code = (i.wrapping_mul(2_654_435_761) >> 7) as u8;
            if code & 0x7f == 0x7f { code ^ 1 } else { code }
        });
        seed(&file, &format!("{name}_scale"), |i| {
            120 + (i.wrapping_mul(40_503) >> 3) as u8 % 15
        });
    }
    let src = ztensor_compat::index(&file).unwrap();
    let d = poem_compiler::catalog::Deployment::of_target(
        crate::programs::program("hy4_mini.poem"),
        poem::star::Deploy {
            weights: vec![poem::Precision::of(poem::Dtype::Bf16)],
            layers: Some(2),
            ..poem_compiler::catalog::one_rank(poem::Dtype::Bf16, poem::Dtype::Bf16)
        },
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let contract = d
        .contract(&src, poem::Platform::Cuda)
        .unwrap_or_else(|e| panic!("{e}"));
    let held = checkpoint::file::zt::describe(&src).unwrap();
    let plan = checkpoint::plan::compile_streaming(
        &held,
        &contract,
        checkpoint::plan::StorageTarget::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let mut sink = checkpoint::executor::sink::MemorySink::default();
    checkpoint::executor::Execution::new(&plan, &dir.0)
        .streaming()
        .sink(&mut sink)
        .run()
        .unwrap_or_else(|e| panic!("the import runs: {e}"));
    for (name, rows, weight) in seeded {
        let layer = &name["model.layers.".len()..][..1];
        let plane = format!("layers.{layer}.{weight}");
        let got = sink
            .tensors
            .get(&plane)
            .unwrap_or_else(|| panic!("no plane `{plane}` of {:?}", sorted(&sink)));
        let (shape, codes, exps) = (
            stored(&file, name),
            bytes(&file, name),
            bytes(&file, &format!("{name}_scale")),
        );
        let cols = *shape.last().unwrap() as usize;
        let lines = codes.len() / cols;
        assert_eq!(got.len(), 2 * codes.len(), "{plane}");
        for out in 0..lines {
            let line = rows.as_ref().map_or(out, |r| r[out]);
            for k in 0..cols {
                let want = e4m3(codes[line * cols + k])
                    * 2f32.powi(i32::from(exps[line * cols / 32 + k / 32]) - 127);
                let at = 2 * (out * cols + k);
                let have =
                    f32::from_bits(u32::from(u16::from_le_bytes([got[at], got[at + 1]])) << 16);
                assert!(have == want, "{plane} [{out}, {k}]: {have} for {want}");
            }
        }
    }
}

/// `q_b_proj`'s rows as the program holds them: each head's rope part's
/// interleaved pairs as halves (`q_b_rows` in lib/hunyuan4.poem).
fn q_b_rows() -> Vec<usize> {
    let (heads, nope, rope) = (64, 192, 64);
    let mut rows = Vec::new();
    for h in 0..heads {
        let base = h * (nope + rope);
        rows.extend(base..base + nope);
        rows.extend((0..rope / 2).map(|i| base + nope + 2 * i));
        rows.extend((0..rope / 2).map(|i| base + nope + 2 * i + 1));
    }
    rows
}

fn sorted(sink: &checkpoint::executor::sink::MemorySink) -> Vec<&String> {
    let mut names: Vec<_> = sink.tensors.keys().collect();
    names.sort();
    names
}

/// The e4m3 code `b`'s value.
fn e4m3(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let (e, m) = (i32::from((b >> 3) & 0xf), f32::from(b & 7));
    if e == 0xf && b & 7 == 7 {
        return f32::NAN;
    }
    sign * if e == 0 {
        m / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}

/// The header entry of `name` in the safetensors file `path`: its shape and
/// its data's span from the file's start.
fn span(path: &Path, name: &str) -> (Vec<u64>, std::ops::Range<u64>) {
    let mut file = std::fs::File::open(path).unwrap();
    let mut len = [0u8; 8];
    file.read_exact(&mut len).unwrap();
    let len = u64::from_le_bytes(len);
    let mut text = vec![0u8; len as usize];
    file.read_exact(&mut text).unwrap();
    let header: serde_json::Value = serde_json::from_slice(&text).unwrap();
    let entry = &header[name];
    let shape = entry["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d.as_u64().unwrap())
        .collect();
    let offsets = entry["data_offsets"].as_array().unwrap();
    let base = 8 + len;
    (
        shape,
        base + offsets[0].as_u64().unwrap()..base + offsets[1].as_u64().unwrap(),
    )
}

fn stored(path: &Path, name: &str) -> Vec<u64> {
    span(path, name).0
}

fn bytes(path: &Path, name: &str) -> Vec<u8> {
    let range = span(path, name).1;
    let mut file = std::fs::File::open(path).unwrap();
    file.seek(std::io::SeekFrom::Start(range.start)).unwrap();
    let mut out = vec![0u8; (range.end - range.start) as usize];
    file.read_exact(&mut out).unwrap();
    out
}

/// Writes the one-byte tensor `name`'s `i`th byte as `value(i)`.
fn seed(path: &Path, name: &str, value: impl Fn(usize) -> u8) {
    let range = span(path, name).1;
    let data: Vec<u8> = (0..(range.end - range.start) as usize).map(value).collect();
    let mut file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    file.seek(std::io::SeekFrom::Start(range.start)).unwrap();
    file.write_all(&data).unwrap();
}
