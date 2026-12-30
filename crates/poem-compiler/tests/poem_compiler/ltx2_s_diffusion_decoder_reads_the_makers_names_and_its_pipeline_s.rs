//! LTX-2.5's diffusion decoder comes in three layouts of one set of weights:
//! its pipeline's folder, whose q, k and v are three matrices, that folder
//! under its makers' names, whose are one, and its makers' file beside the
//! transformer's. Each must land the same planes, and a frame's
//! 4 x 4 pixels, which both count column by column, land row by row. What its
//! one step's time scales and shifts each block's norms by lands as weights,
//! and a release that states more steps is refused. No step of it makes more
//! rows of a clip than its planes are carved at.

use std::collections::BTreeMap;

use poem::Platform;
use poem::star::{Program, Source};
use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
use poem_ir::{Conv, Def, Operation, RuntimeInput};

use crate::release_values::{
    Held, Scratch, bytes, imported_of, plane, seed, write_sparse, write_sparse_stating,
};

const DIMS: [u64; 5] = [2048, 1024, 512, 512, 256];
const DEPTHS: [u64; 5] = [4, 6, 4, 2, 8];
/// The columns each stage's cells are widened to before they are opened.
const WIDENED: [u64; 4] = [4096, 1024, 4096, 2048];

/// The decoder with nothing beside it.
const ALONE: &str = r#"
load("./ltx2.poem", "SIZES", "diffusion_decoder")

def model():
    s = struct(vae = diffusion_decoder(SIZES["2p5"]))
    return program(s, lambda s, inputs: s.vae(inputs))
"#;

const ALONE_READ: &str = r#"
load("./ltx2.poem", "read_diffusion_decoder")
load("./lib/staged.poem", staged = "reads")

def checkpoints(b, s, c):
    held = lambda checkpoint: has("diffusion_decoder.decoder.conv_in.weight") or has("decoder.conv_in.weight")
    return [checkpoint("hf", recognizes = held, extra = lambda b, m: read_diffusion_decoder(staged(b), m.vae))]
"#;

fn alone(dir: &Scratch) -> Program {
    let models = crate::programs::models();
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    files.retain(|(name, _)| name != "alone.poem");
    files.push(("alone.poem".into(), ALONE.into()));
    let source = Source::files(files).expect("the files are held");
    let importers = dir.0.join("importers");
    std::fs::create_dir_all(importers.join("lib")).unwrap();
    for part in ["ltx2.poem", "lib"] {
        let from = models.join("../importers").join(part);
        if from.is_file() {
            std::fs::copy(&from, importers.join(part)).unwrap();
            continue;
        }
        for file in std::fs::read_dir(from).unwrap() {
            let file = file.unwrap();
            std::fs::copy(file.path(), importers.join(part).join(file.file_name())).unwrap();
        }
    }
    let read = importers.join("alone.poem");
    std::fs::write(&read, ALONE_READ).unwrap();
    Program::open_with_importer(&source, "alone.poem", &poem::Args::new(), &read)
        .unwrap_or_else(|e| panic!("{e:#}"))
}

/// The release's weights, each name after `lead`, under its makers' names
/// (`makers`) or its pipeline's, all bf16.
fn release(makers: bool, lead: &str) -> Vec<Held> {
    let mut held: Vec<Held> = Vec::new();
    let mut one = |name: String, shape: &[u64]| {
        held.push((format!("{lead}{name}"), shape.to_vec(), "BF16"));
    };
    let name = |a: &'static str, b: &'static str| if makers { a } else { b };
    for (a, b) in [
        ("mean-of-means", "latents_mean"),
        ("std-of-means", "latents_std"),
    ] {
        match makers {
            true => one(format!("per_channel_statistics.{a}"), &[128]),
            false => one(b.into(), &[128]),
        }
    }
    let mut biased = |name: &str, rows: u64, cols: u64| {
        one(format!("decoder.{name}.weight"), &[rows, cols]);
        one(format!("decoder.{name}.bias"), &[rows]);
    };
    biased("conv_in", 2048, 128);
    biased("conv_in_x_t", 256, 48);
    biased("conv_out", 48, 256);
    biased("shared_adaln.proj", 1792, 384);
    let time = |a, b| format!("t_embedder.{}", name(a, b));
    biased(&time("mlp.0", "timestep_embedder.linear_1"), 384, 256);
    biased(&time("mlp.2", "timestep_embedder.linear_2"), 384, 384);
    for (i, wide) in WIDENED.into_iter().enumerate() {
        biased(&format!("upsamples.{i}.proj"), wide, DIMS[i]);
    }
    let mut blocks = Vec::new();
    for (stage, depth) in DEPTHS.into_iter().enumerate() {
        for n in 0..depth {
            let stem = match stage {
                4 => format!("diff_blocks.{n}"),
                _ => format!("det_stages.{stage}.{n}"),
            };
            blocks.push((stem, DIMS[stage]));
        }
    }
    for (stem, dim) in &blocks {
        let legs = match makers {
            true => vec![("attn.qkv", 3 * dim)],
            false => vec![
                ("attn.to_q", *dim),
                ("attn.to_k", *dim),
                ("attn.to_v", *dim),
            ],
        };
        for (leg, rows) in legs {
            biased(&format!("{stem}.{leg}"), rows, *dim);
        }
        let out = name("attn.proj", "attn.to_out.0");
        biased(&format!("{stem}.{out}"), *dim, *dim);
        if *dim == 256 {
            biased(&format!("{stem}.context_proj"), 256, 256);
        }
    }
    one("decoder.norm_out.weight".into(), &[256]);
    for (stem, dim) in blocks {
        let mut at = |tail: &str, shape: &[u64]| one(format!("decoder.{stem}.{tail}"), shape);
        at("norm1.weight", &[dim]);
        at("norm2.weight", &[dim]);
        at(name("attn.q_norm.weight", "attn.norm_q.weight"), &[64]);
        at(name("attn.k_norm.weight", "attn.norm_k.weight"), &[64]);
        at("mlp.w_gate.weight", &[4 * dim, dim]);
        at("mlp.w_up.weight", &[4 * dim, dim]);
        at("mlp.w_down.weight", &[dim, 4 * dim]);
        if dim == 256 {
            at("scale_shift_table", &[7, dim]);
        }
    }
    held
}

/// Its configuration, a decode of `steps` steps.
fn configured(dir: &std::path::Path, steps: u32) {
    let config = serde_json::json!({"diffusion_decoder": {
        "decoder_num_inference_steps": steps,
        "decoder_model_output_type": "x0",
        "decoder_timestep_scale_multiplier": 1000.0,
    }});
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
}

/// Its makers' files in `dir`: the transformer's, which states a configuration
/// of its own and is read first, and the decoder's, a decode of `steps` steps.
fn filed(dir: &std::path::Path, steps: u32) -> std::path::PathBuf {
    let marks = "model.diffusion_model.patchify_proj.weight".to_string();
    let transformer = [(marks, vec![1, 1], "BF16")];
    let own = r#"{"transformer": {}}"#;
    write_sparse_stating(
        &dir.join("dit.safetensors"),
        &transformer,
        &[("config", own)],
    );
    let states = serde_json::json!({"vae": {
        "decoder": {"timestep_scale_multiplier": 1000.0, "default_num_inference_steps": steps},
        "model_output_type": "x0",
    }});
    let file = dir.join("vae.safetensors");
    write_sparse_stating(
        &file,
        &release(true, ""),
        &[("config", &states.to_string())],
    );
    file
}

/// The planes the test reads, each with its makers' name and its pipeline's.
const PLANES: [(&str, &str, &str); 8] = [
    ("vae.conv_in.w", "conv_in.weight", "conv_in.weight"),
    (
        "vae.stages.1.blocks.5.attn.q_norm.w",
        "det_stages.1.5.attn.q_norm.weight",
        "det_stages.1.5.attn.norm_q.weight",
    ),
    (
        "vae.stages.3.blocks.1.attn.out.w",
        "det_stages.3.1.attn.proj.weight",
        "det_stages.3.1.attn.to_out.0.weight",
    ),
    (
        "vae.blocks.7.mlp.gate",
        "diff_blocks.7.mlp.w_gate.weight",
        "diff_blocks.7.mlp.w_gate.weight",
    ),
    (
        "vae.blocks.7.mlp.up",
        "diff_blocks.7.mlp.w_up.weight",
        "diff_blocks.7.mlp.w_up.weight",
    ),
    ("vae.latents_std", "", ""),
    ("vae.noise_in.w", "conv_in_x_t.weight", "conv_in_x_t.weight"),
    ("vae.out.bias", "conv_out.bias", "conv_out.bias"),
];

#[test]
fn ltx2_s_diffusion_decoder_reads_the_makers_names_and_its_pipeline_s() {
    let value = |i: usize, n: usize| (i.wrapping_mul(2_654_435_761) >> 9) as u8 ^ (n * 17) as u8;
    let legs = ["q", "k", "v"].map(|leg| format!("vae.stages.2.blocks.3.attn.{leg}.w"));
    let mut named: Vec<&str> = PLANES.iter().map(|p| p.0).collect();
    named.extend(legs.iter().map(String::as_str));
    let mut patched = Vec::new();
    let folder = "diffusion_decoder.";
    let layouts = [(true, folder), (false, folder), (true, "")];
    let [makers, pipeline, files] = layouts.map(|(makers, lead)| {
        let dir = Scratch::new("ltx2-diffusion-decoder");
        let release_dir = dir.0.join("release");
        std::fs::create_dir_all(&release_dir).unwrap();
        let file = if lead.is_empty() {
            filed(&release_dir, 1)
        } else {
            let file = release_dir.join("model.safetensors");
            write_sparse(&file, &release(makers, lead));
            configured(&release_dir, 1);
            file
        };
        for (n, (at, a, b)) in PLANES.into_iter().enumerate() {
            let name = match (at, makers) {
                ("vae.latents_std", true) => "per_channel_statistics.std-of-means".into(),
                ("vae.latents_std", false) => "latents_std".into(),
                (_, true) => format!("decoder.{a}"),
                (_, false) => format!("decoder.{b}"),
            };
            seed(&file, &format!("{lead}{name}"), |i| value(i, n));
        }
        // The legs' rows one after another: q's, k's, v's.
        let leg = 512 * 512 * 2;
        let stem = format!("{lead}decoder.det_stages.2.3.attn");
        match makers {
            true => seed(&file, &format!("{stem}.qkv.weight"), |i| value(i, 40)),
            false => {
                for (n, name) in ["to_q", "to_k", "to_v"].into_iter().enumerate() {
                    let name = format!("{stem}.{name}.weight");
                    seed(&file, &name, |i| value(n * leg + i, 40));
                }
            }
        }
        patched = ["conv_in_x_t.weight", "conv_out.bias"]
            .map(|name| bytes(&file, &format!("{lead}decoder.{name}")))
            .to_vec();
        imported_of(alone(&dir), poem::Dtype::Bf16, &release_dir, &named)
    });
    for at in &named {
        let read = plane(&makers, at);
        assert!(read.iter().any(|&b| b != 0), "`{at}` holds zeros");
        for other in [&pipeline, &files] {
            assert!(
                read == plane(other, at),
                "`{at}` differs between the layouts"
            );
        }
    }
    // (a channel's 16 pixels: ours `4 y + x`, the release's `4 x + y`)
    let theirs = |ours: usize| ours / 16 * 16 + ours % 4 * 4 + ours % 16 / 4;
    let column = |held: &[u8], at: usize| [held[2 * at], held[2 * at + 1]];
    for i in 0..48 {
        assert_eq!(
            column(plane(&makers, "vae.out.bias"), i),
            column(&patched[1], theirs(i)),
            "pixel {i} of `vae.out.bias`"
        );
        assert_eq!(
            column(plane(&makers, "vae.noise_in.w"), 48 * 255 + i),
            column(&patched[0], 48 * 255 + theirs(i)),
            "pixel {i} of `vae.noise_in.w`"
        );
    }
}

/// The frames repeated past its last come with the clip: a step that made
/// them would write past the rows a plan carves for the clip fed.
#[test]
fn ltx2_s_diffusion_decoder_makes_no_more_rows_than_its_plan_carves() {
    let program = alone(&Scratch::new("ltx2-diffusion-rows"));
    for platform in [Platform::Cuda, Platform::Vulkan, Platform::Wgpu] {
        let trace = (program.trace("alone", platform, &poem::star::Knobs::default()))
            .unwrap_or_else(|e| panic!("{e:#}"));
        // Its least clip, a small one and the default's.
        for clip in [[3, 1, 1], [7, 10, 16], [18, 16, 24]] {
            let rows = clip.iter().product::<u32>();
            let budgets =
                Budgets::of(Budget::new(1, 16)).with_voxels(VoxelLadder::new(rows * 512, 1));
            compile_axes(&trace, &budgets, &DeviceProfile::default())
                .unwrap_or_else(|why| panic!("{platform:?}: {why}"));
            let mut held: BTreeMap<u32, [u32; 3]> = BTreeMap::new();
            for (at, decl) in (0..).zip(&trace.values) {
                if decl.def == Def::Input(RuntimeInput::Grid) {
                    held.insert(at, clip);
                }
            }
            let mut made = 0;
            for node in &trace.nodes {
                let Operation::Conv(Conv::Grid { grid, rule, y }) = &node.op else {
                    continue;
                };
                let from = held[&grid.0];
                assert!(rule.admits(from), "{platform:?}: {rule:?} of {from:?}");
                let to = (rule.out_extent(from)).unwrap_or_else(|| panic!("{rule:?} of {from:?}"));
                held.insert(y.0, to);
                made += 1;
            }
            assert!(made > 10, "{made} grids made");
        }
    }
}

/// Element `i` of a tensor `n` of the time's layers: a bf16 small and its own.
fn small(n: usize, i: usize) -> u16 {
    let x = ((i * 7919 + n * 104_729) % 1009) as f32 / 1009.0 - 0.5;
    (((x * 0.25).to_bits()) >> 16) as u16
}

#[test]
fn ltx2_s_diffusion_decoder_holds_its_one_step_s_rows() {
    let dir = Scratch::new("ltx2-diffusion-step");
    let release_dir = dir.0.join("release");
    std::fs::create_dir_all(&release_dir).unwrap();
    let file = release_dir.join("model.safetensors");
    write_sparse(&file, &release(false, "diffusion_decoder."));
    configured(&release_dir, 1);
    let layers = [
        "t_embedder.timestep_embedder.linear_1",
        "t_embedder.timestep_embedder.linear_2",
        "shared_adaln.proj",
    ];
    let mut names: Vec<String> = (layers.iter())
        .flat_map(|l| [format!("{l}.weight"), format!("{l}.bias")])
        .collect();
    names.push("diff_blocks.5.scale_shift_table".into());
    for (n, name) in names.iter().enumerate() {
        seed(&file, &format!("diffusion_decoder.decoder.{name}"), |b| {
            small(n, b / 2).to_le_bytes()[b % 2]
        });
    }
    let planes = [
        "vae.blocks.5.moved1.scale",
        "vae.blocks.5.moved1.shift",
        "vae.blocks.5.moved2.scale",
        "vae.blocks.5.moved2.shift",
    ];
    let sink = imported_of(alone(&dir), poem::Dtype::Bf16, &release_dir, &planes);

    let held = |n: usize, i: usize| f64::from(f32::from_bits(u32::from(small(n, i)) << 16));
    let layer = |n: usize, rows: usize, x: &[f64]| -> Vec<f64> {
        (0..rows)
            .map(|r| {
                let row = x.iter().enumerate();
                row.map(|(c, v)| held(2 * n, r * x.len() + c) * v)
                    .sum::<f64>()
                    + held(2 * n + 1, r)
            })
            .collect()
    };
    let silu =
        |x: Vec<f64>| -> Vec<f64> { x.into_iter().map(|x| x / (1.0 + (-x).exp())).collect() };
    let angles: Vec<f64> = (0..128)
        .map(|i| 1000.0 * 10000f64.powf(-f64::from(i) / 128.0))
        .collect();
    let time: Vec<f64> = (angles.iter().map(|a| a.cos()))
        .chain(angles.iter().map(|a| a.sin()))
        .collect();
    let rows = layer(
        2,
        7 * 256,
        &silu(layer(1, 384, &silu(layer(0, 384, &time)))),
    );
    for (plane_at, (part, past)) in planes.iter().zip([(0, 1.0), (1, 0.0), (3, 1.0), (4, 0.0)]) {
        let got: Vec<f32> = (plane(&sink, plane_at).as_chunks::<4>().0.iter())
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(got.len(), 256);
        for (c, got) in got.iter().enumerate() {
            let want = rows[part * 256 + c] + held(6, part * 256 + c) + past;
            assert!(
                (f64::from(*got) - want).abs() < 1e-5,
                "`{plane_at}` {c}: {got} for {want}"
            );
        }
    }

    configured(&release_dir, 4);
    let files_dir = dir.0.join("files");
    std::fs::create_dir_all(&files_dir).unwrap();
    filed(&files_dir, 4);
    let program = alone(&dir);
    for (held, key) in [
        (&release_dir, "decoder_num_inference_steps"),
        (&files_dir, "default_num_inference_steps"),
    ] {
        let source = checkpoint::file::snapshot::open(held).unwrap();
        let knobs = poem::star::Knobs::default();
        let refused = program.import(&source, poem::Platform::Cuda, &knobs);
        let why = refused.err().map(|e| format!("{e}")).unwrap_or_default();
        assert!(
            why.contains(&format!("{key}` is 4")),
            "a decode of four steps is refused by name: {why}"
        );
    }
}
