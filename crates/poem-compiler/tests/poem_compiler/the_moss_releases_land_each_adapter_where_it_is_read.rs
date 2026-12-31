//! OpenMOSS's speech releases as published: an audio encoder, what brings
//! its rows to the trunk's width, and a Qwen 3 of its own prefix. Imported,
//! the whole release is read, and each adapter lands where its rows are:
//! the last layer's first, then the three layers' the trunk adds in turn.

use crate::release_values::{Held, Scratch, bytes, imported_of_parts, plane, seed, write_sparse};

/// A release's tensors: its header's names and shapes, all bf16.
struct Release(Vec<Held>);

impl Release {
    fn put(&mut self, name: String, shape: &[u64]) {
        self.0.push((name, shape.to_vec(), "BF16"));
    }

    fn biased(&mut self, stem: &str, shape: &[u64]) {
        self.put(format!("{stem}.weight"), shape);
        self.put(format!("{stem}.bias"), &shape[..1]);
    }

    /// `layers` of Whisper's encoder layers, its keys' projection biased or not.
    fn encoder(&mut self, at: &str, layers: u64, width: u64, k_bias: bool) {
        for l in 0..layers {
            let n = |leaf: &str| format!("{at}layers.{l}.{leaf}");
            for leaf in ["q_proj", "v_proj", "out_proj"] {
                self.biased(&n(&format!("self_attn.{leaf}")), &[width, width]);
            }
            if k_bias {
                self.biased(&n("self_attn.k_proj"), &[width, width]);
            } else {
                self.put(n("self_attn.k_proj.weight"), &[width, width]);
            }
            self.biased(&n("fc1"), &[4 * width, width]);
            self.biased(&n("fc2"), &[width, 4 * width]);
            self.biased(&n("self_attn_layer_norm"), &[width]);
            self.biased(&n("final_layer_norm"), &[width]);
        }
    }

    /// The three strided convolutions, `stems` their names.
    fn convolutions(&mut self, stems: [&str; 3]) {
        for (stem, bands) in stems.iter().zip([1, 480, 480]) {
            self.biased(stem, &[480, bands, 3, 3]);
        }
    }

    fn gated(&mut self, stem: &str, from: u64, to: u64) {
        self.put(format!("{stem}.gate_proj.weight"), &[8192, from]);
        self.put(format!("{stem}.up_proj.weight"), &[8192, from]);
        self.put(format!("{stem}.down_proj.weight"), &[to, 8192]);
    }

    /// The first layer of a Qwen 3 `hidden` wide, its table and last norm.
    fn trunk(&mut self, at: &str, hidden: u64, q: u64, inter: u64) {
        self.put(format!("{at}embed_tokens.weight"), &[151_936, hidden]);
        self.put(format!("{at}norm.weight"), &[hidden]);
        let n = |leaf: &str| format!("{at}layers.0.{leaf}.weight");
        self.put(n("input_layernorm"), &[hidden]);
        self.put(n("post_attention_layernorm"), &[hidden]);
        self.put(n("self_attn.q_proj"), &[q, hidden]);
        self.put(n("self_attn.k_proj"), &[1024, hidden]);
        self.put(n("self_attn.v_proj"), &[1024, hidden]);
        self.put(n("self_attn.o_proj"), &[hidden, q]);
        self.put(n("self_attn.q_norm"), &[128]);
        self.put(n("self_attn.k_norm"), &[128]);
        self.put(n("mlp.gate_proj"), &[inter, hidden]);
        self.put(n("mlp.up_proj"), &[inter, hidden]);
        self.put(n("mlp.down_proj"), &[hidden, inter]);
    }
}

/// `entry`'s import of `release` with its optional `parts`, one trunk layer
/// deep: each pair's tensors, one after the other, land as its plane, byte
/// for byte, every tensor's bytes its own.
fn lands(entry: &str, parts: &[&str], release: Release, pairs: &[(&[&str], &str)]) {
    let dir = Scratch::new("moss-release");
    let file = dir.0.join("model.safetensors");
    write_sparse(&file, &release.0);
    let names = pairs.iter().flat_map(|(names, _)| *names);
    for (i, name) in names.enumerate() {
        seed(&file, name, |b| (b * 7 + b / 251 * 17 + 31 * i) as u8);
    }
    let planes: Vec<&str> = pairs.iter().map(|(_, plane)| *plane).collect();
    let program = crate::programs::program(entry);
    let sink = imported_of_parts(program, poem::Dtype::Bf16, parts, &dir.0, &planes);
    for (names, landed) in pairs {
        let held: Vec<u8> = names.iter().flat_map(|name| bytes(&file, name)).collect();
        assert!(
            plane(&sink, landed) == held,
            "{entry}: {names:?} in `{landed}`"
        );
    }
}

#[test]
fn moss_transcribe_s_adapter_lands_before_its_trunk() {
    let mut r = Release(Vec::new());
    let tower = "model.audio_model.";
    r.convolutions(
        [1, 2, 3]
            .map(|i| format!("{tower}conv2d{i}"))
            .each_ref()
            .map(|s| &**s),
    );
    r.put(format!("{tower}conv_out.weight"), &[1280, 7680]);
    r.encoder(tower, 32, 1280, true);
    r.biased(&format!("{tower}ln_post"), &[1280]);
    r.biased(&format!("{tower}proj1"), &[1280, 1280]);
    r.biased(&format!("{tower}proj2"), &[2048, 1280]);
    r.gated("model.audio_adapter", 2048, 2048);
    r.trunk("model.language_model.", 2048, 2048, 6144);
    let adapter = "model.audio_adapter.down_proj.weight";
    lands(
        "moss_transcribe(layers=1)",
        &[],
        r,
        &[(&[adapter], "text.inlet.adapter.down")],
    );
}

#[test]
fn moss_transcribe_diarize_s_adaptor_lands_before_its_trunk() {
    let mut r = Release(Vec::new());
    let tower = "model.whisper_encoder.";
    r.biased(&format!("{tower}conv1"), &[1024, 80, 3]);
    r.biased(&format!("{tower}conv2"), &[1024, 1024, 3]);
    r.put(format!("{tower}embed_positions.weight"), &[1500, 1024]);
    r.encoder(tower, 24, 1024, false);
    r.biased(&format!("{tower}layer_norm"), &[1024]);
    r.biased("model.vq_adaptor.layers.0", &[1024, 4096]);
    r.biased("model.vq_adaptor.layers.2", &[1024, 1024]);
    r.biased("model.vq_adaptor.layers.3", &[1024]);
    r.trunk("model.language_model.", 1024, 2048, 3072);
    let adaptor = "model.vq_adaptor.layers.2.weight";
    lands(
        "moss_transcribe_diarize(layers=1)",
        &[],
        r,
        &[(&[adaptor], "text.inlet.fc2.w")],
    );
}

#[test]
fn moss_audio_s_adapters_land_in_the_order_its_trunk_adds_them() {
    let mut r = Release(Vec::new());
    let tower = "audio_encoder.";
    r.convolutions([
        "audio_encoder.conv1",
        "audio_encoder.conv2",
        "audio_encoder.conv3",
    ]);
    r.biased(&format!("{tower}stem_proj"), &[1280, 7680]);
    r.encoder(tower, 32, 1280, false);
    r.biased(&format!("{tower}layer_norm"), &[1280]);
    r.gated("audio_adapter", 1280, 2560);
    for i in 0..3 {
        r.gated(&format!("deepstack_audio_merger_list.{i}"), 1280, 2560);
    }
    r.trunk("language_model.", 2560, 4096, 9728);
    r.put("lm_head.weight".into(), &[151_936, 2560]);
    lands(
        "moss_audio(layers=1)",
        &["audio"],
        r,
        &[
            // A gate and its up are laid as one, the gate's rows first.
            (
                &[
                    "audio_adapter.gate_proj.weight",
                    "audio_adapter.up_proj.weight",
                ],
                "text.inlet.adapters.0.gate_up",
            ),
            (
                &[
                    "deepstack_audio_merger_list.0.gate_proj.weight",
                    "deepstack_audio_merger_list.0.up_proj.weight",
                ],
                "text.inlet.adapters.1.gate_up",
            ),
            (
                &[
                    "deepstack_audio_merger_list.2.gate_proj.weight",
                    "deepstack_audio_merger_list.2.up_proj.weight",
                ],
                "text.inlet.adapters.3.gate_up",
            ),
            (
                &["deepstack_audio_merger_list.2.down_proj.weight"],
                "text.inlet.adapters.3.down",
            ),
        ],
    );
}
