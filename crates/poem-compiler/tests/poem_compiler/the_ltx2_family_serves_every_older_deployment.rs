//! The LTX-2 family's closure: every older deployment of the `ltx2`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and, for a single-dtype one, imported to its one dtype as its
//! target (`gate_by_target`), each over a fixture of its bf16 release (a
//! diffusers pipeline), which the bf16 deployments serve as stored
//! (`gate_as_stored`).
//!
//! One intended divergence: the older package states a ChatML template and
//! Qwen's `<|im_end|>` and `<|endoftext|>`, which Gemma 4, the encoder it
//! runs, has no tokens for. The program states Gemma 4's tokenizer (google/
//! gemma-4-12B-it's `tokenizer.json`), over a prompt in no turn, as
//! diffusers' `LTX2Pipeline` encodes it. Unconfirmed: LTX-2.5's own
//! `tokenizer.json` is gated and was not read; whether the program should
//! state `<bos>` as its `bos` depends on that file's `post_processor`.

use crate::equivalence::diffusion::{
    Faults, bf16_twin, each_fault_is_caught, ltx2_release, serve_every,
};

/// Each size's model id and the entry serving it.
const MOVED: &[(&str, &str)] = &[("ltx25", "ltx25.poem"), ("ltx25-mini", "ltx25_mini.poem")];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let served = serve_every("ltx2", MOVED, |d, dir| {
        Some(ltx2_release(&bf16_twin(d)).write(dir))
    });
    assert_eq!(served, (3, 3, 2));
}

#[test]
fn each_minimum_fault_is_caught() {
    each_fault_is_caught(&Faults {
        bf16: ("ltx25-mini-bf16-kv-bf16", "ltx25_mini.poem"),
        other_size: "ltx25-bf16-kv-bf16",
        u4: Some(("ltx25-u4g64-kv-bf16", "ltx25.poem", "ltx25-bf16-kv-bf16")),
        release: ltx2_release,
        weight: "dit.transformer_blocks.0.attn1.to_q.weight",
    });
}
