//! The Haru family's closure: every older deployment of the `haru`
//! package is served by the program of its size, gated weight by weight
//! (`gate`), imported to its one dtype as its target (`gate_by_target`),
//! the bf16 ones served as the fixture stores them (`gate_as_stored`); the
//! text-only ones with each layer's adapter, the audio ones with the audio
//! part (`head` and `codec`) and without it.

use crate::equivalence::altered::altered_gate;
use crate::equivalence::haru::{HARU_4B, HARU_4B_MINI, haru_checkpoint};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

const MINI: &str = "haru_4b_mini.poem";

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let mut gated = (0, 0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "haru"))
    {
        let (entry, c) = match d.model.id.as_str() {
            "haru-4b" => ("haru_4b.poem", HARU_4B),
            "haru-4b-mini" => (MINI, HARU_4B_MINI),
            id => panic!("`{}`: no program serves `{id}`", d.name),
        };
        let dir = Scratch::new("haru");
        let src = haru_checkpoint(dir.path(), &c, |_| {});
        let alike = gate(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        gated.0 += 1;
        let alike =
            gate_by_target(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        gated.1 += 1;
        if d.deploy.weights[0].dtype == poem::Dtype::Bf16 {
            let alike =
                gate_as_stored(&d.name, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            gated.2 += 1;
        }
    }
    // The older package's six deployments; the four bf16 ones as stored.
    assert_eq!(gated, (6, 6, 4));
}

#[test]
fn a_width_other_than_the_release_s_is_caught() {
    let why = altered_gate("haru-4b-mini-bf16-kv-bf16", MINI, |text| {
        text.replace("inter = 4096", "inter = 2048")
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn a_codec_of_other_stages_is_caught() {
    let why = altered_gate("haru-4b-mini-audio-bf16-kv-bf16", MINI, |text| {
        text.replace("dec_depths = [2, 1, 1]", "dec_depths = [1, 1, 1]")
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn four_bit_codes_on_the_table_are_caught() {
    let why = gate_with("haru-4b-mini-u4g64-kv-bf16", MINI, None, None, |knobs| {
        for p in knobs.precisions.values_mut() {
            p.dtype = poem::Dtype::U4g64;
        }
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn the_audio_part_served_where_the_older_one_was_not_is_caught() {
    let why = gate_with("haru-4b-mini-bf16-kv-bf16", MINI, None, None, |knobs| {
        knobs.parts = Some(["audio".to_string()].into());
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn a_checkpoint_stored_at_other_extents_is_caught() {
    for (name, shape) in [
        ("lm.layers.0.linear_attn.in_proj_z.weight", vec![2048, 2560]),
        ("codec.decoder.up.0.weight", vec![128, 256, 4]),
    ] {
        let dir = Scratch::new("haru-misshapen");
        let src = haru_checkpoint(dir.path(), &HARU_4B_MINI, |tensors| {
            tensors.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = gate("haru-4b-mini-audio-bf16-kv-bf16", MINI, Some(&src), None).expect_err(name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}
