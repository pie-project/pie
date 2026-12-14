//! SigLIP 2 and SigLIP: every older `siglip2` deployment served by its
//! size's program.

use super::{Negatives, Passed, every_deployment, negatives};
use crate::equivalence::vision_encoders::clip::Tower;
use crate::equivalence::vision_encoders::siglip2::{
    Siglip, siglip_checkpoint, siglip_checkpoint_with,
};

const fn tower(layers: u64, hidden: u64, inter: u64) -> Tower {
    Tower {
        layers,
        hidden,
        inter,
    }
}

const SO400M: Tower = tower(27, 1152, 4304);

const SIZES: [(&str, &str, Siglip); 4] = [
    (
        "siglip2-so400m-patch14-384",
        "siglip2_so400m_patch14_384.poem",
        siglip(256_000, SO400M, SO400M, 14, 27, 1152),
    ),
    (
        "siglip2-base-patch16-224",
        "siglip2_base_patch16_224.poem",
        siglip(
            256_000,
            tower(12, 768, 3072),
            tower(12, 768, 3072),
            16,
            14,
            768,
        ),
    ),
    (
        "siglip-so400m-patch14-384",
        "siglip_so400m_patch14_384.poem",
        siglip(32_000, SO400M, SO400M, 14, 27, 1152),
    ),
    (
        "siglip2-mini",
        "siglip2_mini.poem",
        siglip(4096, tower(2, 256, 512), tower(2, 256, 512), 16, 8, 256),
    ),
];

const fn siglip(
    vocab: u64,
    text: Tower,
    vision: Tower,
    patch: u64,
    grid_side: u64,
    proj_dim: u64,
) -> Siglip {
    Siglip {
        vocab,
        text,
        vision,
        patch,
        grid_side,
        max_pos: 64,
        proj_dim,
    }
}

fn dims(id: &str) -> Siglip {
    SIZES
        .iter()
        .find(|s| s.0 == id)
        .unwrap_or_else(|| panic!("no SigLIP `{id}`"))
        .2
}

#[test]
fn every_older_siglip2_deployment_is_served_by_its_size_s_program() {
    let entries: Vec<(&str, &str)> = SIZES.iter().map(|s| (s.0, s.1)).collect();
    let passed = every_deployment("siglip2", &entries, |id, dir, stored| {
        siglip_checkpoint(dir, &dims(id), stored)
    });
    // Three released sizes at bf16 and u8g64, and the miniature at bf16.
    assert_eq!(
        passed,
        Passed {
            gate: 7,
            by_target: 7,
            as_stored: 4,
        }
    );
}

#[test]
fn a_siglip2_program_holds_the_family_s_negatives() {
    // So400m: its MLPs' width no multiple of 64, computed as they are.
    let c = dims("siglip2-so400m-patch14-384");
    negatives(&Negatives {
        entry: "siglip2_so400m_patch14_384.poem",
        other: "siglip_so400m_patch14_384.poem",
        bf16: "siglip2-so400m-patch14-384-bf16-kv-bf16",
        quantized: "siglip2-so400m-patch14-384-u8g64-kv-bf16",
        fixture: &|dir, stored, edit| siglip_checkpoint_with(dir, &c, stored, edit),
        tensor: "vision_model.encoder.layers.4.self_attn.q_proj.weight",
        misshapen: &[1152, 576],
        refused: Some(("v_head_dim = 72", "v_head_dim = 64", "v_heads * v_head_dim")),
    });
}
