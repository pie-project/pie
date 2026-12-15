//! TimesFM 2.0 and 2.5: every older `timesfm2` deployment served by its
//! size's program.

use super::{Negatives, Passed, every_deployment, negatives};
use crate::equivalence::vision_encoders::timesfm2::{
    Timesfm, timesfm_checkpoint, timesfm_checkpoint_with,
};

const SIZES: [(&str, &str, Timesfm); 3] = [
    (
        "timesfm-2.0-500m",
        "timesfm_2p0_500m.poem",
        Timesfm {
            layers: 50,
            hidden: 1280,
            head_dim: 80,
            inter: 1280,
            patch_len: 32,
            horizon_len: 128,
            quantiles: 10,
            quantile_horizon_len: 0,
            freq_size: 3,
        },
    ),
    (
        "timesfm-2.5-200m",
        "timesfm_2p5_200m.poem",
        Timesfm {
            layers: 20,
            hidden: 1280,
            head_dim: 80,
            inter: 1280,
            patch_len: 32,
            horizon_len: 128,
            quantiles: 10,
            quantile_horizon_len: 1024,
            freq_size: 0,
        },
    ),
    (
        "timesfm2-mini",
        "timesfm2_mini.poem",
        Timesfm {
            layers: 2,
            hidden: 256,
            head_dim: 64,
            inter: 256,
            patch_len: 32,
            horizon_len: 32,
            quantiles: 10,
            quantile_horizon_len: 64,
            freq_size: 0,
        },
    ),
];

fn dims(id: &str) -> Timesfm {
    SIZES
        .iter()
        .find(|s| s.0 == id)
        .unwrap_or_else(|| panic!("no TimesFM `{id}`"))
        .2
}

#[test]
fn every_older_timesfm2_deployment_is_served_by_its_size_s_program() {
    let entries: Vec<(&str, &str)> = SIZES.iter().map(|s| (s.0, s.1)).collect();
    let passed = every_deployment("timesfm2", &entries, |id, dir, stored| {
        timesfm_checkpoint(dir, &dims(id), stored)
    });
    // Two released sizes at bf16 and u8g64, and the miniature at bf16.
    assert_eq!(
        passed,
        Passed {
            gate: 5,
            by_target: 5,
            as_stored: 3,
        }
    );
}

#[test]
fn a_timesfm2_program_holds_the_family_s_negatives() {
    for (id, entry, other, tensor) in [
        (
            "timesfm-2.0-500m",
            "timesfm_2p0_500m.poem",
            "timesfm_2p5_200m.poem",
            "decoder.layers.7.mlp.gate_proj.weight",
        ),
        (
            "timesfm-2.5-200m",
            "timesfm_2p5_200m.poem",
            "timesfm_2p0_500m.poem",
            "stacked_xf.7.ff0.weight",
        ),
    ] {
        let c = dims(id);
        let (bf16, quantized) = (format!("{id}-bf16-kv-bf16"), format!("{id}-u8g64-kv-bf16"));
        negatives(&Negatives {
            entry,
            other,
            bf16: &bf16,
            quantized: &quantized,
            fixture: &|dir, stored, edit| timesfm_checkpoint_with(dir, &c, stored, edit),
            tensor,
            misshapen: &[1280, 640],
            // The older package refuses no dimensions.
            refused: None,
        });
    }
}
