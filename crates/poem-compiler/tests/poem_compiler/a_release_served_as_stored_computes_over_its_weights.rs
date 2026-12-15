//! A release stored f32 or f16, served as it is stored
//! (`Deployment::of_program`, as `[model] spec` serves a checkpoint nobody
//! imported): its weights are held at the dtype the deployment computes in,
//! read over at load as a weight stating its own dtype is, not served wide
//! beside bf16 activations.
//! The kernels compute at one float dtype, and a plan that mixes the two
//! answers what the product reads of the wide bytes — on CUDA, NaN.
//!
//! A checkpoint whose weights a release quantizes (MLX's affine codes,
//! NVFP4, block FP8) is served as stored still: those the products read as
//! stored, and `a_program_tells_the_precisions_its_checkpoint_stores`
//! gates them.

use poem::Platform;
use poem_compiler::catalog::Deployment;

use crate::equivalence::encoders::{Bert, bert_checkpoint};
use crate::equivalence::{Scratch, models};

/// bge-small-en-v1.5, and MPNet's relative bias beside it.
const BGE_SMALL: Bert = Bert {
    vocab: 30522,
    hidden: 384,
    layers: 12,
    heads: 12,
    inter: 1536,
    max_pos: 512,
    rel_buckets: None,
};

const MPNET_BASE: Bert = Bert {
    vocab: 30527,
    hidden: 768,
    inter: 3072,
    max_pos: 514,
    rel_buckets: Some(32),
    ..BGE_SMALL
};

fn program(entry: &str) -> poem::star::Program {
    poem::star::Program::open(&poem::star::Source::dir(models()), entry)
        .unwrap_or_else(|e| panic!("`{entry}` opens: {e}"))
}

/// Every weight of `entry` served over an f32 release of dimensions `c`, by
/// the dtype its plan holds it at.
fn served_as_stored(entry: &str, c: &Bert, stored: &'static str) -> Vec<(String, poem::Dtype)> {
    let dir = Scratch::new("stored-wide");
    let src = bert_checkpoint(dir.path(), c, stored, false);
    let served = Deployment::of_program(program(entry), "default", &src, None, None, 1, 1)
        .unwrap_or_else(|e| panic!("`{entry}` serves its f32 release: {e}"));
    served
        .trace(Platform::Cuda)
        .params
        .iter()
        .map(|p| (p.name.clone(), p.dtype))
        .collect()
}

#[test]
fn a_release_served_as_stored_computes_over_its_weights() {
    for (entry, c, stored) in [
        ("bge_small_en_v1p5.poem", BGE_SMALL, "F32"),
        ("bge_small_en_v1p5.poem", BGE_SMALL, "F16"),
        ("all_mpnet_base_v2.poem", MPNET_BASE, "F32"),
    ] {
        let held = served_as_stored(entry, &c, stored);
        assert!(!held.is_empty(), "`{entry}` traces no weight");
        let wide: Vec<&(String, poem::Dtype)> = held
            .iter()
            .filter(|(_, dtype)| matches!(dtype, poem::Dtype::F32 | poem::Dtype::F16))
            .collect();
        assert!(
            wide.is_empty(),
            "`{entry}` served as a {stored} release stores it holds {} of its {} weights wider \
             than it computes, which the products read at their own width: {:?}",
            wide.len(),
            held.len(),
            &wide[..wide.len().min(4)]
        );
    }
}
