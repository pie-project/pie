//! Mistral 5's miniature, its routed experts MXFP4 as the release stores
//! them, served on the device: Gated DeltaProduct blocks (three updates a
//! row), sparse NoPE attention over its indexer's picks, dense and routed
//! feed-forwards. Two lanes prefilled and decoded together answer each
//! step as a fresh prefill of its prefix does; a prompt prefilled in two
//! fires answers as one (its indexer keeping every key, so no pick a
//! rounding turns stands between the two); and a lane resuming a prefix another lane wrote
//! (its kv pages shared, its state forked at the prefix's page boundary,
//! as a prefix cache hit resumes) answers as the whole prompt.
//!
//! Its products buffer as a gated delta rule of one update does: a
//! speculative lane buffers its drafts, keeps a prefix of them as it goes
//! on (a run replaying the kept ones ahead of its own rows, then a decode
//! step folding the rows it carries), and answers as a fresh prefill of
//! what it kept; and a lane forked from another's prefix, each branch
//! buffering and committing rows of its own in one fire, answers as a
//! fresh prefill of its own branch.

use engine::chunk::SlotRole;
use poem::Dtype;
use poem_ir::{Operation, Ssm};

use crate::common::miniature::{self, CONTEXT, PAGE, drift, finite, seat};

/// Six blocks (`M-`, `M-`, `M`, `*E`, `ME`, `ME`) at a narrow width, the
/// indexer keeping 8 keys so a prompt is sparse.
const ENTRY: &str = "mistral5(experts=16,gdp_heads=4,heads=4,hidden=256,index_heads=2,\
                     index_top_k=8,inter=512,latent=256,layers=6,moe_inter=256,\
                     shared_inter=256,size=nano).poem";
/// The same blocks, the indexer keeping every key of a prompt. A fire of
/// sixteen rows or fewer runs its dense products on another kernel than a
/// wider one, and the two round apart: enough to turn a sparse pick whose
/// score stands that near the next key's.
const DENSE: &str = "mistral5(experts=16,gdp_heads=4,heads=4,hidden=256,index_heads=2,\
                     index_top_k=64,inter=512,latent=256,layers=6,moe_inter=256,\
                     shared_inter=256,size=nano).poem";
/// Bf16 compute over picks (experts, keys) a rounding can turn.
const TOLERANCE: f32 = 0.1;

/// On the bare defaults (no branches, skinny products anchored) the
/// miniature answers as its ops do with no kernel of the catalog: its
/// shared expert's anchor once left a bf16 + bf16 residual sum written to
/// the F32 stream bare, and a bf16 kernel took it.
#[test]
fn a_mistral5_miniature_on_the_defaults_answers_as_its_ops_do() {
    if !crate::common::require_device() {
        return;
    }
    let trace = miniature::traced(
        "mistral5.poem",
        ENTRY,
        &[],
        poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16),
    );
    let answer = |tag: &str, no_kernels: bool| {
        let knobs = backend_cuda::Knobs {
            chip: Some(backend_cuda::chip::profile("")),
            no_kernels,
            ..backend_cuda::Knobs::default()
        };
        let (mut shell, _scratch) = miniature::load_with(&trace, tag, 1, knobs);
        shell.open(0).expect("the slot opens");
        let prompt: Vec<u32> = (0..13).map(|t| (t * 11 + 5) % 1000).collect();
        miniature::fire(&mut shell, &trace, &[(0, &prompt)]).remove(0)
    };
    let fused = answer("mistral5-defaults", false);
    let ops = answer("mistral5-ops", true);
    let d = drift(&fused, &ops);
    eprintln!("defaults against its ops: drift {d}");
    assert!(d <= TOLERANCE, "the defaults answer {d} away from the ops");
}

#[test]
fn a_mistral5_miniature_decodes_as_it_prefills() {
    if !crate::common::require_device() {
        return;
    }
    let trace = miniature::traced(
        "mistral5.poem",
        ENTRY,
        &[],
        poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16),
    );
    assert!(
        trace.params.iter().any(|param| param.dtype == Dtype::Mxfp4),
        "the routed experts are MXFP4"
    );
    assert!(
        trace.nodes.iter().any(|node| matches!(
            node.op,
            Operation::Ssm(Ssm::GatedDelta { householder: 3, .. })
        )),
        "the recurrences are products of three updates"
    );
    let (mut shell, _scratch) = miniature::load(&trace, "mistral5", 4);
    let facts = shell.chunk_facts().expect("the chunk facts");
    assert!(
        facts
            .shapes
            .iter()
            .any(|shape| shape.role == SlotRole::RsBuffer),
        "a load of products lays no rs buffer"
    );
    assert!(
        shell.rs_snapshots() > 0,
        "a load of products lands no snapshots"
    );

    let a: Vec<u32> = (0..37).map(|t| (t * 7 + 3) % 1000).collect();
    let b: Vec<u32> = (0..13).map(|t| (t * 11 + 5) % 1000).collect();
    let worst = miniature::decodes_as_it_prefills(&mut shell, &trace, [&a, &b], 4, 2, TOLERANCE);
    eprintln!("decode against prefill: worst drift {worst}");

    // A prompt in two fires (a chunked prefill) answers as one.
    {
        let dense = miniature::traced(
            "mistral5.poem",
            DENSE,
            &[],
            poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16),
        );
        let (mut whole_keys, _scratch) = miniature::load(&dense, "mistral5-dense", 4);
        whole_keys.open(0).expect("the slot opens");
        miniature::fire(&mut whole_keys, &dense, &[(0, &a[..21])]);
        let chunked = miniature::fire(&mut whole_keys, &dense, &[(0, &a[21..])]);
        whole_keys.open(1).expect("the slot opens");
        let whole = miniature::fire(&mut whole_keys, &dense, &[(1, &a)]);
        let d = drift(&chunked[0], &whole[0]);
        eprintln!("chunked prefill against whole: drift {d}");
        assert!(
            d <= TOLERANCE,
            "a prompt in two fires answers {d} away from one"
        );
        // Its branches step a few rows at a time against whole prefills, so
        // they keep every key too.
        miniature::forks(&mut whole_keys, &dense, TOLERANCE);
    }

    // A prefix of two pages written by slot 0; slot 1 resumes it from a
    // fork of slot 0's state at its end and its pages, beside slot 0
    // going on past it, both in one fire; slots 2 and 3 prefill each whole.
    let per = CONTEXT / PAGE;
    let pages = |slot: u32| -> Vec<u32> { (slot * per..(slot + 1) * per).collect() };
    let prefix: Vec<u32> = (0..2 * PAGE).map(|t| (t * 13 + 1) % 1000).collect();
    let tails: [Vec<u32>; 2] = [
        (0..9).map(|t| (t * 17 + 2) % 1000).collect(),
        (0..11).map(|t| (t * 19 + 4) % 1000).collect(),
    ];
    for slot in 0..4 {
        shell.open(slot).expect("the slot opens");
    }
    let own = [pages(0), pages(1), pages(2), pages(3)];
    shell
        .fire_media(&[seat(&trace, 0, &own[0], 0, &prefix)], &[], &[])
        .expect("the prefix fires");
    shell.fork_state(0, 1).expect("the state forks");
    let shared: Vec<u32> = own[0][..2].iter().chain(&own[1][2..]).copied().collect();
    let resumed = shell
        .fire_media(
            &[
                seat(&trace, 0, &own[0], prefix.len() as u32, &tails[0]),
                seat(&trace, 1, &shared, prefix.len() as u32, &tails[1]),
            ],
            &[],
            &[],
        )
        .expect("the resumed lanes fire");
    finite(&resumed);
    for (lane, tail) in tails.iter().enumerate() {
        let mut full = prefix.clone();
        full.extend_from_slice(tail);
        let slot = 2 + lane as u32;
        let whole = shell
            .fire_media(
                &[seat(&trace, slot, &own[slot as usize], 0, &full)],
                &[],
                &[],
            )
            .expect("the whole prompt fires");
        let d = drift(&resumed[lane], &whole[0]);
        eprintln!("prefix lane {lane}: drift {d}");
        assert!(
            d <= TOLERANCE,
            "a lane resuming a shared prefix answers {d} away from the whole prompt"
        );
    }

    miniature::speculates(&mut shell, &trace, TOLERANCE);
}
