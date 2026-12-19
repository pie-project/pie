//! Mistral 5's miniature, its routed experts MXFP4 as the release stores
//! them, served on the device: Gated DeltaProduct blocks (three updates a
//! row), sparse NoPE attention over its indexer's picks, dense and routed
//! feed-forwards. Two lanes prefilled and decoded together answer each
//! step as a fresh prefill of its prefix does; a prompt prefilled in two
//! fires answers as one; and a lane resuming a prefix another lane wrote
//! (its kv pages shared, its state forked at the prefix's page boundary,
//! as a prefix cache hit resumes) answers as the whole prompt.
//!
//! A load whose every recurrence is a product lays no rs buffer and lands
//! no snapshot: an ordinary serve folds every row each fire writes, so no
//! fire cuts a lane at a fold boundary or commits part of its rows.

use backend_cuda::{Lane, Seated};
use engine::chunk::SlotRole;
use poem::{Dtype, Request};
use poem_ir::{Operation, Ssm, Trace};

use crate::common::miniature::{self, CONTEXT, drift, finite};

/// Six blocks (`M-`, `M-`, `M`, `*E`, `ME`, `ME`) at a narrow width, the
/// indexer keeping 8 keys so a prompt is sparse.
const ENTRY: &str = "mistral5(experts=16,gdp_heads=4,heads=4,hidden=256,index_heads=2,\
                     index_top_k=8,inter=512,latent=256,layers=6,moe_inter=256,\
                     shared_inter=256,size=nano).poem";
const PAGE: u32 = 16;
/// Bf16 compute over picks (experts, keys) a rounding can turn.
const TOLERANCE: f32 = 0.1;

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
        !facts
            .shapes
            .iter()
            .any(|shape| shape.role == SlotRole::RsBuffer),
        "a load of products alone lays an rs buffer"
    );
    assert_eq!(
        shell.rs_snapshots(),
        0,
        "a load of products lands snapshots"
    );

    let a: Vec<u32> = (0..37).map(|t| (t * 7 + 3) % 1000).collect();
    let b: Vec<u32> = (0..13).map(|t| (t * 11 + 5) % 1000).collect();
    let worst = miniature::decodes_as_it_prefills(&mut shell, &trace, [&a, &b], 4, 2, TOLERANCE);
    eprintln!("decode against prefill: worst drift {worst}");

    // A prompt in two fires (a chunked prefill) answers as one.
    shell.open(2).expect("the slot opens");
    miniature::fire(&mut shell, &trace, &[(2, &a[..21])]);
    let chunked = miniature::fire(&mut shell, &trace, &[(2, &a[21..])]);
    shell.open(3).expect("the slot opens");
    let whole = miniature::fire(&mut shell, &trace, &[(3, &a)]);
    let d = drift(&chunked[0], &whole[0]);
    eprintln!("chunked prefill against whole: drift {d}");
    assert!(
        d <= TOLERANCE,
        "a prompt in two fires answers {d} away from one"
    );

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
}

/// `tokens` on `slot` over `pages`, `held` rows of them written before.
fn seat<'a>(
    trace: &Trace,
    slot: u32,
    pages: &'a [u32],
    held: u32,
    tokens: &'a [u32],
) -> Seated<'a> {
    Seated {
        pages,
        held: Some(held),
        ..Seated::of(Lane {
            slot,
            word: trace.facts.word(&Request::new(tokens.len() as u32, false)),
            tokens,
        })
    }
}
