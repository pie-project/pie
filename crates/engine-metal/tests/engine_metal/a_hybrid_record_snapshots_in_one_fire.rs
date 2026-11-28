#![cfg(target_vendor = "apple")]

use engine::fire::{FoldLen, Lineage, RsSnapshot, WindowFold};
use engine::frame::Shell as FrameShell;
use engine_metal::Lane;
use engine_metal::serve::{Seated, StepView};
use engine_metal::store::layout::{FIXED, RING};
use poem_ir::{CacheRow, Operation, ops::Attn};

use super::a_scattered_pool_serves_the_same_logits::{Load, close, fixture_from, word};

#[test]
fn a_hybrid_record_snapshots_in_one_fire() {
    let _device = crate::device_alone();
    if !engine_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }

    // Add a short window to a tiny model with a numbered attention layer
    // beside the recurrent layers.
    let name = "qwen35-tiny";
    let package = poem_compiler::catalog::package_of(name).unwrap();
    let deploy = poem_compiler::catalog::one_rank(poem::Dtype::Bf16, poem::Dtype::Bf16);
    let mut trace = package
        .trace(name, &deploy, name, poem::Platform::Metal)
        .unwrap();
    const WINDOW: u32 = 8;
    for row in &mut trace.caches {
        if let CacheRow::Kv { window, .. } = row {
            *window = Some(WINDOW);
        }
    }
    for node in &mut trace.nodes {
        if let Operation::Attn(
            Attn::PlanPrefill { window, .. }
            | Attn::PlanDecode { window, .. }
            | Attn::Prefill { window, .. }
            | Attn::Decode { window, .. },
        ) = &mut node.op
        {
            *window = Some(WINDOW);
        }
    }
    let fixture = fixture_from(trace, "qwen35-tiny-hybrid-record");
    let mut shell = Load {
        context: 1024,
        page_size: 16,
        budget: poem_compiler::Budget::new(1, 512),
        residency: engine_metal::ResidencyPlan::default().with_chunk_bytes(256 * 1024),
        measure: engine::rates::Measuring::Skip,
        ..Load::default()
    }
    .boot(&fixture)
    .expect("the hybrid load boots");
    shell.raise_whole().unwrap();
    let layout = shell.pool_layout();
    let page = layout.window(0).unwrap().tokens;
    let ring_rows = engine_metal::chunks::MetalRing::rows(WINDOW, page);
    let checkpoint = ring_rows + page;
    let prompt = checkpoint + page;
    assert!(
        prompt <= shell.budgets().tokens.max_tokens,
        "prompt {prompt}, page {page}, cap {}",
        shell.budgets().tokens.max_tokens
    );
    assert!(engine_metal::rs::snapshots(&fixture.trace) > 0);
    let facts = shell.pool_chunk_facts();
    let ring = facts.shape(RING).unwrap();
    let fixed = facts.shape(FIXED).unwrap();
    assert!(layout.pieces > 1);
    let mut chunk = layout.free_chunk();
    let mut refs = |shape: &engine::chunk::SlotShape, pieces| {
        (0..pieces)
            .map(|_| {
                let slot = chunk * shape.slots_per_chunk;
                chunk += 1;
                slot
            })
            .collect::<Vec<_>>()
    };
    let records: Vec<_> = (0..3)
        .map(|_| {
            vec![
                (RING, refs(ring, shell.pool_ring().unwrap().pieces)),
                (FIXED, refs(fixed, layout.pieces)),
            ]
        })
        .collect();
    shell
        .commit_segments(chunk.div_ceil(facts.segment_chunks))
        .unwrap();

    let tokens: Vec<u32> = (0..=prompt).map(|row| (row * 37 + 11) % 256).collect();
    let mut fire = |record: usize, have: u32, tokens: &[u32], snapshots: &[RsSnapshot]| {
        let rows = tokens.len() as u32;
        let ring: Vec<_> = records[record][0]
            .1
            .iter()
            .map(|&slot| [slot, slot])
            .collect();
        let seated = [Seated {
            held: Some(have),
            folded: have,
            refs: true,
            record: Some(&records[record][1].1),
            ring: Some(&ring),
            window: Some(WindowFold {
                base: (have + rows) / page * page,
                fold: FoldLen::Host(rows),
                lineage: Lineage::Set,
            }),
            rs_snapshots: snapshots,
            ..Seated::of(Lane {
                slot: 0,
                word: word(&fixture.trace, rows),
                tokens,
            })
        }];
        if have != 0 {
            return shell.fire_seated(&seated).map(|logits| (None, logits));
        }
        let prepared = FrameShell::prepare(
            &mut shell,
            StepView {
                lanes: &seated,
                attachments: &[],
                media: &[],
                clips: &[],
                done: None,
            },
            None,
        )?;
        let queued = FrameShell::enqueue(&mut shell, prepared)?;
        let landed = FrameShell::settle(&mut shell, queued)?;
        assert_eq!(landed.lanes, 1);
        Ok((Some(landed.seq), Vec::new()))
    };

    let snapshot = RsSnapshot {
        row: checkpoint,
        fixed: records[1].clone(),
    };
    let (prefix, _) =
        fire(2, 0, &tokens[..checkpoint as usize], &[]).expect("the cut prefix lands");
    let (whole, _) =
        fire(0, 0, &tokens[..prompt as usize], &[snapshot]).expect("the full prompt lands");
    assert_eq!(
        whole.unwrap(),
        prefix.unwrap() + 1,
        "the full prompt took one fire"
    );

    // The next token still attends to rows in the checkpoint's ring.
    let continuation = &tokens[checkpoint as usize..][..1];
    let (_, resumed) = fire(1, checkpoint, continuation, &[]).expect("the snapshot resumes");
    let (_, cut) = fire(2, checkpoint, continuation, &[]).expect("the cut prefix resumes");
    close("the snapshot and cut prefix resume alike", &resumed, &cut);
}
