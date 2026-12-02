#![cfg(target_vendor = "apple")]

use engine::fire::{FoldLen, Lineage, RsSnapshot, WindowFold};
use engine::frame::Shell as FrameShell;
use engine_metal::Lane;
use engine_metal::serve::{Seated, Shell, StepView};
use engine_metal::store::layout::{FIXED, RING, WINDOWS};
use poem_ir::{CacheRow, Def, Operands, Operation, ops::Attn};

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
    // Only rows a numbered layer reads are windowed; an unread cache row
    // stays full.
    let mut numbered = vec![false; trace.caches.len()];
    let mut inputs = Vec::new();
    for node in trace.nodes.iter().filter(|node| node.layer.is_some()) {
        inputs.clear();
        node.op.inputs(&mut inputs);
        for value in &inputs {
            if let Some(Def::Cache(row)) = trace.values.get(value.0 as usize).map(|v| &v.def) {
                numbered[*row as usize] = true;
            }
        }
    }
    for (row, _) in trace.caches.iter_mut().zip(&numbered).filter(|(_, n)| **n) {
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
    const BATCH: usize = 36;
    let mut shell = Load {
        context: 1024,
        page_size: 16,
        slots: BATCH as u32,
        budget: poem_compiler::Budget::new(BATCH as u32, 512),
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
    let end = 2 * ring_rows + 5;
    assert!(engine_metal::rs::snapshots(&fixture.trace) >= 2);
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
    let records: Vec<_> = (0..4 + 2 * BATCH)
        .map(|_| {
            vec![
                (RING, refs(ring, shell.pool_ring().unwrap().pieces)),
                (FIXED, refs(fixed, layout.pieces)),
            ]
        })
        .collect();
    let rings: Vec<Vec<_>> = records
        .iter()
        .map(|record| record[0].1.iter().map(|&slot| [slot, slot]).collect())
        .collect();
    let per = facts.shape(WINDOWS[0]).unwrap().slots_per_chunk;
    let buffer = [vec![chunk * per]];
    shell
        .commit_segments((chunk + 1).div_ceil(facts.segment_chunks))
        .unwrap();

    let tokens: Vec<u32> = (0..=end).map(|row| (row * 37 + 11) % 256).collect();
    let run = |shell: &mut Shell, have: u32, tokens: &[u32], batch: &[(usize, &[RsSnapshot])]| {
        let rows = tokens.len() as u32;
        let buffered = have != 0 && batch.iter().any(|(_, snapshots)| !snapshots.is_empty());
        let seat = |slot, record: usize, snapshots| Seated {
            held: Some(have),
            folded: have,
            refs: true,
            record: Some(&records[record][1].1),
            ring: Some(&rings[record]),
            window: Some(WindowFold {
                base: if buffered {
                    page
                } else {
                    (have + rows) / page * page
                },
                fold: FoldLen::Host(rows),
                lineage: Lineage::Set,
            }),
            windows: if buffered { &buffer } else { &[] },
            rs_snapshots: snapshots,
            ..Seated::of(Lane {
                slot,
                word: word(&fixture.trace, rows),
                tokens,
            })
        };
        let seated: Vec<_> = batch
            .iter()
            .enumerate()
            .map(|(slot, &(record, snapshots))| seat(slot as u32, record, snapshots))
            .collect();
        if have != 0 && !buffered {
            return shell.fire_seated(&seated).map(|logits| (None, logits));
        }
        let prepared = FrameShell::prepare(
            shell,
            StepView {
                lanes: &seated,
                attachments: &[],
                media: &[],
                clips: &[],
                done: None,
            },
            None,
        )?;
        let queued = FrameShell::enqueue(shell, prepared)?;
        let landed = FrameShell::settle(shell, queued)?;
        shell.drain()?;
        assert_eq!(landed.lanes, batch.len());
        Ok((Some(landed.seq), Vec::new()))
    };

    // The fixture has one windowed cache row with equal-width K and V planes.
    let recipe = engine_metal::chunks::recipe(&fixture.trace, shell.budgets()).unwrap();
    let window = recipe.windowed.as_ref().unwrap();
    let runs = window.buffer_runs(&recipe, 0);
    let cell = runs[0].per_token as usize / 2;
    let ring_page = |shell: &mut Shell, record: usize, at: u32| {
        let slot = records[record][0].1[(at / per) as usize] * per + at % per;
        shell.read_slot_bytes(WINDOWS[0], slot).unwrap()
    };
    let check_ring = |shell: &mut Shell, checkpoint: u32, record| {
        let mut row = checkpoint.saturating_sub(ring_rows);
        while row < checkpoint {
            let at = row % ring_rows / page;
            let snapshot = ring_page(shell, record, at);
            let cut = ring_page(shell, 2, at);
            let end = checkpoint.min((row / page + 1) * page);
            for plane in 0..2 {
                let start = runs[0].offset as usize + (plane * page + row % page) as usize * cell;
                let span = start..start + (end - row) as usize * cell;
                assert!(
                    snapshot[span.clone()] == cut[span],
                    "ring at {row}, checkpoint {checkpoint}"
                );
            }
            row = end;
        }
    };

    let fire = |shell: &mut Shell, record, have, tokens: &[u32], snapshots: &[RsSnapshot]| {
        run(shell, have, tokens, &[(record, snapshots)])
    };
    let snapshot = |record: usize, row| RsSnapshot {
        row,
        fixed: records[record].clone(),
    };
    let seed = vec![0xa5; ring.slot_bytes as usize];
    shell
        .write_slot_bytes(RING, records[1][0].1[0], &seed)
        .unwrap();
    let (prefix, _) =
        fire(&mut shell, 2, 0, &tokens[..checkpoint as usize], &[]).expect("the cut prefix lands");
    let snaps = [snapshot(1, checkpoint)];
    let (whole, _) =
        fire(&mut shell, 0, 0, &tokens[..prompt as usize], &snaps).expect("the full prompt lands");
    assert_eq!(
        whole.unwrap(),
        prefix.unwrap() + 1,
        "the full prompt took one fire"
    );

    check_ring(&mut shell, checkpoint, 1);

    // The next token still attends to rows in the checkpoint's ring.
    let continuation = &tokens[checkpoint as usize..][..1];
    let (_, resumed) =
        fire(&mut shell, 1, checkpoint, continuation, &[]).expect("the snapshot resumes");
    let (_, cut) =
        fire(&mut shell, 2, checkpoint, continuation, &[]).expect("the cut prefix resumes");
    close("the snapshot and cut prefix resume alike", &resumed, &cut);

    // The second fire starts with an old ring page followed by a partially
    // filled buffer page. Its live fold wraps twice, overwriting the old
    // rows the early checkpoint needs. Both checkpoints split a page.
    let have = page + 1;
    let checkpoints = [page + 3, ring_rows + 3];
    assert!(checkpoints[0] < ring_rows);
    assert!(checkpoints.iter().all(|row| row % page != 0));
    let (head, _) = fire(&mut shell, 0, 0, &tokens[..have as usize], &[]).unwrap();
    let snapshots = checkpoints
        .into_iter()
        .zip([1, 3])
        .map(|(row, record)| snapshot(record, row - have))
        .collect::<Vec<_>>();
    let tail = &tokens[have as usize..end as usize];
    let (landed, _) =
        fire(&mut shell, 0, have, tail, &snapshots).expect("the prefill with two snapshots lands");
    assert_eq!(landed.unwrap(), head.unwrap() + 1);

    for (checkpoint, record) in checkpoints.into_iter().zip([1, 3]) {
        let next = &tokens[checkpoint as usize..][..1];
        fire(&mut shell, 2, 0, &tokens[..checkpoint as usize], &[]).unwrap();
        check_ring(&mut shell, checkpoint, record);
        let (_, cut) = fire(&mut shell, 2, checkpoint, next, &[]).unwrap();
        let (_, resumed) = fire(&mut shell, record, checkpoint, next, &[]).unwrap();
        close(&format!("snapshot at row {checkpoint}"), &resumed, &cut);
    }

    // Every lane stages a page, even with only two rows and an empty prefix.
    let snapshots: Vec<_> = (4 + BATCH..4 + 2 * BATCH)
        .map(|record| [snapshot(record, 1)])
        .collect();
    let batch: Vec<_> = (4..4 + BATCH)
        .zip(snapshots.iter().map(|snapshots| snapshots.as_slice()))
        .collect();
    run(&mut shell, 0, &tokens[..2], &batch).expect("all snapshotting lanes land together");
}
