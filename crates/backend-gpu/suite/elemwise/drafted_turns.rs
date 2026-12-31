//! A draft head that turns its rows by (t, h, w) positions: its rows are the
//! fire's readouts and the positions a triple a token. A load names its passes
//! by lanes that read out every row, as a drafting lane does. Behind a
//! lane that reads out its last row alone the head drafts, and drafts on over the
//! rows it kept, as in a fire of its own.

use std::path::Path;

use poem::Request;

use backend_gpu::named::{Facts, Named};
use backend_gpu::serve::{Boot, Shell as Serving};

use crate::backend::{self, DeviceBoot, Lane, Seated, Shell};
use crate::model_logits::{CONTEXT, Fixture, PAGE, fixture_deployed, load_on, near};

/// A gated delta-net layer and an indexed attention, every token taking all
/// eight experts.
const MINIATURE: &str = "layers = 2, attn_every = 2, vocab = 1024, eos = 1023, hidden = 64, \
     q_heads = 4, kv_heads = 2, head_dim = 64, rotary_dim = 16, mrope_sections = [4, 2, 2], \
     k_heads = 2, v_heads = 4, k_dim = 16, v_dim = 16, lowrank = 16, experts = 8, top_k = 8, \
     inter = 32, shared_inter = 32, ple_layer = 1, ple_heads_per_ngram = 2, \
     ple_base_vocab = 1000, ple_divisible_by = 128, index_heads = 2, index_head_dim = 16, \
     index_budget = 32, vision_depth = 1, vision_hidden = 64, vision_heads = 2, \
     vision_inter = 128, vision_grid_side = 4";

/// The miniature, a drafting lane's logits its head's: both tokens' it
/// drafts, summed. Without its tower a load states no pictures, and its tokens
/// are placed by triples all the same.
fn drafting() -> Fixture {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    files.retain(|(name, _)| name != "qwen4.poem");
    let mut text = std::fs::read_to_string(models.join("qwen4.poem")).expect("the family is read");
    for (from, to) in [
        (
            "            if step == 0:\n                output(\"mtp.logits\", draft)\n",
            "",
        ),
        (
            "        output(\"mtp.drafts\", ops.sampling.argmax(chain))\n",
            "        return chain[0] + chain[1]\n",
        ),
        (
            "            s.mtp(s.embed,",
            "            drafted = s.mtp(s.embed,",
        ),
        (
            "        output(\"logits\", logits)\n",
            "        output(\"logits\", merge([logits.on(~fact.drafts), drafted]))\n",
        ),
    ] {
        assert_eq!(text.matches(from).count(), 1, "the family says `{from}`");
        text = text.replace(from, to);
    }
    let bare = [
        (
            "        tower = vision_tower(c),\n",
            "        tower = None,\n",
        ),
        (
            "        vision = s.tower != None\n        towered = s.tower(inputs) if vision else None\n",
            "        vision = True\n        towered = None\n",
        ),
        (
            "        parts = {\"mtp\": \"mtp\", \"vision\": \"tower\"},\n        \
             media = {\"vision\": image(c)},\n",
            "        parts = {\"mtp\": \"mtp\"},\n",
        ),
    ];
    for (from, to) in bare {
        assert_eq!(text.matches(from).count(), 1, "the family says `{from}`");
        text = text.replace(from, to);
    }
    files.push(("qwen4.poem".to_string(), text));
    served(files)
}

/// The miniature with its head served, of the model files `files`.
fn served(mut files: Vec<(String, String)>) -> Fixture {
    let name = "qwen4_drafting";
    files.push((
        format!("{name}.poem"),
        format!(
            "load(\"./qwen4.poem\", family = \"model\")\n\ndef model():\n    \
             return family({MINIATURE})\n"
        ),
    ));
    let source = poem::star::Source::files(files).expect("the files are held");
    let program = poem::star::Program::open(&source, &format!("{name}.poem"))
        .unwrap_or_else(|why| panic!("the miniature opens: {why:#}"));
    let deploy = poem::star::Deploy {
        drafter: Some("mtp".to_string()),
        ..poem_compiler::catalog::one_rank(poem::Dtype::Bf16, poem::Dtype::Bf16)
    };
    fixture_deployed(Some(&program), name, &deploy, "")
}

/// One fire of `(slot, rows held, tokens, whether it drafts)` a lane: a lane
/// that drafts reads out every row, any other its last.
fn fire(
    shell: &mut Shell,
    fixture: &Fixture,
    lanes: &[(u32, u32, &[u32], bool)],
) -> Vec<Vec<Vec<f32>>> {
    let every: Vec<Vec<u32>> = (lanes.iter())
        .map(|(_, _, tokens, _)| (0..tokens.len() as u32).collect())
        .collect();
    let seated: Vec<Seated<'_>> = (lanes.iter().zip(&every))
        .map(|(&(slot, held, tokens, drafts), every)| Seated {
            held: Some(held),
            readout: drafts.then_some(&every[..]),
            ..Seated::of(Lane {
                slot,
                word: (fixture.trace.facts)
                    .word(&Request::new(tokens.len() as u32, false).drafting(drafts)),
                tokens,
            })
        })
        .collect();
    let read = shell.fire_seated(&seated).expect("the fire lands");
    (read.iter().zip(lanes))
        .map(|(values, (_, _, tokens, drafts))| {
            let rows = if *drafts { tokens.len() } else { 1 };
            (values.chunks(values.len() / rows))
                .map(<[f32]>::to_vec)
                .collect()
        })
        .collect()
}

/// No device is opened: the load is named on one of room for anything, of a
/// few rows a fire and of many, of one lane and of several.
#[test]
fn a_load_names_the_passes_its_head_drafts_in() {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let device = DeviceBoot::default();
    let mut refused = Vec::new();
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    let file = "qwen4.poem".to_string();
    if !files.iter().any(|(name, _)| *name == file) {
        let text = std::fs::read_to_string(models.join(&file)).expect("the family is read");
        files.push((file, text));
    }
    let fixture = served(files);
    // (a rung alone, so three lanes of several rows each are named)
    for (lanes, top, rungs) in [
        (1, 16, vec![]),
        (4, 64, vec![64]),
        (4, 2048, vec![]),
        (64, 2048, vec![]),
    ] {
        let named = Serving::<Named<backend::Api>>::named_on(
            Boot {
                trace: fixture.trace.clone(),
                contract: &fixture.contract,
                checkpoint: &fixture.container,
                budget: poem_compiler::Budget {
                    buckets: rungs,
                    ..poem_compiler::Budget::new(lanes, top)
                },
                patches: Some(poem_compiler::PatchLadder::new(4 * top, lanes)),
                voxels: None,
                profile: None,
                page_size: PAGE,
                context: CONTEXT,
                declared: None,
                slots: lanes,
                runahead: engine::runahead::Runahead::F1,
                device: &device,
                residency: engine::load::Residency::default(),
                handed: None,
                check: None,
                places_programs: false,
            },
            Facts::roomy(),
            backend::tuning(),
        );
        let at = format!("{lanes} lanes, {top} rows");
        match named {
            Ok(asks) => refused.extend(
                (asks.unservable.iter()).map(|held| format!("{at}: {}: {}", held.what, held.why)),
            ),
            Err(why) => refused.push(format!("{at}: the load: {why}")),
        }
    }
    assert!(refused.is_empty(), "{}", refused.join("\n"));
}

#[test]
fn a_drafted_row_turns_by_its_own_token_s_triple() {
    // (its rates say nothing here)
    let device = DeviceBoot {
        measure: engine::rates::Measuring::Skip,
        ..crate::gpu::device_boot()
    };
    if crate::gpu::bound(&device).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let fixture = drafting();
    let mut shell = load_on(
        &fixture,
        PAGE,
        CONTEXT,
        &device,
        engine::load::Residency::default(),
        engine::runahead::Runahead::F1,
    )
    .expect("a device is bound");
    let drafted: Vec<u32> = (0..9).map(|at| (at * 37 + 11) % 1000).collect();
    let (drafted, next) = drafted.split_at(8);
    // Each lane from rows and a record of its own that hold nothing yet.
    shell.open(0).expect("the slot opens");
    let alone = fire(&mut shell, &fixture, &[(0, 0, drafted, true)]).swap_remove(0);
    let after = fire(&mut shell, &fixture, &[(0, 8, next, true)]).swap_remove(0);
    let mut wrong = Vec::new();
    for ahead in [1usize, 2, 3, 5, 9] {
        let said: Vec<u32> = (0..ahead as u32).map(|at| (at * 53 + 5) % 1000).collect();
        for slot in [1, 2] {
            shell.open(slot).expect("the slot opens");
        }
        let plain = fire(&mut shell, &fixture, &[(1, 0, &said, false)]).swap_remove(0);
        shell.open(1).expect("the slot opens");
        let both = fire(
            &mut shell,
            &fixture,
            &[(1, 0, &said, false), (2, 0, drafted, true)],
        );
        let on = fire(&mut shell, &fixture, &[(2, 8, next, true)]).swap_remove(0);
        for (what, got, want) in [
            ("the lane ahead", &both[0], &plain),
            ("its drafts", &both[1], &alone),
            ("the draft after", &on, &after),
        ] {
            let what = format!("behind {ahead} rows: {what}");
            if let Err(why) = std::panic::catch_unwind(|| near(&what, got, want)) {
                let why = why.downcast_ref::<String>().cloned().unwrap_or(what);
                wrong.push(why);
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "behind another lane, not as in a fire of its own:\n{}",
        wrong.join("\n")
    );
}
