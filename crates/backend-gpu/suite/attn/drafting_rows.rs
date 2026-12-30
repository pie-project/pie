//! A drafting lane's rows are the fire's readouts and its tables are its
//! tokens': each starts at its own row of the fire. Beside a lane that reads
//! out its last row, over one to nine rows, two small families draft and then
//! draft on over the rows they kept, and answer as they do in a fire of their
//! own.

use std::path::Path;

use poem::Request;

use crate::backend::{DeviceBoot, Lane, Seated, Shell};
use crate::model_logits::{CONTEXT, Fixture, PAGE, fixture_deployed, load_on, near};

/// A latent attention indexed a key a row.
const ROWS: (&str, &str) = (
    "glm5",
    "size = \"v5p3\", layers = 2, dense_layers = 1, experts = 4, top_k = 2, vocab = 512, \
     hidden = 256, dense_inter = 256, moe_inter = 128, shared_inter = 128, heads = 2, \
     q_lora_rank = 128, kv_lora_rank = 128, qk_nope_head_dim = 64, qk_rope_head_dim = 64, \
     v_head_dim = 64, index_heads = 2, index_head_dim = 64, index_top_k = 32, vision = False, \
     drafters = [\"mtp\"]",
);

/// One indexed over keys pooled four rows a block.
const POOLED: (&str, &str) = (
    "glm5_next",
    "size = \"v5p3_flash\", layers = 2, dense_layers = 1, full_attn_every = 2, experts = 4, \
     top_k = 2, vocab = 512, hidden = 256, dense_inter = 256, moe_inter = 128, \
     shared_inter = 128, mla_heads = 2, q_lora_rank = 128, kv_lora_rank = 128, \
     qk_nope_head_dim = 64, v_head_dim = 64, kda_heads = 2, kda_head_dim = 64, \
     kda_f_rank = 32, index_heads = 2, index_head_dim = 64, index_top_k = 8, streams = 2, \
     vision = False, drafters = [\"mtp\"]",
);

/// `family`'s miniature of `args`, a drafting lane's logits its head's.
fn drafting(family: &str, args: &str) -> Fixture {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    let file = format!("{family}.poem");
    files.retain(|(name, _)| *name != file);
    files.push((
        file.clone(),
        std::fs::read_to_string(models.join(&file)).expect("the family is read"),
    ));
    let mut turned = [false; 4];
    for (_, text) in &mut files {
        for (at, (from, to)) in [
            (
                "        output(\"mtp.logits\", proposal)\n        output(\"mtp.drafts\", \
                 ops.sampling.argmax([proposal] * picks))\n\n    return module(s, forward)\n\n\
                 def tapped_mtp",
                "        return proposal\n\n    return module(s, forward)\n\ndef tapped_mtp",
            ),
            (
                "            s.mtp(inputs,",
                "            drafted = s.mtp(inputs,",
            ),
            (
                "            drafter(inputs,",
                "            drafted = drafter(inputs,",
            ),
            (
                "        output(\"logits\", logits)\n",
                "        output(\"logits\", merge([logits.on(~fact.drafts), drafted]))\n",
            ),
        ]
        .into_iter()
        .enumerate()
        {
            if text.contains(from) && (at != 3 || text.contains("drafted = ")) {
                turned[at] = true;
                *text = text.replace(from, to);
            }
        }
    }
    assert!(
        turned[0] && (turned[1] || turned[2]) && turned[3],
        "{family} reads out its head's logits where it did"
    );
    let name = format!("{family}_drafting");
    files.push((
        format!("{name}.poem"),
        format!(
            "load(\"./{file}\", family = \"model\")\n\ndef model():\n    return family({args})\n"
        ),
    ));
    let source = poem::star::Source::files(files).expect("the files are held");
    let program = poem::star::Program::open(&source, &format!("{name}.poem"))
        .unwrap_or_else(|why| panic!("the miniature opens: {why:#}"));
    let deploy = poem::star::Deploy {
        drafter: Some("mtp".to_string()),
        ..poem_compiler::catalog::one_rank(poem::Dtype::Bf16, poem::Dtype::Bf16)
    };
    fixture_deployed(Some(&program), &name, &deploy, "")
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

#[test]
fn a_drafting_lane_s_rows_and_its_tables_start_each_at_their_own() {
    // (its rates say nothing here)
    let device = DeviceBoot {
        measure: engine::rates::Measuring::Skip,
        ..crate::gpu::device_boot()
    };
    if crate::gpu::bound(&device).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let mut wrong = Vec::new();
    for (family, args) in [ROWS, POOLED] {
        let fixture = drafting(family, args);
        let mut shell = load_on(
            &fixture,
            PAGE,
            CONTEXT,
            &device,
            engine::load::Residency::default(),
            engine::runahead::Runahead::F1,
        )
        .expect("a device is bound");
        let drafted: Vec<u32> = (0..9).map(|at| (at * 37 + 11) % 512).collect();
        let (drafted, next) = drafted.split_at(8);
        let alone = fire(&mut shell, &fixture, &[(0, 0, drafted, true)]).swap_remove(0);
        let after = fire(&mut shell, &fixture, &[(0, 8, next, true)]).swap_remove(0);
        for ahead in [1usize, 2, 3, 5, 9] {
            let said: Vec<u32> = (0..ahead as u32).map(|at| (at * 53 + 5) % 512).collect();
            let plain = fire(&mut shell, &fixture, &[(1, 0, &said, false)]).swap_remove(0);
            let both = fire(
                &mut shell,
                &fixture,
                &[(1, 0, &said, false), (2, 0, drafted, true)],
            );
            let on = fire(&mut shell, &fixture, &[(2, 8, next, true)]).swap_remove(0);
            for (what, got, want) in [
                ("the lane beside it", &both[0], &plain),
                ("its drafts", &both[1], &alone),
                ("the draft after", &on, &after),
            ] {
                let what = format!("{family}, beside {ahead} rows: {what}");
                let same = std::panic::catch_unwind(|| near(&what, got, want));
                if same.is_err() {
                    wrong.push(what);
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "beside another lane, not as in a fire of its own:\n{}",
        wrong.join("\n")
    );
}
