//! A checkpoint nothing named an entry for (`identify_entry`): read by the
//! one entry that finds every weight it needs at the shapes it states. Two
//! releases stored alike are refused, listed, unless the release's tokenizer
//! tells them apart; so is a checkpoint no entry reads, the nearest named.

use std::collections::BTreeMap;

use poem::star::{Fit, Program, Shelf};
use poem_compiler::catalog::{Deployment, entries};
use poem_compiler::identify::{Unidentified, identify_entry};
use poem_ir::Platform;

use crate::equivalence::{
    Layout, Qwen35, Scratch, added_tokens, models, qwen35_checkpoint, qwen35_checkpoint_with,
};
use crate::every_qwen35_entry_is_served_as_pinned::PINS;

/// The entries whose releases are stored alike, at one shape: Qwen 3.6's and
/// Qwen 3.8's 27B, Qwen 3.5's and Qwen 3.6's 35B-A3B, and Qwen 3.5's
/// 397B-A17B and Ornith 1.5.
const TWINS: [&[&str]; 4] = [
    &["qwen36_27b", "qwen38_27b"],
    &["qwen36_27b_mini", "qwen38_27b_mini"],
    &["qwen35_a3b", "qwen36_35b_a3b"],
    &["ornith15_397b", "qwen35_397b_a17b"],
];

fn identified(
    dir: &Scratch,
    src: &ztensor::Source,
    released: Option<BTreeMap<String, u32>>,
) -> Result<Deployment, Unidentified> {
    let metadata = checkpoint::file::read::parse_metadata(dir.path()).unwrap();
    let mut shelf = Shelf::over(poem::star::Source::dir(models()));
    let programs = entries().iter().map(|stem| {
        let program = shelf
            .open(&format!("{stem}.poem"))
            .unwrap_or_else(|e| panic!("`{stem}`: {e:#}"));
        (stem.as_str(), program)
    });
    // A host loads the release's file by the entry's spec; here, the specials
    // the spec pins against the added tokens the release's spells.
    let ruled_out = |program: &Program| {
        released.as_ref().is_some_and(|ids| {
            program
                .tokenizers()
                .values()
                .any(|(spec, _)| spec.specials.iter().any(|(t, id)| ids.get(t) != Some(id)))
        })
    };
    identify_entry(programs, src, &metadata, ruled_out, Platform::Cuda).map(|found| found.served)
}

#[test]
#[ignore = "identifies each release-size checkpoint the pins store"]
fn every_stored_checkpoint_is_read_by_its_entry_or_listed_among_its_twins() {
    let mut wrong = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for pin in PINS.iter().filter(|p| p.target.is_none()) {
        let stem = pin.entry.trim_end_matches(".poem");
        if !seen.insert((stem, format!("{:?}", pin.layout), pin.parts, pin.drafter)) {
            continue;
        }
        let dir = Scratch::new(&format!("identified-{}", pin.older));
        let src = qwen35_checkpoint(dir.path(), &pin.dims, pin.layout);
        let found = identified(&dir, &src, None);
        let says = match &found {
            Ok(served) => format!("`{}`", served.name),
            Err(why) => why.to_string(),
        };
        let right = match &found {
            Ok(served) => {
                served.name == stem
                    && served.deploy.drafter.as_deref() == pin.drafter
                    && served.deploy.parts == pin.parts
            }
            Err(Unidentified::Several { entries }) => TWINS
                .iter()
                .any(|twins| twins.contains(&stem) && entries.as_slice() == *twins),
            Err(Unidentified::None { .. }) => false,
        };
        if !right {
            wrong.push(format!("{}: {says}", pin.older));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The stored checkpoint of the pin standing for `older`.
fn stored(older: &str) -> (Scratch, ztensor::Source) {
    let pin = PINS.iter().find(|p| p.older == older).expect("a pin");
    let dir = Scratch::new(&format!("identify-{older}"));
    let src = qwen35_checkpoint(dir.path(), &pin.dims, pin.layout);
    (dir, src)
}

#[test]
fn a_miniature_and_a_small_size_are_read_by_their_entries() {
    for (older, entry) in [
        ("qwen35-tiny-u4g64-kv-bf16", "qwen35_tiny"),
        ("qwen35-d0.8b-vision-mtp-bf16-kv-bf16", "qwen35_d0p8b"),
        ("qwen35-d9b-mtp-bf16-kv-bf16", "qwen35_d9b"),
        ("qwen36-35b-a3b-mini-u4g64-kv-bf16", "qwen36_35b_a3b_mini"),
    ] {
        let (dir, src) = stored(older);
        let served = identified(&dir, &src, None).unwrap_or_else(|e| panic!("{older}: {e}"));
        assert_eq!(served.name, entry);
    }
}

#[test]
fn releases_stored_alike_are_refused_by_name_unless_a_tokenizer_tells_them_apart() {
    let (dir, src) = stored("qwen38-27b-vision-mtp-bf16-kv-bf16");
    let why = identified(&dir, &src, None).map(|d| d.name).unwrap_err();
    assert_eq!(
        why,
        Unidentified::Several {
            entries: vec!["qwen36_27b".to_string(), "qwen38_27b".to_string()]
        }
    );
    let said = why.to_string();
    assert!(
        said.contains("`qwen36_27b`, `qwen38_27b`") && said.contains("--spec <entry>"),
        "{said}"
    );
    // Qwen 3.6's tokenizer spells none of the audio tokens Qwen 3.8 pins.
    let released = added_tokens("qwen35_added_tokens");
    let served = identified(&dir, &src, Some(released)).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(served.name, "qwen36_27b");
    // Qwen 3.8's spells every token Qwen 3.6 pins beside them: still two.
    let released = added_tokens("qwen38_tokenizer");
    assert!(matches!(
        identified(&dir, &src, Some(released)),
        Err(Unidentified::Several { .. })
    ));
}

#[test]
fn an_entry_stating_no_tower_is_listed_where_the_checkpoint_holds_one() {
    // Qwen 3.5 35B-A3B's entry states no tower, and its release ships one:
    // Qwen 3.6's reading more of it is no word that it is Qwen 3.6's.
    let (dir, src) = stored("qwen36-35b-a3b-vision-bf16-kv-bf16");
    assert_eq!(
        identified(&dir, &src, None).map(|d| d.name).unwrap_err(),
        Unidentified::Several {
            entries: vec!["qwen35_a3b".to_string(), "qwen36_35b_a3b".to_string()]
        }
    );
}

#[test]
fn no_other_family_s_format_recognizes_a_qwen_3_5_checkpoint() {
    let tiny = PINS.iter().find(|p| p.entry == "qwen35_tiny.poem").unwrap();
    for layout in [Layout::Hf, Layout::Mlx] {
        let dir = Scratch::new(&format!("recognized-{layout:?}"));
        let src = qwen35_checkpoint(dir.path(), &tiny.dims, layout);
        let mut shelf = Shelf::over(poem::star::Source::dir(models()));
        for stem in entries() {
            let program = shelf.open(&format!("{stem}.poem")).unwrap();
            let own = program.files().any(|f| f == "lib/qwen35.poem");
            let foreign = matches!(program.fits(&src), Fit::Foreign);
            assert!(foreign || own, "{layout:?}: `{stem}`");
        }
    }
}

#[test]
fn a_checkpoint_no_entry_reads_names_the_nearest_and_what_it_misses() {
    let tiny = PINS.iter().find(|p| p.entry == "qwen35_tiny.poem").unwrap();
    // Nothing of a format the entries read.
    let dir = Scratch::new("identify-foreign");
    let src = qwen35_checkpoint_with(dir.path(), &tiny.dims, Layout::Hf, |tensors| {
        for t in tensors.iter_mut() {
            t.0 = format!("elsewhere.{}", t.0);
        }
    });
    assert_eq!(
        identified(&dir, &src, None).map(|d| d.name),
        Err(Unidentified::None { closest: None })
    );
    // The tiny model, one tensor lost.
    let dir = Scratch::new("identify-lost");
    let lost = "model.language_model.layers.2.mlp.up_proj.weight";
    let src = qwen35_checkpoint_with(dir.path(), &tiny.dims, Layout::Hf, |tensors| {
        tensors.retain(|t| t.0 != lost);
    });
    let Err(Unidentified::None {
        closest: Some((entry, miss)),
    }) = identified(&dir, &src, None).map(|d| d.name)
    else {
        panic!("a checkpoint missing a weight is read");
    };
    assert_eq!(entry, "qwen35_tiny");
    assert!(miss.contains(lost), "{miss}");
    // A size no entry states.
    let dir = Scratch::new("identify-other-size");
    let other = Qwen35 {
        inter: 1024,
        ..tiny.dims
    };
    let src = qwen35_checkpoint(dir.path(), &other, Layout::Hf);
    let Err(Unidentified::None {
        closest: Some((entry, miss)),
    }) = identified(&dir, &src, None).map(|d| d.name)
    else {
        panic!("a checkpoint of another size is read");
    };
    assert_eq!(entry, "qwen35_tiny");
    assert!(miss.contains("mlp"), "{miss}");
}
