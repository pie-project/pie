use std::collections::BTreeSet;

use serde_json::Value;

use super::*;
use crate::formats::latent;

/// The literals named here are those the families' specials find.
#[test]
fn the_stops_named_here_are_those_the_specials_find() {
    let literals = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        DEEPSEEK_BOS,
        "<｜User｜>",
        "<｜Assistant｜>",
        DEEPSEEK_END_OF_SENTENCE,
        DEEPSEEK_END_OF_TURN,
    ];
    let id = |literal: &str| {
        literals
            .iter()
            .position(|l| *l == literal)
            .map(|i| i as u32)
    };
    let chatml = chatml::Specials::find(id).unwrap();
    assert_eq!(chatml.stops().map(|i| literals[i as usize]), CHATML_STOPS);
    let deepseek = deepseek::Specials::find(id).unwrap();
    assert_eq!(deepseek.bos, 3);
    let stops: Vec<&str> = deepseek
        .stops()
        .iter()
        .map(|i| literals[*i as usize])
        .collect();
    assert_eq!(stops, [DEEPSEEK_END_OF_SENTENCE, DEEPSEEK_END_OF_TURN]);
}

#[test]
fn every_name_opens_its_family_s_format() {
    for name in NAMES {
        let format = Format::named(name).unwrap_or_else(|why| panic!("{name}: {why}"));
        assert_eq!(format.name(), *name);
    }
}

/// Each route `drivers/README.md` lists, as `(program, driver)`: the
/// program's spelling (`qwen3(size=8b)`) and its driver's name.
fn routes() -> Vec<(String, String)> {
    let readme = include_str!("../../../../README.md");
    readme
        .lines()
        .filter_map(|line| {
            let program = line.strip_prefix("| `")?.split('`').next()?;
            let driver = line.split("driver = \"").nth(1)?.split('"').next()?;
            let driver = driver.trim_end_matches(".wasm");
            Some((program.to_string(), driver.to_string()))
        })
        .collect()
}

/// The program `spelling` names.
fn program(spelling: &str) -> poem::star::Program {
    let models = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models");
    let (stem, args) = spelling.split_once('(').unwrap_or((spelling, ")"));
    let args = args
        .strip_suffix(')')
        .expect("a spelling closes its arguments");
    let args = if args.is_empty() {
        poem::Args::new()
    } else {
        poem::Args::parse(args.split(',')).expect("a spelling's arguments parse")
    };
    let source = poem::star::Source::dir(models);
    poem::star::Program::open_with_args(&source, &format!("{stem}.poem"), &args)
        .unwrap_or_else(|e| panic!("`{spelling}`: {e:#}"))
}

/// What the program `spelling` publishes of itself (its meta).
pub(crate) fn meta(spelling: &str) -> Value {
    serde_json::from_str(&program(spelling).meta()).expect("meta is JSON")
}

/// A format whose template writes no system message refuses one to an
/// inferlet too, by the format's name, not writing the prompt without it.
#[test]
fn a_message_a_template_cannot_hold_is_refused_not_left_out() {
    let format = Format::named("turns/phi4_reasoning").unwrap();
    let user = ChatRequest::new(vec![Message::text(Role::User, "hi")]);
    let written = format.pieces(&user, &[], 0).unwrap().text();
    assert!(written.contains("hi"), "{written}");
    assert_eq!(
        format.prompt(Some("Be brief."), "hi", None).unwrap_err(),
        "`turns/phi4_reasoning`: this model's template writes no system message"
    );
}

/// A program the turns driver serves with no chat format states the
/// token its text ends on, its tokenizer's `eos`, where a route states
/// no `stop`: those that state none, named.
#[test]
fn every_base_program_states_its_eos() {
    let unstated: Vec<String> = routes()
        .into_iter()
        .filter(|(program, driver)| driver == "turns" && meta(program).get("format").is_none())
        .filter(|(spelling, _)| {
            let program = program(spelling);
            let mut specs = program.tokenizers().values();
            !specs.any(|(spec, _)| spec.roles.contains_key("eos"))
        })
        .map(|(program, _)| program)
        .collect();
    assert!(unstated.is_empty(), "no `eos` stated: {unstated:?}");
}

/// Every program a format driver serves states the format it is
/// written in, one that driver holds; a turns model may state none and
/// serve completions alone. The names are those formats, each once.
#[test]
fn every_served_program_states_a_format_its_driver_holds() {
    let drivers: BTreeSet<&str> = NAMES.iter().filter_map(|n| n.split('/').next()).collect();
    let mut stated = BTreeSet::new();
    for (program, driver) in routes() {
        let served = self::program(&program);
        let meta: Value = serde_json::from_str(&served.meta()).expect("meta is JSON");
        // (a one-step restorer reads no prompt)
        if driver == "latent" && meta.pointer("/latent/restore").is_some() {
            continue;
        }
        if driver == "latent" {
            let read = latent::stated(&meta, &json!({}));
            assert!(read.is_ok(), "{program}: {}", read.unwrap_err());
            continue;
        }
        if !drivers.contains(driver.as_str()) {
            if driver == "harmony" {
                assert_eq!(meta["format"], driver.as_str(), "{program}");
            }
            continue;
        }
        let Some(format) = meta.get("format") else {
            assert_eq!(driver, "turns", "{program} states no format");
            continue;
        };
        let name = format!("{driver}/{}", format.as_str().expect("a format is a name"));
        Format::named(&name).unwrap_or_else(|why| panic!("{program}: {why}"));
        // One with a tower states how its pictures are read.
        let sees = served.parts().any(|part| part == "vision");
        let picture = crate::vision::Vision::stated(meta.get("picture"));
        assert_eq!(picture.map(|p| p.is_some()), Ok(sees), "{program}");
        stated.insert(name);
    }
    let names: BTreeSet<String> = NAMES.iter().map(|n| (*n).to_string()).collect();
    assert_eq!(names.len(), NAMES.len(), "a name is listed twice");
    assert_eq!(names, stated);
}

/// Every size of a chat driver's families states a `sampling` a request
/// takes its unnamed values from, or none.
#[test]
fn every_size_states_a_sampling_a_request_reads() {
    const OTHERS: [&str; 6] = ["asr", "embed", "latent", "marked", "tts", "zonos"];
    let models = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models");
    let source = poem::star::Source::dir(models);
    let families: BTreeSet<String> = routes()
        .into_iter()
        .filter(|(_, driver)| !OTHERS.contains(&driver.as_str()))
        .filter_map(|(program, _)| program.split('(').next().map(str::to_string))
        .collect();
    let mut stated = 0;
    for family in families {
        let entry = format!("{family}.poem");
        let args = poem::Args::new();
        let program = poem::star::Program::open_with_args(&source, &entry, &args)
            .unwrap_or_else(|e| panic!("`{family}`: {e:#}"));
        for size in program.sizes() {
            let meta = meta(&format!("{family}(size={size})"));
            let mut sampling = crate::Sampling::default();
            sampling
                .or_release(&meta)
                .unwrap_or_else(|why| panic!("`{family}` `{size}`: {why}"));
            stated += usize::from(sampling != crate::Sampling::default());
        }
    }
    assert!(stated > 0);
}

#[test]
fn a_bare_format_names_the_one_driver_that_has_it() {
    assert_eq!(resolve("qwen3"), Ok("chatml/qwen3"));
    assert_eq!(resolve("llama/llama31"), Ok("llama/llama31"));
    assert_eq!(resolve("gemma4_e"), Ok("gemma/gemma4_e"));
}

#[test]
fn a_bare_format_two_drivers_have_is_refused_naming_both() {
    let why = resolve("v3").unwrap_err();
    assert!(
        why.contains("deepseek/v3") && why.contains("inst/v3"),
        "{why}"
    );
}

#[test]
fn an_unknown_name_is_refused_listing_every_format() {
    for asked in ["qwen9", "chatml/qwen9", "nope/qwen3"] {
        let why = Format::named(asked).unwrap_err();
        assert!(why.contains(asked), "{why}");
        assert!(NAMES.iter().all(|n| why.contains(n)), "{why}");
    }
    let why = Format::asked(None).unwrap_err();
    assert!(NAMES.iter().all(|n| why.contains(n)), "{why}");
}

#[test]
fn qwen4_keeps_message_ends_and_picture_offsets() {
    let mut req = ChatRequest::new(vec![Message::text(Role::User, "before")]);
    req.messages[0].push_image(vec![7]);
    req.messages[0].push_text("after");
    let tokenizer = || Tokenizer {
        marked: |_| Ok(vec![0]),
        plain: |_| unreachable!(),
        id: |_| unreachable!(),
        bos: None,
    };
    let format = Format::named("qwen4").unwrap();
    let built = format.encoded_as_written(&req, tokenizer, &|_| Ok(Span::new(&[1], 2, 1, &[3])));
    assert!(matches!(built, Some(Ok(e)) if e.ends == [3, 10] && e.media == [6]));
}
