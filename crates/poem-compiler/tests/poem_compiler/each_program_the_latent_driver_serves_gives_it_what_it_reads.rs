//! A program the latent driver serves (`drivers/README.md`) gives it what it runs on: a latent
//! space (and the waveform it decodes to, for sound; one that compresses time, for video), the
//! `schedule` reading, a prompt one tokenizer's `text` rows or what its conditions make of it,
//! and a denoiser that reads nothing the driver does not bind (`drivers/latent`).

use std::collections::BTreeSet;

use poem::star::{Knobs, Program, Source};
use poem_ir::{Def, Dim, GeomKind, InputAxis, Operands, Platform, RowCount, RuntimeInput, Ty};

/// What the driver binds of a denoiser's lanes.
const BOUND: [&str; 14] = [
    "latents",
    "opening",
    "timestep",
    "fps",
    "target_timestep",
    "guidance",
    "image_size",
    "references",
    "pictured",
    "context",
    "length",
    "seconds_start",
    "seconds_total",
    "skips",
];

/// What the lanes the driver denoises by never read: the `schedule` reading's, `vae.encode`'s
/// (a picture's or a sound's), the `given` positions', a `reference` picture's and the `noise` a
/// decoder that draws reads, its cells' `places` (`vae.decode`), and a picture's read among a
/// prompt's words.
const ELSEWHERE: [&str; 11] = [
    "steps",
    "latent_cells",
    "pixels",
    "audio",
    "positions",
    "reference",
    "noise",
    "places",
    "given",
    "rows",
    "place",
];

/// The programs of the diffusion families the driver serves.
const SERVED: [&str; 16] = [
    "flux(size=dev)",
    "flux(size=schnell)",
    "flux2(size=dev).poem",
    "flux2(size=klein_4b).poem",
    "flux2(size=klein_9b).poem",
    "flux3(size=klein)",
    "hunyuan3_image(size=80b_a13b)",
    "hunyuan3_image(size=80b_a13b_instruct)",
    "krea2(size=12b)",
    "moss_image(size=5b)",
    "p_image(size=oss)",
    "qwen_image(size=2p1)",
    "sd15(size=base)",
    "sd35(size=large)",
    "sdxl(size=base_1p0)",
    "z_image(size=turbo)",
];

/// Those of [`SERVED`] and [`FILMED`] whose release samples without guidance: distilled, its
/// pipeline guiding none of it (`latent.guidance` `none`).
const UNGUIDED: [&str; 7] = [
    "flux(size=schnell)",
    "flux2(size=klein_4b).poem",
    "flux2(size=klein_9b).poem",
    "flux3(size=klein)",
    "p_image(size=oss)",
    "ltx2(size=2p5)",
    "ltx2(size=2p5,decoder=diffusion)",
];

/// The sound families it serves (`/v1/audio/generations`).
const SOUNDED: [&str; 2] = ["moss_sound2(size=1p3b)", "stable_audio(size=open_1p0)"];

/// The song families it serves (`/v1/audio/generations` with `lyrics`), whose denoiser also
/// reads what the driver's composing stage lays out (`drivers/latent/src/compose.rs`).
const SUNG: [&str; 1] = ["ace_music(size=v1_flash)"];

/// The video families it serves (`/v1/videos/generations`).
const FILMED: [&str; 6] = [
    "wan2(size=t2v_1p3b)",
    "wan2(size=i2v_a14b)",
    "mova(size=360p)",
    "hunyuan_video(size=13b)",
    "ltx2(size=2p5)",
    "ltx2(size=2p5,decoder=diffusion)",
];

/// Those it cannot sample: a prompt read under tokenizers no condition states, a conditioning
/// the driver does not bind or does not meet, a clip, or no text encoder or tokenizer (a one-step
/// restorer, served apart: [`RESTORERS`]).
const APART: [&str; 3] = [
    "kandinsky_sr(size=2p0)",
    "wan2(size=t2v_a14b)",
    "wan2(size=ti2v_5b)",
];

/// One encoding a condition states: the reading, its output and the tokenizer it is read by.
struct Encoding {
    reading: String,
    output: String,
    tokenizer: String,
}

/// The program's meta (`program(..., meta = ...)`).
fn meta(program: &Program) -> serde_json::Value {
    serde_json::from_str(&program.meta()).expect("meta is JSON")
}

/// Each denoiser input a prompt makes, as the program's meta states it (`conditions`): the input
/// and its blocks' encodings.
fn conditions(program: &Program) -> Vec<(String, Vec<Vec<Encoding>>)> {
    let meta = meta(program);
    let Some(stated) = meta.get("conditions").and_then(serde_json::Value::as_array) else {
        return Vec::new();
    };
    let text = |v: &serde_json::Value, key: &str| {
        v.get(key)
            .and_then(serde_json::Value::as_str)
            .unwrap_or_else(|| panic!("a condition's `{key}`: {v}"))
            .to_string()
    };
    stated
        .iter()
        .map(|c| {
            let blocks = c["blocks"].as_array().expect("blocks").iter().map(|block| {
                block
                    .as_array()
                    .expect("a block")
                    .iter()
                    .map(|e| Encoding {
                        reading: text(e, "reading"),
                        output: text(e, "output"),
                        tokenizer: text(e, "tokenizer"),
                    })
                    .collect()
            });
            (text(c, "input"), blocks.collect())
        })
        .collect()
}

fn opened(entry: &str) -> Program {
    crate::programs::program(entry)
}

/// The inputs `entry` reads that the driver neither binds, nor makes as its conditions state,
/// nor leaves to another lane.
fn unbound(entry: &str, program: &Program) -> BTreeSet<String> {
    let trace = program
        .trace(entry, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    let made: BTreeSet<String> = conditions(program).into_iter().map(|(i, _)| i).collect();
    (trace.inputs.iter().map(|i| i.name.clone()))
        .filter(|n| !BOUND.contains(&n.as_str()) && !ELSEWHERE.contains(&n.as_str()))
        .filter(|n| !made.contains(n))
        .collect()
}

#[test]
fn a_program_the_latent_driver_serves_gives_it_what_it_reads() {
    for entry in SERVED.into_iter().chain(SOUNDED).chain(FILMED) {
        let program = opened(entry);
        let latent = meta(&program)["latent"].clone();
        for fact in ["channels", "spatial_compression", "first_frames"] {
            assert!(
                latent[fact].as_i64().is_some_and(|n| n >= 1),
                "{entry}: no `latent.{fact}`"
            );
        }
        let audio = meta(&program)["audio"].clone();
        if SOUNDED.contains(&entry) {
            for fact in ["sample_rate", "channels", "longest", "window"] {
                assert!(
                    audio[fact].as_i64().is_some_and(|n| n >= 1),
                    "{entry}: no `audio.{fact}`"
                );
            }
        } else if FILMED.contains(&entry) {
            assert!(
                latent["temporal_compression"]
                    .as_i64()
                    .is_some_and(|n| n > 1),
                "{entry} films"
            );
        } else {
            assert_eq!(latent["temporal_compression"], 1, "{entry} draws pictures");
            assert!(audio.is_null(), "{entry} draws pictures");
        }
        let trace = program
            .trace(entry, Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
        let reads = |reading: &str| {
            (trace.facts.check("reading", reading)).unwrap_or_else(|e| panic!("{entry}: {e}"));
        };
        let stated = conditions(&program);
        if stated.is_empty() {
            assert_eq!(program.tokenizers().len(), 1, "{entry}: one tokenizer");
        }
        // (`context` the `text` reading's rows where no condition makes it)
        if !stated.iter().any(|(input, _)| input == "context") {
            reads("text");
        }
        stated_as_it_has(entry, &program);
        assert!(
            meta(&program)["format"].as_str().is_some(),
            "{entry}: its meta states the `format` its prompts are written in"
        );
        // (`skips` is bound of what the meta states of it)
        let skips = meta(&program)["skips"].clone();
        let read = (trace.values.iter()).find_map(|decl| match (&decl.def, &decl.ty) {
            (Def::Input(RuntimeInput::Guest { id, .. }), Ty::Tensor { shape, .. }) => {
                let name = trace.inputs[*id as usize].name.as_str();
                match shape.last() {
                    Some(Dim::Const(width)) if name == "skips" => Some((name, *width)),
                    _ => None,
                }
            }
            _ => None,
        });
        assert_eq!(
            read,
            skips["input"].as_str().zip(skips["blocks"].as_u64()),
            "{entry}: its `skips`, as its denoiser reads them"
        );
        let embedded = trace.inputs.iter().any(|i| i.name == "guidance");
        let stated = if embedded {
            "embedded"
        } else if UNGUIDED.contains(&entry) {
            "none"
        } else {
            "cfg"
        };
        assert_eq!(
            latent["guidance"].as_str(),
            Some(stated),
            "{entry}: its `latent.guidance` is `embedded` where its denoiser reads `guidance`, \
             `none` where its release samples without guidance ([`UNGUIDED`]), else `cfg`"
        );
        for reading in ["denoise", "vae.decode", "schedule"] {
            reads(reading);
        }
        assert_eq!(unbound(entry, &program), BTreeSet::new(), "{entry}");
    }
}

/// The values the nodes of `trace` read in the readings `of` names.
fn read_in(trace: &poem_ir::Trace, of: impl Fn(&str) -> bool) -> BTreeSet<usize> {
    let requests = trace.facts.requests();
    // A request names no switch at its first value.
    let first = (trace.facts.declared("reading")).map(|switch| switch.values[0].as_str());
    let words: Vec<u64> = (requests.iter())
        .filter(|request| request.switch("reading").or(first).is_some_and(&of))
        .map(|request| trace.facts.word(request))
        .collect();
    (trace.nodes.iter())
        .filter(|node| words.iter().any(|&word| node.guard.holds(word)))
        .flat_map(|node| {
            let mut read = Vec::new();
            node.op.inputs(&mut read);
            read
        })
        .map(|v| v.0 as usize)
        .collect()
}

/// No program reads one clip input both to denoise and to decode, whether it states a `grid` or
/// none: a run or a tile asked of the decode would bound the clip denoised.
#[test]
fn a_denoiser_s_clip_is_no_input_of_its_decode_s() {
    let served = SERVED.iter().chain(&SOUNDED).chain(&SUNG).chain(&FILMED);
    for entry in served.chain(&VIDEO) {
        let trace = opened(entry)
            .trace(entry, Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
        let read = |reading: &str| -> BTreeSet<u32> {
            (read_in(&trace, |name| name == reading).into_iter())
                .filter_map(|v| match trace.values[v].def {
                    Def::Input(RuntimeInput::Guest {
                        id,
                        axis: InputAxis::Voxel,
                        ..
                    }) => Some(id),
                    _ => None,
                })
                .collect()
        };
        let (denoised, decoded) = (read("denoise"), read("vae.decode"));
        assert!(!decoded.is_empty(), "{entry}: its decode reads no clip");
        assert!(denoised.is_disjoint(&decoded), "{entry}");
    }
}

/// Each program the driver serves names, by its meta, the tokenizer each reading reads a
/// prompt by, as the driver resolves it: each encoding a condition states names one the
/// program has, and the `text` reading (where it makes `context`) reads by the one
/// `text.tokenizer` names, else the program's only one; a program of several states which.
#[test]
fn each_program_resolves_its_tokenizers_by_what_its_meta_states() {
    for entry in SERVED.into_iter().chain(SOUNDED).chain(FILMED) {
        let program = opened(entry);
        let has: Vec<&String> = program.tokenizers().keys().collect();
        let stated = conditions(&program);
        for (input, blocks) in &stated {
            for encoding in blocks.iter().flatten() {
                assert!(
                    has.contains(&&encoding.tokenizer),
                    "{entry}: `{input}` is read by a tokenizer `{}` it has not: it has {has:?}",
                    encoding.tokenizer
                );
            }
        }
        if stated.iter().any(|(input, _)| input == "context") {
            continue;
        }
        match &meta(&program)["text"]["tokenizer"] {
            serde_json::Value::String(name) => assert!(
                has.contains(&name),
                "{entry}: `text.tokenizer` is `{name}`, which it has not: it has {has:?}"
            ),
            serde_json::Value::Null => assert_eq!(
                has.len(),
                1,
                "{entry}: it has the tokenizers {has:?} and states no `text.tokenizer`, the one \
                 its `text` reading reads a prompt by"
            ),
            said => panic!("{entry}: `text.tokenizer` is a tokenizer's name, not {said}"),
        }
    }
}

#[test]
fn a_song_program_reads_what_its_composing_stage_lays_out() {
    for entry in SUNG {
        let program = opened(entry);
        let left = ["code", "frame", "kind"].map(String::from);
        assert_eq!(unbound(entry, &program), BTreeSet::from(left), "{entry}");
        let song = meta(&program)["song"].clone();
        for named in [&song["tokenizer"], &song["conditions"]["tokenizer"]] {
            let name = named.as_str().expect("a tokenizer's name");
            assert!(program.tokenizers().contains_key(name), "{entry}: {name}");
        }
    }
}

/// `entry`'s conditions, each encoding a reading's output in a tokenizer the program states,
/// for an input its denoiser reads.
fn stated_as_it_has(entry: &str, program: &Program) {
    let trace = program
        .trace(entry, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    for (input, blocks) in conditions(program) {
        assert!(
            trace.inputs.iter().any(|i| i.name == input),
            "{entry}: `{input}` is no input"
        );
        for encoding in blocks.iter().flatten() {
            (trace.facts.check("reading", &encoding.reading))
                .unwrap_or_else(|e| panic!("{entry}: {e}"));
            assert!(
                trace.outputs.iter().any(|o| o.name == encoding.output),
                "{entry}: no output `{}`",
                encoding.output
            );
            assert!(
                program.tokenizers().contains_key(&encoding.tokenizer),
                "{entry}: no tokenizer `{}`",
                encoding.tokenizer
            );
        }
    }
}

#[test]
fn each_program_stating_conditions_names_what_it_has() {
    let dir = crate::programs::models();
    let mut stating = Vec::new();
    for file in std::fs::read_dir(&dir).expect("the models") {
        let name = file
            .expect("an entry")
            .file_name()
            .into_string()
            .expect("UTF-8");
        if !name.ends_with(".poem") {
            continue;
        }
        let Ok(program) = Program::open(&Source::dir(&dir), &name) else {
            continue;
        };
        if !conditions(&program).is_empty() {
            stated_as_it_has(&name, &program);
            stating.push(name);
        }
    }
    stating.sort();
    assert_eq!(
        stating,
        [
            "flux.poem",
            "hunyuan_video.poem",
            "sd15.poem",
            "sd35.poem",
            "sdxl.poem"
        ]
    );
}

/// Every program stating a latent space states how its release guides it (`latent.guidance`),
/// never left to a default the driver would refuse at load: `embedded` exactly where its
/// denoiser reads `guidance`, else `cfg` or `none`.
#[test]
fn each_latent_program_states_how_its_release_guides_it() {
    let dir = crate::programs::models();
    let mut stating = Vec::new();
    let entries = (std::fs::read_dir(&dir).expect("the models"))
        .map(|file| {
            file.expect("an entry")
                .file_name()
                .into_string()
                .expect("UTF-8")
        })
        .filter(|name| name.ends_with(".poem"))
        .map(|name| (name, true))
        .chain(
            SERVED
                .iter()
                .chain(&SOUNDED)
                .chain(&FILMED)
                .chain(&APART)
                .chain(&VIDEO)
                .map(|e| (e.to_string(), false)),
        )
        .chain([("minimax_h3(size=image)".to_string(), false)]);
    for (entry, file) in entries {
        // (a file that opens to no program at its defaults is no latent program's)
        let Ok(program) = poem_compiler::catalog::open_spelled(&Source::dir(&dir), &entry) else {
            assert!(file, "`{entry}` opens");
            continue;
        };
        // (a `latent` that is no latent space, as speech's flow states
        // one, states its guidance where its own sampling does)
        let latent = meta(&program)["latent"].clone();
        if latent["channels"].is_null() {
            continue;
        }
        let trace = program
            .trace(&entry, Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
        let embedded = trace.inputs.iter().any(|i| i.name == "guidance");
        let guidance = latent["guidance"].as_str();
        assert!(
            if embedded {
                guidance == Some("embedded")
            } else {
                matches!(guidance, Some("cfg" | "none"))
            },
            "{entry}: its `latent.guidance` is `embedded` where its denoiser reads `guidance`, \
             else `cfg` or `none`; it states {guidance:?}"
        );
        if file {
            stating.push(entry);
        }
    }
    stating.sort();
    assert_eq!(
        stating,
        [
            "ace_music.poem",
            "flux.poem",
            "flux2.poem",
            "flux3.poem",
            "hunyuan3_image.poem",
            "hunyuan_video.poem",
            "kandinsky_sr.poem",
            "krea2.poem",
            "ltx2.poem",
            "minimax_h3.poem",
            "moss_image.poem",
            "moss_sound2.poem",
            "mova.poem",
            "p_image.poem",
            "qwen_image.poem",
            "sd15.poem",
            "sd35.poem",
            "sdxl.poem",
            "stable_audio.poem",
            "wan2.poem",
            "z_image.poem",
        ]
    );
}

/// Every latent program reading its prompt through `text` as `context` (not
/// through a condition making `context`, whose encodings each state their own
/// `tokens`) states how its release reads one, never left to a default the
/// driver would refuse when it reads the meta: `text.max_tokens` a count or
/// `none`, `text.pad` a `multiple` or `none`.
#[test]
fn each_latent_program_states_how_its_release_reads_a_prompt() {
    let dir = crate::programs::models();
    let mut stating = Vec::new();
    let entries = (std::fs::read_dir(&dir).expect("the models"))
        .map(|file| {
            file.expect("an entry")
                .file_name()
                .into_string()
                .expect("UTF-8")
        })
        .filter(|name| name.ends_with(".poem"))
        .map(|name| (name, true))
        .chain(
            (SERVED
                .iter()
                .chain(&SOUNDED)
                .chain(&FILMED)
                .chain(&APART)
                .chain(&VIDEO))
            .map(|e| (e.to_string(), false)),
        )
        .chain([("minimax_h3(size=image)".to_string(), false)]);
    for (entry, file) in entries {
        let Ok(program) = poem_compiler::catalog::open_spelled(&Source::dir(&dir), &entry) else {
            assert!(file, "`{entry}` opens");
            continue;
        };
        let meta = meta(&program);
        let made = conditions(&program);
        if meta["latent"]["channels"].is_null() || made.iter().any(|(input, _)| input == "context")
        {
            continue;
        }
        let trace = program
            .trace(&entry, Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
        // (a denoiser of no prompt states no `text` and reads no `context`)
        let reads = trace.inputs.iter().any(|input| input.name == "context");
        if meta["text"].is_null() && !reads {
            continue;
        }
        let text = &meta["text"];
        let reading = text["reading"]
            .as_str()
            .unwrap_or_else(|| panic!("{entry}: it names no `text.reading`"));
        assert!(
            trace.facts.check("reading", reading).is_ok(),
            "{entry}: its `text.reading` is `{reading}`, a reading it has not"
        );
        let max = &text["max_tokens"];
        assert!(
            max.as_u64().is_some_and(|n| n > 0) || max.as_str() == Some("none"),
            "{entry}: its `text.max_tokens` is a count or `none`, not {max}"
        );
        let cut = &text["cut"];
        assert!(
            if max.is_u64() {
                matches!(cut.as_str(), Some("end" | "prompt"))
            } else {
                cut.is_null()
            },
            "{entry}: a `text.max_tokens` count states its `text.cut`, `end` or `prompt`; \
             `none` states none: it states {cut}"
        );
        let pad = &text["pad"];
        assert!(
            pad.as_str() == Some("none") || pad["multiple"].as_u64().is_some_and(|n| n > 0),
            "{entry}: its `text.pad` is a `multiple` or `none`, not {pad}"
        );
        if file {
            stating.push(entry);
        }
    }
    stating.sort();
    assert_eq!(
        stating,
        [
            "ace_music.poem",
            "flux2.poem",
            "flux3.poem",
            "hunyuan3_image.poem",
            "hunyuan_video.poem",
            "krea2.poem",
            "ltx2.poem",
            "minimax_h3.poem",
            "moss_image.poem",
            "moss_sound2.poem",
            "mova.poem",
            "p_image.poem",
            "qwen_image.poem",
            "stable_audio.poem",
            "wan2.poem",
            "z_image.poem",
        ]
    );
}

/// The one-step restorers the driver serves apart from its sampler (`drivers/latent`
/// `restore`).
const RESTORERS: [&str; 1] = ["kandinsky_sr(size=2p0)"];

/// A restorer's `denoise` reads its latent and the lane input its meta names its timestep's
/// index by, nothing else; each factor's timestep is one its denoiser was baked at, its
/// default factor one it states and its tile whole latents of every factor's source tile.
#[test]
fn a_restorer_steps_from_timesteps_its_denoiser_was_baked_at() {
    for entry in RESTORERS {
        let program = opened(entry);
        let meta = meta(&program);
        let restore = &meta["latent"]["restore"];
        let numbers = |key: &str| -> Vec<f64> {
            (restore[key].as_array())
                .unwrap_or_else(|| panic!("{entry}: `latent.restore.{key}`"))
                .iter()
                .map(|v| v.as_f64().expect("a number"))
                .collect()
        };
        let baked = numbers("baked");
        let factors = numbers("factors");
        for t in numbers("timesteps") {
            assert!(
                baked.iter().any(|b| (b - t).abs() <= 1e-6),
                "{entry}: the timestep {t} is not one its denoiser was baked at"
            );
        }
        let default = restore["default"].as_f64().expect("a default factor");
        assert!(factors.contains(&default), "{entry}: its default factor");
        let tile = restore["tile"].as_u64().expect("a tile");
        let sc = meta["latent"]["spatial_compression"]
            .as_u64()
            .expect("a compression");
        assert!(
            factors.iter().all(|&f| tile.is_multiple_of(f as u64)) && tile.is_multiple_of(sc),
            "{entry}: a tile of {tile} pixels is no whole source tile or latents"
        );
        let index = restore["index"].as_str().expect("an index input");
        let trace = program
            .trace(entry, Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
        let read: BTreeSet<&str> = (trace.inputs.iter())
            .map(|i| i.name.as_str())
            .filter(|n| !ELSEWHERE.contains(n))
            .collect();
        assert_eq!(read, BTreeSet::from(["latents", index]), "{entry}");
    }
}

#[test]
fn a_program_the_latent_driver_cannot_serve_reads_what_it_does_not_bind() {
    for entry in APART {
        opened(entry);
    }
}

/// A size a program states its release samples a plain request at (`sampling.size`) is one it
/// serves: whole latents, none past what a lane of its widest `latents` reads at most, so that
/// a plain request is never the one refused.
#[test]
fn each_stated_size_is_one_the_program_reads() {
    let mut stating = Vec::new();
    for entry in SERVED
        .iter()
        .chain(&SOUNDED)
        .chain(&FILMED)
        .chain(&APART)
        .chain(&["minimax_h3(size=image)"])
    {
        let program = opened(entry);
        let meta = meta(&program);
        let Some(size) = meta.pointer("/sampling/size") else {
            continue;
        };
        let side = |key: &str| {
            size[key]
                .as_u64()
                .unwrap_or_else(|| panic!("{entry}: {size}"))
        };
        let (width, height) = (side("width"), side("height"));
        let f = meta["latent"]["spatial_compression"]
            .as_u64()
            .expect("a picture's compression");
        assert!(
            width % f == 0 && height % f == 0,
            "{entry}: its stated {width}x{height} is no whole latent of {f} pixels"
        );
        let cells = u32::try_from((width / f) * (height / f)).expect("cells");
        let trace = program
            .trace(entry, Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
        // (a picture's: a clip's latents are its frames' too, which no
        // stated size counts)
        let picture = meta["latent"]["temporal_compression"]
            .as_u64()
            .is_none_or(|t| t <= 1);
        // (a program of several streams reads a `latents` in each, a
        // sound's beside the picture's: the picture's is the widest)
        let most = (trace.inputs.iter().filter(|i| i.name == "latents"))
            .map(|input| input.rows.and_then(RowCount::most))
            .try_fold(0, |widest, most| most.map(|most| widest.max(most)));
        assert!(
            most.is_none_or(|most| cells <= most),
            "{entry}: its stated {width}x{height} is {cells} latents, past the {most:?} \
             its widest `latents` reads"
        );
        let mut defaulted = 0;
        for input in trace.inputs.iter().filter(|i| i.name == "latents") {
            // A reading a plain request passes through states the latents
            // its default size reads, the floor a load seats: from the one
            // size the meta publishes, never stated twice (an edit's
            // reference, read at its picture's size, states none).
            assert!(
                input
                    .default
                    .is_none_or(|default| picture && default == cells),
                "{entry}: its stated {width}x{height} is {cells} latents, and a `latents` it \
                 reads states {:?} at its default size",
                input.default
            );
            defaulted += usize::from(input.default.is_some());
        }
        assert!(
            !picture || defaulted > 0,
            "{entry}: no `latents` it reads states its default size's {cells}"
        );
        stating.push(*entry);
    }
    assert_eq!(
        stating,
        [
            "flux(size=dev)",
            "flux(size=schnell)",
            "flux2(size=dev).poem",
            "flux2(size=klein_4b).poem",
            "flux2(size=klein_9b).poem",
            "flux3(size=klein)",
            "hunyuan3_image(size=80b_a13b)",
            "hunyuan3_image(size=80b_a13b_instruct)",
            "krea2(size=12b)",
            "moss_image(size=5b)",
            "p_image(size=oss)",
            "qwen_image(size=2p1)",
            "sd15(size=base)",
            "sd35(size=large)",
            "sdxl(size=base_1p0)",
            "z_image(size=turbo)",
            "wan2(size=t2v_1p3b)",
            "wan2(size=i2v_a14b)",
            "mova(size=360p)",
            "hunyuan_video(size=13b)",
            "ltx2(size=2p5)",
            "ltx2(size=2p5,decoder=diffusion)",
            "wan2(size=t2v_a14b)",
            "wan2(size=ti2v_5b)",
            "minimax_h3(size=image)",
        ]
    );
}

/// A video denoiser the driver's samplers bind as they bind a picture's: one lane a stream.
const VIDEO: [&str; 1] = ["minimax_h3(size=fl2va)"];

/// Every denoiser a sampler drives reads its `timestep` one value a lane: a lane is one
/// stream, so a stream timed apart from another is a lane of its own, not a column of one.
#[test]
fn each_denoiser_reads_one_timestep_a_lane() {
    for entry in SERVED.iter().chain(&APART).chain(&VIDEO) {
        let trace = opened(entry)
            .trace(entry, Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
        for decl in &trace.values {
            let Def::Input(RuntimeInput::Guest {
                id, axis, width, ..
            }) = decl.def
            else {
                continue;
            };
            if trace.inputs[id as usize].name == "timestep" {
                assert_eq!(
                    (axis, width),
                    (InputAxis::Lane, 1),
                    "{entry}: `timestep` is read {width} wide on {axis:?}"
                );
            }
        }
    }
}

/// Stable Audio guides as its release does where a request names no negative: beside zeros where
/// the prompt's rows go (`latent.negative = "zeros"`), its seconds' context rows zeroed with them
/// (read where its context's `length` is a prompt's, which the zeros make 0), its global row the
/// prompt's.
#[test]
fn stable_audio_guides_beside_zeros_its_seconds_rows_too() {
    let entry = "stable_audio(size=open_1p0)";
    let program = opened(entry);
    assert_eq!(
        meta(&program)["latent"]["negative"],
        "zeros",
        "{entry}: its release's unconditional is zeros"
    );
    let trace = program
        .trace(entry, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    for input in ["context", "length", "seconds_start", "seconds_total"] {
        assert!(
            trace.inputs.iter().any(|i| i.name == input),
            "{entry}: its denoiser reads `{input}`"
        );
    }
}

/// A clip's sound decoded as its meta states it (`latent.sound`): its stream a value of the
/// `stream` switch the denoiser samples a latent on, rows of its own, and its reading one the
/// program states, reading that stream out as the output it names, at a rate and channels past
/// 0. A program stating none is served silent.
#[test]
fn each_stated_sound_is_one_its_program_decodes() {
    let every = (SERVED.iter())
        .chain(&SOUNDED)
        .chain(&FILMED)
        .chain(&APART)
        .chain(&VIDEO);
    for entry in every {
        let program = opened(entry);
        let meta = meta(&program);
        let Some(sound) = meta["latent"].get("sound") else {
            continue;
        };
        let text = |key: &str| {
            sound[key]
                .as_str()
                .unwrap_or_else(|| panic!("{entry}: `latent.sound` states no `{key}`: {sound}"))
                .to_string()
        };
        let (stream, reading, output) = (text("stream"), text("reading"), text("output"));
        for key in ["rate", "channels"] {
            assert!(
                sound[key].as_u64().is_some_and(|n| n > 0),
                "{entry}: `latent.sound.{key}` is {}",
                sound[key]
            );
        }
        assert!(
            meta["latent"]["stream_rates"].get(&stream).is_some(),
            "{entry}: its sound's stream `{stream}` states no `latent.stream_rates`"
        );
        let trace = program
            .trace(entry, Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
        for (switch, value) in [("reading", &reading), ("stream", &stream)] {
            trace
                .facts
                .check(switch, value)
                .unwrap_or_else(|e| panic!("{entry}: {e}"));
        }
        assert!(
            trace.outputs.iter().any(|o| o.name == output),
            "{entry}: its sound is read out as `{output}`, which no reading writes"
        );
    }
}

/// Each stream a program denoises beside its clip (its sound's, or one it states a rate for),
/// as the driver samples it: a latent of the stream's own name, read
/// as rows, as many as its stated rate (`latent.stream_rates`) makes of the clip's seconds. Read
/// as cells of a clip instead, the driver lays it on the clip's own grid, a sound as many rows as
/// the picture.
#[test]
fn each_stream_beside_the_clip_reads_rows_of_its_own_at_its_stated_rate() {
    let every = (SERVED.iter())
        .chain(&SOUNDED)
        .chain(&FILMED)
        .chain(&APART)
        .chain(&VIDEO);
    let mut beside = Vec::new();
    for entry in every {
        let program = opened(entry);
        let latent = meta(&program)["latent"].clone();
        let mut streams = BTreeSet::new();
        streams.extend(
            latent["stream_rates"]
                .as_object()
                .into_iter()
                .flatten()
                .map(|(s, _)| s.clone()),
        );
        streams.extend(latent["sound"]["stream"].as_str().map(str::to_string));
        streams.remove("latents");
        if streams.is_empty() {
            continue;
        }
        let trace = program
            .trace(entry, Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
        for stream in &streams {
            let axis = trace.values.iter().find_map(|decl| match decl.def {
                Def::Input(RuntimeInput::Guest { id, axis, .. })
                    if trace.inputs[id as usize].name == *stream =>
                {
                    Some(axis)
                }
                _ => None,
            });
            assert_eq!(
                axis,
                Some(InputAxis::Row),
                "{entry}: denoises `{stream}` beside its clip, and reads no `{stream}` latent as rows"
            );
            assert!(
                latent["stream_rates"][stream]
                    .as_f64()
                    .is_some_and(|r| r > 0.0),
                "{entry}: denoises `{stream}` beside its clip, and states no `latent.stream_rates.{stream}`"
            );
            // (as many rows as the clip's seconds make: no lane is held to
            // one count of them)
            for input in trace.inputs.iter().filter(|i| i.name == *stream) {
                assert!(
                    !matches!(input.rows, Some(RowCount::Exact(_))),
                    "{entry}: its `{stream}` rows are a clip's seconds' worth, and it holds a lane \
                     to exactly {:?}",
                    input.rows
                );
            }
        }
        // (the rows its load seats for them in its default clip, beside the
        // picture's)
        let rows = poem::meta::latent_rows(&program.meta(), None, 1)
            .unwrap_or_else(|| panic!("{entry}: its default clip's rows are unstated"));
        beside.push((entry.to_string(), rows.fire.streams));
    }
    // As many as its release counts, which the driver fires: a row short, and
    // a load holding its default exactly draws it at half its length.
    let counted = [
        ("mova(size=360p)", 403),
        ("ltx2(size=2p5)", 126),
        ("ltx2(size=2p5,decoder=diffusion)", 126),
        ("minimax_h3(size=fl2va)", 414),
    ];
    assert_eq!(
        beside,
        counted.map(|(entry, rows)| (entry.to_string(), rows))
    );
}

/// A video decoder the driver feeds as its meta states: the clip held out to `decode_frames`
/// latent frames, and each stream of `decode_streams` a lane of its ids beside the clip's, a
/// value of the `stream` switch its `vae.decode` reading reads.
#[test]
fn each_video_decoder_reads_the_streams_its_meta_appends() {
    for entry in VIDEO {
        let program = opened(entry);
        let latent = meta(&program)["latent"].clone();
        assert!(
            latent["decode_frames"].as_u64().is_some_and(|n| n > 0),
            "{entry}: no `latent.decode_frames` in {latent}"
        );
        let streams = latent["decode_streams"]
            .as_object()
            .unwrap_or_else(|| panic!("{entry}: no `latent.decode_streams` in {latent}"));
        assert!(!streams.is_empty(), "{entry}: its decode appends no stream");
        let trace = program
            .trace(entry, Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
        trace
            .facts
            .check("reading", "vae.decode")
            .unwrap_or_else(|e| panic!("{entry}: {e}"));
        for (name, rows) in streams {
            assert!(
                rows.as_u64().is_some_and(|n| n > 0),
                "{entry}: `{name}` appends {rows}"
            );
            trace
                .facts
                .check("stream", name)
                .unwrap_or_else(|e| panic!("{entry}: {e}"));
        }
    }
}

/// Each FLUX.2 release reads a prompt padded out to 512 rows, [dev]'s as [klein]'s: the
/// model states it (`text.pad`), never left unstated.
#[test]
fn each_flux2_size_reads_its_prompt_padded_to_512_rows() {
    for entry in [
        "flux2(size=dev).poem",
        "flux2(size=klein_4b).poem",
        "flux2(size=klein_9b).poem",
    ] {
        let text = &meta(&opened(entry))["text"];
        assert_eq!(
            (&text["max_tokens"], &text["cut"], &text["pad"]),
            (
                &512.into(),
                &"end".into(),
                &serde_json::json!({"multiple": 512})
            ),
            "{entry}"
        );
    }
}

/// HunyuanVideo's release reads a prompt twice: in its video template through Llama
/// (`context`, the `text` reading's rows, its format's), and as given through CLIP-L, cut or
/// padded to 77, its pooled row at the end of text (`pooled`, a condition's).
#[test]
fn hunyuan_video_states_its_pooled_text_as_clip_l_s_end_of_text() {
    let meta = meta(&opened("hunyuan_video(size=13b)"));
    assert_eq!(meta["format"], "hunyuan_video");
    assert_eq!(
        meta["conditions"],
        serde_json::json!([{"input": "pooled", "blocks": [[{
            "reading": "clip", "tokenizer": "tokenizer_2", "output": "hidden", "tokens": 77,
            "rows": "end"
        }]]}])
    );
}

/// Krea 2's release cuts a prompt's own ids before writing its template's 5-token suffix whole,
/// 546 ids in all: the model states the cut on the prompt.
#[test]
fn krea2_cuts_its_prompt_before_its_template_s_suffix() {
    assert_eq!(
        meta(&opened("krea2(size=12b)"))["text"],
        serde_json::json!({
            "reading": "text", "max_tokens": 546, "cut": "prompt", "pad": "none"
        })
    );
}

/// qwen_image's one attention a lane's stated mask reaches reads its prompt's rows alone, as
/// queries and as keys: the driver states a mask over the text rows (causal) and none over a
/// picture's, whose rows attend their whole group unmasked, so no mask of a group's every row by
/// every row is ever laid.
#[test]
fn qwen_image_states_its_mask_over_its_text_rows_alone() {
    let entry = "qwen_image(size=2p1)";
    let trace = opened(entry)
        .trace(entry, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    let text = (trace.facts.table.iter())
        .position(|fact| {
            *fact
                == poem_ir::Fact::Switch {
                    name: "stream".into(),
                    value: "context".into(),
                }
        })
        .expect("qwen_image switches its `context` stream");
    let bit = 1u32 << text;
    let select = |id: poem_ir::ValueId| match &trace.values[id.0 as usize].def {
        Def::Input(RuntimeInput::Geometry {
            kind: poem_ir::GeomKind::GroupIndptr { select },
        }) => *select,
        other => panic!("{entry}: a ragged attention's bounds are {other:?}"),
    };
    // (whether a selection holds the text rows: 1, none of them: 0)
    let reads_text = |s: poem_ir::Selection| (s.mask & bit != 0).then_some(s.value & bit != 0);
    let mut stated = 0;
    for node in &trace.nodes {
        let poem_ir::Operation::Attn(poem_ir::Attn::Ragged {
            q_indptr,
            kv_indptr,
            mask,
            ..
        }) = &node.op
        else {
            continue;
        };
        let (q, kv) = (
            reads_text(select(*q_indptr)),
            reads_text(select(*kv_indptr)),
        );
        if *mask == poem_ir::RaggedMask::Stated {
            stated += 1;
            assert_eq!(
                (q, kv),
                (Some(true), Some(true)),
                "{entry}: its stated mask reaches past its text rows"
            );
        } else {
            assert_eq!(
                q,
                Some(false),
                "{entry}: an unmasked attention's queries hold text rows"
            );
        }
    }
    assert!(
        stated > 0,
        "{entry}: no attention reads its lanes' stated mask"
    );
}

/// The multiple of a picture's side its program reads (`latent.size_multiple`, in pixels; a
/// latent's, `spatial_compression`, where it states none) is the one its denoiser's grids need:
/// each grid it reads group bounds at (`GroupIndptrAt`'s `down`) and each patch it cuts the
/// latents into tokens by (`TokenGrid`'s `p`) divides each side of the latents, so that a size
/// the driver names as drawn is one the host does not refuse as indivisible. A patch in time is
/// the clip's frame grid's, apart; and a grid another reading cuts a picture by (an edit's, for
/// a tower), its own.
#[test]
fn each_stated_size_multiple_is_the_one_its_grids_need() {
    let lcm = |a: u32, b: u32| {
        let (mut x, mut y) = (a, b);
        while y != 0 {
            (x, y) = (y, x % y);
        }
        a / x * b
    };
    let mut stating = Vec::new();
    for entry in SERVED.iter().chain(&SOUNDED).chain(&FILMED).chain(&APART) {
        let program = opened(entry);
        let meta = meta(&program);
        let trace = program
            .trace(entry, Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
        let mut grid = 1;
        for value in read_in(&trace, |reading| reading.starts_with("denoise")) {
            let decl = &trace.values[value];
            if let Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::GroupIndptrAt { down, .. },
            }) = &decl.def
            {
                assert_eq!(
                    down[0], 1,
                    "{entry}: a grid divided in time ({down:?}) is not stated"
                );
                assert_eq!(
                    down[1], down[2],
                    "{entry}: a grid divided unevenly ({down:?})"
                );
                grid = lcm(grid, down[1]);
            }
            if let Def::Input(RuntimeInput::TokenGrid { p }) = &decl.def {
                assert_eq!(p[1], p[2], "{entry}: a patch cut unevenly ({p:?})");
                grid = lcm(grid, p[1]);
            }
        }
        let latent = &meta["latent"];
        let f = latent["spatial_compression"].as_u64();
        let stated = latent.get("size_multiple").map(|m| {
            m.as_u64()
                .unwrap_or_else(|| panic!("{entry}: `size_multiple` is pixels, not {m}"))
        });
        if grid == 1 {
            assert!(
                stated.is_none() || stated == f,
                "{entry}: it states a size multiple {stated:?} its grids do not need"
            );
            continue;
        }
        let f = f.expect("a picture's compression");
        assert_eq!(
            stated,
            Some(f * u64::from(grid)),
            "{entry}: its denoiser reads grids of {grid} latents, of {f} pixels"
        );
        if let Some(size) = meta.pointer("/sampling/size") {
            for key in ["width", "height"] {
                let side = size[key].as_u64().expect("a side");
                assert_eq!(
                    side % (f * u64::from(grid)),
                    0,
                    "{entry}: its stated {size}"
                );
            }
        }
        stating.push(*entry);
    }
    assert_eq!(
        stating,
        [
            "flux(size=dev)",
            "flux(size=schnell)",
            "flux2(size=dev).poem",
            "flux2(size=klein_4b).poem",
            "flux2(size=klein_9b).poem",
            "flux3(size=klein)",
            "krea2(size=12b)",
            "moss_image(size=5b)",
            "p_image(size=oss)",
            "sd15(size=base)",
            "sd35(size=large)",
            "sdxl(size=base_1p0)",
            "z_image(size=turbo)",
            "wan2(size=t2v_1p3b)",
            "wan2(size=i2v_a14b)",
            "mova(size=360p)",
            "hunyuan_video(size=13b)",
            "kandinsky_sr(size=2p0)",
            "wan2(size=t2v_a14b)",
            "wan2(size=ti2v_5b)",
        ]
    );
}

/// What a program states of its sampling beside its size's (Wan 2's solver) is published with
/// it, neither in the other's place.
#[test]
fn a_program_s_own_sampling_is_published_beside_its_size_s() {
    let sampling = &meta(&opened("wan2(size=t2v_1p3b)"))["sampling"];
    assert_eq!(sampling["solver"]["kind"], "unipc", "{sampling}");
    assert_eq!(
        (&sampling["steps"], &sampling["frames"]),
        (&50.into(), &81.into()),
        "{sampling}"
    );
}

/// Wan 2.2 T2V-A14B states its card's guidance one an expert, 4.0 its high-noise expert's and
/// 3.0 its low-noise one's, at 40 steps; the same size as one denoiser (`experts=1`) stating
/// two is refused as it opens, naming both counts.
#[test]
fn a_guidance_one_an_expert_is_one_each_expert() {
    let stated = meta(&opened("wan2(size=t2v_a14b)"))["sampling"].clone();
    assert_eq!(stated["steps"], 40);
    assert_eq!(stated["guidance"], serde_json::json!([4.0, 3.0]));
    let entry = "wan2(experts=1,size=t2v_a14b)";
    let Err(refused) =
        poem_compiler::catalog::open_spelled(&Source::dir(crate::programs::models()), entry)
    else {
        panic!("{entry}: two guidances for one expert open");
    };
    let refused = format!("{refused:#}");
    assert!(
        refused.contains("states 2 numbers, one an expert; this model's experts are 1"),
        "{refused}"
    );
}

/// Those that answer a request naming no `steps` with a 400 naming it, each with why: no step
/// count of its release's to state.
const NO_STEPS: [(&str, &str); 2] = [
    (
        "kandinsky_sr.poem",
        "it restores an edit's picture in one step",
    ),
    (
        "kandinsky_sr(size=2p0)",
        "it restores an edit's picture in one step",
    ),
];

/// Every latent program answers a request of a prompt alone with a step count, as the driver
/// reads one where the request names none (`drivers/latent` `picture_sampling`, and its
/// clips' the same): its schedule's pinned sigmas, else its release's `sampling.steps`. A
/// new program stating neither fails here, not at a user's request; those that cannot are
/// named, each with why ([`NO_STEPS`]). Its `sampling.size`, where stated, is a size.
#[test]
fn each_latent_program_answers_a_prompt_alone_with_a_step_count() {
    let dir = crate::programs::models();
    let entries = (std::fs::read_dir(&dir).expect("the models"))
        .map(|file| {
            file.expect("an entry")
                .file_name()
                .into_string()
                .expect("UTF-8")
        })
        .filter(|name| name.ends_with(".poem"))
        .chain(
            SERVED
                .iter()
                .chain(&SOUNDED)
                .chain(&FILMED)
                .chain(&APART)
                .chain(&VIDEO)
                .map(ToString::to_string),
        )
        .chain(["minimax_h3(size=image)".to_string()]);
    let mut without = Vec::new();
    for entry in entries {
        let Ok(program) = poem_compiler::catalog::open_spelled(&Source::dir(&dir), &entry) else {
            continue;
        };
        let meta = meta(&program);
        if meta["latent"]["channels"].is_null() {
            continue;
        }
        let pinned = meta["schedule"]["pinned_sigmas"]
            .as_array()
            .is_some_and(|sigmas| !sigmas.is_empty());
        let steps = meta["sampling"]["steps"].as_u64().filter(|&n| n > 0);
        if let Some(size) = meta["sampling"].get("size") {
            let side = |key: &str| size[key].as_u64().filter(|&v| v > 0);
            assert!(
                side("width").is_some() && side("height").is_some(),
                "{entry}: `sampling.size` is a width and a height, not {size}"
            );
        }
        if !pinned && steps.is_none() {
            without.push(entry);
        }
    }
    without.sort();
    without.dedup();
    let unnamed: Vec<&String> = (without.iter())
        .filter(|entry| !NO_STEPS.iter().any(|(named, _)| named == entry))
        .collect();
    assert!(
        unnamed.is_empty(),
        "these answer a prompt alone with \"`steps` is required\": state their release's \
         `sampling.steps`, or name them in `NO_STEPS` with why: {unnamed:?}"
    );
    // (one named that now states a count is named no longer)
    let mut named: Vec<&str> = NO_STEPS.iter().map(|(entry, _)| *entry).collect();
    named.sort_unstable();
    assert_eq!(without, named);
}

/// The voxel inputs of a program that state no most a lane, by its entry: a load seats each from
/// the room its stated needs leave. Each release's code takes a clip or a picture of any size.
const ROWS_UNSTATED: [(&str, &str); 8] = [
    ("convnext", "pixels"),
    ("depth_anything2", "features"),
    ("depth_anything2", "pixels"),
    ("flux3", "latents"),
    ("vjepa2", "video"),
    ("vocos", "mel"),
    ("wan2", "latents"),
    ("wav2vec2", "audio"),
];

/// Each voxel input of each program of the catalog, at its default size and with all its parts,
/// states the rows a request makes of it (`most`, `made_for`, or a `grid` it is read on): a
/// load sizes a voxel class by them, and one stating none can seat too few on a card whose room
/// is tight beside its weights. Those of no most are named, so that a program new to the catalog
/// states its own or is named here.
#[test]
fn each_voxel_input_states_the_rows_a_request_makes_of_it() {
    let formats = [(poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16)];
    let unstated: BTreeSet<(String, String)> =
        poem_compiler::testing::over_traced(&formats, Platform::Cuda, |row, trace| {
            let entry = row.name.split('-').next().unwrap_or(&row.name).to_string();
            let mut names = BTreeSet::new();
            for decl in &trace.values {
                let Def::Input(RuntimeInput::Guest { id, axis, .. }) = decl.def else {
                    continue;
                };
                let input = &trace.inputs[id as usize];
                if axis == InputAxis::Voxel && input.rows == Some(poem_ir::RowCount::Unbounded) {
                    names.insert((entry.clone(), input.name.clone()));
                }
            }
            names
        })
        .into_iter()
        .flatten()
        .collect();
    let traced: BTreeSet<&str> = poem_compiler::testing::traced(&formats, Platform::Cuda)
        .iter()
        .map(|(row, _)| row.name.split('-').next().unwrap_or(&row.name))
        .collect();
    let untraced: Vec<&str> = (ROWS_UNSTATED.iter().map(|&(entry, _)| entry))
        .filter(|entry| !traced.contains(entry))
        .collect();
    assert!(
        untraced.is_empty(),
        "named, and traced at none of its formats: {untraced:?}"
    );
    let named: BTreeSet<(String, String)> = ROWS_UNSTATED
        .iter()
        .map(|&(entry, input)| (entry.to_string(), input.to_string()))
        .collect();
    let new: Vec<_> = unstated.difference(&named).collect();
    let cured: Vec<_> = named.difference(&unstated).collect();
    assert!(
        new.is_empty() && cured.is_empty(),
        "voxel inputs stating no rows: {new:?}; named as stating none and now stating them: \
         {cured:?}"
    );
}
