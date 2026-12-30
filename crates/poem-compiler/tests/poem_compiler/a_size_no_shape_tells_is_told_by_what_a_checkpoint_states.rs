//! Two sizes of a family alike in every weight's shape are told apart by what
//! a checkpoint states of itself, in its configuration or its GGUF's header;
//! a checkpoint stating nothing that tells is refused, both named, and so is
//! one of more layers than the size reads. A size named is refused where the
//! checkpoint's weights are another's.

use std::path::Path;

use poem::Arg;
use poem::star::{Knobs, Program, Source};
use poem_compiler::catalog::{Deployment, entries, models_dir};
use poem_compiler::identify::{args_told, identify_entry};
use serde_json::{Map, Value, json};

fn sized(program: &Program, size: &str) -> Program {
    let args = poem::Args::new().with("size", Arg::Str(size.into()));
    (program.with_args(&args)).unwrap_or_else(|e| panic!("{size}: {e:#}"))
}

/// Of every family, each two sizes alike in shape that serve a checkpoint
/// otherwise: some statement of each format they read is one no checkpoint
/// agrees with both by, or they read formats of their own.
#[test]
fn every_two_sizes_of_one_shape_state_what_tells_them_apart() {
    let source = Source::dir(models_dir());
    let untold = |entry: &String| -> Vec<String> {
        let family = Program::open(&source, &format!("{entry}.poem")).expect("it opens");
        // (a part may be missing from a checkpoint: it tells no size)
        let shapes = |program: &Program| -> Vec<(String, Vec<u64>)> {
            let of_a_part = |name: &str| {
                let mut fields = program.parts().flat_map(|part| program.fields_of(part));
                fields.any(|field| name.starts_with(field.as_str()))
            };
            let weights = program.declared_weights(&Knobs::default(), &[]);
            let mut shapes: Vec<_> = (weights.expect("its weights").into_iter())
                .filter(|w| !of_a_part(&w.name))
                .map(|w| (w.name, w.shape))
                .collect();
            shapes.sort();
            shapes
        };
        let sizes: Vec<_> = (family.sizes().into_iter())
            .map(|size| {
                let program = sized(&family, &size);
                (shapes(&program), size, program)
            })
            .collect();
        let mut untold = Vec::new();
        for (i, (shape, a, one)) in sizes.iter().enumerate() {
            for (_, b, other) in sizes[..i].iter().filter(|(of, ..)| of == shape) {
                if one.serves().expect("it traces") == other.serves().expect("it traces") {
                    continue;
                }
                let [ours, theirs] = [one, other].map(|p| p.states().expect("it lists formats"));
                // (or read from a file of its own)
                let apart = |one: &Program, other: &Program| {
                    let [ours, theirs] =
                        [one, other].map(|p| p.checkpoint_files().unwrap_or_default());
                    ours.iter().any(|file| !theirs.contains(file))
                };
                let told = (apart(one, other) && apart(other, one))
                    || ours.len() != theirs.len()
                    || (ours.iter().zip(&theirs)).all(|(ours, theirs)| {
                        (ours.iter()).any(|a| theirs.iter().any(|b| a.excludes(b)))
                    });
                if !told {
                    untold.push(format!("{entry}: {b} and {a}"));
                }
            }
        }
        untold
    };
    let untold: Vec<String> = std::thread::scope(|scope| {
        let workers: Vec<_> = (entries().chunks(entries().len().div_ceil(16)))
            .map(|entries| {
                let of = || entries.iter().flat_map(untold).collect::<Vec<_>>();
                let stack = std::thread::Builder::new().stack_size(256 << 20);
                stack.spawn_scoped(scope, of).expect("a thread")
            })
            .collect();
        (workers.into_iter())
            .flat_map(|worker| worker.join().expect("a family's sizes"))
            .collect()
    });
    assert!(untold.is_empty(), "nothing tells apart {untold:?}");
}

/// Two sizes alike in shape, two layers deep, `a` the default, that differ in
/// what they turn by, end on and publish; each kept packed where a checkpoint
/// holds it so.
const FAMILY: &str = r#"
SIZES = {
    "a": struct(layers = 2, theta = 10000.0, eos = 1, words = wording(lacks = ["<think>"])),
    "b": struct(layers = 2, theta = 20000.0, eos = [1, 9], words = wording(has = ["<think>"])),
}
FORMS = {"packed": [True, False]}

def model(size = "a", packed = False, layers = 2):
    c = SIZES[size]

    def forward(s, inputs):
        y = s.embed(inputs.tokens())
        for layer in s.layers:
            y = layer(y)
        output("logits", s.head(y.read()))

    def checkpoints(b, s):
        def read(b, s):
            b.read(s.embed, held("embed.weight", "token_embd.weight"))
            b.read(s.head, held("head.weight", "output.weight"))
            for l, w in enumerate(s.layers):
                name = held("layers.{}.up.".format(l), "blk.{}.up.".format(l))
                if packed:
                    b.read(w, name + "packed")
                else:
                    b.read(w, name + ("weight" if has(name + "weight") else "packed"))

        held = lambda hf, gguf: hf if has("embed.weight") else gguf
        return [checkpoint(
            "hf",
            recognizes = lambda ckpt: has("embed.weight") or has("token_embd.weight"),
            states = {
                "rope_theta": c.theta,
                "generation_config.eos_token_id": c.eos,
                "chat_template": c.words,
            },
            extra = read,
        )]

    return program(
        struct(embed = embed(64, 16), layers = [linear(16, 16) for _ in range(layers)], head = linear(16, 64)),
        forward,
        checkpoints = checkpoints,
        meta = {"theta": c.theta, "packed": packed},
    )
"#;

/// The family's tensors `layers` deep, each layer's leaf `leaf`, as a
/// safetensors release names them or as a GGUF does.
fn tensors(layers: usize, leaf: &str, gguf: bool) -> Vec<(String, [u64; 2])> {
    let (embed, head, layer) = match gguf {
        true => ("token_embd.weight", "output.weight", "blk"),
        false => ("embed.weight", "head.weight", "layers"),
    };
    let mut held = vec![(embed.to_string(), [64, 16]), (head.to_string(), [64, 16])];
    held.extend((0..layers).map(|l| (format!("{layer}.{l}.up.{leaf}"), [16, 16])));
    held
}

/// A release of `held` beside the files `beside`, each a name and its JSON.
fn release(held: Vec<(String, [u64; 2])>, beside: &[(&str, Value)]) -> tempfile::TempDir {
    let (mut header, mut at) = (Map::new(), 0);
    for (name, shape) in held {
        let end = at + shape.iter().product::<u64>() * 2;
        let tensor = json!({"dtype": "BF16", "shape": shape, "data_offsets": [at, end]});
        header.insert(name, tensor);
        at = end;
    }
    let text = Value::Object(header).to_string();
    let mut file = [&(text.len() as u64).to_le_bytes()[..], text.as_bytes()].concat();
    file.resize(file.len() + usize::try_from(at).unwrap(), 0);
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("model.safetensors"), file).unwrap();
    for (name, json) in beside {
        std::fs::write(dir.path().join(name), json.to_string()).unwrap();
    }
    dir
}

/// Its GGUF in f32, the header stating `theta` where one is given.
fn gguf(at: &Path, theta: Option<f32>) {
    let string = |text: &str| [&(text.len() as u64).to_le_bytes()[..], text.as_bytes()].concat();
    let held = tensors(2, "weight", true);
    let mut file = b"GGUF\x03\0\0\0".to_vec();
    file.extend((held.len() as u64).to_le_bytes());
    file.extend((1 + u64::from(theta.is_some())).to_le_bytes());
    file.extend(string("general.architecture"));
    file.extend(8u32.to_le_bytes());
    file.extend(string("tiny"));
    if let Some(theta) = theta {
        file.extend(string("tiny.rope.freq_base"));
        file.extend(6u32.to_le_bytes());
        file.extend(theta.to_le_bytes());
    }
    let mut data = 0u64;
    for (name, [rows, cols]) in held {
        file.extend(string(&name));
        file.extend(2u32.to_le_bytes());
        file.extend([cols, rows].into_iter().flat_map(u64::to_le_bytes));
        file.extend(0u32.to_le_bytes());
        file.extend(data.to_le_bytes());
        data += rows * cols * 4;
    }
    file.resize(
        file.len().next_multiple_of(32) + usize::try_from(data).unwrap(),
        0,
    );
    std::fs::write(at, file).unwrap();
}

/// What the checkpoint at `path` is told to be of the family, `args` stated.
fn told(path: &Path, args: poem::Args) -> Result<String, String> {
    told_of(FAMILY, path, args)
}

/// As [`told`], of the family `family` writes.
fn told_of(family: &str, path: &Path, args: poem::Args) -> Result<String, String> {
    let source = checkpoint::file::snapshot::open(path).unwrap();
    let metadata = checkpoint::file::read::parse_metadata(path).unwrap();
    let files = Source::files([("tiny.poem", family)]).unwrap();
    let family = Program::open_with_args(&files, "tiny.poem", &args).unwrap();
    let held = |file: &str| path.join(file).is_file();
    let found = identify_entry([("tiny", family)], &source, &metadata, held, |_| false);
    (found.map(|found| found.served.name)).map_err(|why| why.to_string())
}

/// A release that packs its weights is read packed, and as values by an
/// import that quantizes them again.
#[test]
fn an_import_that_recodes_takes_the_plain_form() {
    let packed = release(
        tensors(2, "packed", false),
        &[("config.json", json!({"rope_theta": 2e4}))],
    );
    let source = checkpoint::file::snapshot::open(packed.path()).unwrap();
    let metadata = checkpoint::file::read::parse_metadata(packed.path()).unwrap();
    let files = Source::files([("tiny.poem", FAMILY)]).unwrap();
    let family = Program::open(&files, "tiny.poem").unwrap();
    let of = |recodes| {
        let told = args_told(
            "tiny",
            &family,
            &source,
            &metadata,
            recodes,
            |_| false,
            |_| false,
        );
        told.unwrap_or_else(|why| panic!("{why}"))
            .expect("it is no default size")
    };
    let b = poem::Args::new().with("size", Arg::Str("b".into()));
    assert_eq!(of(true), b);
    let kept = b.with("packed", Arg::Bool(true));
    assert_eq!(of(false), kept);
    let plain = family.with_args(&kept).unwrap().as_values().unwrap();
    assert_eq!(plain.args().get("packed"), Some(&Arg::Bool(false)));
}

/// An importer that stops by a fault of its own says so, with its line: at a
/// size named it is not told as another size's checkpoint, and with none named
/// a size that leaves tensors unread is not taken in its place. One that finds
/// the checkpoint another's, by a tensor it lacks or in its own words, is not
/// at fault.
#[test]
fn an_importer_s_own_fault_is_no_other_checkpoint() {
    let family = |stops: &str| {
        format!(
            r#"
SIZES = {{"plain": 0, "guided": 1}}

def model(size = "plain"):
    def forward(s, inputs):
        output("logits", s.head(s.embed(inputs.tokens()).read()))

    def read(b, s):
        if s.guide != None:
            {stops}
            b.read(s.guide, "guide.weight")
        b.read(s.embed, "embed.weight")
        b.read(s.head, "head.weight")

    return program(
        struct(embed = embed(64, 16), head = linear(16, 64), guide = linear(16, 16) if size == "guided" else None),
        forward,
        checkpoints = lambda b, s: [checkpoint("hf", recognizes = lambda ckpt: has("embed.weight"), extra = read)],
        meta = {{"size": size}},
    )
"#
        )
    };
    let told = |stops: &str, held: &[&str], size: Option<&str>| {
        let mut all = tensors(0, "", false);
        all.extend(held.iter().map(|name| ((*name).to_string(), [16, 16])));
        let release = release(all, &[]);
        let source = checkpoint::file::snapshot::open(release.path()).unwrap();
        let metadata = checkpoint::file::read::parse_metadata(release.path()).unwrap();
        let files = Source::files([("tiny.poem", family(stops))]).unwrap();
        let sized = |args: poem::Args, size: &str| args.with("size", Arg::Str(size.into()));
        let args = size.into_iter().fold(poem::Args::new(), sized);
        let program = Program::open_with_args(&files, "tiny.poem", &args).unwrap();
        let (none, never) = (|_: &str| false, |_: &Program| false);
        let named = args_told("tiny", &program, &source, &metadata, false, none, never);
        let found = identify_entry([("tiny", program)], &source, &metadata, none, never);
        [
            named.map(|args| format!("{args:?}")),
            found.map(|found| found.served.name),
        ]
        .map(|told| told.map_err(|why| why.to_string()))
    };
    for size in [Some("guided"), None] {
        let refused = told("b.lays_down", &["guide.weight"], size);
        // (what is named is not asked for by name)
        for (why, asked) in refused.into_iter().zip([size.is_none(), true]) {
            let why = why.expect_err("its importer is broken");
            for said in [
                "`tiny(size=guided)`",
                "a fault of its own",
                "lays_down",
                "tiny.poem:",
            ] {
                assert!(why.contains(said), "{size:?}: {said}: {why}");
            }
            assert!(!why.contains("name that size"), "{size:?}: {why}");
            assert_eq!(why.contains("`--arch`"), asked, "{why}");
        }
    }
    // (nothing left unread: the size that reads it all is the checkpoint's)
    for stops in [
        "b.lays_down",
        "shape(\"guide.weight\")",
        "fail(\"no guide\")",
    ] {
        let [_, found] = told(stops, &[], None);
        assert_eq!(found, Ok("tiny".into()), "{stops}");
    }
    let [named, _] = told("fail(\"no guide\")", &[], Some("guided"));
    assert!(named.unwrap_err().contains("it is `tiny(size=plain)`"));
}

/// Of two sizes that read a release's weights alike, the one whose import
/// names files of its release is told by their lying beside them, though the
/// weights alone were opened; where they do not, it is the other.
#[test]
fn a_size_is_told_by_the_files_its_release_keeps_beside_its_weights() {
    let family = r#"
def model(size = "plain"):
    def forward(s, inputs):
        output("logits", s.head(s.embed(inputs.tokens()).read()))

    def read(b, s):
        b.read(s.embed, "embed.weight")
        b.read(s.head, "head.weight")

    def checkpoints(b, s):
        if size == "headed":
            b.read_files(["model.safetensors", "sparse.pt"])
        return [checkpoint("hf", recognizes = lambda ckpt: has("embed.weight"), extra = read)]

    return program(
        struct(embed = embed(64, 16), head = linear(16, 64)),
        forward,
        checkpoints = checkpoints,
        meta = {"size": size},
    )

SIZES = {"plain": 0, "headed": 1}
"#;
    let release = release(tensors(0, "", false), &[]);
    let told = || told_of(family, release.path(), poem::Args::new());
    assert_eq!(told(), Ok("tiny".into()));
    std::fs::write(release.path().join("sparse.pt"), "").unwrap();
    assert_eq!(told(), Ok("tiny(size=headed)".into()));
}

/// A size named that reads the checkpoint but for weights another takes, or
/// that lacks some it needs, is refused by both names; the size it is, and
/// one no other reads more of, is not. Two of one shape are the user's to name.
#[test]
fn a_size_named_is_refused_where_the_weights_are_another_s() {
    let family = r#"
SIZES = {"plain": struct(guided = False), "guided": struct(guided = True), "twin": struct(guided = True)}

def model(size = "plain"):
    c = SIZES[size]

    def forward(s, inputs):
        output("logits", s.head(s.embed(inputs.tokens()).read()))

    def read(b, s):
        b.read(s.embed, "embed.weight")
        b.read(s.head, "head.weight")
        if s.guide != None:
            b.read(s.guide, "guide.weight")

    return program(
        struct(embed = embed(64, 16), head = linear(16, 64), guide = linear(16, 16) if c.guided else None),
        forward,
        checkpoints = lambda b, s: [checkpoint("hf", recognizes = lambda ckpt: has("embed.weight"), extra = read)],
        meta = {"size": size},
    )
"#;
    let files = Source::files([("tiny.poem", family)]).unwrap();
    let of = |more: &[&str], size: &str| {
        let mut held = tensors(0, "", false);
        held.extend(more.iter().map(|name| ((*name).to_string(), [16, 16])));
        let release = release(held, &[]);
        let source = checkpoint::file::snapshot::open(release.path()).unwrap();
        let metadata = checkpoint::file::read::parse_metadata(release.path()).unwrap();
        let args = poem::Args::new().with("size", Arg::Str(size.into()));
        let named = Program::open_with_args(&files, "tiny.poem", &args).unwrap();
        let told = args_told(
            "tiny",
            &named,
            &source,
            &metadata,
            false,
            |_| false,
            |_| false,
        );
        told.map_err(|why| why.to_string())
    };
    let guide = ["guide.weight"];
    let refused = |more: &[&str], size: &str, says: &[&str]| {
        let why = of(more, size).expect_err("it is another size's");
        for said in says {
            assert!(why.contains(said), "{said}: {why}");
        }
    };
    let others = "it is `tiny(size=guided)` or `tiny(size=twin)`";
    let left = "holds 1 tensor(s) that size leaves out (`guide.weight`)";
    refused(&guide, "plain", &["no `tiny(size=plain)`", left, others]);
    let lacks = [
        "no `tiny(size=guided)`",
        "guide",
        "it is `tiny(size=plain)`",
    ];
    refused(&[], "guided", &lacks);
    for (more, size) in [(&guide[..], "guided"), (&guide, "twin"), (&[], "plain")] {
        assert_eq!(of(more, size), Ok(None), "{size}");
    }
    // (what no size takes is warned of, as before)
    assert_eq!(of(&["other.weight"], "plain"), Ok(None));
}

#[test]
fn a_checkpoint_is_the_size_and_form_it_states_and_refused_where_it_states_neither() {
    let plain = || tensors(2, "weight", false);
    let of = |beside: &[(&str, Value)]| told(release(plain(), beside).path(), poem::Args::new());
    let named = |name: &str| Ok(name.to_string());
    let theta = |theta: f64| ("config.json", json!({ "rope_theta": theta }));
    let eos = |eos: Value| ("generation_config.json", json!({ "eos_token_id": eos }));
    let template = |text: &str| ("tokenizer_config.json", json!({ "chat_template": text }));

    assert_eq!(of(&[theta(1e4)]), named("tiny"));
    for stated in [theta(2e4), eos(json!([9, 1])), template("a <think> b")] {
        assert_eq!(of(&[stated]), named("tiny(size=b)"));
    }
    assert_eq!(of(&[eos(json!(1))]), named("tiny"));
    assert_eq!(of(&[template("a b")]), named("tiny"));
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("tiny.gguf");
    gguf(&file, Some(2e4));
    assert_eq!(told(&file, poem::Args::new()), named("tiny(size=b)"));

    let refused = |found: Result<String, String>, why: &str| {
        let said = found.expect_err("it is no one size's");
        assert!(said.contains(why), "{said}");
    };
    let both = "`tiny(size=a)`, `tiny(size=b)`";
    refused(of(&[]), both);
    refused(of(&[]), "`chat_template.jinja` is not in the folder");
    // Each size read from a file of its own is told by the one there is.
    for (a, b, is) in [
        ("model", "other", "tiny"),
        ("other", "model", "tiny(size=b)"),
    ] {
        let files = format!(
            "b.read_files([{{\"a\": \"{a}.safetensors\", \"b\": \"{b}.safetensors\"}}[size]])"
        );
        let family = FAMILY.replace(
            "        return [checkpoint(",
            &format!("        {files}\n        return [checkpoint("),
        );
        let found = told_of(&family, release(plain(), &[]).path(), poem::Args::new());
        assert_eq!(found, named(is));
    }
    refused(of(&[("config.json", json!({"eos_token_id": 9}))]), both);
    gguf(&file, None);
    refused(told(&file, poem::Args::new()), both);
    refused(of(&[theta(3e4)]), "`rope_theta` as 30000");
    refused(of(&[theta(1e4), eos(json!([1, 9]))]), "`eos_token_id`");
    gguf(&file, Some(3e4));
    refused(
        told(&file, poem::Args::new()),
        "`tiny.rope.freq_base` as 30000",
    );
    let at = |key: &str, value| poem::Args::new().with(key, value);
    let stated = release(plain(), &[theta(1e4)]);
    let of_b = told(stated.path(), at("size", Arg::Str("b".into())));
    refused(of_b, "built for 20000");

    // A form follows the checkpoint, and one stated has to be one it holds.
    refused(told(stated.path(), at("packed", Arg::Bool(true))), "packed");
    let packed = release(tensors(2, "packed", false), &[theta(1e4)]);
    let of = |args| told(packed.path(), args);
    assert_eq!(of(poem::Args::new()), named("tiny(packed=true,size=a)"));
    assert_eq!(of(at("packed", Arg::Bool(false))), named("tiny"));

    let deeper = release(tensors(3, "weight", false), &[theta(1e4)]);
    refused(
        told(deeper.path(), poem::Args::new()),
        "`layers.2.up.weight`",
    );
    let cut = told(deeper.path(), at("layers", Arg::Int(2)));
    assert!(
        cut.is_ok(),
        "a miniature is cut to its first layers: {cut:?}"
    );
}

/// Releases of one configuration are told apart by the pixels their
/// `preprocessor_config.json` has a message's pictures share.
#[test]
fn a_release_is_told_by_what_its_preprocessor_states() {
    let family = FAMILY.replace(
        "\"rope_theta\": c.theta,",
        "\"preprocessor_config.multi_image_max_pixels\": 201326592 if size == \"a\" else 65536000,",
    );
    for (pixels, is) in [(201_326_592, "tiny"), (65_536_000, "tiny(size=b)")] {
        let states =
            json!({"multi_image_max_pixels": pixels, "size": {"longest_edge": 16_777_216}});
        let beside = [
            ("config.json", json!({"model_type": "tiny"})),
            ("preprocessor_config.json", states),
        ];
        let dir = release(tensors(2, "weight", false), &beside);
        let told = told_of(&family, dir.path(), poem::Args::new());
        assert_eq!(told, Ok(is.to_string()));
    }
}

/// A size names those its chat template alone tells it from: none its
/// configuration does too.
#[test]
fn a_size_names_those_its_template_alone_tells_it_from() {
    let others = |family: String| {
        let files = Source::files([("tiny.poem", family)]).unwrap();
        let program = Program::open(&files, "tiny.poem").unwrap();
        poem_compiler::identify::told_from_by_template("tiny", &program)
    };
    let alike = FAMILY.replace("theta = 20000.0, eos = [1, 9]", "theta = 10000.0, eos = 1");
    assert_eq!(others(alike), ["tiny(size=b)"]);
    assert!(others(FAMILY.to_string()).is_empty());
}

/// A tune may state otherwise than the model it was made of. Named to be one
/// of its sizes it is read as that one where only what tells releases apart
/// differs, each difference told; a number the program computes with has to be
/// stated of it, and the refusal's arguments are those that do.
#[test]
fn a_tune_named_to_be_a_size_is_read_as_it_unless_it_computes_otherwise() {
    let template = json!({"chat_template": "a <think> b"});
    let states = [
        ("config.json", json!({"rope_theta": 3e4, "context": 9})),
        ("tokenizer_config.json", template),
    ];
    let tune = release(tensors(2, "weight", false), &states);
    let source = checkpoint::file::snapshot::open(tune.path()).unwrap();
    let family = FAMILY
        .replace(
            "def model(size = \"a\",",
            "def model(size = \"a\", theta = None,",
        )
        .replace(
            "    c = SIZES[size]\n",
            "    c = SIZES[size]\n    theta = theta or c.theta\n",
        )
        .replace(
            "\"rope_theta\": c.theta,",
            "\"rope_theta\": theta, \"context\": telltale(8),",
        );
    let files = Source::files([("tiny.poem", family)]).unwrap();
    let open = |args: poem::Args| Program::open_with_args(&files, "tiny.poem", &args).unwrap();
    let read = |args: poem::Args| {
        let served = Deployment::of_program(open(args), "tiny", &source, None, None, 1, 1);
        let read = served
            .map_err(|why| why.0)
            .and_then(|served| (served.canonical_contract(&source)).map_err(|why| why.to_string()));
        (read, poem::import::format::differing())
    };
    let size = poem::Args::new().with("size", Arg::Str("a".into()));
    let (refused, _) = read(size.clone());
    let refused = refused.expect_err("it turns otherwise");
    assert!(refused.contains("as 30000"), "{refused}");
    let restating = open(size.clone()).restating(&source).expect("a field");
    assert_eq!(restating.to_string(), "theta=30000");

    let told = size.with("theta", Arg::Int(30000));
    let (read_as_a, differs) = read(told.clone());
    assert_eq!(read_as_a.expect("it is read").tensors.len(), 4);
    assert_eq!(differs.len(), 2, "{differs:?}");
    for told in ["`context` as 9", "<think>"] {
        assert!(differs.iter().any(|d| d.contains(told)), "{differs:?}");
    }
    let unnamed = poem::Args::new().with("theta", Arg::Int(30000));
    let (refused, differs) = read(unnamed);
    assert!(refused.expect_err("no size is named").contains("`context`"));
    assert!(differs.is_empty(), "{differs:?}");
}

/// A draft head a release holds and an import leaves out is told by the word
/// the family's `drafter` takes it by, at the size that has it.
#[test]
fn a_draft_head_left_out_is_told_by_its_argument() {
    let family = r#"
SIZES = {"plain": False, "drafts": True}

def model(size = "plain", drafter = None):
    if drafter != None and not (drafter == "mtp" and SIZES[size]):
        fail("no such drafter")

    def forward(s, inputs):
        x = s.embed(inputs.tokens())
        if s.mtp != None:
            output("draft", s.mtp(x))
        output("logits", s.head(x))

    def checkpoints(b, s):
        b.read(s.embed, "embed.weight")
        b.read(s.head, "head.weight")
        if drafter != None and not b.reads_weights:
            b.reads_part("mtp", ["mtp.fc.weight"])
        elif s.mtp != None:
            b.read(s.mtp, "mtp.fc.weight")

    return program(
        struct(embed = embed(64, 16), head = linear(16, 64), mtp = linear(16, 16) if drafter else None),
        forward,
        checkpoints = checkpoints,
        parts = {"mtp": "mtp"} if drafter else {},
    )
"#;
    let left = |family: &str, names: &[&str], args: poem::Args| {
        let mut held = tensors(0, "", false);
        held.extend(names.iter().map(|name| ((*name).to_string(), [16, 16])));
        let release = release(held, &[]);
        let source = checkpoint::file::snapshot::open(release.path()).unwrap();
        let files = Source::files([("tiny.poem", family)]).unwrap();
        let program = Program::open_with_args(&files, "tiny.poem", &args).unwrap();
        let named = args.get("size").is_some();
        let served = Deployment::of_program(program, "tiny", &source, None, None, 1, 1);
        let served = served.unwrap_or_else(|why| panic!("{}", why.0));
        let contract = served.canonical_contract(&source).unwrap();
        poem_compiler::identify::head_left(&served.program().program, &source, &contract, named)
    };
    let mtp = ["mtp.fc.weight"];
    let none = poem::Args::new;
    assert_eq!(left(family, &mtp, none()), Some(("mtp".into(), vec![])));
    assert_eq!(left(family, &["other.weight"], none()), None);
    let plain = none().with("size", Arg::Str("plain".into()));
    assert_eq!(left(family, &mtp, plain), None);
    let without = family.replace(
        "def model(size = \"plain\", drafter = None):",
        "def model(size = \"plain\"):\n    drafter = None",
    );
    assert_eq!(left(&without, &mtp, none()), None);
}
