//! Two sizes of a family alike in every weight's shape are told apart by what
//! a checkpoint states of itself, in its configuration or its GGUF's header;
//! a checkpoint stating nothing that tells is refused, both named, and so is
//! one of more layers than the size reads.

use std::path::Path;

use poem::Arg;
use poem::star::{Knobs, Program, Source};
use poem_compiler::catalog::{Deployment, entries, models_dir};
use poem_compiler::identify::identify_entry;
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
    let bolt = sized(&Program::open(&source, "gemma4.poem").unwrap(), "bolt_e2b");
    let line = "if role == 'model' and message.get('tool_calls')";
    assert!(bolt.states().unwrap().iter().flatten().any(|s| matches!(
        &s.want, poem::import::format::Want::Wording { has, .. } if has == &[line]
    )));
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
        output("logits", s.head(ops.gather.rows(y, inputs.readout_rows())))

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
    let found = identify_entry([("tiny", family)], &source, &metadata, |_| false);
    (found.map(|found| found.served.name)).map_err(|why| why.to_string())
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
