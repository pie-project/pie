//! A program's tokenizers are the fields of its state that hold one: none,
//! one or two, each with the paths `checkpoints(b, s)` reads it from; the
//! kinds' defaults are the spec's; and the split regexes of
//! `models/lib/tokenizers.poem` arrive byte for byte.

use std::collections::{BTreeMap, BTreeSet};

use poem::star::{Program, Source};
use tokenizer::{Kind, Prepend, Split, TokenizerSpec};

const LIB: &str = include_str!("../../../../models/lib/tokenizers.poem");

fn program(entry: &str) -> anyhow::Result<Program> {
    let source = Source::files([("m.poem", entry), ("lib/tokenizers.poem", LIB)])?;
    Program::open(&source, "m.poem")
}

fn opened(entry: &str) -> Program {
    program(entry).unwrap_or_else(|e| panic!("{e:#}"))
}

fn refused(entry: &str) -> String {
    format!("{:#}", program(entry).expect_err("the program is refused"))
}

const FORWARD: &str = "def forward(s, inputs):\n    pass\n";

#[test]
fn a_model_with_no_tokenizer_names_none() {
    let p = opened(&format!(
        "{FORWARD}\ndef checkpoints(b, s):\n    pass\n\nMODEL = model(struct(patch = linear(3, 4, dtype.bf16)), forward, checkpoints = checkpoints)\n"
    ));
    assert!(p.tokenizers().is_empty());
}

#[test]
fn a_model_with_one_tokenizer_names_it_and_where_it_is_read() {
    let p = opened(&format!(
        r#"load("./lib/tokenizers.poem", "QWEN4_SPLIT_REGEX")
{FORWARD}
def checkpoints(b, s):
    b.read_tokenizer(s.tok, ["tokenizer.json", "tiktoken.model"])

s = struct(
    tok = tokenizer.byte_bpe(
        vocab = 248320,
        split = QWEN4_SPLIT_REGEX,
        prefer_whole_token = True,
        specials = {{"<|im_start|>": 151644, "<|im_end|>": 151645}},
    ),
    embed = embed(248320, 8, dtype.bf16),
)
MODEL = model(s, forward, checkpoints = checkpoints)
"#
    ));
    let (spec, paths) = &p.tokenizers()["tok"];
    assert_eq!(p.tokenizers().len(), 1);
    assert_eq!(paths, &["tokenizer.json", "tiktoken.model"]);
    assert_eq!(
        *spec,
        TokenizerSpec {
            kind: Kind::ByteBpe {
                split: Some(QWEN4.into()),
                prefer_whole_token: true,
                nfc: false,
                collapse_whitespace: false,
                lowercase: false,
                end_of_word: None,
            },
            vocab: 248320,
            specials: BTreeMap::from([
                ("<|im_start|>".to_string(), 151644),
                ("<|im_end|>".to_string(), 151645),
            ]),
            roles: BTreeMap::new(),
            text: BTreeSet::new(),
            offset: 0,
        }
    );
}

#[test]
fn a_model_with_two_tokenizers_names_each_by_its_field() {
    let p = opened(&format!(
        r#"{FORWARD}
def checkpoints(b, s):
    b.read_tokenizer(s.clip_tok, ["tokenizer/tokenizer.json"])
    b.read_tokenizer(s.t5_tok, ["tokenizer_2/tokenizer.json", "tokenizer_2/spiece.model"])

s = struct(
    clip_tok = tokenizer.byte_bpe(
        vocab = 49408,
        lowercase = True,
        collapse_whitespace = True,
        nfc = True,
        end_of_word = "</w>",
        specials = {{"<|startoftext|>": 49406, "<|endoftext|>": 49407}},
    ),
    t5_tok = tokenizer.unigram(vocab = 32128, prepend_always = True, unk_id = 2, specials = {{"<pad>": 0, "</s>": 1, "<unk>": 2}}),
    clip_embed = embed(49408, 8, dtype.bf16),
)
MODEL = model(s, forward, checkpoints = checkpoints)
"#
    ));
    let names: Vec<&str> = p.tokenizers().keys().map(String::as_str).collect();
    assert_eq!(names, ["clip_tok", "t5_tok"]);
    let (clip, clip_paths) = &p.tokenizers()["clip_tok"];
    assert_eq!(clip_paths, &["tokenizer/tokenizer.json"]);
    assert!(matches!(
        &clip.kind,
        Kind::ByteBpe { lowercase: true, collapse_whitespace: true, nfc: true, end_of_word: Some(eow), split: None, prefer_whole_token: false } if eow == "</w>"
    ));
    let (t5, t5_paths) = &p.tokenizers()["t5_tok"];
    assert_eq!(
        t5_paths,
        &["tokenizer_2/tokenizer.json", "tokenizer_2/spiece.model"]
    );
    assert_eq!(
        t5.kind,
        Kind::Unigram {
            replacement: "\u{2581}".to_string(),
            prepend_always: true,
            unk_id: 2,
            byte_fallback: false,
        }
    );
    assert_eq!(t5.specials.len(), 3);
}

#[test]
fn a_tokenizer_no_checkpoint_reads_has_no_paths() {
    let p = opened(&format!(
        "{FORWARD}\nMODEL = model(struct(tok = tokenizer.wordpiece(vocab = 30522, unk_id = 100)), forward)\n"
    ));
    let (spec, paths) = &p.tokenizers()["tok"];
    assert!(paths.is_empty());
    assert_eq!(
        spec.kind,
        Kind::WordPiece {
            prefix: "##".to_string(),
            unk_id: 100,
            lowercase: false,
        }
    );
}

/// A split stated as a list is its steps, in order; a list of one is that
/// regex.
#[test]
fn a_split_in_steps_arrives_as_its_steps() {
    let p = opened(&format!(
        r#"{FORWARD}
s = struct(
    a = tokenizer.byte_bpe(vocab = 1, split = ["x", "y"]),
    b = tokenizer.byte_bpe(vocab = 1, split = ["x"]),
)
MODEL = model(s, forward)
"#
    ));
    let t = p.tokenizers();
    let split = |field: &str| match &t[field].0.kind {
        Kind::ByteBpe { split, .. } => split.clone(),
        kind => panic!("`{field}` is {kind:?}"),
    };
    assert_eq!(split("a"), Some(Split::Steps(vec!["x".into(), "y".into()])));
    assert_eq!(split("b"), Some(Split::One("x".into())));
    let why = refused(&format!(
        "{FORWARD}\nMODEL = model(struct(a = tokenizer.byte_bpe(vocab = 1, split = [])), forward)\n"
    ));
    assert!(why.contains("at least one regex"), "{why}");
}

#[test]
fn every_kind_takes_its_fields_by_name() {
    let p = opened(&format!(
        r#"{FORWARD}
s = struct(
    a = tokenizer.char_bpe(vocab = 10, split = " ", unk_id = 0),
    b = tokenizer.sentencepiece_bpe(vocab = 32000, prepend = "first", unk_id = 0),
    c = tokenizer.wordpiece(vocab = 9, unk_id = 1, prefix = "@@", lowercase = True),
    d = tokenizer.sentencepiece_bpe(vocab = 32000, unk_id = 0),
)
MODEL = model(s, forward)
"#
    ));
    let t = p.tokenizers();
    assert_eq!(
        t["a"].0.kind,
        Kind::CharBpe {
            split: Some(" ".into()),
            unk_id: Some(0),
            space_as: None,
        }
    );
    assert_eq!(
        t["b"].0.kind,
        Kind::SentencePieceBpe {
            replacement: "\u{2581}".to_string(),
            prepend: Some(Prepend::First),
            unk_id: 0,
            split_cjk: false,
        }
    );
    // Unstated, the release's file says.
    assert_eq!(
        t["d"].0.kind,
        Kind::SentencePieceBpe {
            replacement: "\u{2581}".to_string(),
            prepend: None,
            unk_id: 0,
            split_cjk: false,
        }
    );
    assert_eq!(
        t["c"].0.kind,
        Kind::WordPiece {
            prefix: "@@".to_string(),
            unk_id: 1,
            lowercase: true,
        }
    );
    let why = refused(&format!(
        "{FORWARD}\nMODEL = model(struct(t = tokenizer.sentencepiece_bpe(vocab = 1, prepend = \"sometimes\", unk_id = 0)), forward)\n"
    ));
    assert!(why.contains("`prepend` is"), "{why}");
    // `char_bpe` has no `lowercase`: CLIP's is a `byte_bpe`.
    assert!(program(&format!(
        "{FORWARD}\nMODEL = model(struct(t = tokenizer.char_bpe(vocab = 1, lowercase = True)), forward)\n"
    ))
    .is_err());
}

#[test]
fn a_read_names_a_field_once_and_some_path() {
    let entry = |body: &str| {
        format!(
            "{FORWARD}\nOTHER = tokenizer.byte_bpe(vocab = 2)\n\ndef checkpoints(b, s):\n{body}\n\nMODEL = model(struct(tok = tokenizer.byte_bpe(vocab = 2)), forward, checkpoints = checkpoints)\n"
        )
    };
    let why = refused(&entry("    b.read_tokenizer(OTHER, [\"t.json\"])"));
    assert!(why.contains("no field of the model's state"), "{why}");
    let why = refused(&entry(
        "    b.read_tokenizer(s.tok, [\"t.json\"])\n    b.read_tokenizer(s.tok, [\"u.json\"])",
    ));
    assert!(why.contains("read twice"), "{why}");
    let why = refused(&entry("    b.read_tokenizer(s.tok, [])"));
    assert!(why.contains("at least one path"), "{why}");
    let why = refused(&entry("    b.read_tokenizer(1, [\"t.json\"])"));
    assert!(why.contains("is a tokenizer of the state"), "{why}");
    let why = refused(&entry(
        "    b.read_tokenizer(s.tok, [\"tokenizer.json\", \"gguf:tokenizer\"])",
    ));
    assert!(why.contains("other than \"gguf:tokenizer.ggml\""), "{why}");
    let why = refused(&entry("    b.read_tokenizer(s.tok, [\"../t.json\"])"));
    assert!(why.contains("inside the checkpoint's directory"), "{why}");
}

#[test]
fn a_gguf_checkpoint_names_its_own_metadata_as_a_candidate() {
    let p = opened(&format!(
        "{FORWARD}\ndef checkpoints(b, s):\n    b.read_tokenizer(s.tok, [\"tokenizer.json\", \"gguf:tokenizer.ggml\"])\n\nMODEL = model(struct(tok = tokenizer.byte_bpe(vocab = 2, split = \"x\")), forward, checkpoints = checkpoints)\n"
    ));
    let (_, paths) = &p.tokenizers()["tok"];
    assert_eq!(paths, &["tokenizer.json", tokenizer::GGUF_METADATA]);
}

#[test]
fn the_older_constructor_is_still_called_by_its_name() {
    let source = Source::files([(
        "m.poem",
        format!(
            "{FORWARD}\nOLD = tokenizer(markers = [[\"<|im_end|>\"]], pinned = {{\"<x>\": 3}})\nMODEL = model(struct(), forward)\n"
        ),
    )])
    .unwrap();
    Program::open(&source, "m.poem").unwrap_or_else(|e| panic!("{e:#}"));
}

const KIMI: &str = r"[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN4: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[test]
fn the_split_regexes_arrive_byte_for_byte() {
    let p = opened(&format!(
        r#"load("./lib/tokenizers.poem", "KIMI_SPLIT_REGEX", "QWEN4_SPLIT_REGEX", "QWEN2_SPLIT_REGEX")
{FORWARD}
s = struct(
    kimi = tokenizer.byte_bpe(vocab = 1, split = KIMI_SPLIT_REGEX),
    qwen4 = tokenizer.byte_bpe(vocab = 1, split = QWEN4_SPLIT_REGEX),
    qwen2 = tokenizer.byte_bpe(vocab = 1, split = QWEN2_SPLIT_REGEX),
)
MODEL = model(s, forward)
"#
    ));
    for (field, want) in [("kimi", KIMI), ("qwen4", QWEN4), ("qwen2", QWEN2)] {
        let Kind::ByteBpe { split, .. } = &p.tokenizers()[field].0.kind else {
            panic!("`{field}` is a byte_bpe");
        };
        assert_eq!(
            split.as_ref().and_then(Split::one).map(str::as_bytes),
            Some(want.as_bytes()),
            "{field}"
        );
    }
}
