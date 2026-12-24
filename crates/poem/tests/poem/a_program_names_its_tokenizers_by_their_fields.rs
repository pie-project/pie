//! A program's tokenizers are the fields of its state that hold one: none,
//! one or two, each with the paths `checkpoints(b, s)` reads it from; the
//! kinds' defaults are the spec's; and the split regexes of
//! `models/lib/text_tokenizers.poem` arrive byte for byte.

use std::collections::{BTreeMap, BTreeSet};

use poem::star::{Program, Source};
use tokenizer::{Kind, Split, TokenizerSpec};

const LIB: &str = include_str!("../../../../models/lib/text_tokenizers.poem");

fn program(entry: &str) -> anyhow::Result<Program> {
    let source = Source::files([("m.poem", entry), ("lib/text_tokenizers.poem", LIB)])?;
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
fn a_model_with_one_tokenizer_names_it_and_where_it_is_read() {
    let p = opened(&format!(
        r#"load("./lib/text_tokenizers.poem", "QWEN4_SPLIT_REGEX")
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
def model():
    return program(s, forward, checkpoints = checkpoints)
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
            shown: BTreeSet::new(),
            offset: 0,
        }
    );
}

#[test]
fn a_read_names_a_field_once_and_some_path() {
    let entry = |body: &str| {
        format!(
            "{FORWARD}\nOTHER = tokenizer.byte_bpe(vocab = 2)\n\ndef checkpoints(b, s):\n{body}\n\ndef model():\n    return program(struct(tok = tokenizer.byte_bpe(vocab = 2)), forward, checkpoints = checkpoints)\n"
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

const KIMI: &str = r"[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN4: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[test]
fn the_split_regexes_arrive_byte_for_byte() {
    let p = opened(&format!(
        r#"load("./lib/text_tokenizers.poem", "KIMI_SPLIT_REGEX", "QWEN4_SPLIT_REGEX", "QWEN2_SPLIT_REGEX")
{FORWARD}
s = struct(
    kimi = tokenizer.byte_bpe(vocab = 1, split = KIMI_SPLIT_REGEX),
    qwen4 = tokenizer.byte_bpe(vocab = 1, split = QWEN4_SPLIT_REGEX),
    qwen2 = tokenizer.byte_bpe(vocab = 1, split = QWEN2_SPLIT_REGEX),
)
def model():
    return program(s, forward)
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
