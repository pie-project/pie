//! The tokens the host splices a still between and fills it with are
//! each one its model's tokenizer pins; a program states its depth and a
//! digest of every file it reads.

use poem::star::{Media, Program, Source};

fn models() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

const UNPINNED: &str = r#"
def forward(s, inputs):
    output("logits", s.head(s.embed(inputs.tokens())))

MODEL = model(
    struct(embed = embed(64, 16), head = linear(16, 64), vision = struct(proj = linear(16, 16))),
    forward,
    parts = {"vision": "vision"},
    media = {"vision": media.image(
        patch = 16,
        block = 2,
        mrope = True,
        resize = resize.smart(factor = 32, min_pixels = 1024, max_pixels = 4096),
        mean = [0.5],
        std = [0.5],
        markers = ["<s>", "<pad>", "</s>"],
    )},
)
"#;

#[test]
fn a_family_s_still_markers_are_specials_of_its_tokenizer() {
    let program = Program::open_with_args(
        &Source::dir(models()),
        "qwen35.poem",
        &poem::Args::parse(["size=d0p8b"]).unwrap(),
    )
    .unwrap();
    let media = program.media(&poem::star::Knobs::default());
    let Some(Media::Image(image)) = media.get("vision") else {
        panic!("the 0.8B reads stills: {media:?}");
    };
    let markers = image.markers.as_ref().expect("its stills are marked");
    assert_eq!(markers.placeholder, "<|image_pad|>");
    assert_eq!(program.depth(), Some(24));
}

#[test]
fn a_marker_no_tokenizer_pins_is_refused() {
    let source = Source::files([("m.poem", UNPINNED)]).unwrap();
    let why = Program::open(&source, "m.poem").unwrap_err();
    assert!(
        format!("{why:#}").contains("no tokenizer of the model pins"),
        "{why:#}"
    );
}

/// A release may mark no start or end, so either may be empty; its run is
/// still filled with a token, so the placeholder may not.
#[test]
fn an_empty_prefix_or_suffix_is_none_and_an_empty_placeholder_is_refused() {
    let stated = |markers: &str| {
        let text = UNPINNED
            .replace(r#"["<s>", "<pad>", "</s>"]"#, markers)
            .replace(
                "    struct(embed",
                "    struct(tokenizer = TOKENIZER, embed",
            );
        let text = format!(
            "TOKENIZER = tokenizer.byte_bpe(vocab = 64, specials = {{\"<pad>\": 3}})\n{text}"
        );
        let source = Source::files([("m.poem", text.as_str())]).unwrap();
        Program::open(&source, "m.poem").map_err(|why| format!("{why:#}"))
    };
    let program = stated(r#"["", "<pad>", ""]"#).unwrap();
    let media = program.media(&poem::star::Knobs::default());
    let Some(Media::Image(image)) = media.get("vision") else {
        panic!("it reads stills: {media:?}");
    };
    let markers = image.markers.as_ref().expect("its stills are marked");
    assert_eq!((markers.prefix.as_str(), markers.suffix.as_str()), ("", ""));
    for markers in [r#"["", "", ""]"#, r#"["<s>", "<pad>", ""]"#] {
        let Err(why) = stated(markers) else {
            panic!("{markers} is taken");
        };
        assert!(why.contains("no tokenizer of the model pins"), "{why}");
    }
}

#[test]
fn markers_are_a_prefix_a_placeholder_and_a_suffix() {
    let two = UNPINNED.replace(r#"["<s>", "<pad>", "</s>"]"#, r#"["<s>", "</s>"]"#);
    let source = Source::files([("m.poem", two.as_str())]).unwrap();
    let why = Program::open(&source, "m.poem").unwrap_err();
    assert!(
        format!("{why:#}").contains("(prefix, placeholder, suffix)"),
        "{why:#}"
    );
}

#[test]
fn a_program_s_digest_follows_every_file_it_loads() {
    let entry = "load(\"./lib/a.poem\", \"W\")\n\ndef forward(s, inputs):\n    output(\"logits\", s.head(s.embed(inputs.tokens())))\n\nMODEL = model(struct(embed = embed(64, W), head = linear(W, 64)), forward)\n";
    let digest = |lib: &str| {
        let source = Source::files([("m.poem", entry), ("lib/a.poem", lib)]).unwrap();
        Program::open(&source, "m.poem").unwrap().digest().unwrap()
    };
    assert_eq!(digest("W = 16\n"), digest("W = 16\n"));
    assert_ne!(digest("W = 16\n"), digest("W = 16\n# edited\n"));
}
