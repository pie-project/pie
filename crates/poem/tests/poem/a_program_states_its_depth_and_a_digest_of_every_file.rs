//! A program states its depth, the cut of the stills it reads, and a digest
//! of every file it reads.

use poem::star::{Media, Program, Source};

fn models() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

#[test]
fn a_family_states_its_depth_and_how_it_cuts_a_still() {
    let program = Program::open(&Source::dir(models()), "qwen35_d0p8b.poem").unwrap();
    let media = program.media(&poem::star::Knobs::default());
    let Some(Media::Image(image)) = media.get("vision") else {
        panic!("the 0.8B reads stills: {media:?}");
    };
    assert_eq!((image.patch, image.block, image.mrope), (16, 2, true));
    assert_eq!(program.depth(), Some(24));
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
