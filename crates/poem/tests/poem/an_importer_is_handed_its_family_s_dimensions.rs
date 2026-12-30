//! An importer reads by the dimensions its family's `config(...)` makes of the
//! arguments the model was opened with, and by those arguments. One asking a
//! dimension of a file that defines no `config` is told that it does not.

use poem::Args;
use poem::star::{Program, Source};

const MODEL: &str = r#"
def forward(s, inputs):
    output("y", s.e(inputs.tokens()))

def model(width = 4, wide = False):
    return program(struct(e = embed(8, width), t = tokenizer.byte_bpe(vocab = 2)), forward)
"#;
const CONFIG: &str = r#"
def config(width = 4, wide = False):
    return struct(rows = 2 * width)
"#;
const IMPORTER: &str = r#"
def checkpoints(b, s, c):
    b.read_tokenizer(s.t, ["{}-{}-{}".format(c.args["width"], c.args["wide"], c.rows)])
    return []
"#;

fn read(model: &str) -> anyhow::Result<Vec<String>> {
    let root = tempfile::tempdir()?;
    for (at, text) in [("models/m.poem", model), ("importers/m.poem", IMPORTER)] {
        let file = root.path().join(at);
        std::fs::create_dir_all(file.parent().unwrap())?;
        std::fs::write(file, text)?;
    }
    let source = Source::dir(root.path().join("models"));
    let program = Program::open_with_args(&source, "m.poem", &Args::parse(["width=6"])?)?;
    Ok(program.tokenizers()["t"].1.clone())
}

#[test]
fn an_importer_is_handed_its_family_s_dimensions() {
    let named = read(&format!("{MODEL}{CONFIG}")).unwrap();
    assert_eq!(named, ["6-False-12"]);
    let why = format!("{:#}", read(MODEL).unwrap_err());
    assert!(
        why.contains("defines no `config`") && why.contains("rows"),
        "{why}"
    );
}
