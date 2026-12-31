//! A program's import may name the files of a release it reads
//! (`b.read_files([...])`): a release shipping several checkpoints beside
//! each other, their tensors named alike, is read by the one the program is.
//! Named once, each a path within the checkpoint's directory, or several one
//! file may lie under.

use poem::star::{Program, Source};

fn program(names: &str) -> anyhow::Result<Program> {
    let entry = format!(
        r#"
def forward(s, inputs):
    output("logits", s.head(s.embed(inputs.tokens())))

def checkpoints(b, s):
    {names}
    return [checkpoint("hf", recognizes = lambda ckpt: True, extra = lambda b, s: None)]

def model():
    return program(struct(embed = embed(64, 16), head = linear(16, 64)), forward, checkpoints = checkpoints)
"#
    );
    Program::open(&Source::files([("m.poem", entry)])?, "m.poem")
}

#[test]
fn a_program_names_the_files_of_a_release_it_reads() {
    let named = r#"b.read_files(["t3_cfg.safetensors", ["conds.safetensors", "conds.pt"]])"#;
    let files = [
        vec!["t3_cfg.safetensors".to_string()],
        vec!["conds.safetensors".to_string(), "conds.pt".to_string()],
    ];
    assert_eq!(program(named).unwrap().checkpoint_files(), Some(&files[..]));
    assert_eq!(program("pass").unwrap().checkpoint_files(), None);
    for (names, why) in [
        (r#"b.read_files(["../x.safetensors"])"#, "no path within"),
        (
            r#"b.read_files([["x.pt", "/x.safetensors"]])"#,
            "no path within",
        ),
        (r#"b.read_files([])"#, "at least one"),
        (r#"b.read_files([[]])"#, "at least one"),
        (r#"b.read_files(["a.pt"]); b.read_files(["b.pt"])"#, "once"),
    ] {
        let Err(why_not) = program(names) else {
            panic!("{names} is refused");
        };
        let why_not = format!("{why_not:#}");
        assert!(why_not.contains(why), "{names}: {why_not}");
    }
}
