//! A program's entry and what it loads, by paths relative to each file, from
//! a directory or an in-memory map; each file evaluated once, a cycle refused
//! with its chain, no path out of the root; the shared helpers under `lib/`
//! load each other as `//lib/…`.

use poem::star::{Program, Source, is_entry};

const FORWARD: &str = "def forward(s, inputs):\n    pass\n";

fn files(files: &[(&str, &str)]) -> Source {
    Source::files(files.iter().copied()).unwrap_or_else(|e| panic!("{e:#}"))
}

fn opened(source: &Source, entry: &str) -> Program {
    Program::open(source, entry).unwrap_or_else(|e| panic!("{e:#}"))
}

fn refused(source: &Source, entry: &str) -> String {
    format!(
        "{:#}",
        Program::open(source, entry).expect_err("the program is refused")
    )
}

fn entry(loads: &str, state: &str) -> String {
    format!("{loads}\n{FORWARD}\ndef model():\n    return program({state}, forward)\n")
}

#[test]
fn a_cycle_is_refused_with_its_chain() {
    let source = files(&[
        ("m.poem", &entry("load(\"./a.poem\", \"A\")", "struct()")),
        ("a.poem", "load(\"./lib/b.poem\", \"B\")\nA = 1\n"),
        ("lib/b.poem", "load(\"../a.poem\", \"A\")\nB = 2\n"),
    ]);
    let why = refused(&source, "m.poem");
    assert!(
        why.contains("m.poem → a.poem → lib/b.poem → a.poem"),
        "{why}"
    );
}

#[test]
fn no_load_leaves_the_root() {
    let source = files(&[("m.poem", &entry("load(\"../x.poem\", \"X\")", "struct()"))]);
    let why = refused(&source, "m.poem");
    assert!(why.contains("leaves the root"), "{why}");
    let source = files(&[
        (
            "m.poem",
            &entry("load(\"./lib/x.poem\", \"X\")", "struct()"),
        ),
        ("lib/x.poem", "load(\"../../y.poem\", \"Y\")\nX = 1\n"),
    ]);
    let why = refused(&source, "m.poem");
    assert!(why.contains("leaves the root"), "{why}");
    assert!(Source::files([("../m.poem", "")]).is_err());
}

#[test]
fn a_directory_is_read_as_the_map_is() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("models");
    std::fs::create_dir_all(root.join("lib")).unwrap();
    std::fs::write(
        root.join("m.poem"),
        entry("load(\"./lib/w.poem\", \"W\")", "struct(w = W)"),
    )
    .unwrap();
    std::fs::write(root.join("lib/w.poem"), "W = 5\n").unwrap();
    let program = opened(&Source::dir(&root), "m.poem");
    assert_eq!(
        program.files().collect::<Vec<_>>(),
        ["lib/w.poem", "m.poem"]
    );

    // A link out of the root is refused as a `..` past it is.
    std::fs::write(dir.path().join("outside.poem"), "W = 6\n").unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(dir.path().join("outside.poem"), root.join("lib/out.poem"))
            .unwrap();
        std::fs::write(
            root.join("e.poem"),
            entry("load(\"./lib/out.poem\", \"W\")", "struct()"),
        )
        .unwrap();
        let why = refused(&Source::dir(&root), "e.poem");
        assert!(why.contains("links out of the root"), "{why}");
    }
}

#[test]
fn an_entry_binds_a_model() {
    let source = files(&[
        ("none.poem", "X = 1\n"),
        ("wrong.poem", "def model():\n    return struct()\n"),
        (
            "fwd.poem",
            "def model():\n    return program(struct(), 3)\n",
        ),
    ]);
    assert!(refused(&source, "none.poem").contains("defines no `model`"));
    assert!(refused(&source, "wrong.poem").contains("not `program(state, forward, ...)`"));
    assert!(refused(&source, "fwd.poem").contains("`forward` is a function"));

    assert!(is_entry(&entry("", "struct()")));
    assert!(!is_entry("def model(c, deploy):\n    pass\n"));
}
