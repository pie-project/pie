//! A program's entry and what it loads, by paths relative to each file, from
//! a directory or an in-memory map; each file evaluated once, a cycle refused
//! with its chain, no path out of the root; and the older packages, their
//! `//lib/` and `//pie/` loads, still read as they were.

use poem::star::{Package, Program, Source, is_entry};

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
    format!("{loads}\n{FORWARD}\nMODEL = model({state}, forward)\n")
}

#[test]
fn a_load_is_resolved_against_the_directory_of_its_file() {
    let source = files(&[
        (
            "fam/m.poem",
            &entry(
                "load(\"../lib/width.poem\", \"WIDTH\")\nload(\"./depth.poem\", \"DEPTH\")",
                "struct(width = WIDTH, depth = DEPTH)",
            ),
        ),
        ("fam/depth.poem", "DEPTH = 3\n"),
        (
            "lib/width.poem",
            "load(\"./base.poem\", \"BASE\")\nWIDTH = BASE * 2\n",
        ),
        ("lib/base.poem", "BASE = 4\n"),
    ]);
    let program = opened(&source, "fam/m.poem");
    assert_eq!(program.entry(), "fam/m.poem");
    assert_eq!(
        program.files().collect::<Vec<_>>(),
        [
            "lib/base.poem",
            "lib/width.poem",
            "fam/depth.poem",
            "fam/m.poem"
        ]
    );
    assert_eq!(program.state_fields(), ["width", "depth"]);
}

#[test]
fn a_module_two_files_load_is_evaluated_once() {
    let source = files(&[
        (
            "m.poem",
            &entry(
                "load(\"./a/a.poem\", \"A\")\nload(\"./b.poem\", \"B\")\nload(\"./lib/shared.poem\", \"S\")",
                "struct(a = A, b = B, s = S)",
            ),
        ),
        (
            "a/a.poem",
            "load(\"../lib/shared.poem\", \"S\")\nA = S + 1\n",
        ),
        (
            "b.poem",
            "load(\"./lib/./shared.poem\", \"S\")\nB = S + 2\n",
        ),
        ("lib/shared.poem", "S = 10\n"),
    ]);
    let program = opened(&source, "m.poem");
    let files: Vec<&str> = program.files().collect();
    assert_eq!(
        files.iter().filter(|f| **f == "lib/shared.poem").count(),
        1,
        "{files:?}"
    );
    assert_eq!(files.len(), 4, "{files:?}");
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
fn a_program_file_loads_only_by_a_relative_path() {
    for id in ["//lib/x.poem", "//pie/codec.poem", "lib/x.poem"] {
        let source = files(&[
            (
                "m.poem",
                &entry(&format!("load(\"{id}\", \"X\")"), "struct()"),
            ),
            ("lib/x.poem", "X = 1\n"),
        ]);
        let why = refused(&source, "m.poem");
        assert!(why.contains("starting `./` or `../`"), "{id}: {why}");
    }
}

#[test]
fn a_shared_helper_under_lib_loads_the_others_as_the_older_packages_do() {
    // The models' own helpers: `nn.poem` loads `//lib/attn.poem` and more.
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("lib")).unwrap();
    for entry in std::fs::read_dir(root.join("lib")).unwrap() {
        let path = entry.unwrap().path();
        std::fs::copy(
            &path,
            dir.path().join("lib").join(path.file_name().unwrap()),
        )
        .unwrap();
    }
    std::fs::write(
        dir.path().join("m.poem"),
        entry(
            "load(\"./lib/nn.poem\", \"rmsnorm\")",
            "struct(norm = rmsnorm(16))",
        ),
    )
    .unwrap();
    let program = opened(&Source::dir(dir.path()), "m.poem");
    assert!(program.files().any(|f| f == "lib/attn.poem"));

    // A program's own file is held to relative loads, even naming a helper.
    std::fs::write(
        dir.path().join("m.poem"),
        entry(
            "load(\"//lib/nn.poem\", \"rmsnorm\")",
            "struct(norm = rmsnorm(16))",
        ),
    )
    .unwrap();
    let why = refused(&Source::dir(dir.path()), "m.poem");
    assert!(why.contains("starting `./` or `../`"), "{why}");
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
fn a_micro_model_declares_its_weights_at_its_top() {
    let source = files(&[
        (
            "lib/tiny.poem",
            "def tiny(vocab, hidden):\n    s = struct(embed = embed(vocab, hidden, dtype.bf16), head = linear(hidden, vocab, dtype.bf16))\n\n    def forward(s, inputs):\n        output(\"logits\", s.head(s.embed(inputs.tokens())))\n\n    def checkpoints(b, s):\n        pass\n\n    return model(s, forward, checkpoints = checkpoints)\n",
        ),
        (
            "tiny_8.poem",
            "load(\"./lib/tiny.poem\", \"tiny\")\n\nMODEL = tiny(vocab = 8, hidden = 4)\n",
        ),
    ]);
    let program = opened(&source, "tiny_8.poem");
    assert_eq!(program.state_fields(), ["embed", "head"]);
    assert!(program.reads_checkpoints());

    let bare = files(&[("m.poem", &entry("", "struct(w = embed(4, 2, dtype.bf16))"))]);
    assert!(!opened(&bare, "m.poem").reads_checkpoints());
}

#[test]
fn an_entry_binds_a_model_and_no_specs() {
    let source = files(&[
        ("none.poem", "X = 1\n"),
        ("specs.poem", "MODEL = 1\nSPECS = []\n"),
        ("wrong.poem", "MODEL = struct()\n"),
        ("fwd.poem", "MODEL = model(struct(), 3)\n"),
    ]);
    assert!(refused(&source, "none.poem").contains("binds no `MODEL`"));
    assert!(refused(&source, "specs.poem").contains("binds `SPECS`"));
    assert!(refused(&source, "wrong.poem").contains("not `model(state, forward, ...)`"));
    assert!(refused(&source, "fwd.poem").contains("`forward` is a function"));

    assert!(is_entry(&entry("", "struct()")));
    assert!(!is_entry("MODEL = 1\nSPECS = []\n"));
    assert!(!is_entry("def model(c, deploy):\n    pass\n"));
}

#[test]
fn an_older_package_loads_as_it_did_and_refuses_an_entry() {
    // `//lib/`, `//pie/codec.poem` and a bare name still resolve in a package.
    let package = Package::new(
        "old",
        &[
            ("old.poem", "load(\"//lib/x.poem\", \"X\")\nload(\"//pie/codec.poem\", \"mapped\")\nload(\"helper.poem\", \"H\")\nY = X + H\n"),
            ("helper.poem", "H = 1\n"),
            ("//lib/x.poem", "X = 1\n"),
        ],
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    // The files keep the names they were given; the codec is not one of them.
    let mut names: Vec<&str> = package.files().map(|(f, _)| f).collect();
    names.sort_unstable();
    assert_eq!(names, ["//lib/x.poem", "helper.poem", "old.poem"]);

    // The codec read from `models/lib/` is the one embedded, and moves no digest.
    let codec = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../models/lib/codec.poem"
    ))
    .unwrap();
    let with_codec = Package::new(
        "old",
        &[
            ("old.poem", "load(\"//lib/x.poem\", \"X\")\nload(\"//pie/codec.poem\", \"mapped\")\nload(\"helper.poem\", \"H\")\nY = X + H\n"),
            ("helper.poem", "H = 1\n"),
            ("//lib/x.poem", "X = 1\n"),
            ("//lib/codec.poem", &codec),
        ],
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(with_codec.digest(), package.digest());

    let why = Package::new("new", &[("m.poem", &entry("", "struct()"))])
        .err()
        .expect("an entry is no package file");
    assert!(format!("{why:#}").contains("binds `MODEL`"), "{why:#}");
}

#[test]
fn an_entry_a_library_loads_is_opened_and_the_library_after_it() {
    // `b.poem` is a family's file and an entry: `c.poem` loads it through
    // `a.poem`, which the shelf holds once `d.poem` has loaded it.
    let source = files(&[
        ("b.poem", &entry("B = 2", "struct(b = B)")),
        ("a.poem", "load(\"./b.poem\", \"B\")\nA = B + 1\n"),
        (
            "c.poem",
            &entry("load(\"./a.poem\", \"A\")", "struct(a = A)"),
        ),
        (
            "d.poem",
            &entry("load(\"./a.poem\", \"A\")", "struct(d = A)"),
        ),
    ]);
    let mut shelf = poem::star::Shelf::over(source);
    for entry in ["d.poem", "b.poem", "c.poem"] {
        shelf
            .open(entry)
            .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    }
}
