//! A package's digest follows its own files and the `lib/` files it loads,
//! each other `lib/` file apart: a file added to the library moves the
//! digest of no package that does not load it, and a file changed moves the
//! digest of each that does.

use poem_compiler::catalog::{Catalog, Tree};

const LOADS: &str = r#"
load("//lib/shared.poem", "width")

def wide():
    return width() * 2
"#;

const ALONE: &str = r#"
def wide():
    return 8
"#;

fn digests(library: &[(&str, &str)]) -> (String, String) {
    let tree = Tree {
        packages: vec![
            (
                "loads".to_string(),
                vec![("loads.poem".to_string(), LOADS.to_string())],
            ),
            (
                "alone".to_string(),
                vec![("alone.poem".to_string(), ALONE.to_string())],
            ),
        ],
        library: library
            .iter()
            .map(|(f, s)| (f.to_string(), s.to_string()))
            .collect(),
    };
    let one = |name: &str| {
        Catalog::one_of_tree(&tree, name)
            .expect("the tree holds the package")
            .unwrap_or_else(|why| panic!("{why:?}"))
            .digest()
    };
    (one("loads"), one("alone"))
}

#[test]
fn a_library_file_moves_the_digest_of_the_packages_that_load_it_alone() {
    let shared = ("//lib/shared.poem", "def width():\n    return 4\n");
    let (loads, alone) = digests(&[shared]);

    // A library file no package loads: no digest moves.
    let added = ("//lib/family.poem", "def family():\n    return 1\n");
    assert_eq!(digests(&[shared, added]), (loads.clone(), alone.clone()));

    // The file one package loads changes: its digest moves, the other's not.
    let changed = ("//lib/shared.poem", "def width():\n    return 8\n");
    let (loads_after, alone_after) = digests(&[changed]);
    assert_ne!(loads_after, loads);
    assert_eq!(alone_after, alone);

    // A file loaded by a library file the package loads is the package's.
    let through = (
        "//lib/shared.poem",
        "load(\"./deep.poem\", \"four\")\n\ndef width():\n    return four()\n",
    );
    let deep = |n: u32| format!("def four():\n    return {n}\n");
    let (a, b) = (deep(4), deep(5));
    let (loads_4, alone_4) = digests(&[through, ("//lib/deep.poem", &a)]);
    let (loads_5, alone_5) = digests(&[through, ("//lib/deep.poem", &b)]);
    assert_ne!(loads_4, loads_5);
    assert_eq!(alone_4, alone_5);
    assert_eq!(alone_4, alone);
}
