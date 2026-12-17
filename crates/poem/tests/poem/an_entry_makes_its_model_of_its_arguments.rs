//! An entry's `def model(...)` is called with the program's arguments as
//! keyword arguments (a config's `[model] args`, `-a key=value`): the file
//! and its arguments are the program, its digest of both.

use poem::star::{Program, Source};
use poem::{Arg, Args};

const FAMILY: &str = r#"
SIZES = {"small": 2, "large": 4}

def forward(s, inputs):
    y = inputs.input("x", dtype.bf16, "row", 64)
    for layer in s.layers:
        y = layer(y)
    output("y", y)

def model(size = "small", layers = None, **kwargs):
    if kwargs:
        fail("no argument {}".format(sorted(kwargs.keys())))
    n = layers if layers != None else SIZES[size]
    return program(struct(layers = [linear(64, 64) for _ in range(n)]), forward)
"#;

fn open(text: &str, args: &Args) -> anyhow::Result<Program> {
    Program::open_with_args(
        &Source::files([("family.poem", text)])?,
        "family.poem",
        args,
    )
}

fn args(pairs: &[&str]) -> Args {
    Args::parse(pairs.iter().copied()).unwrap()
}

#[test]
fn the_arguments_choose_what_the_family_builds() {
    assert_eq!(open(FAMILY, &Args::new()).unwrap().depth(), Some(2));
    assert_eq!(
        open(FAMILY, &args(&["size=large"])).unwrap().depth(),
        Some(4)
    );
    let cut = open(FAMILY, &args(&["size=large", "layers=1"])).unwrap();
    assert_eq!(cut.depth(), Some(1));
    assert_eq!(cut.args().get("layers"), Some(&Arg::Int(1)));
    assert_eq!(cut.identity(), "family.poem layers=1 size=large");
}

#[test]
fn a_program_is_its_file_and_its_arguments() {
    let plain = open(FAMILY, &Args::new()).unwrap();
    let small = open(FAMILY, &args(&["size=small"])).unwrap();
    let large = open(FAMILY, &args(&["size=large"])).unwrap();
    // The same model, made of other arguments, is another program.
    assert_eq!(plain.depth(), small.depth());
    let digests = [&plain, &small, &large].map(|p| p.digest().unwrap());
    assert_ne!(digests[0], digests[1]);
    assert_ne!(digests[1], digests[2]);
    assert_eq!(
        small.digest().unwrap(),
        open(FAMILY, &args(&["size=small"]))
            .unwrap()
            .digest()
            .unwrap()
    );
}

#[test]
fn an_argument_the_family_does_not_take_is_refused_by_it() {
    let why = open(FAMILY, &args(&["drafter=eagle"])).unwrap_err();
    assert!(
        format!("{why:#}").contains("no argument [\"drafter\"]"),
        "{why:#}"
    );
    let strict = FAMILY.replace(", **kwargs", "").replace(
        "    if kwargs:\n        fail(\"no argument {}\".format(sorted(kwargs.keys())))\n",
        "",
    );
    assert!(!strict.contains("kwargs"));
    let why = open(&strict, &args(&["drafter=eagle"])).unwrap_err();
    assert!(format!("{why:#}").contains("drafter"), "{why:#}");
}

#[test]
fn a_model_needing_an_argument_is_no_entry() {
    let needing = FAMILY.replace("def model(size = \"small\"", "def model(size");
    assert!(!poem::star::is_entry(&needing));
    assert!(poem::star::is_entry(FAMILY));
    let why = open(&needing, &args(&["size=large"])).unwrap_err();
    assert!(
        format!("{why:#}").contains("each parameter with a default"),
        "{why:#}"
    );
}

#[test]
fn an_entry_binding_model_takes_no_arguments() {
    let bound = FAMILY.replace("def model(", "def family(") + "\nMODEL = family()\n";
    assert_eq!(open(&bound, &Args::new()).unwrap().depth(), Some(2));
    let why = open(&bound, &args(&["size=large"])).unwrap_err();
    assert!(format!("{why:#}").contains("takes no arguments"), "{why:#}");
    let both = FAMILY.to_string() + "\nMODEL = model()\n";
    let why = open(&both, &Args::new()).unwrap_err();
    assert!(format!("{why:#}").contains("does one"), "{why:#}");
}
