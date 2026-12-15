//! A weight turned by signs the program's state holds names them by their
//! path when the program's frozen model is walked: the signs are one
//! declaration wherever they are met, as in an older package's layout,
//! though freezing moves them.

use poem::star::{Knobs, Program, Source};

const ENTRY: &str = r#"
def forward(s, inputs):
    x = s.embed(inputs.tokens())
    output("logits", s.head(s.down(s.up(x))))

def build():
    signs = struct(hidden = weight([1, 64]), inner = weight([1, 128]))
    turn = (signs.hidden, 64)
    return struct(
        signs = signs,
        embed = embed(64, 64, turn = turn, group = "table"),
        up = linear(64, 128, turn = turn, group = "proj"),
        down = linear(128, 64, turn = (signs.inner, 64), group = "proj"),
        head = linear(64, 64, turn = turn, group = "head"),
    )

MODEL = model(build(), forward)
"#;

#[test]
fn a_turned_weight_names_its_signs_by_their_path() {
    let program = Program::open(&Source::files([("m.poem", ENTRY)]).unwrap(), "m.poem").unwrap();
    let trace = program
        .trace("m", poem::Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    let names: Vec<&str> = trace.params.iter().map(|p| p.name.as_str()).collect();
    for name in ["signs.hidden", "signs.inner", "up", "down", "head"] {
        assert!(names.contains(&name), "{name} in {names:?}");
    }
}
