//! A conv stating `causal` (0.6.0's spelling) is refused in the words that
//! rewrite it: its time is padded as `time_pad` states.

use poem::star::{Program, Source};

fn refused(mode: &str) -> String {
    let entry = format!(
        "SHAPE = conv([3, 1, 1], [1, 1, 1], [0, 0, 0], causal = \"{mode}\")\n\
         def forward(s, inputs):\n    pass\n\
         def model():\n    return program(struct(), forward)\n"
    );
    let source = Source::files([("m.poem", entry.as_str())]).unwrap_or_else(|e| panic!("{e:#}"));
    format!("{:#}", Program::open(&source, "m.poem").expect_err("`causal` is refused"))
}

#[test]
fn a_conv_stating_causal_is_told_its_time_pad() {
    for mode in ["zero", "replicate"] {
        let why = refused(mode);
        assert!(
            why.contains(&format!("`causal` is now `time_pad = \"causal {mode}\"`")),
            "{why}"
        );
    }
}
