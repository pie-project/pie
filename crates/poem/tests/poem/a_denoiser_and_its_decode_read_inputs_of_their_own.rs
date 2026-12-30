//! Two readings that state the same clip, one a request sizes, read an input
//! each, whether or not it states a default size, so that a pass asked of a
//! decode is not asked of its denoiser; one reading that states it twice reads
//! one, and so do two whose clip is of one `grid`, which no request sizes (a
//! backbone's features, two heads').

use poem::Platform;
use poem::star::{Knobs, Program, Source};

const ENTRY: &str = r#"
def forward(s, inputs):
    switch("reading", ["denoise", "decode"])
    for reading, at in [("denoise", "velocity"), ("decode", "pixels"), ("decode", "again")]:
        arm = inputs.on(fact.switch("reading", reading))
        x = arm.input("latents", "voxel", 3, rows = most(64), default = [1, 4, 4])
        output(at, s.proj(x))

def model():
    return program(struct(proj = linear(3, 8)), forward)
"#;

#[test]
fn a_denoiser_and_its_decode_read_inputs_of_their_own() {
    let read = |entry: &str| -> Vec<String> {
        let trace = Program::open(&Source::files([("m.poem", entry)]).unwrap(), "m.poem")
            .and_then(|p| p.trace("m", Platform::Cuda, &Knobs::default()))
            .unwrap_or_else(|e| panic!("{e:#}"));
        trace.inputs.iter().map(|i| i.name.clone()).collect()
    };
    assert_eq!(read(ENTRY), ["latents", "latents"]);
    let undrawn = ENTRY.replace(", default = [1, 4, 4]", "");
    assert_eq!(read(&undrawn), ["latents", "latents"]);
    let features = ENTRY.replace("default = [1, 4, 4]", "grid = [4, 4]");
    assert_eq!(read(&features), ["latents"]);
}
