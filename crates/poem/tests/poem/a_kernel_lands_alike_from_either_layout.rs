//! A convolution over a picture lands one way from either layout a release
//! stores it in: its channels second (torch's) or last (mlx's). Read flat
//! where they are last, it is refused by name.

use crate::a_vocoder_s_kernels_land_as_torch_computes_them::landed_by;

const ENTRY: &str = r#"
def forward(s, inputs):
    output("y", s.e(inputs.tokens()))

def model():
    return program(
    struct(e = embed(4, 4, dtype.f32), still = weight([2, 12], dtype.f32), clip = weight([2, 24], dtype.f32)),
    forward,
)
"#;

/// What `reader` lands of a still's kernel and a clip's, their channels last
/// where `last`; each value is its place in the layout with them second.
fn kernels(reader: &str, last: bool) -> [Vec<f32>; 2] {
    let importer = format!(
        r#"
load("./lib/codec.poem", "conv_rows", "flattened", "kernel_rows")

def second(name, want):
    return conv_rows(src(name), name, want)

def timed(name, want):
    return conv_rows(src(name), name, want, taps = want[1] // 3)

def read(b, s):
    b.read(s.e, "e")
    b.read_expr(s.still, {reader}("still", [2, 12]))
    b.read_expr(s.clip, {reader}("clip", [2, 24]))

def checkpoints(b, s, c):
    return [checkpoint("hf", recognizes = lambda ckpt: has("e"), extra = read)]
"#
    );
    let stored = |frames: usize| {
        let cells = 4 * frames;
        (0..6 * cells)
            .map(|i| {
                let (out, i) = (i / (3 * cells), i % (3 * cells));
                let i = if last { i % 3 * cells + i / 3 } else { i };
                (out * 3 * cells + i) as f32
            })
            .collect::<Vec<_>>()
    };
    let shape = |cells: &[u64]| match last {
        true => [&[2], cells, &[3]].concat(),
        false => [&[2, 3], cells].concat(),
    };
    let mut landed = landed_by(
        ENTRY,
        &importer,
        &[
            ("e", vec![4, 4], vec![0.0; 16]),
            ("still", shape(&[2, 2]), stored(1)),
            ("clip", shape(&[2, 2, 2]), stored(2)),
        ],
    );
    ["still", "clip"].map(|name| landed.remove(name).expect("it lands"))
}

#[test]
fn a_kernel_lands_alike_from_either_layout() {
    let rows = [24, 48].map(|n| (0..n).map(|i| i as f32).collect::<Vec<_>>());
    assert_eq!(kernels("kernel_rows", false), rows);
    assert_eq!(kernels("kernel_rows", true), rows);
    assert_eq!(kernels("second", false), rows);
    assert_eq!(kernels("timed", false), rows);
}

#[test]
#[should_panic(expected = "its channels last")]
fn a_kernel_with_its_channels_last_is_not_read_flat() {
    kernels("flattened", true);
}

#[test]
#[should_panic(expected = "channels are read second")]
fn a_convolution_with_its_channels_last_is_refused() {
    kernels("second", true);
}

#[test]
#[should_panic(expected = "channels are read second")]
fn a_convolution_along_time_tells_its_channels_by_its_taps() {
    kernels("timed", true);
}
