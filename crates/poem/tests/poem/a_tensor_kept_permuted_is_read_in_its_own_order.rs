//! A tensor its checkpoint keeps permuted (a torch file's transposed view,
//! its bytes in its storage's order under its own shape, `vocab::LAID`) is
//! read in its own shape's order: a square one too, which a read of its
//! bytes as they lie would land transposed with no shape to tell. A large
//! one is laid back as one transposing repack, no per-element gather table.

use poem::Platform;
use poem::star::{Knobs, Program, Source};
use ztensor::format::cbor::Value;

const ENTRY: &str = r#"
def forward(s, inputs):
    output("y", s.e(inputs.tokens()))

def read(b, s):
    b.read(s.e, "e")
    b.read(s.w, "w")
    b.read(s.big, "x")

def checkpoints(b, s):
    return [checkpoint("hf", recognizes = lambda ckpt: has("e"), extra = read)]

def model():
    return program(struct(e = embed(4, 4, dtype.f32), w = weight([2, 2], dtype.f32), big = weight([1100, 1000], dtype.f32)), forward, checkpoints = checkpoints)
"#;

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn a_tensor_kept_permuted_is_read_in_its_own_order() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.zt");
    let mut writer = ztensor::Writer::create(&path).unwrap();
    writer
        .add("e", vec![4, 4], ztensor::Leaf::F32, &bytes(&[0.0; 16]))
        .unwrap();
    // `[[1, 2], [3, 4]]` kept as its transpose lies: columns outermost
    let stored = bytes(&[1.0, 3.0, 2.0, 4.0]);
    writer
        .object("w", |o| {
            o.shape(vec![2, 2])
                .term(ztensor::Leaf::F32)
                .attr(
                    ztensor::vocab::LAID,
                    Value::Array(vec![Value::Uint(1), Value::Uint(0)]),
                )
                .bytes(&stored)
        })
        .unwrap();
    // `x[r][c] = r * 1000 + c`, kept as its transpose lies
    let (rows, cols) = (1100usize, 1000usize);
    let lying: Vec<f32> = (0..cols)
        .flat_map(|c| (0..rows).map(move |r| (r * cols + c) as f32))
        .collect();
    let lying = bytes(&lying);
    writer
        .object("x", |o| {
            o.shape(vec![rows as u64, cols as u64])
                .term(ztensor::Leaf::F32)
                .attr(
                    ztensor::vocab::LAID,
                    Value::Array(vec![Value::Uint(1), Value::Uint(0)]),
                )
                .bytes(&lying)
        })
        .unwrap();
    writer.finish().unwrap();

    let program = Program::open(&Source::files([("m.poem", ENTRY)]).unwrap(), "m.poem").unwrap();
    let src = ztensor::Source::open(&path).unwrap();
    let contract = program
        .import(&src, Platform::Cuda, &Knobs::default())
        .unwrap();
    drop(src);
    let metadata = checkpoint::file::read::parse_metadata(dir.path()).unwrap();
    let plan = checkpoint::plan::compile(
        &metadata,
        &contract,
        // as `ztensor import` lands a release
        checkpoint::plan::StorageTarget {
            tile_map_mask: checkpoint::plan::CONVERT_TILE_MAP_MASK,
            max_tile_bytes: 64 << 20,
            ..checkpoint::plan::StorageTarget::default()
        },
    )
    .unwrap();
    let mut sink = checkpoint::executor::sink::MemorySink::default();
    checkpoint::executor::Execution::new(&plan, dir.path())
        .sink(&mut sink)
        .run()
        .unwrap();
    let w: Vec<f32> = (sink.tensors["w"].as_chunks::<4>().0.iter())
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(w, vec![1.0, 2.0, 3.0, 4.0]);

    let big = contract.tensors.iter().find(|t| t.name == "big").unwrap();
    assert!(!gathers(&big.expr), "{:?}", big.expr);
    let big: Vec<f32> = (sink.tensors["big"].as_chunks::<4>().0.iter())
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert!(big.iter().enumerate().all(|(i, &v)| v == i as f32));
}

/// Whether `expr` gathers anywhere.
fn gathers(expr: &checkpoint::contract::Expr) -> bool {
    let mut found = false;
    let _ = expr.clone().map_children(|child| {
        found |= gathers(&child);
        Ok(child)
    });
    found || matches!(expr, checkpoint::contract::Expr::Gather { .. })
}

const SQUARE: &str = r#"
def forward(s, inputs):
    output("y", s.e(inputs.tokens()))

def read(b, s):
    b.read(s.e, "e")
    b.read(s.w, "w")

def checkpoints(b, s):
    return [checkpoint("hf", recognizes = lambda ckpt: has("e"), extra = read)]

def model():
    return program(struct(e = embed(4, 4, dtype.f32), w = weight([2, 2], dtype.f32)), forward, checkpoints = checkpoints)
"#;

/// A stated storage order that is no order of the tensor's dims (a dim
/// twice, one short) is refused by name, its order and its dims beside it:
/// read as it lies, the tensor would land permuted with nothing to tell.
#[test]
fn a_storage_order_of_no_order_of_the_dims_is_refused() {
    for stated in [vec![0u64, 0], vec![1]] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.zt");
        let mut writer = ztensor::Writer::create(&path).unwrap();
        writer
            .add("e", vec![4, 4], ztensor::Leaf::F32, &bytes(&[0.0; 16]))
            .unwrap();
        let w = bytes(&[1.0, 2.0, 3.0, 4.0]);
        writer
            .object("w", |o| {
                o.shape(vec![2, 2])
                    .term(ztensor::Leaf::F32)
                    .attr(
                        ztensor::vocab::LAID,
                        Value::Array(stated.iter().map(|&d| Value::Uint(d)).collect()),
                    )
                    .bytes(&w)
            })
            .unwrap();
        writer.finish().unwrap();

        let program =
            Program::open(&Source::files([("m.poem", SQUARE)]).unwrap(), "m.poem").unwrap();
        let src = ztensor::Source::open(&path).unwrap();
        let Err(why) = program.import(&src, Platform::Cuda, &Knobs::default()) else {
            panic!("the stated order {stated:?} is refused");
        };
        let why = why.to_string();
        assert!(why.contains("`w`"), "{why}");
        let order = format!("{:?}", stated);
        assert!(why.contains(&order[1..order.len() - 1]), "{why}");
        assert!(
            why.contains("[2, 2]") && why.contains("no order of its 2 dims"),
            "{why}"
        );
    }
}
