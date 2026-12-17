//! A gather that repeats a source block back to back (a row's one scale
//! spread over its spans) is a byte run a repeat as a copy list: it lowers to
//! one gather write instead, landing the bytes the copy list would. A gather
//! that repeats nothing back to back (a row permutation) keeps its copy list.

use checkpoint::contract::{Expr, ModelContract, TensorContract};
use checkpoint::executor::Execution;
use checkpoint::executor::sink::MemorySink;
use checkpoint::file::read::parse_metadata;
use checkpoint::plan::{LoadPlan, StorageInstr, StorageTarget, compile, compile_streaming};
use checkpoint::types::{DType, Encoding};

const ROWS: usize = 6;
const SPANS: usize = 5;

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The gather writes of `plan`.
fn gather_writes(plan: &LoadPlan) -> usize {
    plan.instrs
        .iter()
        .filter(|instr| matches!(instr, StorageInstr::GatherWrite { .. }))
        .count()
}

/// `contract` planned over the checkpoint in `dir` (streamed or not), and
/// the planes it lands.
fn landed(
    dir: &std::path::Path,
    contract: &ModelContract,
    streamed: bool,
) -> (LoadPlan, MemorySink) {
    let metadata = parse_metadata(dir).expect("the checkpoint reads");
    let plan = if streamed {
        compile_streaming(&metadata, contract, StorageTarget::default())
    } else {
        compile(&metadata, contract, StorageTarget::default())
    }
    .expect("the contract compiles");
    let mut sink = MemorySink::default();
    let run = Execution::new(&plan, dir).sink(&mut sink);
    let run = if streamed { run.streaming() } else { run };
    run.run().expect("the plan executes");
    (plan, sink)
}

fn one(name: &str, expr: Expr, shape: Vec<i64>) -> ModelContract {
    ModelContract {
        alignment: 256,
        tensors: vec![TensorContract::new(
            name,
            expr,
            shape,
            Encoding::Raw(DType::F32),
        )],
        groups: Vec::new(),
        factors: Default::default(),
    }
}

#[test]
fn a_broadcast_gather_lands_as_one_gather_write() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let scale: Vec<f32> = (0..ROWS).map(|r| 0.5 + r as f32).collect();
    let mut writer =
        ztensor::Writer::create(dir.path().join("model.zt")).expect("the container opens");
    writer
        .add(
            "scale",
            vec![ROWS as u64, 1],
            ztensor::Leaf::F32,
            &bytes(&scale),
        )
        .expect("the plane lands");
    writer.finish().expect("the container closes");

    let shape = vec![ROWS as i64, SPANS as i64];
    let spread = one(
        "spread",
        Expr::src("scale").gather(1, vec![0; SPANS]),
        shape.clone(),
    );
    // The same bytes as a join: a copy list, a run a factor.
    let joined = one(
        "spread",
        Expr::concat(1, vec![Expr::src("scale"); SPANS]),
        shape,
    );
    let want: Vec<f32> = scale
        .iter()
        .flat_map(|s| std::iter::repeat_n(*s, SPANS))
        .collect();
    for streamed in [false, true] {
        let (plan, gathered) = landed(dir.path(), &spread, streamed);
        assert_eq!(
            gather_writes(&plan),
            1,
            "streamed: {streamed}: one gather write"
        );
        let (plan, copied) = landed(dir.path(), &joined, streamed);
        assert_eq!(
            gather_writes(&plan),
            0,
            "streamed: {streamed}: a join is copied"
        );
        assert_eq!(
            gathered.tensors["spread"], copied.tensors["spread"],
            "streamed: {streamed}"
        );
        assert_eq!(
            gathered.tensors["spread"],
            bytes(&want),
            "streamed: {streamed}"
        );
    }
}

#[test]
fn a_row_permutation_keeps_its_copy_list() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let grid: Vec<f32> = (0..ROWS * SPANS).map(|i| i as f32).collect();
    let mut writer =
        ztensor::Writer::create(dir.path().join("model.zt")).expect("the container opens");
    writer
        .add(
            "grid",
            vec![ROWS as u64, SPANS as u64],
            ztensor::Leaf::F32,
            &bytes(&grid),
        )
        .expect("the plane lands");
    writer.finish().expect("the container closes");

    let order = [3usize, 0, 5, 1, 4, 2];
    let permuted = one(
        "permuted",
        Expr::src("grid").gather(0, order.iter().map(|&r| r as i64).collect()),
        vec![ROWS as i64, SPANS as i64],
    );
    let want: Vec<f32> = order
        .iter()
        .flat_map(|&r| grid[r * SPANS..(r + 1) * SPANS].to_vec())
        .collect();
    for streamed in [false, true] {
        let (plan, sink) = landed(dir.path(), &permuted, streamed);
        assert_eq!(gather_writes(&plan), 0, "streamed: {streamed}: copied");
        assert_eq!(
            sink.tensors["permuted"],
            bytes(&want),
            "streamed: {streamed}"
        );
    }
}
