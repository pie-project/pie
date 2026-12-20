//! A gather that repeats a source block back to back (a row's one scale
//! spread over its spans) is a byte run a repeat as a copy list: it lowers to
//! one gather write instead, landing the bytes the copy list would. So does
//! a join of one leaf; a join of two leaves is copied, and so is a pick of
//! some of a leaf's columns (a shard), which a gather would read whole.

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
            "again",
            vec![ROWS as u64, 1],
            ztensor::Leaf::F32,
            &bytes(&scale),
        )
        .expect("the plane lands");
    writer
        .add(
            "scale",
            vec![ROWS as u64, 1],
            ztensor::Leaf::F32,
            &bytes(&scale),
        )
        .expect("the plane lands");
    let grid: Vec<f32> = (0..ROWS * SPANS).map(|at| at as f32).collect();
    writer
        .add(
            "wide",
            vec![ROWS as u64, SPANS as u64],
            ztensor::Leaf::F32,
            &bytes(&grid),
        )
        .expect("the plane lands");
    writer.finish().expect("the container closes");

    let shape = vec![ROWS as i64, SPANS as i64];
    let spread = one(
        "spread",
        Expr::src("scale").gather(1, vec![0; SPANS]),
        shape.clone(),
    );
    // The same bytes as a join: a copy list of a piece a span, all of one
    // leaf, so one gather write too.
    let joined = one(
        "spread",
        Expr::concat(1, vec![Expr::src("scale"); SPANS]),
        shape.clone(),
    );
    // The same bytes joined from two leaves: a copy list, a run a factor.
    let mixed = one(
        "spread",
        Expr::concat(
            1,
            (0..SPANS)
                .map(|at| Expr::src(if at % 2 == 0 { "scale" } else { "again" }))
                .collect(),
        ),
        shape,
    );
    let want: Vec<f32> = scale
        .iter()
        .flat_map(|s| std::iter::repeat_n(*s, SPANS))
        .collect();
    // Every other column of the spread, picked back to front: part of the
    // leaf, a piece a column.
    let picks: Vec<i64> = (0..SPANS as i64).rev().step_by(2).collect();
    let shard = one(
        "shard",
        Expr::src("wide").gather(1, picks.clone()),
        vec![ROWS as i64, picks.len() as i64],
    );
    let picked: Vec<f32> = (0..ROWS)
        .flat_map(|r| picks.iter().map(move |&c| (r * SPANS) as f32 + c as f32))
        .collect();
    for streamed in [false, true] {
        let (plan, sharded) = landed(dir.path(), &shard, streamed);
        assert_eq!(
            gather_writes(&plan),
            0,
            "streamed: {streamed}: a shard of a leaf is copied"
        );
        assert_eq!(
            sharded.tensors["shard"],
            bytes(&picked),
            "streamed: {streamed}"
        );
        let (plan, gathered) = landed(dir.path(), &spread, streamed);
        assert_eq!(
            gather_writes(&plan),
            1,
            "streamed: {streamed}: one gather write"
        );
        let (plan, rejoined) = landed(dir.path(), &joined, streamed);
        assert_eq!(
            gather_writes(&plan),
            1,
            "streamed: {streamed}: a join of one leaf is one gather write"
        );
        let (plan, copied) = landed(dir.path(), &mixed, streamed);
        assert_eq!(
            gather_writes(&plan),
            0,
            "streamed: {streamed}: a join of two leaves is copied"
        );
        assert_eq!(
            gathered.tensors["spread"], rejoined.tensors["spread"],
            "streamed: {streamed}"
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
