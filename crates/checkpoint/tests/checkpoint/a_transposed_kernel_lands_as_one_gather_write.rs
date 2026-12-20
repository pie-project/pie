//! A kernel laid in another axis order by one gather over another (a
//! transposed convolution's taps picked a phase at a time, its channels
//! reordered) is a copy list of one-element pieces, a read each: it lands
//! as one gather write over the kernel instead, the bytes the copy list
//! would land.

use checkpoint::contract::{Expr, ModelContract, TensorContract};
use checkpoint::executor::Execution;
use checkpoint::executor::sink::MemorySink;
use checkpoint::file::read::parse_metadata;
use checkpoint::plan::{LoadPlan, StorageInstr, StorageTarget, compile, compile_streaming};
use checkpoint::types::{DType, Encoding};

const C_IN: usize = 64;
const C_OUT: usize = 16;
const K: usize = 5;
/// The taps a phase reads, back to front, the first twice (an edge clamped).
const TAPS: [usize; 6] = [4, 4, 2, 0, 3, 1];

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn count(plan: &LoadPlan, gathers: bool) -> usize {
    plan.instrs
        .iter()
        .filter(|instr| match instr {
            StorageInstr::GatherWrite { .. } => gathers,
            StorageInstr::ExtentWrite { .. } => !gathers,
            _ => false,
        })
        .count()
}

#[test]
fn a_transposed_kernel_lands_as_one_gather_write() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let kernel: Vec<f32> = (0..C_IN * C_OUT * K).map(|i| i as f32 * 0.25).collect();
    let mut writer =
        ztensor::Writer::create(dir.path().join("model.zt")).expect("the container opens");
    writer
        .add(
            "w",
            vec![C_IN as u64, C_OUT as u64, K as u64],
            ztensor::Leaf::F32,
            &bytes(&kernel),
        )
        .expect("the plane lands");
    writer.finish().expect("the container closes");

    // The taps, then the input channels back to front.
    let taps: Vec<i64> = TAPS.iter().map(|&t| t as i64).collect();
    let channels: Vec<i64> = (0..C_IN as i64).rev().collect();
    let contract = ModelContract {
        alignment: 256,
        tensors: vec![TensorContract::new(
            "laid",
            Expr::src("w").gather(2, taps).gather(0, channels),
            vec![C_IN as i64, C_OUT as i64, TAPS.len() as i64],
            Encoding::Raw(DType::F32),
        )],
        groups: Vec::new(),
        factors: Default::default(),
    };
    let want: Vec<f32> = (0..C_IN)
        .rev()
        .flat_map(|c| (0..C_OUT).flat_map(move |o| TAPS.map(|t| (c, o, t))))
        .map(|(c, o, t)| kernel[(c * C_OUT + o) * K + t])
        .collect();
    let metadata = parse_metadata(dir.path()).expect("the checkpoint reads");
    for streamed in [false, true] {
        let plan = if streamed {
            compile_streaming(&metadata, &contract, StorageTarget::default())
        } else {
            compile(&metadata, &contract, StorageTarget::default())
        }
        .expect("the contract compiles");
        assert_eq!(
            count(&plan, true),
            1,
            "streamed: {streamed}: one gather write"
        );
        assert_eq!(
            count(&plan, false),
            0,
            "streamed: {streamed}: no piece read alone"
        );
        let mut sink = MemorySink::default();
        let run = Execution::new(&plan, dir.path()).sink(&mut sink);
        let run = if streamed { run.streaming() } else { run };
        run.run().expect("the plan executes");
        assert_eq!(sink.tensors["laid"], bytes(&want), "streamed: {streamed}");
    }
}
