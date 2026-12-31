//! Qwen 4's miniature: a lane whose rows stand unfolded in its buffer hashes
//! each new row's n-grams from those rows, not from the window its state
//! keeps. Were they passed over, the row after them would answer another
//! prefix, and the window it folds would mislead every later row. And a beam
//! group's fold leaves the window as its rows make it.

use backend_cuda::device::Buffer;
use backend_cuda::kernels_cuda::ssm::Carry;
use backend_cuda::kernels_cuda::{RecurrentPool, Segments, Snapshots, Tensor};
use poem::Dtype;

use crate::common::miniature;

/// Every token takes all eight experts: of two, a rounding turns one now and
/// then, and the answer steps 0.09 away whether rows are held or not.
const MICRO: &str = r#"
SIZES["micro"] = struct(
    layers = 4,
    vocab = 1024,
    hidden = 64,
    attn_every = 2,
    q_heads = 4,
    kv_heads = 2,
    head_dim = 64,
    rotary_dim = 16,
    theta = 10000000.0,
    yarn_native = 262144,
    k_heads = 2,
    v_heads = 4,
    k_dim = 16,
    v_dim = 16,
    conv_kernel = 4,
    streams = 4,
    lowrank = 16,
    experts = 8,
    top_k = 8,
    inter = 32,
    shared_inter = 32,
    ple_layer = 2,
    ple_heads_per_ngram = 2,
    ple_ngram = 3,
    ple_base_vocab = 1000,
    ple_divisible_by = 128,
    ple_split_parts = 128,
    ple_seed = 1234,
    ple_conv_kernel = 4,
    index_heads = 2,
    index_head_dim = 16,
    index_budget = 32,
    index_ratio = 4,
    eos = 1023,
    norm_eps = 1e-6,
    mrope_sections = [4, 2, 2],
    draft_depth = 2,
    vision_depth = 1,
    vision_hidden = 64,
    vision_heads = 2,
    vision_inter = 128,
    vision_patch = 16,
    vision_temporal = 2,
    vision_merge = 2,
    vision_grid_side = 4,
    vision_theta = 10000.0,
    vision_norm_eps = 1e-6,
)
"#;
/// Bf16 compute over random weights; a window two rows stale answers 0.1 to
/// 0.46 away.
const TOLERANCE: f32 = 0.05;

#[test]
fn a_qwen4_miniature_s_ngram_window_reads_the_rows_a_lane_holds() {
    if !crate::common::require_device() {
        return;
    }
    let from = "\n# The chat format each size's release writes its prompts in";
    let to = format!("\n{MICRO}{from}");
    let trace = miniature::traced(
        "qwen4.poem",
        "qwen4(size=micro).poem",
        &[(from, to.as_str())],
        poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16),
    );
    let (mut shell, _scratch) = miniature::load(&trace, "qwen4-window", 4);
    miniature::speculates(&mut shell, &trace, TOLERANCE);
    miniature::forks(&mut shell, &trace, TOLERANCE);
}

/// The miniature's hashed table in pinned host memory answers, bit for bit,
/// what it does on the device: plain, and coded with its scales beside it.
#[test]
fn a_hashed_table_off_the_device_answers_as_on_it() {
    if !crate::common::require_device() {
        return;
    }
    let from = "\n# The chat format each size's release writes its prompts in";
    // The mixers' rank and the table's rows a whole group of 4-bit codes wide.
    let micro = (MICRO.replace("lowrank = 16", "lowrank = 32"))
        .replace("ple_heads_per_ngram = 2", "ple_heads_per_ngram = 1");
    let to = format!("\n{micro}{from}");
    for stored in [Dtype::Bf16, Dtype::U4g32] {
        let trace = miniature::traced(
            "qwen4.poem",
            "qwen4(size=micro).poem",
            &[(from, to.as_str())],
            poem_compiler::catalog::one_rank(stored, Dtype::Bf16),
        );
        let answers = [0, 1].map(|off| {
            let tag = format!("qwen4-table-{stored:?}-{off}");
            let knobs = backend_cuda::Knobs::default();
            let (mut shell, _scratch) = miniature::load_placed(&trace, &tag, 2, knobs, off);
            let prompts = [0, 1].map(|lane| miniature::steps(lane, 37));
            for lane in 0..2 {
                shell.open(lane).expect("the slot opens");
            }
            let lanes = [(0, &prompts[0][..]), (1, &prompts[1][..])];
            let mut rows = miniature::fire(&mut shell, &trace, &lanes);
            let mut said = rows.clone();
            let began = std::time::Instant::now();
            for _ in 0..64 {
                let next = [0, 1].map(|lane| {
                    let best = |a: &(usize, &f32), b: &(usize, &f32)| a.1.total_cmp(b.1);
                    let row: &Vec<f32> = &rows[lane];
                    [row.iter().enumerate().max_by(best).expect("a logit").0 as u32]
                });
                rows = miniature::fire(&mut shell, &trace, &[(0, &next[0]), (1, &next[1])]);
                said.extend(rows.iter().cloned());
            }
            eprintln!(
                "table {} the device, {stored:?}: {:.0} tokens a second",
                ["on", "off"][off],
                128.0 / began.elapsed().as_secs_f64()
            );
            said
        });
        assert!(
            answers[0] == answers[1],
            "{stored:?}: the placement moved a logit"
        );
    }
}

/// The miniature with its n-gram layer's conv a short one, its input added
/// back (ZONOS3's vocoder has such convs beside a recurrence): its state
/// waits for the rows a lane holds back as the SiLU conv's does.
#[test]
fn a_short_conv_beside_a_recurrence_waits_for_the_rows_a_lane_holds() {
    if !crate::common::require_device() {
        return;
    }
    let from = "\n# The chat format each size's release writes its prompts in";
    let to = format!("\n{MICRO}{from}");
    let trace = miniature::traced(
        "qwen4.poem",
        "qwen4(size=micro).poem",
        &[
            (from, to.as_str()),
            (
                "s.conv(normed, s.conv_state, dilation = c.ple_ngram)",
                "ops.ssm.causal_conv1d(normed, s.conv.w, s.conv_state, c.ple_conv_kernel, residual = True)",
            ),
            (
                "state([(c.ple_conv_kernel - 1) * c.ple_ngram + 1, sh]",
                "state([c.ple_conv_kernel, sh]",
            ),
        ],
        poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16),
    );
    let (mut shell, _scratch) = miniature::load(&trace, "qwen4-short-conv", 4);
    miniature::speculates(&mut shell, &trace, TOLERANCE);
    miniature::forks(&mut shell, &trace, TOLERANCE);
}

#[test]
fn a_beam_group_s_fold_leaves_the_window_its_rows_make() {
    if !crate::common::require_device() {
        return;
    }
    fn upload<T: Copy, const B: usize>(xs: &[T], bytes: fn(T) -> [u8; B]) -> Buffer {
        let bytes: Vec<u8> = xs.iter().flat_map(|&x| bytes(x)).collect();
        let mut buffer = Buffer::zeroed(bytes.len()).expect("a device buffer");
        buffer.write(0, &bytes).expect("the bytes land");
        buffer
    }
    let device = backend_cuda::device::ctx::Context::bind(0, None).expect("the device binds");
    // A window of two ids as its state holds them, one past each; a page of
    // four buffered ids.
    let state = upload(&[5i32, 6], i32::to_le_bytes);
    let slot = upload(&[0i32], i32::to_le_bytes);
    let page = upload(&[10i32, 11, 12, 13], i32::to_le_bytes);
    let pages = upload(&[page.ptr()], u64::to_le_bytes);
    let lanes = upload(&[0u32; 5], u32::to_le_bytes);
    // One row from the second on, then two from the third.
    let spans = upload(&[1u32, 1, 2, 2], u32::to_le_bytes);
    let pool = RecurrentPool {
        slab: Tensor::new(state.ptr(), 1, 2, Dtype::I32),
        slot_ids: Tensor::new(slot.ptr(), 1, 1, Dtype::I32),
        slot_stride_elems: 2,
        conv_slab: Tensor::ABSENT,
        conv_stride: 0,
        write_state: true,
        write_state_mask: Tensor::ABSENT,
        commit_len: Tensor::ABSENT,
        begin_at: Tensor::ABSENT,
        snapshots: Snapshots::NONE,
        segments: Segments::ONE,
    };
    let mut carry = Carry {
        lanes: lanes.ptr(),
        pages: pages.ptr(),
        replay_spans: spans.ptr(),
        page_tokens: 4,
        ..Carry::NONE
    };
    carry.plane_stride[0] = 4;
    for (off, rows, want) in [(0, 1, [6, 12]), (2, 2, [13, 14])] {
        let folds = upload(&[0, off, rows], u32::to_le_bytes);
        backend_cuda::kernels_cuda::gather::ngram_ids_fold(
            device.ctx(),
            &pool,
            2,
            &carry,
            Tensor::new(folds.ptr(), 1, 3, Dtype::U32),
            1,
        )
        .expect("the fold launches");
        device.synchronize().expect("the stream drains");
        let mut bytes = [0u8; 8];
        state.read(0, &mut bytes).expect("the state reads");
        let got = [0, 4].map(|at| i32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()));
        assert_eq!(got, want, "the window after {rows} row(s)");
    }
}
