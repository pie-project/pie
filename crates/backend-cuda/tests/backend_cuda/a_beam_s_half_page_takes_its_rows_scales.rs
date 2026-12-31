#![cfg(feature = "device")]

use backend_cuda::device::Buffer;
use backend_cuda::kernels_cuda::runtime::channel::{PageCopyRun, copy_pages};
use backend_cuda::store::{Pools, kv};
use poem::{Dtype, Platform};
use poem_exec::store::kv::Paging;
use poem_ir::CacheRow;

const PAGE: u32 = 16;
const CONTEXT: u32 = 256;

fn words<T: Copy>(of: &[T]) -> Vec<u8> {
    // SAFETY: plain words, read as their bytes.
    #[allow(unsafe_code)]
    unsafe {
        core::slice::from_raw_parts(of.as_ptr().cast::<u8>(), size_of_val(of)).to_vec()
    }
}

/// A beam that forks a half-filled page of block-scaled rows takes each row's
/// codes and its scales: a page lays every row's codes, then every row's
/// scales.
#[test]
fn a_beam_s_half_page_takes_its_rows_scales() {
    if !crate::common::require_device() {
        return;
    }
    for kv_dtype in ["e4m3", "nvfp4"] {
        let trace = poem_compiler::catalog::trace_of(
            &format!("deepseek4(kv_dtype={kv_dtype},layers=4,size=v4_flash)"),
            Dtype::Bf16,
            Dtype::Bf16,
            Platform::Cuda,
        );
        let device = backend_cuda::device::ctx::Context::bind(0, None).expect("the device binds");
        let budgets = poem_compiler::Budgets::of(poem_compiler::Budget::new(1, 64));
        let facts = kv::probe(&trace).expect("the cache rows probe");
        let paging = Paging::of(PAGE, CONTEXT, 1, u64::from(CONTEXT / PAGE)).expect("a pool");
        let (free, total) = backend_cuda::store::device_memory().expect("the card's memory");
        let budget = Some(4 << 30);
        let ceiling = backend_cuda::device::elastic::ceiling_of(
            total,
            total - free,
            engine::Allowance { budget },
        );
        let mut pools = Pools::reserve(
            0,
            ceiling,
            &trace,
            paging,
            None,
            &facts,
            &budgets,
            0,
            None,
            &[],
            true,
            0,
        )
        .expect("the pool reserves");
        let stream = device.stream();
        let zeros = pools.read_device_kv_bytes(stream, &[1]).expect("a page");
        let held: Vec<u8> = (0..zeros.len()).map(|at| (at % 251) as u8 + 1).collect();
        pools
            .write_device_kv_bytes(stream, &[1, 2], &[&held[..], &zeros].concat())
            .expect("the pages are written");

        let planes = pools.page_planes();
        let half = PAGE / 2;
        let bases = [1, 2].map(|page| pools.page_base(0, page).expect("a seated page"));
        let mut table = Buffer::zeroed(4096 + size_of_val(&planes[..])).expect("a table");
        let at = |bytes: u64| table.ptr() + bytes;
        let run = PageCopyRun {
            copy: at(64),
            base: at(128),
            fault: at(192),
            reserve: 2,
            page: PAGE,
            floor_rel: 0,
            plane_at: 0,
            planes: planes.len() as u32,
            _pad: 0,
        };
        let (runs_at, planes_at) = (at(0), at(4096));
        table.write(0, &words(&[run])).expect("the run");
        table.write(64, &words(&[0u32, 1, half])).expect("its copy");
        table.write(128, &words(&bases)).expect("its bases");
        table.write(4096, &words(&planes)).expect("its planes");
        copy_pages(device.ctx(), runs_at, planes_at, 1, planes.len() as u32).expect("the copy");
        device.synchronize().expect("the stream drains");
        let got = pools.read_device_kv_bytes(stream, &[2]).expect("a page");

        // Each row's planes in turn (this paging lays the windowed ones
        // beside the others), a block-scaled one's codes, a token's share of
        // them `data` bytes, then its scales.
        assert!(paging.window.is_none());
        let (mut first, mut seen) = (0usize, 0);
        for row in &trace.caches {
            let CacheRow::Kv {
                planes,
                dtype,
                rows,
                ..
            } = row
            else {
                continue;
            };
            let element = if *dtype == Dtype::Bf16 { 2 } else { 1 };
            let cell: u64 = planes.iter().sum::<u64>() * element;
            let bytes = (cell * u64::from(PAGE)) as usize;
            if let Some(rows) = rows {
                let data = (planes[0] * rows.data() / rows.bytes()) as usize;
                let scales = planes[0] as usize - data;
                let scaled = first + PAGE as usize * data;
                for (what, from, cell) in [("codes", first, data), ("scales", scaled, scales)] {
                    let taken = from..from + half as usize * cell;
                    assert!(
                        got[taken.clone()] == held[taken],
                        "{kv_dtype}: half a page's {what} are not all taken"
                    );
                    let left = from + half as usize * cell..from + PAGE as usize * cell;
                    assert!(
                        got[left].iter().all(|&byte| byte == 0),
                        "{kv_dtype}: {what} past the half page are taken"
                    );
                }
                seen += 1;
            }
            first += bytes;
        }
        assert!(seen > 0, "{kv_dtype}: a block-scaled row");
        // (and behind the rows, the slabs their pages key)
        assert!(first <= got.len(), "{kv_dtype}: the rows lie in the page");
    }
}
