#![cfg(feature = "cuda")]

//! Regression test for LB-3: quantized `kv_append` (`Fp8PerTensor` / `Fp8PerTokenHead`)
//! must land each token at its explicit `(write_page, write_offset)` and honor `row_valid`
//! rather than deriving write offsets from `kv_last_page_lens`.

use crate::common::{Gpu, to_bf16};
use dtype::Dtype;
use kernels_cuda::attn;
use kernels_cuda::tensor::{KvPool, RaggedTensor, Tensor};

#[test]
fn quantized_kv_append_uses_explicit_write_page_offset_and_row_valid() {
    let mut gpu = Gpu::open();
    let page_size = 4u32;
    let num_pages = 3u32;
    let kv_heads = 2u32;
    let head_dim = 8u32;
    let row_elems = (kv_heads * head_dim) as usize;
    let pool_elems = (num_pages * page_size) as usize * row_elems;

    // 2 tokens: token 0 valid -> explicit (page=2, offset=3);
    // token 1 invalid (`row_valid=0`) -> explicit (page=1, offset=1), must stay zero.
    let k_host: Vec<u16> = (0..2 * row_elems)
        .map(|i| to_bf16(if i < row_elems { 2.0 } else { 4.0 }))
        .collect();
    let v_host: Vec<u16> = (0..2 * row_elems)
        .map(|i| to_bf16(if i < row_elems { 1.0 } else { 3.0 }))
        .collect();

    let k_t = Tensor::new(gpu.up(&k_host), 2, kv_heads * head_dim, Dtype::Bf16);
    let v_t = Tensor::new(gpu.up(&v_host), 2, kv_heads * head_dim, Dtype::Bf16);
    let indptr = Tensor::new(gpu.up(&[0i32, 2]), 2, 1, Dtype::I32);
    let write_page = Tensor::new(gpu.up(&[2u32, 1u32]), 2, 1, Dtype::U32);
    let write_offset = Tensor::new(gpu.up(&[3u32, 1u32]), 2, 1, Dtype::U32);
    let row_valid = Tensor::new(gpu.up(&[1u8, 0u8]), 2, 1, Dtype::U8);

    // Deliberately set `last_page_lens` / `page_indices` to point to page 0, offset 0..1
    // so the old `resolve_dst` path would write to page 0 instead of (page=2, offset=3).
    let page_indices = Tensor::new(gpu.up(&[0i32]), 1, 1, Dtype::I32);
    let page_indptr = Tensor::new(gpu.up(&[0i32, 1]), 2, 1, Dtype::I32);
    let last_page_lens = Tensor::new(gpu.up(&[2i32]), 1, 1, Dtype::I32);

    let k_pages_ptr = gpu.zeros(pool_elems);
    let v_pages_ptr = gpu.zeros(pool_elems);
    let pool = KvPool {
        keys: Tensor::new(
            k_pages_ptr,
            num_pages * page_size,
            kv_heads * head_dim,
            Dtype::U8,
        ),
        values: Tensor::new(
            v_pages_ptr,
            num_pages * page_size,
            kv_heads * head_dim,
            Dtype::U8,
        ),
        bf16_keys: Tensor::ABSENT,
        bf16_values: Tensor::ABSENT,
        key_scales: Tensor::ABSENT,
        value_scales: Tensor::ABSENT,
        page_indices,
        page_indptr,
        last_page_lens,
        row_valid,
        env_min: Tensor::ABSENT,
        env_max: Tensor::ABSENT,
        has_envelopes: false,
        page_size: page_size as i32,
        seq_stride: 0,
        head_stride: head_dim as i64,
        layout: 0,
        scheme_byte: 1, // Fp8PerTensor
        block_size: 0,
        max_pages_per_request: num_pages as i32,
        pages_in_batch: num_pages as i32,
        live: [0, 0],
        page_stride: [0, 0],
    }
    .with_packed_stride();

    attn::kv_append(
        &gpu.ctx(),
        RaggedTensor { data: k_t, indptr },
        v_t,
        &pool,
        write_page,
        write_offset,
    )
    .expect("fp8 per-tensor kv_append fires");
    gpu.sync();

    let k_out: Vec<u8> = gpu.down(k_pages_ptr, pool_elems);
    let v_out: Vec<u8> = gpu.down(v_pages_ptr, pool_elems);

    let target_slot = (2 * page_size + 3) as usize * row_elems;
    assert!(
        k_out[target_slot..target_slot + row_elems].iter().all(|&b| b != 0),
        "token 0 must land at explicit (page=2, offset=3)"
    );
    assert!(
        v_out[target_slot..target_slot + row_elems].iter().all(|&b| b != 0),
        "token 0 values must land at explicit (page=2, offset=3)"
    );
    // Page 0 (what last_page_lens pointed to) and page 1 (masked by row_valid=0) must stay zero.
    assert!(
        k_out[..target_slot].iter().all(|&b| b == 0),
        "page 0 and masked token 1 slot must remain untouched"
    );
}
