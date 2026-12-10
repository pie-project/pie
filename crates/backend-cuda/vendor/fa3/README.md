# FlashAttention-3 forward (Hopper), vendored

The Hopper forward kernel of FlashAttention-3 and the CUTLASS/CuTe headers
it includes, for `native/fa3_prefill.cu` (`attn.poem`'s FA3 arm
on sm_90).

- FlashAttention: https://github.com/Dao-AILab/flash-attention at
  `cee706055392ec091d41f43a03000dfd965e1709`, `hopper/` (BSD-3-Clause,
  `LICENSE`, `AUTHORS`): the headers the forward includes,
  `flash_prepare_scheduler.cu`, and the one instantiation built
  (`instantiations/flash_fwd_hdim256_bf16_paged_sm90.cu`).
  One change, marked `// pie:` in `epilogue_fwd.hpp`: the LSE is stored
  only where a pointer for it was given (pie's arm asks for none; upstream
  stores it unconditionally).
- CUTLASS: https://github.com/NVIDIA/cutlass at
  `7127592069c2fe01b041e174ba4345ef9b279671` (the submodule pin of that
  FlashAttention commit), `include/` (BSD-3-Clause, `cutlass/LICENSE.txt`):
  the headers those files include (`nvcc -M`), nothing else.

`build.rs` compiles them with nvcc for `sm_90a` when the `cuda` feature is
on and nvcc is found; without nvcc the arm is off (`kernel.sdpa.prefill.fa3`
reads false) and prefill keeps its other arms.
