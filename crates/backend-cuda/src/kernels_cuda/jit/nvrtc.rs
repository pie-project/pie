#![allow(unsafe_code)]
use std::ffi::{CStr, CString, c_char};

use cudarc::nvrtc::sys as nvrtc;

use crate::kernels_cuda::jit::{Fault, Toolchain};
use crate::kernels_cuda::source::Header;

fn loads() -> bool {
    // SAFETY: probing for the library only tries to load it; no symbol
    // from it is called.
    unsafe { nvrtc::is_culib_present() }
}

#[cfg(test)]
pub(crate) fn nvrtc_is_here() -> bool {
    let present = loads();
    if !present {
        eprintln!("skipping: libnvrtc is not loadable on this machine");
    }
    present
}

pub(crate) fn version() -> Result<Toolchain, Fault> {
    // (its first call panics where the library does not load)
    if !loads() {
        return Err(Fault::Absent {
            library: "libnvrtc",
        });
    }
    let mut major = 0i32;
    let mut minor = 0i32;

    // SAFETY: both out-pointers are locals that live across the call.
    let code = unsafe { nvrtc::nvrtcVersion(&raw mut major, &raw mut minor) };
    if code != nvrtc::nvrtcResult::NVRTC_SUCCESS {
        return Err(Fault::Device {
            call: "nvrtcVersion",
            code: code as i32,
        });
    }
    Ok(Toolchain::new(
        u32::try_from(major).unwrap_or(0),
        u32::try_from(minor).unwrap_or(0),
    ))
}

fn admits(unit: &'static str, floor: Toolchain) -> Result<(), Fault> {
    if floor.is_any() {
        return Ok(());
    }
    let have = version()?;
    if floor.met_by(have) {
        Ok(())
    } else {
        Err(Fault::Compile {
            unit,
            log: format!("needs NVRTC {floor} and this process loaded {have}"),
        })
    }
}

pub(crate) struct Job<'a> {
    pub name: &'static str,
    pub source: String,
    pub arch: &'a str,
    pub options: &'a [&'a str],
    pub headers: &'a [Header],
    pub floor: Toolchain,
    pub wanted: &'a [String],
}

pub(crate) struct Built {
    pub cubin: Vec<u8>,
    pub lowered: Vec<String>,
    pub log: String,
}

pub(crate) fn compile_text(job: &Job<'_>) -> Result<Built, Fault> {
    let unit = job.name;
    let arch = job.arch;
    let headers = job.headers;
    admits(unit, job.floor)?;
    let options = options(arch, job.options)?;

    let root = CString::new(job.source.clone()).map_err(|_| Fault::Compile {
        unit,
        log: format!("`{unit}`'s source contains a NUL"),
    })?;
    let name = CString::new(unit).map_err(|_| Fault::Compile {
        unit,
        log: format!("the unit name `{unit}` has a NUL"),
    })?;

    let (header_texts, header_names) = crate::kernels_cuda::source::as_nvrtc_arrays(headers)
        .map_err(|log| Fault::Compile { unit, log })?;
    let text_ptrs: Vec<*const c_char> = header_texts.iter().map(|t| t.as_ptr()).collect();
    let name_ptrs: Vec<*const c_char> = header_names.iter().map(|n| n.as_ptr()).collect();
    let count = i32::try_from(text_ptrs.len()).map_err(|_| Fault::Compile {
        unit,
        log: "more headers than NVRTC can take".into(),
    })?;

    let mut handle: nvrtc::nvrtcProgram = std::ptr::null_mut();

    // SAFETY: `root` and `name` are NUL-terminated CStrings; each array holds
    // `count` pointers into the CStrings of `header_texts`/`header_names`,
    // all of which outlive the call (NVRTC copies them) and `handle` is a
    // local out-pointer. An empty array is passed as null, as NVRTC asks.
    let code = unsafe {
        nvrtc::nvrtcCreateProgram(
            &raw mut handle,
            root.as_ptr(),
            name.as_ptr(),
            count,
            if text_ptrs.is_empty() {
                std::ptr::null()
            } else {
                text_ptrs.as_ptr()
            },
            if name_ptrs.is_empty() {
                std::ptr::null()
            } else {
                name_ptrs.as_ptr()
            },
        )
    };
    if code != nvrtc::nvrtcResult::NVRTC_SUCCESS {
        return Err(Fault::Device {
            call: "nvrtcCreateProgram",
            code: code as i32,
        });
    }
    let program = Program(handle);

    let wanted: Vec<CString> = job
        .wanted
        .iter()
        .map(|expr| {
            CString::new(expr.as_str()).map_err(|_| Fault::Compile {
                unit,
                log: format!("`{unit}` names the instantiation `{expr}`, which has a NUL in it"),
            })
        })
        .collect::<Result<_, Fault>>()?;
    for expr in &wanted {
        // SAFETY: `program` holds the handle nvrtcCreateProgram just made and
        // `expr` is a CString that outlives the call.
        let code = unsafe { nvrtc::nvrtcAddNameExpression(program.0, expr.as_ptr()) };
        if code != nvrtc::nvrtcResult::NVRTC_SUCCESS {
            return Err(Fault::Compile {
                unit,
                log: format!(
                    "`{unit}` names `{}`, which NVRTC would not accept as an expression",
                    expr.to_string_lossy()
                ),
            });
        }
    }

    let option_ptrs: Vec<*const c_char> = options.iter().map(|o| o.as_ptr()).collect();

    // SAFETY: `program` is live; `option_ptrs` holds `len` pointers into the
    // CStrings of `options`, which outlive the call. NVRTC only reads them,
    // so the `cast_mut` the C signature asks for is never written through.
    let code = unsafe {
        nvrtc::nvrtcCompileProgram(
            program.0,
            i32::try_from(option_ptrs.len()).expect("five options fit an i32"),
            option_ptrs.as_ptr().cast_mut(),
        )
    };
    let log = program.log();
    if code != nvrtc::nvrtcResult::NVRTC_SUCCESS {
        let log = log.unwrap_or_else(|| "NVRTC rejected the source and offered no log".into());
        return Err(Fault::Compile { unit, log });
    }
    let log = log.unwrap_or_default();

    let mut lowered = Vec::with_capacity(wanted.len());
    for expr in &wanted {
        let mut mangled: *const c_char = std::ptr::null();

        // SAFETY: `program` is live and compiled, `expr` was added to it
        // before the compile, and `mangled` is a local out-pointer.
        let code =
            unsafe { nvrtc::nvrtcGetLoweredName(program.0, expr.as_ptr(), &raw mut mangled) };
        if code != nvrtc::nvrtcResult::NVRTC_SUCCESS || mangled.is_null() {
            return Err(Fault::Compile {
                unit,
                log: format!(
                    "`{}` compiled and NVRTC would not lower a name for it",
                    expr.to_string_lossy()
                ),
            });
        }

        // SAFETY: NVRTC returned success and a non-null pointer to a
        // NUL-terminated name it owns until `program` is destroyed, which is
        // after this copy.
        let mangled = unsafe { CStr::from_ptr(mangled) }
            .to_string_lossy()
            .into_owned();
        lowered.push(mangled);
    }

    let mut size = 0usize;

    // SAFETY: `program` is live and compiled; `size` is a local out-pointer.
    let code = unsafe { nvrtc::nvrtcGetCUBINSize(program.0, &raw mut size) };
    if code != nvrtc::nvrtcResult::NVRTC_SUCCESS {
        return Err(Fault::Device {
            call: "nvrtcGetCUBINSize",
            code: code as i32,
        });
    }
    let mut cubin = vec![0u8; size];

    // SAFETY: `cubin` has the `size` bytes NVRTC just reported for this same
    // program, so the copy stays in bounds.
    let code = unsafe { nvrtc::nvrtcGetCUBIN(program.0, cubin.as_mut_ptr().cast()) };
    if code != nvrtc::nvrtcResult::NVRTC_SUCCESS {
        return Err(Fault::Device {
            call: "nvrtcGetCUBIN",
            code: code as i32,
        });
    }

    Ok(Built {
        cubin,
        lowered,
        log,
    })
}

/// `sm_XY`, its arch-specific `sm_XYa` or its family `sm_XYf`: each makes
/// NVRTC emit SASS.
fn real(arch: &str) -> bool {
    let Some(rest) = arch.strip_prefix("sm_") else {
        return false;
    };
    let digits = rest.strip_suffix(['a', 'f']).unwrap_or(rest);
    digits.len() >= 2 && digits.bytes().all(|b| b.is_ascii_digit())
}

fn options(arch: &str, extra: &[&str]) -> Result<Vec<CString>, Fault> {
    if !real(arch) {
        return Err(Fault::Compile {
            unit: "nvrtc",
            log: format!(
                "`{arch}` is not a real architecture: only `sm_XY` (or its `sm_XYa`/`sm_XYf` \
                 twin) makes NVRTC emit SASS, and a virtual `compute_XY` would hand the \
                 driver PTX to JIT a second time at load"
            ),
        });
    }
    let gpu = CString::new(format!("--gpu-architecture={arch}")).map_err(|_| Fault::Compile {
        unit: "nvrtc",
        log: format!("the architecture `{arch}` has a NUL"),
    })?;
    let mut all = vec![
        gpu,
        c"-std=c++17".to_owned(),
        c"--fmad=false".to_owned(),
        c"--prec-div=true".to_owned(),
        c"--prec-sqrt=true".to_owned(),
    ];
    for option in extra {
        all.push(CString::new(*option).map_err(|_| Fault::Compile {
            unit: "nvrtc",
            log: format!("the option `{option}` contains a NUL"),
        })?);
    }
    Ok(all)
}

struct Program(nvrtc::nvrtcProgram);

impl Program {
    fn log(&self) -> Option<String> {
        let mut size = 0usize;

        // SAFETY: `self.0` is the live handle this `Program` owns; `size` is a
        // local out-pointer.
        if unsafe { nvrtc::nvrtcGetProgramLogSize(self.0, &raw mut size) }
            != nvrtc::nvrtcResult::NVRTC_SUCCESS
            || size <= 1
        {
            return None;
        }
        let mut buf = vec![0u8; size];

        // SAFETY: `buf` has the `size` bytes NVRTC just reported for this log,
        // terminator included.
        if unsafe { nvrtc::nvrtcGetProgramLog(self.0, buf.as_mut_ptr().cast()) }
            != nvrtc::nvrtcResult::NVRTC_SUCCESS
        {
            return Some("NVRTC has a log for this program and would not hand it over".into());
        }
        buf.pop();
        Some(String::from_utf8_lossy(&buf).into_owned())
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        // SAFETY: `Program` is built only from a handle nvrtcCreateProgram
        // returned, owns it alone, and drops it once.
        unsafe { nvrtc::nvrtcDestroyProgram(&raw mut self.0) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels_cuda::jit::{Features, Root, Toolchain};

    /// The units that include the fp8 shim directly, each named with a kernel
    /// that converts fp8 and one that does not. The bf16 one is the point:
    /// NVRTC lowers the whole unit, so a shim that refuses an architecture
    /// takes every kernel in the unit with it, not only the fp8 ones.
    const FP8_UNITS: &[(&str, &[&str])] = &[
        (
            "attn/kv_append.cu",
            &[
                "::pie::attn::kv_append_explicit<::pie::true_type::value>",
                "::pie::attn::kv_append_fp8_per_tensor",
                "::pie::attn::kv_append_per_token_head<::pie::true_type::value>",
            ],
        ),
        (
            "attn/kv_dequant.cu",
            &[
                "::pie::attn::dequant_fp8_pages_active",
                "::pie::attn::dequant_fp8_per_token_head_pages_active<::pie::bf16>",
            ],
        ),
        (
            "linear/act_quant.cu",
            &["::pie::linear::quant_act_fp8_per_group"],
        ),
    ];

    fn lowers(file: &'static str, arch: &str, extra: &[&str]) -> Result<(), String> {
        let (_, wanted) = FP8_UNITS
            .iter()
            .find(|(name, _)| *name == file)
            .expect("listed above");
        let root = Root::of(file).expect("a carried unit");
        let mut options: Vec<&str> = root.options.to_vec();
        options.extend_from_slice(extra);
        let wanted: Vec<String> = wanted.iter().map(|&w| w.to_owned()).collect();
        compile_text(&Job {
            name: root.name,
            source: root.text.to_owned(),
            arch,
            options: &options,
            headers: root.header_set(),
            floor: Toolchain::ANY,
            wanted: &wanted,
        })
        .map(|_| ())
        .map_err(|why| why.to_string())
    }

    /// The instantiations the launch sites' source does not spell, each
    /// standing in for that kernel's scanned ones in its unit: a name a
    /// planner builds (fa2's, from the host's own symbol builders), a helper
    /// the scan cannot follow, or integers no stand-in fits.
    fn instantiated() -> Vec<(&'static str, Vec<String>)> {
        use crate::kernels_cuda::attn::fa2::{
            DecodeArm, DecodeGeometry, KvWidth, PrefillArm, PrefillGeometry, RaggedArm,
            decode_symbol, prefill_ragged_symbol, prefill_symbol,
        };

        const OP: &str = "every_unit_lowers";
        let b200 = crate::kernels_cuda::attn::plan::Device {
            num_sm: 148,
            cc_major: 10,
            max_smem_per_sm: 233_472,
            max_smem_per_block_optin: 232_448,
        };
        let decode = DecodeGeometry::derive(OP, 128, 4, KvWidth::BF16).expect("a decode shape");
        let prefill = PrefillGeometry::derive(OP, 128, [128, 128], 64, KvWidth::BF16, &b200)
            .expect("a prefill shape");
        let merge =
            crate::kernels_cuda::attn::merge::merge_varlen_inst(128).expect("a merge shape");
        let decode_sym =
            decode_symbol(OP, &decode, DecodeArm::Full, KvWidth::BF16).expect("a decode");
        let prefill_sym =
            prefill_symbol(OP, &prefill, PrefillArm::CausalFull, KvWidth::BF16).expect("a prefill");
        let fa2 = vec![
            decode_sym.clone(),
            decode_sym.replace("BatchDecodeWithPagedKVCacheKernel", "pie_fa2_decode_paged"),
            prefill_sym.clone(),
            prefill_sym.replace(
                "BatchPrefillWithPagedKVCacheKernel",
                "pie_fa2_prefill_paged",
            ),
            prefill_ragged_symbol(OP, &prefill, prefill.head_dim, RaggedArm::Full, false)
                .expect("a ragged prefill"),
        ];
        let listed: &[(&str, &[&str])] = &[
            (
                "attn/compressed/decode.cu",
                &["::pie::attn::compressed::decode_flat<512, ::pie::bf16, 1, 0, 0>"],
            ),
            (
                "attn/compressed/kv_fp8.cu",
                &[
                    "::pie::attn::compressed::rows_append<1>",
                    "::pie::attn::compressed::rows_store_entries<1>",
                ],
            ),
            (
                "attn/compressed/pool.cu",
                &[
                    "::pie::attn::compressed::pool_gather<::pie::bf16>",
                    "::pie::attn::compressed::pool_lse_paged<false>",
                ],
            ),
            (
                "attn/compressed/pool_lse_sm80.cu",
                &["::pie::attn::compressed::pool_lse_mma<512, false, ::pie::bf16>"],
            ),
            (
                "attn/compressed/prefill_sm100.cu",
                &["::pie::attn::compressed::sm100::pie_compressed_sparse<false, 0, 0>"],
            ),
            (
                "attn/decode_gqa_sm80.cu",
                &[
                    "::pie::attn::pie_decode_gqa_paged<128, 1, 4, 2, float>",
                    "::pie::attn::pie_decode_gqa_deep_paged<64, 1, 4, 3, 4, float>",
                ],
            ),
            (
                "attn/dense.cu",
                &[
                    "::pie::attn::dense_bidirectional<::pie::bf16, 64, 4>",
                    "::pie::attn::voxel::attention<::pie::bf16, 64, 8>",
                ],
            ),
            (
                "attn/index/logits_fp4_sm100.cu",
                &["::pie::attn::index::pie_index_logits_fp4<32>"],
            ),
            (
                "attn/index/logits_sm100.cu",
                &["::pie::attn::index::pie_index_logits_tc5<64>"],
            ),
            (
                "attn/index/select.cu",
                &["::pie::attn::index::pie_index_select_rows"],
            ),
            ("attn/kv_envelope.cu", &["::pie::attn::dot<256>"]),
            (
                "attn/merge.cu",
                &[
                    "::pie::attn::merge_partials_warp<128, float>",
                    "::pie::attn::pie_fa2_merge_warp<128, float, 128, false>",
                    "::pie::attn::pie_fa2_merge_persistent<8, 16, 8, 4, false>",
                ],
            ),
            (
                "attn/mla/sparse_sm100.cu",
                &[
                    "::pie::attn::mla::pie_mla_sparse<64, false>",
                    "::pie::attn::mla::pie_mla_sparse_e4<64>",
                ],
            ),
            (
                "attn/prefill_sm100.cu",
                &[
                    "::pie::attn::fmha::tc5_fmha_prefill<128, 128, 3, 128>",
                    "::pie::attn::fmha::tc5_fmha_prefill_wide<512, 128, 0, 2, 3>",
                    "::pie::attn::fmha::pie_tc5_fmha_prefill<128, 128, 3, 128, false, false>",
                    "::pie::attn::fmha::pie_tc5_fmha_prefill_wide<512, 128, 0, 2, 3>",
                ],
            ),
            (
                "attn/voxel_window.cu",
                &["::pie::attn::voxel_window::attention_mma<64, 4, 4, 4>"],
            ),
            (
                "elemwise/skeleton.cu",
                &[
                    "::pie::elemwise::row_skeleton<::pie::elemwise::ResidualAddRmsnorm<false>, 256, 256, 4, 3, 2>",
                    "::pie::elemwise::universal_row_skeleton<::pie::elemwise::UniversalIdentity, 256, 1, 1, 0u, 0ull, false, 0ull>",
                ],
            ),
            (
                "elemwise/hc_sm100.cu",
                &[
                    "::pie::elemwise::hc_fold_pre_tc5<4096, false>",
                    "::pie::elemwise::pie_hc_fold_pre_tc5<4096, false>",
                ],
            ),
            (
                "elemwise/norm.cu",
                &[
                    "::pie::elemwise::rmsnorm<::pie::bf16, 256>",
                    "::pie::elemwise::rmsnorm_plus_one<::pie::bf16, 256>",
                ],
            ),
            (
                "elemwise/rope.cu",
                &[
                    "::pie::elemwise::rope_mrope<::pie::bf16>",
                    "::pie::elemwise::rope_mrope_blocked<::pie::bf16>",
                    "::pie::elemwise::rope_mrope_split<::pie::bf16>",
                    "::pie::elemwise::rope_mrope_sections<::pie::bf16>",
                ],
            ),
            (
                "gather/embed.cu",
                &[
                    "::pie::gather::embed<false, ::pie::bf16>",
                    "::pie::gather::embed_concat_e4m3<::pie::bf16>",
                    "::pie::gather::embed_concat_e4m3_vec16<::pie::bf16, false>",
                    "::pie::gather::embed_concat_e4m3_vec16<::pie::bf16, true>",
                ],
            ),
            (
                "gather/rows.cu",
                &[
                    "::pie::gather::gather_rows<::pie::bf16>",
                    "::pie::gather::scatter_rows<::pie::bf16>",
                    "::pie::gather::pack_rows<::pie::bf16>",
                    "::pie::gather::unpack_rows<::pie::bf16>",
                ],
            ),
            (
                "linear/act_quant.cu",
                &["::pie::linear::act_quant_e4m3<0, 128, false>"],
            ),
            (
                "linear/affine.cu",
                &[
                    "::pie::linear::matmul_affine_tiled<::pie::bf16, ::pie::i32(4), ::pie::i32(64), \
                     ::pie::i32(64), ::pie::i32(128), ::pie::i32(256), ::pie::i32(2)>",
                ],
            ),
            (
                "linear/skeleton.cu",
                &[
                    "::pie::linear::gemv_skeleton<::pie::linear::Store, 4, 4, 1, 0, 1, true>",
                    "::pie::linear::gemv_splitk_skeleton<::pie::linear::Store, 8, 1, 1, 0, 1, true>",
                    "::pie::linear::gemv_multi_skeleton<::pie::linear::Store, 2, 4, 4, 1, 0, 1, true>",
                    "::pie::linear::gemv_multi_splitk_skeleton<::pie::linear::Store, 2, 8, 1, 1, 0, 1, true>",
                    "::pie::linear::rows_skeleton<::pie::linear::Store, 4, 8, 1, 1, 0, 1, true>",
                    "::pie::linear::skinny_skeleton<::pie::linear::Store, 4, 2, 128, 1, 0, 1, 0, 1, true>",
                    "::pie::linear::skinny_skeleton<::pie::linear::Store, 8, 2, 64, 128, 0, 1, 0, 1, false>",
                ],
            ),
            (
                "linear/gemm_sm100.cu",
                &[
                    "::pie::linear::tc5_gemm<0, 1, 1, 0, 0, 128, 4, 0, 1, 0, 0, 0, 0>",
                    "::pie::linear::pie_tc5_gemm<0, 1, 1, 0, 0, 128, 4, 0, 1, 0, 0, 0, 0>",
                ],
            ),
            (
                "linear/moe/mega_sm100.cu",
                &["::pie::linear::pie_mega_moe<0, 32, 0, 0, 2>"],
            ),
            (
                "linear/moe/route_sm100.cu",
                &[
                    "::pie::linear::moe_gate_tc5<1, 64, 2, 2, 0, true>",
                    "::pie::linear::pie_moe_gate_tc5<1, 64, 2, 2, 0, true>",
                ],
            ),
            (
                "linear/moe/select_fp4_sm100.cu",
                &["::pie::linear::moe_select_mxfp4_cvt<2, 1, 2, 4, 3, 1>"],
            ),
            (
                "linear/w8a16_sm80.cu",
                &["::pie::linear::fp8_w8a16_mma<1, 2, 1, 8, 4, 128>"],
            ),
            (
                "ssm/gdn_prep.cu",
                &[
                    "::pie::ssm::widen<::pie::bf16>",
                    "::pie::ssm::narrow<::pie::bf16>",
                ],
            ),
        ];
        let mut all: Vec<(&'static str, Vec<String>)> = listed
            .iter()
            .map(|(file, names)| (*file, names.iter().map(|&n| n.to_owned()).collect()))
            .collect();
        for (file, names) in [("attn/fa2.cu", fa2), ("attn/merge.cu", vec![merge])] {
            match all.iter_mut().find(|(f, _)| *f == file) {
                Some((_, listed)) => listed.extend(names),
                None => all.push((file, names)),
            }
        }
        all
    }

    /// The plain targets a unit compiles for, by its file's suffix: the
    /// arch-specific twin's chip for `_sm100` and `_sm90`; for `_sm80` and
    /// the generic units, sm_80 (the oldest a unit is compiled for) and
    /// sm_100 (the B200's plain target, past whose `__CUDA_ARCH__` gates).
    fn tiers(file: &str) -> &'static [&'static str] {
        if file.contains("_sm120") {
            &["sm_120"]
        } else if file.contains("_sm100") {
            &["sm_100"]
        } else if file.contains("_sm90") {
            &["sm_90"]
        } else {
            &["sm_80", "sm_100"]
        }
    }

    /// The most compiles one kernel's names and stand-ins are tried at.
    const TRIES: usize = 12;

    /// The chip a refusal says the PTX needs (`requires .target sm_89`): a
    /// kernel its launch gates on a newer chip than its unit's oldest.
    fn needs(why: &str) -> Option<String> {
        let at = why.find("requires .target sm_")? + "requires .target ".len();
        let arch: String = why[at..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        Some(arch)
    }

    /// Every unit under `kernels/` compiles for each target it is
    /// registered for, as `cache::load` would compile it there: its
    /// options, its headers, its NVRTC floor and the target
    /// [`Root::target`] picks for its tier's chip. Its non-template code is
    /// checked bare; each template `__global__` through an instantiation
    /// its launch sites name ([`launches::scan`]: the first of their names,
    /// an integer the launch computes at each stand-in, that compiles) or
    /// [`instantiated`] lists, since NVRTC checks a template's body only
    /// where something instantiates it. A template neither names fails.
    #[test]
    fn every_unit_lowers() {
        use std::collections::{BTreeMap, BTreeSet};
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::kernels_cuda::jit::launches::{self, HOLE, base_of};

        if !nvrtc_is_here() {
            return;
        }
        let nvrtc = version().expect("libnvrtc answers its version");
        let scanned = launches::scan();
        // A unit another unit includes is a header: it compiles as part of
        // its includers, under their options, not on its own.
        let included: BTreeSet<&str> = crate::kernels_cuda::source::LIBRARY
            .iter()
            .flat_map(|h| h.text.lines())
            .filter_map(|line| line.strip_prefix("#include \"")?.split('"').next())
            .collect();
        let mut failed = Vec::new();
        let listed_all = instantiated();
        for (file, wanted) in &listed_all {
            let defined = crate::kernels_cuda::source::LIBRARY
                .iter()
                .find(|h| h.name == *file)
                .map(launches::defined)
                .unwrap_or_default();
            for w in wanted {
                if !defined.iter().any(|g| g.name == base_of(w)) {
                    failed.push(format!(
                        "`instantiated` names `{w}`, which `{file}` does not define"
                    ));
                }
            }
        }
        // A job: a unit at a target, bare or with one kernel's names in the
        // order they are tried.
        let mut jobs: Vec<(Root, String, Vec<String>)> = Vec::new();
        let mut instantiated: BTreeSet<&str> = BTreeSet::new();
        for header in crate::kernels_cuda::source::LIBRARY {
            if included.contains(header.name) {
                continue;
            }
            let Some(root) = Root::of(header.name) else {
                continue;
            };
            let defined = launches::defined(header);
            let listed = listed_all
                .iter()
                .find(|(file, _)| *file == header.name)
                .map_or(&[][..], |(_, wanted)| wanted.as_slice());
            let mut kernels: BTreeMap<&str, Vec<String>> = BTreeMap::new();
            for w in listed {
                kernels.entry(base_of(w)).or_default().push(w.clone());
            }
            for w in scanned.named.get(header.name).into_iter().flatten() {
                if !listed.iter().any(|l| base_of(l) == base_of(w)) {
                    kernels.entry(base_of(w)).or_default().push(w.clone());
                }
            }
            for (base, names) in &mut kernels {
                names.sort_by_key(|n| n.matches(HOLE).count());
                if let Some(g) = defined.iter().find(|g| g.name == *base) {
                    instantiated.insert(g.name);
                }
            }
            let mut plains = tiers(header.name).to_vec();
            if root.tcgen05_twin && !plains.contains(&"sm_100") {
                plains.push("sm_100");
            }
            for plain in plains {
                let tcgen05 = Features::of(plain, nvrtc).tcgen05;
                let Some(arch) = root.target(plain, tcgen05) else {
                    failed.push(format!(
                        "{}: {plain} has no arch-specific twin",
                        header.name
                    ));
                    continue;
                };
                jobs.push((root, arch.clone(), Vec::new()));
                for names in kernels.values() {
                    let tries = names.iter().flat_map(|n| launches::stand_ins(n));
                    jobs.push((root, arch.clone(), tries.take(TRIES).collect()));
                }
            }
        }
        let mut uncovered = false;
        for header in crate::kernels_cuda::source::LIBRARY {
            for g in launches::globals(header.text) {
                if g.params.is_some() && !instantiated.contains(g.name) {
                    uncovered = true;
                    failed.push(format!(
                        "{}: no launch site names the template `{}` and `instantiated` \
                         does not list it",
                        header.name, g.name
                    ));
                }
            }
        }
        if uncovered {
            let unread: Vec<String> = scanned
                .unread
                .iter()
                .map(|u| format!("  {}: {}", u.at, u.name.replace(HOLE, "{?}")))
                .collect();
            failed.push(format!(
                "the launches the scan could not read a kernel off:\n{}",
                unread.join("\n")
            ));
        }
        let compile = |root: &Root, arch: &str, wanted: &[String]| {
            compile_text(&Job {
                name: root.name,
                source: root.text.to_owned(),
                arch,
                options: root.options,
                headers: root.header_set(),
                floor: root.floor,
                wanted,
            })
        };
        let next = AtomicUsize::new(0);
        let refused = Mutex::new(Vec::new());
        let workers = std::thread::available_parallelism().map_or(8, usize::from);
        std::thread::scope(|scope| {
            for _ in 0..workers.min(jobs.len()) {
                scope.spawn(|| {
                    while let Some((root, arch, tries)) =
                        jobs.get(next.fetch_add(1, Ordering::Relaxed))
                    {
                        let mut first = None;
                        let attempts = if tries.is_empty() {
                            vec![Vec::new()]
                        } else {
                            tries.iter().map(|t| vec![t.clone()]).collect()
                        };
                        for wanted in &attempts {
                            let mut built = compile(root, arch, wanted);
                            // A kernel its launch gates on a newer chip is
                            // compiled for the chip it needs.
                            if let Err(why) = &built
                                && !wanted.is_empty()
                                && let Some(newer) = needs(&why.to_string())
                                && newer != *arch
                            {
                                built = compile(root, &newer, wanted);
                            }
                            match built {
                                Ok(_) => {
                                    first = None;
                                    break;
                                }
                                Err(why) => {
                                    first.get_or_insert((wanted.first().cloned(), why));
                                }
                            }
                        }
                        if let Some((what, why)) = first {
                            let what = what.unwrap_or_default();
                            refused
                                .lock()
                                .expect("a worker panicked")
                                .push(format!("{} {what} at {arch}: {why}", root.file));
                        }
                    }
                });
            }
        });
        let mut refused = refused.into_inner().expect("a worker panicked");
        refused.sort();
        failed.extend(refused);
        assert!(failed.is_empty(), "{}", failed.join("\n\n"));
    }

    /// No kernel compiled for sm_120 calls a copy routine: a bulk copy into
    /// `.shared::cluster` lowers to a call there, for whose stack the driver
    /// takes over 1.5 GiB at the kernel's first launch; into `.shared::cta`
    /// it is an instruction. Each kernel is compiled under every name its
    /// launch sites give it, since one arm of a template may copy so alone.
    #[test]
    fn no_kernel_calls_a_copy_routine_at_sm_120() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::kernels_cuda::jit::launches;

        const ROUTINE: &[u8] = b"__cuda_syscall";

        if !nvrtc_is_here() || !Features::NVRTC.met_by(version().unwrap_or(Toolchain::ANY)) {
            return;
        }
        let scanned = launches::scan();
        let listed = instantiated();
        let mut jobs: Vec<(Root, String, Vec<String>)> = Vec::new();
        for header in crate::kernels_cuda::source::LIBRARY {
            // (a `_sm90` or `_sm100` unit is launched on its own chips alone)
            if !header.text.contains("cp.async.bulk")
                || ["_sm90", "_sm100"]
                    .iter()
                    .any(|of| header.name.contains(of))
            {
                continue;
            }
            let Some(root) = Root::of(header.name) else {
                continue;
            };
            let arch = root.target("sm_120", false).expect("sm_120 has its twin");
            let named = scanned.named.get(header.name).into_iter().flatten();
            let named = named.flat_map(|n| launches::stand_ins(n));
            let own = listed.iter().filter(|(file, _)| *file == header.name);
            let own = own.flat_map(|(_, wanted)| wanted.clone());
            jobs.push((root, arch.clone(), Vec::new()));
            jobs.extend(named.chain(own).map(|n| (root, arch.clone(), vec![n])));
        }
        let next = AtomicUsize::new(0);
        let found = Mutex::new((0usize, Vec::new()));
        let workers = std::thread::available_parallelism().map_or(8, usize::from);
        std::thread::scope(|scope| {
            for _ in 0..workers.min(jobs.len()) {
                scope.spawn(|| {
                    while let Some((root, arch, wanted)) =
                        jobs.get(next.fetch_add(1, Ordering::Relaxed))
                    {
                        // A stand-in the kernel does not take is no kernel;
                        // `every_unit_lowers` holds that each has one.
                        let Ok(built) = compile_text(&Job {
                            name: root.name,
                            source: root.text.to_owned(),
                            arch,
                            options: root.options,
                            headers: root.header_set(),
                            floor: root.floor,
                            wanted,
                        }) else {
                            continue;
                        };
                        let mut found = found.lock().expect("a worker panicked");
                        found.0 += 1;
                        if built.cubin.windows(ROUTINE.len()).any(|w| w == ROUTINE) {
                            found.1.push(format!("{} {}", root.file, wanted.concat()));
                        }
                    }
                });
            }
        });
        let (compiled, mut calling) = found.into_inner().expect("a worker panicked");
        calling.sort();
        assert!(compiled > 0, "no kernel compiled for sm_120");
        assert!(calling.is_empty(), "{}", calling.join("\n"));
    }

    /// Every tcgen05 wrapper, issued once: what the arch-specific target
    /// must take and the plain one must refuse.
    const TCGEN05_PROBE: &str = r#"
#include "prim/mma_sm100.cuh"
namespace pie {
__global__ void tc5_probe(const __grid_constant__ tc5::TmaMap map, const void* src, unsigned* out) {
    using namespace tc5;
    __shared__ alignas(1024) unsigned char tile[1024];
    __shared__ u64 bar;
    __shared__ u32 slot;
    if (threadIdx.x == 0) {
        bar_init(&bar, 1);
        bar_init_fence();
        bar_arrive_expect_tx(&bar, 1024);
        tma_load_2d(tile, &bar, &map, 0, 0);
        bulk_load(tile, src, 512, &bar);
        bar_wait(&bar, 0);
    }
    tmem_alloc(&slot, 32);
    tmem_relinquish();
    tc_fence_before();
    __syncthreads();
    tc_fence_after();
    const u32 t = slot;
    const u64 d = sdesc_sw128(smem_addr(tile));
    if (threadIdx.x == 0) {
        tc_cp_sf_atom(t, sdesc_sf(smem_addr(tile)));
        mma_f16(t, d, d, idesc_dense(kF16Bf16, kF16Bf16, 128, 32), false);
        mma_f8f6f4(t, d, d, idesc_dense(kE4M3, kE4M3, 128, 32), true);
        mma_mxf8f6f4(t, d, d, idesc_scaled(kE4M3, kE2M1, 128, 32, true), true, t, t);
        mma_nvf4(t, d, d, idesc_scaled(kNvE2M1, kNvE2M1, 128, 32, false), true, t, t);
        tc_commit(&bar);
    }
    u32 v[32];
    tmem_ld32(t, v);
    tmem_wait_ld();
    out[threadIdx.x] = v[threadIdx.x % 32];
    tmem_dealloc(t, 32);
}
}
"#;

    /// tcgen05 exists at the arch-specific target alone: the wrappers lower
    /// at sm_100a and sm_103a, and the plain sm_100 refuses their PTX.
    #[test]
    fn the_tcgen05_wrappers_lower_at_the_arch_specific_targets_only() {
        if !nvrtc_is_here() || !Features::NVRTC.met_by(version().unwrap_or(Toolchain::ANY)) {
            return;
        }
        let wanted = vec!["::pie::tc5_probe".to_owned()];
        let job = |arch| Job {
            name: "tc5_probe",
            source: TCGEN05_PROBE.to_owned(),
            arch,
            options: &[],
            headers: crate::kernels_cuda::source::DEVICE_HEADERS,
            floor: Features::NVRTC,
            wanted: &wanted,
        };
        for arch in ["sm_100a", "sm_103a"] {
            if let Err(why) = compile_text(&job(arch)) {
                panic!("the tcgen05 unit would not lower at {arch}: {why}");
            }
        }
        assert!(
            compile_text(&job("sm_100")).is_err(),
            "the plain target took tcgen05"
        );
    }

    /// sm_80 has no fp8 cvt and takes the portable path; sm_89 is where the
    /// instruction arrives; sm_120 is the box this crate is developed on.
    /// Needs libnvrtc, not a device: the compile targets an architecture.
    #[test]
    fn the_fp8_shim_lowers_below_sm_89() {
        if !nvrtc_is_here() {
            return;
        }
        for arch in ["sm_80", "sm_89", "sm_120"] {
            for (file, _) in FP8_UNITS {
                if let Err(why) = lowers(file, arch, &[]) {
                    panic!("`{file}` would not lower at {arch}: {why}");
                }
            }
        }
    }

    /// The portable path is what sm_80 runs, so it has to lower on the
    /// architecture that has the hardware cvt too: that is how it is held
    /// against the instruction on a box that has one.
    #[test]
    fn the_portable_fp8_path_lowers_where_the_hardware_one_does() {
        if !nvrtc_is_here() {
            return;
        }
        for (file, _) in FP8_UNITS {
            if let Err(why) = lowers(file, "sm_89", &["-DPIE_HALFTYPE_FORCE_PORTABLE"]) {
                panic!("`{file}` would not lower portably at sm_89: {why}");
            }
        }
    }

    /// The affine-u4 arms are chosen by shape, never by capability, so
    /// sm_90 keeps every arm sm_89 has: no `__CUDA_ARCH__` gate in those
    /// units, the prim headers or the shims may admit 890 and refuse 900 (#680).
    #[test]
    fn no_arch_gate_on_the_affine_u4_path_refuses_sm_90() {
        use crate::kernels_cuda::source::{LIBRARY, SHIM};

        let admits = |op: &str, bound: u32, arch: u32| match op {
            ">=" => arch >= bound,
            "<=" => arch <= bound,
            "==" => arch == bound,
            "!=" => arch != bound,
            ">" => arch > bound,
            _ => arch < bound,
        };
        let units = [
            "linear/affine.cu",
            "linear/dequant.cu",
            "linear/quant.cuh",
            "linear/codec.cuh",
        ]
        .map(|file| Root::of(file).expect("a carried unit"));
        let scanned = units.iter().map(|root| (root.name, root.text)).chain(
            SHIM.iter()
                .chain(LIBRARY.iter().filter(|h| h.name.starts_with("prim/")))
                .map(|h| (h.name, h.text)),
        );
        let mut gates = 0;
        for (name, text) in scanned {
            for (at, _) in text.match_indices("__CUDA_ARCH__") {
                let rest = text[at + "__CUDA_ARCH__".len()..].trim_start();
                let Some(op) = [">=", "<=", "==", "!=", ">", "<"]
                    .into_iter()
                    .find(|op| rest.starts_with(op))
                else {
                    continue;
                };
                let digits: String = rest[op.len()..]
                    .trim_start()
                    .chars()
                    .take_while(char::is_ascii_digit)
                    .collect();
                let Ok(bound) = digits.parse::<u32>() else {
                    continue;
                };
                gates += 1;
                assert!(
                    !admits(op, bound, 890) || admits(op, bound, 900),
                    "`{name}` gates on `__CUDA_ARCH__ {op} {bound}`, which admits sm_89 and \
                     refuses sm_90"
                );
            }
        }
        assert!(gates > 0, "the scan read no `__CUDA_ARCH__` gate at all");
    }
}
