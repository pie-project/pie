//! Engine-owned runtime JIT compiler (`libnvrtc` + `CUmodule` cache + BLAKE3
//! content-addressed cubin disk cache).
//!
//! Compiles CUDA C++ source strings (both `floor/` reference kernels and
//! `kernels/cuda/<domain>/*.cu` assets + `$PIE_HOME/kernels/cuda/` user
//! overlays) directly inside `backend-cuda`, keyed on:
//! `blake3(impl_hash, target_arch, compiler_version, flags)`.

#![allow(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::OnceLock;
#[cfg(all(feature = "cuda", not(feature = "rocm")))]
use std::sync::{Arc, Mutex};

/// One embedded NVRTC header (`name` as seen by `#include "..."` / `<...>`).
#[derive(Clone, Copy, Debug)]
pub struct Header {
    pub name: &'static str,
    pub text: &'static str,
}

include!(concat!(env!("OUT_DIR"), "/cuda_headers.rs"));

/// Unified NVRTC header set combining `SHIM`, `INCLUDE`, and all headers from
/// `crate::kernels_cuda::source::LIBRARY`, deduplicated by header name
/// (preferring `SHIM` on collision, then `INCLUDE`, then `LIBRARY`).
#[must_use]
pub fn unified_headers() -> &'static [Header] {
    static ALL: OnceLock<Vec<Header>> = OnceLock::new();
    ALL.get_or_init(|| {
        let lib = crate::kernels_cuda::source::LIBRARY;
        let cap = SHIM.len() + INCLUDE.len() + lib.len();
        let mut out = Vec::with_capacity(cap);
        let mut seen: HashSet<&'static str> = HashSet::with_capacity(cap);
        for hdr in SHIM.iter().chain(INCLUDE.iter()) {
            if seen.insert(hdr.name) {
                out.push(*hdr);
            }
        }
        for hdr in lib {
            if seen.insert(hdr.name) {
                out.push(Header {
                    name: hdr.name,
                    text: hdr.text,
                });
            }
        }
        out
    })
}

/// Static BLAKE3 digest over all unified embedded headers (`SHIM`, `INCLUDE`,
/// and `kernels_cuda::source::LIBRARY`).
#[must_use]
pub fn headers_digest() -> [u8; 32] {
    static DIGEST: OnceLock<[u8; 32]> = OnceLock::new();
    *DIGEST.get_or_init(|| {
        let mut h = blake3::Hasher::new();
        for hdr in unified_headers() {
            h.update(hdr.name.as_bytes());
            h.update(&[0]);
            h.update(hdr.text.as_bytes());
            h.update(&[0]);
        }
        *h.finalize().as_bytes()
    })
}

/// Computes the canonical `--gpu-architecture` flag for a device `(major, minor)`.
///
/// When `arch_accelerated` is `true`, delegates to `kernels_cuda::jit::specific_of`
/// so only chips with an actual arch-specific NVRTC target (`sm_90a`, `sm_100a`,
/// `sm_101a`, `sm_103a`, `sm_110a`, `sm_120a`, `sm_121a`) receive the `a` suffix.
#[must_use]
pub fn gpu_arch_flag(sm_major: u32, sm_minor: u32, arch_accelerated: bool) -> String {
    let base = format!("sm_{sm_major}{sm_minor}");
    #[cfg(not(feature = "rocm"))]
    if arch_accelerated && let Some(twin) = crate::kernels_cuda::jit::specific_of(&base) {
        return twin;
    }
    #[cfg(feature = "rocm")]
    let _ = arch_accelerated;
    base
}

/// Content-addressed JIT cache key: `blake3(impl_hash, headers_digest, target_arch, compiler_version, flags)`.
#[must_use]
pub fn jit_cache_key(
    impl_hash: &[u8; 32],
    target_arch: &str,
    compiler_version: &str,
    flags: &[&str],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"pie-cuda-jit-v2\0");
    h.update(b"fmad=false,prec-div=true,prec-sqrt=true\0");
    h.update(impl_hash);
    h.update(&headers_digest());
    h.update(target_arch.as_bytes());
    h.update(&[0]);
    h.update(compiler_version.as_bytes());
    h.update(&[0]);
    for flag in flags {
        h.update(flag.as_bytes());
        h.update(&[0]);
    }
    *h.finalize().as_bytes()
}

/// Computes the BLAKE3 hash of a CUDA source file plus extra included source headers.
#[must_use]
pub fn source_impl_hash(source: &str, extra_headers: &[(&str, &str)]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(source.as_bytes());
    for (name, body) in extra_headers {
        h.update(&[0]);
        h.update(name.as_bytes());
        h.update(&[0]);
        h.update(body.as_bytes());
    }
    *h.finalize().as_bytes()
}

/// Hex encoding for 32-byte BLAKE3 digests.
#[must_use]
pub fn hex32(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Disk path for a cached compiled cubin + symbol map, if a cache root is installed.
#[must_use]
pub fn cubin_cache_path(key: &[u8; 32]) -> Option<PathBuf> {
    Some(crate::disk::dir(crate::disk::CUBINS)?.join(format!("j_{}.cubin", hex32(key))))
}

/// Compiled cubin + resolved mangled entry symbol names.
#[derive(Clone, Debug)]
pub struct CompiledUnit {
    pub cubin: Vec<u8>,
    /// Map from requested C++ expression (e.g. `w8a16_wgmma_bf16<64, 128>`)
    /// to NVRTC lowered mangled symbol name.
    pub lowered_names: HashMap<String, String>,
}

/// Compiles a CUDA C++ source unit via NVRTC with embedded `SHIM` + `INCLUDE`
/// headers and optional extra source headers, caching the cubin on disk under
/// `blake3(impl_hash, target_arch, compiler_version, flags)`.
#[cfg(all(feature = "cuda", not(feature = "rocm")))]
pub fn compile_nvrtc(
    unit_name: &str,
    source: &str,
    target_arch: &str,
    extra_flags: &[&str],
    extra_headers: &[(&str, &str)],
    wanted_entries: &[&str],
) -> Result<CompiledUnit, String> {
    use cudarc::nvrtc::sys as nvrtc;
    use std::ffi::{CStr, CString, c_char};

    if !crate::kernels_cuda::jit::nvrtc::loads() {
        return Err("no NVRTC library loads in this process".to_owned());
    }
    let mut major = 0i32;
    let mut minor = 0i32;
    // SAFETY: `major` and `minor` are valid stack out-pointers for `nvrtcVersion`.
    let ver_code = unsafe { nvrtc::nvrtcVersion(&raw mut major, &raw mut minor) };
    if ver_code != nvrtc::nvrtcResult::NVRTC_SUCCESS {
        return Err(format!("nvrtcVersion failed: {}", ver_code as i32));
    }
    let compiler_ver = format!("nvrtc-{major}.{minor}");

    let mut impl_hasher = blake3::Hasher::new();
    impl_hasher.update(&source_impl_hash(source, extra_headers));
    for entry in wanted_entries {
        impl_hasher.update(&[0]);
        impl_hasher.update(entry.as_bytes());
    }
    let impl_hash = *impl_hasher.finalize().as_bytes();
    let cache_key = jit_cache_key(&impl_hash, target_arch, &compiler_ver, extra_flags);

    // Check in-process memory cache first.
    static MEM_CACHE: OnceLock<Mutex<HashMap<[u8; 32], Arc<CompiledUnit>>>> = OnceLock::new();
    let mem_cache = MEM_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = mem_cache.lock()
        && let Some(hit) = guard.get(&cache_key)
    {
        return Ok((**hit).clone());
    }

    // Check disk cache (`cubin` with trailing 32B BLAKE3 checksum + `.names` sidecar).
    if let Some(cubin_path) = cubin_cache_path(&cache_key) {
        let names_path = cubin_path.with_extension("names");
        if let (Ok(raw_cubin), Ok(names_text)) = (
            std::fs::read(&cubin_path),
            std::fs::read_to_string(&names_path),
        ) && raw_cubin.len() > 32
        {
            let split = raw_cubin.len() - 32;
            let (body, checksum) = raw_cubin.split_at(split);
            if blake3::hash(body).as_bytes() == checksum {
                let mut lowered_names = HashMap::new();
                for line in names_text.lines() {
                    if let Some((k, v)) = line.split_once('\t') {
                        lowered_names.insert(k.to_owned(), v.to_owned());
                    }
                }
                if wanted_entries
                    .iter()
                    .all(|e| lowered_names.contains_key(*e))
                {
                    let unit = CompiledUnit {
                        cubin: body.to_vec(),
                        lowered_names,
                    };
                    if let Ok(mut guard) = mem_cache.lock() {
                        guard.insert(cache_key, Arc::new(unit.clone()));
                    }
                    return Ok(unit);
                }
            }
        }
    }

    let c_src = CString::new(source).map_err(|_| format!("{unit_name}: NUL in CUDA source"))?;
    let c_name = CString::new(unit_name).map_err(|_| format!("{unit_name}: NUL in unit name"))?;

    let unified = unified_headers();
    let mut header_names = Vec::with_capacity(unified.len() + extra_headers.len());
    let mut header_texts = Vec::with_capacity(unified.len() + extra_headers.len());
    let mut seen: HashSet<&str> = HashSet::with_capacity(unified.len() + extra_headers.len());
    for hdr in unified {
        if seen.insert(hdr.name) {
            header_names.push(CString::new(hdr.name).map_err(|e| e.to_string())?);
            header_texts.push(CString::new(hdr.text).map_err(|e| e.to_string())?);
        }
    }
    for &(name, text) in extra_headers {
        // NVRTC refuses a program that names one header twice; the shim's
        // spelling of a header wins (`seen` is pre-seeded with `unified_headers()`).
        if seen.insert(name) {
            header_names.push(CString::new(name).map_err(|e| e.to_string())?);
            header_texts.push(CString::new(text).map_err(|e| e.to_string())?);
        }
    }
    let name_ptrs: Vec<*const c_char> = header_names.iter().map(|s| s.as_ptr()).collect();
    let text_ptrs: Vec<*const c_char> = header_texts.iter().map(|s| s.as_ptr()).collect();

    struct Prog(nvrtc::nvrtcProgram);
    impl Drop for Prog {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was created by `nvrtcCreateProgram` and is owned by `Prog`.
                unsafe {
                    let _ = nvrtc::nvrtcDestroyProgram(&raw mut self.0);
                }
            }
        }
    }

    let mut raw_prog: nvrtc::nvrtcProgram = std::ptr::null_mut();
    // SAFETY: all CString pointers and header arrays stay alive across the call.
    let create_rc = unsafe {
        nvrtc::nvrtcCreateProgram(
            &raw mut raw_prog,
            c_src.as_ptr(),
            c_name.as_ptr(),
            header_names.len() as i32,
            text_ptrs.as_ptr(),
            name_ptrs.as_ptr(),
        )
    };
    if create_rc != nvrtc::nvrtcResult::NVRTC_SUCCESS {
        return Err(format!(
            "nvrtcCreateProgram({unit_name}) failed: {}",
            create_rc as i32
        ));
    }
    let prog = Prog(raw_prog);

    let c_wanted: Vec<CString> = wanted_entries
        .iter()
        .map(|e| CString::new(*e).map_err(|err| err.to_string()))
        .collect::<Result<_, _>>()?;
    for expr in &c_wanted {
        // SAFETY: `prog.0` is live and `expr` is a valid NUL-terminated expression.
        let rc = unsafe { nvrtc::nvrtcAddNameExpression(prog.0, expr.as_ptr()) };
        if rc != nvrtc::nvrtcResult::NVRTC_SUCCESS {
            return Err(format!(
                "nvrtcAddNameExpression({unit_name}, {:?}) failed: {}",
                expr, rc as i32
            ));
        }
    }

    let arch_opt = format!("--gpu-architecture={target_arch}");
    let mut opt_strings = vec![
        CString::new(arch_opt).map_err(|e| e.to_string())?,
        CString::new("--std=c++17").map_err(|e| e.to_string())?,
        CString::new("-default-device").map_err(|e| e.to_string())?,
        CString::new("--fmad=false").map_err(|e| e.to_string())?,
        CString::new("--prec-div=true").map_err(|e| e.to_string())?,
        CString::new("--prec-sqrt=true").map_err(|e| e.to_string())?,
    ];
    for &f in extra_flags {
        opt_strings.push(CString::new(f).map_err(|e| e.to_string())?);
    }
    let opt_ptrs: Vec<*const c_char> = opt_strings.iter().map(|s| s.as_ptr()).collect();

    // SAFETY: `prog.0` and `opt_ptrs` are valid for the duration of compilation.
    let comp_rc =
        unsafe { nvrtc::nvrtcCompileProgram(prog.0, opt_ptrs.len() as i32, opt_ptrs.as_ptr()) };
    if comp_rc != nvrtc::nvrtcResult::NVRTC_SUCCESS {
        let mut log_size = 0usize;
        // SAFETY: `prog.0` is live and `log_size` is a valid out-pointer.
        let _ = unsafe { nvrtc::nvrtcGetProgramLogSize(prog.0, &raw mut log_size) };
        let mut log_buf = vec![0u8; log_size];
        if log_size > 0 {
            // SAFETY: `log_buf` has capacity `log_size` bytes as reported by NVRTC.
            let _ = unsafe { nvrtc::nvrtcGetProgramLog(prog.0, log_buf.as_mut_ptr().cast()) };
        }
        let log = String::from_utf8_lossy(&log_buf).into_owned();
        return Err(format!(
            "NVRTC compile failed for `{unit_name}` ({target_arch}):\n{log}"
        ));
    }

    let mut cubin_size = 0usize;
    // SAFETY: `prog.0` compiled successfully and `cubin_size` is a valid out-pointer.
    let sz_rc = unsafe { nvrtc::nvrtcGetCUBINSize(prog.0, &raw mut cubin_size) };
    if sz_rc != nvrtc::nvrtcResult::NVRTC_SUCCESS || cubin_size == 0 {
        return Err(format!(
            "nvrtcGetCUBINSize({unit_name}) failed: {} (size={cubin_size})",
            sz_rc as i32
        ));
    }
    let mut cubin = vec![0u8; cubin_size];
    // SAFETY: `cubin` has `cubin_size` writable bytes matching `nvrtcGetCUBINSize`.
    let get_rc = unsafe { nvrtc::nvrtcGetCUBIN(prog.0, cubin.as_mut_ptr().cast()) };
    if get_rc != nvrtc::nvrtcResult::NVRTC_SUCCESS {
        return Err(format!(
            "nvrtcGetCUBIN({unit_name}) failed: {}",
            get_rc as i32
        ));
    }

    let mut lowered_names = HashMap::with_capacity(wanted_entries.len());
    for (orig, c_expr) in wanted_entries.iter().zip(&c_wanted) {
        let mut lowered: *const c_char = std::ptr::null();
        // SAFETY: `prog.0` is compiled and `c_expr` was registered via `nvrtcAddNameExpression`.
        let rc = unsafe { nvrtc::nvrtcGetLoweredName(prog.0, c_expr.as_ptr(), &raw mut lowered) };
        if rc != nvrtc::nvrtcResult::NVRTC_SUCCESS || lowered.is_null() {
            return Err(format!(
                "nvrtcGetLoweredName({unit_name}, `{orig}`) failed: {}",
                rc as i32
            ));
        }
        // SAFETY: `lowered` is a NUL-terminated string owned by `prog.0` until `Prog::drop`.
        let mangled = unsafe { CStr::from_ptr(lowered) }
            .to_string_lossy()
            .into_owned();
        lowered_names.insert((*orig).to_owned(), mangled);
    }

    // Best-effort atomic disk cache write (unique PID+seq temp files; `.names`
    // published before `.cubin` so any reader observing `.cubin` sees both;
    // `.cubin` carries a trailing 32B BLAKE3 checksum verified on read).
    if let Some(cubin_path) = cubin_cache_path(&cache_key)
        && let Some(parent) = cubin_path.parent()
    {
        static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let write_atomic = |dest: &std::path::Path, bytes: &[u8]| {
            let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let pid = std::process::id();
            let tmp = dest.with_extension(format!("tmp.{pid}.{seq}"));
            if std::fs::write(&tmp, bytes).is_ok() {
                if std::fs::rename(&tmp, dest).is_err() {
                    let _ = std::fs::remove_file(&tmp);
                }
            } else {
                let _ = std::fs::remove_file(&tmp);
            }
        };
        let _ = std::fs::create_dir_all(parent);
        let mut names_out = String::new();
        for (k, v) in &lowered_names {
            names_out.push_str(k);
            names_out.push('\t');
            names_out.push_str(v);
            names_out.push('\n');
        }
        let names_path = cubin_path.with_extension("names");
        write_atomic(&names_path, names_out.as_bytes());
        let mut checked = Vec::with_capacity(cubin.len() + 32);
        checked.extend_from_slice(&cubin);
        checked.extend_from_slice(blake3::hash(&cubin).as_bytes());
        write_atomic(&cubin_path, &checked);
    }

    let unit = CompiledUnit {
        cubin,
        lowered_names,
    };
    if let Ok(mut guard) = mem_cache.lock() {
        guard.insert(cache_key, Arc::new(unit.clone()));
    }
    Ok(unit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_shim_and_include_headers_are_non_empty() {
        assert!(!SHIM.is_empty(), "SHIM headers must be embedded");
        assert!(!INCLUDE.is_empty(), "INCLUDE headers must be embedded");
        assert!(
            INCLUDE.iter().any(|h| h.name == "pie_layout.cuh"),
            "pie_layout.cuh must be embedded"
        );
        assert!(
            INCLUDE.iter().any(|h| h.name == "device.cuh"),
            "device.cuh must be embedded"
        );
    }

    #[test]
    fn gpu_arch_flag_respects_arch_accelerated_suffix() {
        assert_eq!(gpu_arch_flag(8, 9, false), "sm_89");
        assert_eq!(gpu_arch_flag(8, 9, true), "sm_89");
        assert_eq!(gpu_arch_flag(9, 0, false), "sm_90");
        #[cfg(not(feature = "rocm"))]
        {
            assert_eq!(gpu_arch_flag(9, 0, true), "sm_90a");
            assert_eq!(gpu_arch_flag(9, 1, true), "sm_91");
            assert_eq!(gpu_arch_flag(10, 0, true), "sm_100a");
            assert_eq!(gpu_arch_flag(10, 3, true), "sm_103a");
            assert_eq!(gpu_arch_flag(12, 0, true), "sm_120a");
            assert_eq!(gpu_arch_flag(12, 1, true), "sm_121a");
        }
    }

    #[test]
    fn jit_cache_key_changes_with_every_input() {
        let h1 = source_impl_hash("kernel A", &[]);
        let h2 = source_impl_hash("kernel B", &[]);
        let k_base = jit_cache_key(&h1, "sm_89", "nvrtc-12.8", &[]);
        assert_ne!(k_base, jit_cache_key(&h2, "sm_89", "nvrtc-12.8", &[]));
        assert_ne!(k_base, jit_cache_key(&h1, "sm_90", "nvrtc-12.8", &[]));
        assert_ne!(k_base, jit_cache_key(&h1, "sm_89", "nvrtc-13.0", &[]));
        assert_ne!(k_base, jit_cache_key(&h1, "sm_89", "nvrtc-12.8", &["-O3"]));
    }

    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    #[test]
    fn nvrtc_compiles_pie_layout_header_with_static_asserts() {
        if !crate::kernels_cuda::jit::nvrtc::loads() {
            eprintln!("skipping: no NVRTC on this machine");
            return;
        }
        let src = r#"
#include "pie_layout.cuh"
#include "device.cuh"
extern "C" __global__ void pie_layout_probe(
    const pie::PieWindow* win,
    const pie::PieSeqKvMeta* meta,
    pie::PieStateRows state,
    pie::PieStore store,
    uint32_t* out
) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && out != nullptr) {
        out[0] = PIE_LAYOUT_ABI_VERSION + (win ? win->live_rows : 0u) + (meta ? meta->num_seqs : 0u)
            + static_cast<uint32_t>(state.pieces) + static_cast<uint32_t>(store.page_size);
    }
}
"#;
        let unit = compile_nvrtc(
            "pie_layout_probe.cu",
            src,
            "sm_80",
            &[],
            &[],
            &["pie_layout_probe"],
        )
        .expect("NVRTC must compile pie_layout.cuh + device.cuh cleanly");
        assert!(!unit.cubin.is_empty(), "compiled cubin must be non-empty");
        assert!(
            unit.lowered_names.contains_key("pie_layout_probe"),
            "lowered entry symbol must be resolved"
        );
    }
}
