//! Tier-1 `.poem` `configure(call, dev)` kernel loader for `backend-cerebras` (v6).
//!
//! Evaluates `kernels/cerebras/**/*.poem` specs at wafer-program load/compile time,
//! resolves their embedded `.csl` source modules (`kernels/cerebras/`), and
//! exposes deterministic BLAKE3 catalog consensus digests.

use std::collections::HashMap;
use std::sync::Mutex;

use poem::star::pattern::{CallSnapshot, DevSnapshot, eval_configure_variants};
use poem_ir::{ConcreteLaunchPlan, KernelImpl, KernelSpec, LaunchPass};

/// Resolved CSL wafer stamp target produced by a Cerebras `.poem` `configure(call, dev)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CslStamp {
    /// Embedded kernel source path relative to `kernels/` (e.g. `"cerebras/attn/att.csl"`).
    pub source_path: String,
    /// CSL entrypoint function name inside `source_path` (e.g. `"mix"`).
    pub entry: String,
    /// Embedded CSL source text.
    pub source_text: &'static str,
}

/// Runtime / wafer-compilation container of Cerebras `.poem` `PoemConfigure` specs.
pub struct LoadedCerebrasPacks {
    specs: Vec<KernelSpec>,
    plans: Mutex<HashMap<(String, u32), Option<ConcreteLaunchPlan>>>,
}

impl LoadedCerebrasPacks {
    /// Loads all built-in Cerebras `.poem` kernel specs from `kernels/cerebras/**/*.poem`.
    #[must_use]
    pub fn builtin() -> Self {
        let specs = poem_compiler::kernels::builtin_specs("cerebras").to_vec();
        Self {
            specs,
            plans: Mutex::new(HashMap::new()),
        }
    }

    /// All loaded Cerebras [`KernelSpec`] entries.
    #[must_use]
    pub fn specs(&self) -> &[KernelSpec] {
        &self.specs
    }

    /// Deterministic 32-byte BLAKE3 consensus digest of the Cerebras kernel catalog.
    #[must_use]
    pub fn catalog_digest(&self) -> [u8; 32] {
        poem_compiler::kernels::catalog_consensus_digest("cerebras", &self.specs)
    }

    /// Evaluates the `PoemConfigure` spec for `symbol` with `(call, dev)` and caches
    /// the resulting [`ConcreteLaunchPlan`].
    pub fn resolve_plan(
        &self,
        symbol: &str,
        call: &CallSnapshot,
        dev: &DevSnapshot,
    ) -> Result<Option<ConcreteLaunchPlan>, String> {
        let key = (symbol.to_owned(), call.bucket_rows);
        if let Ok(guard) = self.plans.lock()
            && let Some(cached) = guard.get(&key)
        {
            return Ok(cached.clone());
        }
        let Some(spec) = self.specs.iter().find(|s| s.symbol == symbol) else {
            return Ok(None);
        };
        let KernelImpl::PoemConfigure(cfg) = &spec.impl_ else {
            return Ok(None);
        };
        let plan = eval_configure_variants(cfg, call, dev).map_err(|e| e.to_string())?;
        if let Ok(mut guard) = self.plans.lock() {
            guard.insert(key, plan.clone());
        }
        Ok(plan)
    }

    /// Resolves a [`LaunchPass`] from `base_dir` to its embedded CSL source text
    /// and verifies that `pass.entry` exists inside the `.csl` source.
    pub fn resolve_csl_stamp(base_dir: &str, pass: &LaunchPass) -> Result<CslStamp, String> {
        let joined = join_rel_path(base_dir, &pass.source);
        let source_text = poem_compiler::kernels::builtin_kernel_source(&joined)
            .ok_or_else(|| format!("embedded Cerebras CSL source `{joined}` not found"))?;
        let needle = format!("fn {}", pass.entry);
        if !source_text.contains(&needle) {
            return Err(format!(
                "Cerebras CSL entrypoint `{needle}` not found in `{joined}`"
            ));
        }
        Ok(CslStamp {
            source_path: joined,
            entry: pass.entry.clone(),
            source_text,
        })
    }
}

fn join_rel_path(base_dir: &str, rel: &str) -> String {
    let mut parts: Vec<&str> = base_dir
        .split('/')
        .filter(|s| !s.is_empty() && *s != ".")
        .collect();
    for seg in rel.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    parts.join("/")
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem_ir::{BoundAttr, Dtype, PassOp};

    #[test]
    fn cerebras_poem_configure_loader_resolves_every_csl_stamp_and_symbol() {
        let packs = LoadedCerebrasPacks::builtin();
        assert_ne!(packs.catalog_digest(), [0u8; 32]);
        assert!(
            packs.specs().len() >= 8,
            "expected >= 8 Cerebras PoemConfigure specs, got {}",
            packs.specs().len()
        );

        let dev = DevSnapshot {
            target: "cerebras".into(),
            sm_major: 3,
            sm_minor: 0,
            sm_count: 900_000,
            max_smem: 49_152,
            max_smem_optin: 49_152,
            ipc_p2p: true,
            max_storage_buffers: 16,
            launch_ns: None,
            cached_gbps: None,
            rows_vec: false,
            ..Default::default()
        };

        for spec in packs.specs() {
            let KernelImpl::PoemConfigure(cfg) = &spec.impl_ else {
                panic!("Cerebras `{}` must be PoemConfigure", spec.symbol);
            };
            let mut call = CallSnapshot {
                symbol: spec.symbol.clone(),
                bucket_rows: 1,
                ..Default::default()
            };
            for slot in [
                "x", "y", "y_out", "out", "weight", "bias", "packed", "gate", "q", "kv", "routed",
                "weights", "ba", "dt_bias", "a_log", "gates",
            ] {
                call.dtypes.insert(slot.into(), Dtype::Bf16);
                call.cols.insert(slot.into(), 128);
            }
            call.attrs.insert("head_dim".into(), BoundAttr::U32(128));
            call.attrs.insert("q_heads".into(), BoundAttr::U32(8));
            call.attrs.insert("kv_heads".into(), BoundAttr::U32(2));
            call.attrs.insert("top_k".into(), BoundAttr::U32(2));
            call.attrs.insert("inter".into(), BoundAttr::U32(128));

            let plan = packs
                .resolve_plan(&spec.symbol, &call, &dev)
                .expect("resolve_plan")
                .unwrap_or_else(|| {
                    panic!("Cerebras `{}` must match default bf16 call", spec.symbol)
                });
            assert!(!plan.passes.is_empty());
            for op in &plan.passes {
                if let PassOp::Launch(pass) = op {
                    let stamp = LoadedCerebrasPacks::resolve_csl_stamp(&cfg.base_dir, pass)
                        .unwrap_or_else(|e| {
                            panic!("Cerebras `{}` failed CSL resolution: {e}", spec.symbol)
                        });
                    assert!(!stamp.source_text.is_empty());
                }
            }
        }
    }
}
