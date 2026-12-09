use crate::config::EngineKind;

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum Flavor {
    #[cfg(feature = "backend-cuda")]
    Cuda,
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    Metal,
    #[cfg(feature = "vulkan")]
    Vulkan,
    #[cfg(feature = "wgpu")]
    Wgpu,
    #[cfg(feature = "xla")]
    Xla,
    #[cfg(feature = "cerebras")]
    Cerebras,
    #[cfg(feature = "net")]
    Cpu,
}

impl Flavor {
    pub fn as_str(self) -> &'static str {
        match self {
            #[cfg(feature = "backend-cuda")]
            Flavor::Cuda => "cuda",
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            Flavor::Metal => "metal",
            #[cfg(feature = "vulkan")]
            Flavor::Vulkan => "vulkan",
            #[cfg(feature = "wgpu")]
            Flavor::Wgpu => "wgpu",
            #[cfg(feature = "xla")]
            Flavor::Xla => "xla",
            #[cfg(feature = "cerebras")]
            Flavor::Cerebras => "cerebras",
            #[cfg(feature = "net")]
            Flavor::Cpu => "cpu",
        }
    }

    pub fn from_kind(kind: EngineKind) -> Result<Self, String> {
        match kind {
            EngineKind::Cuda => {
                #[cfg(feature = "backend-cuda")]
                {
                    Ok(Flavor::Cuda)
                }
                #[cfg(not(feature = "backend-cuda"))]
                {
                    Err(missing_feature_msg("cuda", "cuda"))
                }
            }
            EngineKind::Metal => {
                #[cfg(all(feature = "metal", target_vendor = "apple"))]
                {
                    Ok(Flavor::Metal)
                }
                #[cfg(all(feature = "metal", not(target_vendor = "apple")))]
                {
                    Err(non_apple_msg())
                }
                #[cfg(not(feature = "metal"))]
                {
                    Err(missing_feature_msg("metal", "metal"))
                }
            }
            EngineKind::Vulkan => {
                #[cfg(feature = "vulkan")]
                {
                    Ok(Flavor::Vulkan)
                }
                #[cfg(not(feature = "vulkan"))]
                {
                    Err(missing_feature_msg("vulkan", "vulkan"))
                }
            }
            EngineKind::Wgpu => {
                #[cfg(feature = "wgpu")]
                {
                    Ok(Flavor::Wgpu)
                }
                #[cfg(not(feature = "wgpu"))]
                {
                    Err(missing_feature_msg("wgpu", "wgpu"))
                }
            }
            EngineKind::Xla => {
                #[cfg(feature = "xla")]
                {
                    Ok(Flavor::Xla)
                }
                #[cfg(not(feature = "xla"))]
                {
                    Err(missing_feature_msg("xla", "xla"))
                }
            }
            EngineKind::Cerebras => {
                #[cfg(feature = "cerebras")]
                {
                    Ok(Flavor::Cerebras)
                }
                #[cfg(not(feature = "cerebras"))]
                {
                    Err(missing_feature_msg("cerebras", "cerebras"))
                }
            }
            EngineKind::Cpu => {
                #[cfg(feature = "net")]
                {
                    Ok(Flavor::Cpu)
                }
                #[cfg(not(feature = "net"))]
                {
                    Err(missing_feature_msg("cpu", "net"))
                }
            }
        }
    }
}

#[cfg(all(feature = "metal", not(target_vendor = "apple")))]
fn non_apple_msg() -> String {
    format!(
        "engine type \"metal\" needs an Apple target and this binary was \
         built for another. The `metal` feature IS on — what it selects \
         off Apple is the engine's portable half, which answers questions no \
         GPU changes and serves nothing. Compiled flavors: {compiled}.",
        compiled = compiled_summary(),
    )
}

#[cfg(not(all(
    feature = "backend-cuda",
    feature = "metal",
    feature = "vulkan",
    feature = "wgpu",
    feature = "xla",
    feature = "cerebras"
)))]
fn missing_feature_msg(toml_type: &str, feature: &str) -> String {
    format!(
        "engine type {toml_type:?} is not built into this binary. \
         Rebuild `worker` with `--features {feature}` (or include \
         it alongside the other backend features). Compiled flavors: {compiled}.",
        compiled = compiled_summary(),
    )
}

#[allow(
    clippy::vec_init_then_push,
    reason = "the pushes are `#[cfg]`-gated, and an attribute cannot be \
              attached to an element inside `vec![]`"
)]
pub fn compiled_summary() -> String {
    #[cfg_attr(
        not(any(
            feature = "backend-cuda",
            feature = "vulkan",
            feature = "wgpu",
            feature = "xla",
            feature = "cerebras",
            all(feature = "metal", target_vendor = "apple")
        )),
        allow(unused_mut, reason = "the pushes below are feature-gated")
    )]
    let mut out: Vec<&'static str> = Vec::new();
    #[cfg(feature = "backend-cuda")]
    out.push("cuda");
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    out.push("metal");
    #[cfg(feature = "vulkan")]
    out.push("vulkan");
    #[cfg(feature = "wgpu")]
    out.push("wgpu");
    #[cfg(feature = "xla")]
    out.push("xla");
    #[cfg(feature = "cerebras")]
    out.push("cerebras");
    out.join(", ")
}

pub fn compiled_embedded() -> [(&'static str, bool); 6] {
    [
        ("cuda", cfg!(feature = "backend-cuda")),
        (
            "metal",
            cfg!(all(feature = "metal", target_vendor = "apple")),
        ),
        ("vulkan", cfg!(feature = "vulkan")),
        ("wgpu", cfg!(feature = "wgpu")),
        ("xla", cfg!(feature = "xla")),
        ("cerebras", cfg!(feature = "cerebras")),
    ]
}

#[must_use]
pub fn this_box() -> Option<poem_ir::Platform> {
    #[cfg(feature = "backend-cuda")]
    {
        return Some(poem_ir::Platform::Cuda);
    }
    #[cfg(all(
        not(feature = "backend-cuda"),
        feature = "metal",
        target_vendor = "apple"
    ))]
    {
        return Some(poem_ir::Platform::Metal);
    }
    #[cfg(all(
        not(feature = "backend-cuda"),
        not(all(feature = "metal", target_vendor = "apple")),
        feature = "vulkan"
    ))]
    {
        return Some(poem_ir::Platform::Vulkan);
    }
    #[cfg(all(
        not(feature = "backend-cuda"),
        not(all(feature = "metal", target_vendor = "apple")),
        not(feature = "vulkan"),
        feature = "wgpu"
    ))]
    {
        return Some(poem_ir::Platform::Wgpu);
    }
    #[cfg(all(
        not(feature = "backend-cuda"),
        not(all(feature = "metal", target_vendor = "apple")),
        not(feature = "vulkan"),
        not(feature = "wgpu"),
        feature = "xla"
    ))]
    {
        return Some(poem_ir::Platform::Xla);
    }
    #[cfg(all(
        not(feature = "backend-cuda"),
        not(all(feature = "metal", target_vendor = "apple")),
        not(feature = "vulkan"),
        not(feature = "wgpu"),
        not(feature = "xla"),
        feature = "cerebras"
    ))]
    {
        return Some(poem_ir::Platform::Cerebras);
    }
    #[allow(unreachable_code)]
    None
}

pub fn default_flavor() -> Option<Flavor> {
    match this_box()? {
        #[cfg(feature = "backend-cuda")]
        poem_ir::Platform::Cuda => Some(Flavor::Cuda),
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        poem_ir::Platform::Metal => Some(Flavor::Metal),
        #[cfg(feature = "vulkan")]
        poem_ir::Platform::Vulkan => Some(Flavor::Vulkan),
        #[cfg(feature = "wgpu")]
        poem_ir::Platform::Wgpu => Some(Flavor::Wgpu),
        #[cfg(feature = "xla")]
        poem_ir::Platform::Xla => Some(Flavor::Xla),
        #[cfg(feature = "cerebras")]
        poem_ir::Platform::Cerebras => Some(Flavor::Cerebras),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

use anyhow::{Result, anyhow};

pub fn resolve(kind: EngineKind, model_name: &str) -> Result<Flavor> {
    Flavor::from_kind(kind).map_err(|msg| anyhow!("model {model_name:?}: {msg}"))
}

/// Whether this process can compile Neural Engine programs: a Metal build
/// on a Mac whose ANE compiler answers. `false` everywhere else.
#[must_use]
pub fn neural_engine_here() -> bool {
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    {
        backend_metal::kernels_metal::ane::available().is_ok()
    }
    #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
    {
        false
    }
}

/// Compiles the Neural Engine programs serving `artifact` from the home
/// `home` would compile on this Mac, into that home's engine cache, so its
/// first boot finds them: the trace and contract a load of it serves by,
/// with the config's defaults, and the profiles under the home. Runs
/// nothing on the GPU. How many programs that load runs; 0 where it gives
/// the Neural Engine nothing, or off a Metal build on a Mac.
pub fn prepare_neural_engine(artifact: &std::path::Path, home: &std::path::Path) -> Result<usize> {
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    {
        use runtime::engine::load::{Overrides, Platform, contract_for, packaged};
        let (_, _, trace) = packaged(artifact, &Overrides::default(), Platform::Metal)?;
        let contract = contract_for(&trace, artifact).map_err(anyhow::Error::msg)?;
        backend_metal::prepare_neural_engine(
            &trace,
            &contract,
            artifact,
            Some(&home.join("profiles")),
            Some(&crate::disk::engine_cache_dir(home)),
        )
        .map_err(anyhow::Error::msg)
    }
    #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
    {
        let _ = (artifact, home);
        Ok(0)
    }
}
