use std::path::PathBuf;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use units::ByteSize;

/// Reference CPU shard engine (`backend-cpu`), supporting `PP x TP` serving
/// over loopback shards without a GPU.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct CpuEngineOptions {
    /// Optional deterministic seed when serving without a checkpoint weight file.
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct CudaEngineOptions {
    #[serde(skip)]
    pub device: String,
    #[serde(skip)]
    pub verbose: bool,
    pub diagnostics: Option<String>,
    pub nccl_transport: Option<String>,
    /// An expert-parallel group rebalances its experts across its ranks
    /// every this many steps (0: never), from the loads of the last
    /// `expert_load_window` steps, each rewriting at most
    /// `expert_rebalance_moves` slots a layer and only where that lowers its
    /// busiest rank by `expert_rebalance_gain` of the mean.
    pub expert_rebalance_steps: Option<u32>,
    pub expert_load_window: Option<u32>,
    pub expert_rebalance_moves: Option<u32>,
    pub expert_rebalance_gain: Option<f64>,
    /// The bytes of local memory a kernel thread may spill, reserved at
    /// load for every thread the device holds at once, before the load
    /// reads the card's room. Omitted, each kernel reserves what it reports
    /// as it loads, the reservation grown to the most any of them spills
    /// where the device has room and refused by name where it has none.
    pub spill_per_thread: Option<u64>,
    /// Every row's numbers its own, whatever shares its pass: a request's
    /// tokens are the same alone, batched with others, or after a cached
    /// prefix. Each dense product sums in one order at every row count and
    /// attention walks each request's keys in one fixed tile; decode at a
    /// few rows is slower. Off by default.
    pub batch_invariant: bool,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct MetalEngineOptions {
    pub diagnostics: Option<String>,
    #[serde(skip)]
    pub device: String,
    #[serde(skip)]
    pub verbose: bool,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct VulkanEngineOptions {
    /// Which physical device, in `vkEnumeratePhysicalDevices` order: the
    /// number in `[engine] device` (`vulkan:1`).
    #[serde(skip)]
    pub device_index: u32,
    pub validation: bool,
    pub pipeline_cache: Option<PathBuf>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct WgpuEngineOptions {
    /// Which adapter, in enumeration order among the reachable ones: the
    /// number in `[engine] device` (`wgpu:1`).
    #[serde(skip)]
    pub adapter_index: u32,
    pub backends: Option<String>,
    pub power_preference: String,
}

impl Default for WgpuEngineOptions {
    fn default() -> Self {
        Self {
            adapter_index: 0,
            backends: None,
            power_preference: "high-performance".to_string(),
        }
    }
}

impl WgpuEngineOptions {
    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            matches!(
                self.power_preference.as_str(),
                "high-performance" | "low-power" | "none"
            ),
            "engine.power_preference must be one of \"high-performance\", \
             \"low-power\", \"none\"; got {:?}",
            self.power_preference
        );
        Ok(())
    }
}

/// The XLA engine: a PJRT plugin (libtpu on a TPU host) driving one device.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct XlaEngineOptions {
    /// The PJRT plugin to load. Omit to find one: `PIE_XLA_PLUGIN`, then
    /// `TPU_LIBRARY_PATH`, then `libtpu.so` on the loader's path.
    pub plugin: Option<PathBuf>,
    /// Which of the plugin's addressable devices this engine drives: the
    /// number in `[engine] device` (`tpu:1`).
    #[serde(skip)]
    pub device_index: u32,
    /// Device memory the load leaves past its weights and kv pool for XLA's
    /// scratch. Omit for the chip's own (1/16 of its HBM).
    pub device_headroom: Option<ByteSize>,
    /// The tokens one sequence is expected to hold, its prompt and output
    /// budget: a hybrid's state slots are balanced against the kv pages a
    /// seat of this many tokens takes rather than one at `max_context`.
    /// The pool still holds one sequence at `max_context`, and one that
    /// outgrows its seat meets kv pressure as any other. Omit for
    /// `max_context`.
    pub seat_tokens: Option<u32>,
}

/// The Cerebras engine: the model forward as a wafer program on a CS system reached by `cmaddr`,
/// or the fabric simulator. A load plans the model's trace, compiles the program and cuts the
/// checkpoint for it (both cached under the engine cache), so the model is all it needs.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct CerebrasEngineOptions {
    /// The wafer generation the program is compiled for: `"wse2"` or
    /// `"wse3"`.
    pub target: String,
    /// The CS system's `host:port`. Omit to run the fabric simulator.
    pub cmaddr: Option<String>,
    /// Host threads the simulator uses; omit for the host's available parallelism.
    pub num_threads: Option<u32>,
    /// Steps a greedy lane's token loop runs past its row in one wafer launch (0: off); omit
    /// for the engine's default.
    pub lookahead: Option<u32>,
    /// Whether frames settle asynchronously (each step lands once its epilogue ran); omit for
    /// the engine's default (off).
    #[serde(rename = "async")]
    pub asynchronous: Option<bool>,
    /// `[engine.wafer]`: `preset` (the family's preset by name, else the first that builds),
    /// `build` (`"on_load"`, or `"never"`: refuse a program not compiled before), `tiles`
    /// (`"cache"`, or `"memory"`: cut for each load). Checked by the engine at boot.
    pub wafer: Option<toml::Table>,
    /// `[engine.toolchain]`: where the SDK image's toolchain is when off its default layout
    /// (`cslc`, `cslang_root`, `python`, `sdk_lib`, `compile_timeout`).
    pub toolchain: Option<toml::Table>,
    /// `[engine.debug]`: bench and experiment settings (`program`, `link`, `stream_fabric`,
    /// `weights`, `set`, `levers`); a load with any logs them.
    pub debug: Option<toml::Table>,
}

impl Default for CerebrasEngineOptions {
    fn default() -> Self {
        Self {
            target: "wse3".to_string(),
            cmaddr: None,
            num_threads: None,
            lookahead: None,
            asynchronous: None,
            wafer: None,
            toolchain: None,
            debug: None,
        }
    }
}

impl CerebrasEngineOptions {
    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            matches!(self.target.as_str(), "wse2" | "wse3"),
            "engine.target must be one of \"wse2\", \"wse3\"; got {:?}",
            self.target
        );
        ensure!(
            self.num_threads != Some(0),
            "engine.num_threads must be > 0 (omit it for the host's available parallelism)"
        );
        Ok(())
    }
}
