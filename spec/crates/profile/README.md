# Profile

Start with [`Compiler::new`](../compiler/src/lib.rs). A machine with no
profile files, counters or clocks for benchmarking must still serve.
`with_profile` supplies an immutable snapshot. A missing entry stays
unknown. Opening a device, waiting for work and missing a cache entry
never trigger measurement.

[`Profile`](src/lib.rs) shares identity and lookup rules. A [platform](src/platform.rs)
can keep its own typed data. A ROCm wave preference and a wafer fabric
coefficient have little in common. Neither belongs in the list of
instructions the machine supports.

1. The application resolves files once, validates units and values,
   diagnoses conflicts and freezes a content revision. Keep rates,
   observations and fitted choices independently replaceable.
2. Check the deployment against the calibration scope. Different
   machines can share the same compilation target.
   Match schema, target and platform first. Then match the work, code
   and method. Include active and padded sizes, types, layouts, relevant
   toolchain and execution mode. A fitted result also needs the same
   model and objective. Ignore invalid, ambiguous or stale evidence.
3. The [compiler](../compiler/src/planning.rs) checks eligibility and
   resource bounds. Its [cost model](../compiler/src/cost.rs) ranks the
   remaining alternatives. Compare like with like. Fall back to a stable
   structural order when estimates are incomplete or within noise.
4. Cache the decision with its inputs, including options, workspace
   ceiling and effective tuning revision. Existing programs remain fixed.
   The device can reject an incompatible build. It cannot start a search.

## Where existing behavior belongs

The links below point to Pie's implementation at the time of the review
(`afa2f16b9d`). Each row gives a migration check.

| Existing behavior | Destination and check |
| --- | --- |
| [Layered defaults](../../../crates/profile/src/shelf.rs#L107), [overrides](../../../crates/profile/src/profile.rs#L836), [stored rates](../../../crates/profile/src/rates/stored.rs#L53) | Resolve sources in `bin/`. Explain precedence. Replacing a fit must preserve unrelated compatible measurements. Operator exclusions survive deletion of all files. |
| [Decision derives](../../../crates/profile-macros/src/lib.rs#L16), [fitted curves](../../../crates/profile/src/curves.rs#L18), [search](../../../crates/profile/src/search.rs#L674) | Use ordinary Rust data. Keep search ranges, fitting and reports in `tools/tune/`. Reject unread controls, wrong results, regressions and wins within noise. |
| [Tune sessions](../../../crates/tune/src/session.rs#L147), [export](../../../tools/pie-tune/src/main.rs#L44), [estimate checks](../../../crates/engine/src/load/check.rs#L1) | Preserve dry runs, quick and full search, refits, workload mixes, estimate checks, inspection, export and rollback offline. Verify actual selected entries. Keep measurements, cover choices and built bodies independently invalidatable. |
| [Open-time rates](../../../crates/backend-cuda/src/serve/load.rs#L575), [idle retiming](../../../crates/backend-gpu/src/submit.rs#L48) | Remove both paths. Disable all telemetry and test cold start, first use, idle and replay. |
| [Submission timeout](../../../crates/backend-gpu/src/serve.rs#L4657), [driver limits](../../../crates/backend-vulkan/profiles/qualcomm.toml#L15) | Publish hard restrictions through `target`. Prove safe work splits or reject explicitly with or without tuning. A duration estimate cannot establish safety. |
| [Captured comparisons](../../../crates/backend-cuda/src/serve/arming/timing.rs#L8), [routes](../../../crates/profile/src/routes.rs#L7) | Keep the surrounding program, baseline, reduction order and measurement method fixed. Never sum whole-run replacements as kernel times. |
| [Live row dispatch](../../../crates/backend-cuda/src/kernels_rocm/linear/dense.rs#L353), [late build rejection](../../../crates/backend-cuda/src/plugins.rs#L2111) | Bound all branches and preserve numerical guarantees. A native mismatch fails preparation without revising the choice. |
| [Fusion](../../../kernels/rocm/linear/linear.poem#L447), [paired tiles](../../../crates/backend-metal/src/run.rs#L1328), [split reduction](../../../crates/backend-metal/src/kernels_metal/linear/qmm/staged.rs#L101) | The compiler compares complete alternatives, including layout conversions, launches and scratch. Kernel codegen may vary only private decisions under one interface. |
| [Family costs](../../../crates/poem-compiler/src/costs.rs#L157), [overlap](../../../crates/poem-compiler/src/temporal.rs#L141) | Reprice compatible schedules. Preserve access rules, class membership and peer agreement across profiles. |
| [Batch sizes](../../../crates/engine/src/load/rung.rs#L1), [service observations](../../../crates/runtime/src/scheduler/frame.rs#L852) | Runtime owns batching. Ignore absent hints. Separate queue time, cold builds and warm group completion. No sample is required for progress. |
| [Weight throughput](../../../crates/backend-cuda/src/weights.rs#L753), [XLA loading](../../../crates/backend-xla/src/serve/warm.rs#L927), [wafer fits](../../../crates/backend-cerebras/profiles/cs3.toml#L6) | Pass optional rates or explicit loading options only to their owners. Keep the standalone weight planner independent. Scope fitted data to one compiler instance. |

## Evidence

[Lookup tests](tests/lookup.rs) and the compiler unit tests exercise
matching, cold defaults, budget filtering and ties. The migration checks
above still require the real compiler, offline tool and serving paths.
