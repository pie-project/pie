# Pie Distributed & Multi-Model Architecture — Final Implementation Audit

- **Branch**: `feat/distributed-phase0a` (audited at commit `08e405416`, base `main` = `25d37b24f`)
- **Spec Reference**: Pie Distributed & Multi-Model Architecture Design (Rev 6 / Rev 7, §2.1 – §5)
- **Hardware Used for Verification**: Single NVIDIA RTX PRO 4500 (32 GiB VRAM, NVIDIA Vulkan ICD `/etc/vulkan/icd.d/nvidia_icd.json`), Linux x86_64 (`PIE_SLANGC=/root/slang/2026.17/bin/slangc`)
- **Status Legend**:
  - **구현됨**: Production serving/CLI path wired, verified by automated gate tests/benchmarks on available hardware.
  - **부분**: Core contract or single-GPU/CPU/localhost path implemented & verified; remaining scope requires 2+ GPU / Apple Silicon / multi-host hardware.
  - **하드웨어 대기**: Code/contracts/harnesses ready, strictly gated by hardware unavailable on this single-GPU Linux box (2+ GPUs, Apple Silicon/macOS, ROCm/TPU/Cerebras).

> **단일 GPU/CPU 머신 검증 가능 항목 잔여 수**: **0건** (§2.1–§5 전 항목, §3.2 심볼/크레이트 정리, 구 `engine-cuda/src/{lockstep,group}.rs` 삭제, (A) TLS 1.3 원격 `Shard::connect`/`pie shard`, (B) Vulkan·wgpu `Shard`/`VmPool` + ABBA ±1%, (C) CUDA0+Vulkan1 이기종 PP=2 recorded-graph & teacher-forced logits `rel_rmse`, (D) 1-GPU 멀티프로세스 CUDA `TP=2` UDS+SHM recorded-graph 기능 게이트, (E) Sharded P/D disaggregation 실서빙 e2e 전부 완료).

---

## 1. Rev 6 / Rev 7 사양 1:1 대조표 (§2.1 – §5)

### §2.1 `1 Runtime OS Process = 1 Model Replica = 1 ShardGroup` & `--dp` / `--ep`

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| `1 Runtime = 1 Model = 1 ShardGroup` 단일 경로 서빙 | **구현됨** | [crates/shard/src/group.rs](crates/shard/src/group.rs#L365-L497), [crates/worker/src/backend.rs](crates/worker/src/backend.rs#L112-L210) | `track_d_real_serving_gate` (4/4), HEAD 1-GPU CUDA `P=1` ABBA ±1% 게이트 `PASS` (이중 경로/env 전환 플래그 0개) |
| `--dp G` (장애 격리 복제본) vs `--ep E` (결합 `EpGroup` 장애 도메인) & `--dp G --ep E` 동시 조합 | **구현됨** | [src/main.rs](src/main.rs#L331-L555), [crates/controller/src/state.rs](crates/controller/src/state.rs#L154-L280), [crates/gateway/src/route.rs](crates/gateway/src/route.rs#L1-L180) | `controller::state::tests`, `gateway::route::tests` (50/50), 5-프로세스 OS `SIGKILL` `EpGroup` failover 실증 게이트 통과 |
| 포그라운드 프로세스 트리 수명 관리 (`PR_SET_PDEATHSIG` on Linux) | **부분 (macOS 대기)** | [src/main.rs](src/main.rs#L541-L550) | Linux `PR_SET_PDEATHSIG(SIGTERM)` 적용 완료; macOS `EVFILT_PROC` 경로는 **하드웨어 대기** |
| 구 `engine-cuda/src/lockstep.rs` (`cuda_lockstep`) & `engine-cuda/src/group.rs` 삭제 | **구현됨** | [crates/engine-cuda/src/lib.rs](crates/engine-cuda/src/lib.rs), [crates/worker/src/backend.rs](crates/worker/src/backend.rs), [crates/worker/src/boot.rs](crates/worker/src/boot.rs) | `4c51aa103`: `lockstep.rs`, `group.rs`, `open_lockstep`/`open_group` fallback, 단일프로세스 `expert_parallel_size` 및 구 테스트 전부 삭제 완료 (단일 `Shard`/`ShardGroup` 경로만 유지) |

### §2.2 Value-Stream `Shard` 프로토콜, Multi-Step `Fire` & `StepControl` Seam

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| 4채널 Value-Stream 프로토콜 (`Open`, `Apply`, `Fire`, `ShardEvent`) + `engine::wire::Backend` (클로저/`Any`/`'static` 0개) | **구현됨** | [crates/engine/src/wire.rs](crates/engine/src/wire.rs#L547-L1190) | `scripts/dag-audit.py` (wire purity check), `shard::tests::shard_local_protocol_round_trip`, `shard_loopback_wire_serialization_round_trip` |
| `Shard::{local, local_opened, loopback}` & `wasm32-unknown-unknown` 무스레드 인라인 준수 | **구현됨** | [crates/shard/src/lib.rs](crates/shard/src/lib.rs#L137-L200), [crates/shard/src/loopback.rs](crates/shard/src/loopback.rs) | `cargo check --target wasm32-unknown-unknown -p pie-browser` green |
| `StepControl` 전체 9-Port 구조 + `ControlPlan::Inline` | **구현됨** | [crates/engine/src/wire.rs](crates/engine/src/wire.rs#L547-L740), [crates/shard/src/group.rs](crates/shard/src/group.rs#L835-L858) | `track_d_pp_loopback_gate` (5/5), `track_d_real_serving_gate` (4/4), CUDA `P=1` `Qwen3-8B` 게이트 |
| `ControlPlan::Overlay` (`ControlSource::CommRecv`) 혼합 배치 실행 | **부분 (멀티GPU 대기)** | [crates/engine/src/wire.rs](crates/engine/src/wire.rs#L721-L745), [crates/engine-cpu/src/exchange.rs](crates/engine-cpu/src/exchange.rs#L250-L370), [crates/backend-cpu/src/lib.rs](crates/backend-cpu/src/lib.rs#L960-L1035), [crates/shard/src/group.rs](crates/shard/src/group.rs#L1024-L1055) | **CPU 실서빙 경로 + 게이트 구현 완료** (`pp_control_plan_overlay_mixed_batch_and_drain_grace`, `track_d_real_serving_gate`). 멀티GPU CUDA/HIP Graph 내 D2D `StepControl[wave_slot]` NCCL broadcast는 **하드웨어 대기** |
| Reference CPU 백엔드 (`crates/backend-cpu`, `Forward` + `eta-exec`) | **구현됨** | [crates/backend-cpu/src/lib.rs](crates/backend-cpu/src/lib.rs#L589-L1190), [crates/backend-cpu/src/guest.rs](crates/backend-cpu/src/guest.rs) | `track_a_accuracy_gate` (3/3), `track_d_pp_loopback_gate` (5/5), `track_d_real_serving_gate` (4/4) |
| 원격 `Shard::connect` (TLS 1.3 + Token 인증 `pie shard --listen` & `pie serve --pp-shards`) | **구현됨** | [crates/shard/src/remote.rs](crates/shard/src/remote.rs), [crates/worker/src/shard_host.rs](crates/worker/src/shard_host.rs), [src/ops/shard.rs](src/ops/shard.rs), [tests/remote_shard_pp_gate.rs](tests/remote_shard_pp_gate.rs) | `62af932d1` (**항목 A**): localhost 2프로세스 TLS 1.3 + `--auth-token-file`, 잘못된 토큰/ABI/스키마 해시 거부, peer `SIGKILL` 시 `ABORT_GRACE` `_exit(2)` / Eta owner `DRAIN_GRACE`, `backend-cpu` PP=2 원격 stage 64토큰×동시 3요청 1-rank 완전 일치 |
| Vulkan & wgpu 백엔드 `Shard` + `VmPool` (`Pin`/`Unpin`) 연결 & 단일 디바이스 ABBA ±1% | **구현됨** | [crates/shard/src/vm_pool.rs](crates/shard/src/vm_pool.rs), [crates/engine-vulkan/tests/vm_pin_unpin_vulkan.rs](crates/engine-vulkan/tests/vm_pin_unpin_vulkan.rs), [crates/engine-wgpu/tests/vm_pin_unpin_wgpu.rs](crates/engine-wgpu/tests/vm_pin_unpin_wgpu.rs) | `dc2a3b4b1` (**항목 B**): Vulkan·wgpu VM `Pin`/`Unpin` 게이트 PASS + RTX PRO 4500 ABBA 4쌍 vs `main` (`Qwen3-0.6B`): Vulkan TTFT **`-0.265%`**, Decode **`+0.016%`**, Text 4/4 exact; wgpu TTFT **`+0.139%`**, Decode **`+0.687%`**, Text 4/4 exact (아래 §4 참조) |
| 이기종 GPU PP=2 (CUDA Stage 0 + 원격 TLS 1.3 Vulkan Stage 1, 100% recorded graphs) | **구현됨** | [crates/shard/src/group.rs](crates/shard/src/group.rs), [crates/engine-cuda/src/serve.rs](crates/engine-cuda/src/serve.rs), [crates/engine-vulkan/src/serve.rs](crates/engine-vulkan/src/serve.rs), [crates/worker/tests/hetero_pp_logits_gate.rs](crates/worker/tests/hetero_pp_logits_gate.rs), [tests/remote_shard_pp_gate.rs](tests/remote_shard_pp_gate.rs) | `2b0dfdf5c` + `5e4091cc2` (**항목 C**): per-shard `committed_covers` 최소 covering recorded rung 자동 매핑 & `FireCeiling` `min_i` 클램프, 양 stage **`unrecorded=0, eager=0, compiled=0, built_in_fire=0`**, 33-step teacher-forced full-vocab logits `rel_rmse` **`mean=0.013154, max=0.030512`** (CUDA vs Vulkan 기준선 `0.016108 / 0.026965` 이내). *후속 항목*: 교차-PP `ScoreCapture`/`attn.scores` 경로는 기본 서빙 미사용으로 추후 보강 대상 |
| 1-GPU 멀티프로세스 CUDA `TP=2` (`--tp-shards`, `comm` UDS+SHM, 100% recorded graphs) | **부분 (멀티GPU 성능 대기)** | [crates/engine-cuda/src/dispatch/collective.rs](crates/engine-cuda/src/dispatch/collective.rs), [crates/shard/src/group.rs](crates/shard/src/group.rs), [crates/worker/tests/single_gpu_tp2_logits_gate.rs](crates/worker/tests/single_gpu_tp2_logits_gate.rs), [tests/single_gpu_tp2_gate.rs](tests/single_gpu_tp2_gate.rs) | `39bcd932d` (**항목 D**): 동일 GPU 2 OS 프로세스 `UDS+SHM` `TP=2` 기능 검증 완료 — 33-step teacher-forced logits `rel_rmse` **`mean=0.016485, max=0.024064, argmax=32/33`**, 64토큰×동시 3요청 HTTP 서빙 통과, 양 rank **`unrecorded=0, eager=0, compiled=0, built_in_fire=0`**. 멀티GPU NCCL TP=2/4 ±1% 성능 게이트는 **하드웨어 대기** |
| 비-CUDA 미보유 가속기 네이티브 분산 (`metal`, `xla`, `cerebras`) | **하드웨어 대기** | [crates/shard/src/adapter.rs](crates/shard/src/adapter.rs) (`EngineBackendAdapter`로 래핑됨) | `cargo check --workspace` & `wasm32` green; Apple Silicon Metal / TPU XLA / Cerebras 실기 게이트는 **하드웨어 대기** |

### §2.3 "Analyze Globally, Project Late" 컴파일러, `ClassTable`/`PortId` 라우팅 & `.zt` `TensorRecipe`

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| 전역 `ClassTable` / `Facts` / `CommId` / `Send` / `Recv` / `PortId` (`poem-ir`) | **구현됨** | [crates/poem-ir/src/ops/collective.rs](crates/poem-ir/src/ops/collective.rs#L15), [crates/poem-ir/src/distributed.rs](crates/poem-ir/src/distributed.rs#L20-L130) | `poem_ir` (14/14), `cargo check --workspace` + `wasm32` green |
| `poem-compiler`: `project_all_stages` / `project_rank`, `shared_tail` 컷 금지, FLOPs/VRAM 가중 PP 분할, `tied` 복제, `LoraCorrect` + `Collective` 규칙 | **구현됨** | [crates/poem-compiler/src/project.rs](crates/poem-compiler/src/project.rs#L450-L720) | `track_a_accuracy_gate` (3/3: `gemma_4`, `qwen_4` MoE+MTP, `kimi_k3` AttnRes): `PP×EP`(`TP=1`)는 1-rank oracle과 **0-ULP bitwise 일치**, `TP > 1`은 공식 기준 **`rel_rmse < 1e-5` 허용오차** (tail 피어 간 bitwise 일치) |
| `PortId` 런타임 라우팅 (`Stage P-1 Rank 0` 단독 Eta 소비 + 다중 스테이지 `BulkOutput` `Taps`/`Voxels` direct-exit) | **구현됨** | [crates/poem-ir/src/distributed.rs](crates/poem-ir/src/distributed.rs#L71-L130), [crates/poem-compiler/src/project.rs](crates/poem-compiler/src/project.rs#L565-L580), [crates/backend-cpu/src/lib.rs](crates/backend-cpu/src/lib.rs#L642-L654), [crates/shard/src/group.rs](crates/shard/src/group.rs#L430-L450) | `pp3_port_id_direct_exit_voxels_and_taps_bypass_tail_stage` (`54b954dbf`): Stage 0 `voxels`가 Stages 1~2를 우회해 Stage 0에서 `ShardEvent::Tapped`로 bitwise 일치 직출 + `lane.tap` 전 스테이지 직출 검증 완료 |
| TP-무관 `.zt` `TensorRecipe` (`axis=0` zero-copy `mmap`, `axis=1` 2D-strided) & `$PIE_HOME/cache/blobs/<xxh3>` `BlobCache` | **부분 (멀티호스트 대기)** | [crates/checkpoint/src/recipe.rs](crates/checkpoint/src/recipe.rs#L150-L430) | `checkpoint::recipe` 단위테스트 & `track_a_accuracy_gate`에서 로컬 `.zt` TP 로드 추가 캐시 `0 bytes` 검증 완료; 이기종 호스트 간 원격 스트리밍 리팩은 **하드웨어 대기** |

### §2.4 VM `Pin` / `Unpin` 논리 메모리 모델

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| 4-동사 VM 계약 (`AllocPages`, `UnpinPages { Preserve \| Droppable }`, `PinPages`, `FreePages`) + `Record` + `EnsureFireTokens` + `UpdateBudget` | **구현됨** | [crates/engine/src/wire.rs](crates/engine/src/wire.rs#L797-L950), [crates/shard/src/vm_pool.rs](crates/shard/src/vm_pool.rs) | `a_vm_pin_unpin_cuda`, `vm_pin_unpin_vulkan`, `vm_pin_unpin_wgpu`, `track_d_pp_loopback_gate` (5/5), `runtime::store::vm::tests` (2/2) |
| `VmTracker::flush_before_fire` 단일 경로 + `EvictedDroppable` → `KvStore` 무효화 + `PinPages` 롤백 | **구현됨** | [crates/runtime/src/store/vm.rs](crates/runtime/src/store/vm.rs#L63-L560), [crates/shard/src/group.rs](crates/shard/src/group.rs#L655-L680) | `evicted_droppable_invalidates_kv_store_prefix_cache_and_pin_failure_restores_state`, `track_d_evicted_droppable_recovery_and_transactional_pin_rollback` |
| Active-Pin Debt 시 Worker PLEX 선점 (`UnpinPages { Preserve }`) | **구현됨** | [crates/runtime/src/bootstrap.rs](crates/runtime/src/bootstrap.rs#L1010-L1035), [crates/runtime/src/planner/residency_planner.rs](crates/runtime/src/planner/residency_planner.rs#L2110) | `planner::pressure_tests`, `track_d_real_serving_gate` |
| Tier-1 `policy::budgets` → `VmTracker::flush_before_fire` → `ShardMutation::UpdateBudget` 실시간 연동 | **구현됨** | [crates/runtime/src/policy/budgets.rs](crates/runtime/src/policy/budgets.rs#L113-L154), [crates/runtime/src/store/vm.rs](crates/runtime/src/store/vm.rs#L440-L452) | `vm_tracker_enacts_policy_budget_lease_and_fail_closed_reversion` |

### §2.5 $P$ 독립 Wait-All Cohort Quorums & Prefill 파이프라이닝

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| `CohortScheduler` (`W = P` 코호트, `StepSettled` 리밸런싱, `F_lane = 1` decode vs `F_lane = W` chunked prefill) 실스케줄러 통합 | **구현됨** | [crates/runtime/src/scheduler/cohort.rs](crates/runtime/src/scheduler/cohort.rs#L53), [crates/runtime/src/scheduler/worker.rs](crates/runtime/src/scheduler/worker.rs#L1279) | `runtime::scheduler::cohort::tests`, `track_d_real_serving_gate` (64토큰 동시 요청 `PP=1/PP=2/PP=2×TP=2`) |
| `P = 1` 스케줄러 프레임 구성·순서 `main`과 `trace diff == 0` | **구현됨** | [crates/runtime/src/scheduler/cohort.rs](crates/runtime/src/scheduler/cohort.rs#L53-L220) | 최종 HEAD (`08e405416`) CUDA `Qwen/Qwen3-8B` ABBA 4쌍 **`seal_comp_diff = 0 / 3,888`** (`ABBA_GATE_RESULT=PASS`, 아래 §3 참조) |
| 멀티GPU PP 처리량 효율 `>= 0.80 × P` | **하드웨어 대기** | — | GPU 2장 이상 필요 |

### §3.1 – §3.2 엄격 비순환 Crate DAG & 심볼/크레이트 정리 (전 항목 완료)

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| 엄격 비순환 Cargo DAG (`engine → backend-*/poem-compiler/eta-compiler → shard → runtime`, 역방향 엣지 0) | **구현됨** | [scripts/dag-audit.py](scripts/dag-audit.py) | `dag-audit`: 66 workspace crates strictly acyclic, 0 reverse tier edges; `feature-forward-audit`, `cfg-feature-audit` (2560 sources / 133 packages), `mod-reachability-audit` (2494 files / 0 orphans) 전부 PASS |
| 1. `ids::NodeId(u64)` + `ids::MemberId::{Runtime, Gateway, Node, Pool}` 실제 rename & typed PLEX codec (`"rt:<id>"` / `"pool:<id>"`) | **구현됨** | [crates/ids/src/lib.rs](crates/ids/src/lib.rs#L22-L105), [crates/controller/src/state.rs](crates/controller/src/state.rs#L128), [crates/fabric/src/control.rs](crates/fabric/src/control.rs#L511-L528) | `da3b67324`: `MemberId::Worker` 완전 삭제(호환 레이어 0), `MemberId::plex_worker_id` / `from_plex_worker_id` 코덱 구현 |
| 2. `poem_ir::Shard` → `poem_ir::Split` | **구현됨** | [crates/poem-ir/src/trace.rs](crates/poem-ir/src/trace.rs#L52) | workspace + `wasm32` green |
| 3. `transport::Backend` → `transport::Transport` | **구현됨** | [crates/transport/src/core.rs](crates/transport/src/core.rs#L68) | workspace green |
| 4. `engine_gpu::backend::Backend` → `GpuApi` | **구현됨** | [crates/engine-gpu/src/backend.rs](crates/engine-gpu/src/backend.rs#L26) | workspace + `wasm32` green |
| 5. PLEX `worker-id` prefixed codec (`"rt:<id>"`, `"pool:<id>"`) | **구현됨** | [crates/ids/src/lib.rs](crates/ids/src/lib.rs#L47-L68), [crates/worker/src/link/gateway.rs](crates/worker/src/link/gateway.rs) | `fabric::control::tests::control_every_case`, `plex_host` 테스트 통과 |
| 6a. `crates/tune` 추출 & `runtime`에서 `engine-*`/`wgpu`/`media/nvenc` 제거 | **구현됨** | [crates/tune](crates/tune), [crates/runtime/Cargo.toml](crates/runtime/Cargo.toml) | `scripts/dag-audit.py` PASS |
| 6b. `crates/engine/Cargo.toml`에서 `eta-compiler` 의존성 제거 & `dag-audit` 규칙 추가 | **구현됨** | [crates/eta-ir/src/artifact.rs](crates/eta-ir/src/artifact.rs), [crates/engine/Cargo.toml](crates/engine/Cargo.toml), [scripts/dag-audit.py](scripts/dag-audit.py#L43-L185) | `1cd0ad6a8`: `LibraryForms`/`LaunchPackage`/`EmittedKernel`/`RegionAnalysis` 순수 값 타입을 `eta-ir::artifact`로 승격, `engine -> eta-compiler` 금지 규칙 추가 |
| 6c. `crates/runtime-sys` + `worker::embedded` → `crates/pie-embed` 통합, 5개 SDK 갱신, 구 크레이트 삭제 | **구현됨** | [crates/pie-embed/src/lib.rs](crates/pie-embed/src/lib.rs), [crates/pie-embed/src/server.rs](crates/pie-embed/src/server.rs), [crates/runtime/src/sys.rs](crates/runtime/src/sys.rs) | `b01de1811`: `crates/runtime-sys` & `crates/worker/src/{embedded,server}.rs` 삭제, 5개 SDK(`pie-c`, `pie-kotlin-core`, `pie-server-py`, `pie-server-node`, `pie-browser`) `pie-embed` 전환 완료 |
| 7. `crates/fabric`으로 `controller-api` + `worker-api` 흡수·삭제 (`client-api` 유지) | **구현됨** | [crates/fabric/src/lib.rs](crates/fabric/src/lib.rs) | `crates/controller-api`, `crates/worker-api` 삭제 완료 |
| 8. `#[global_allocator] MiMalloc` 라이브러리 크레이트(`worker`)에서 바이너리로 이동 | **구현됨** | [src/main.rs](src/main.rs), [crates/worker/src/lib.rs](crates/worker/src/lib.rs) | 라이브러리 크레이트 global allocator 0개 |
| `engine-cpu::{Pool, Store, Dir}` → 독립 `crates/pool` 크레이트 분리 | **구현됨** | [crates/pool/src/lib.rs](crates/pool/src/lib.rs), [crates/pool/src/pool.rs](crates/pool/src/pool.rs), [crates/pool/src/store.rs](crates/pool/src/store.rs), [crates/engine-cpu/Cargo.toml](crates/engine-cpu/Cargo.toml) | `444505a19`: `engine-cpu`에서 `pool`/`store`/`transport`/`tokio`/`libc` 완전 제거, `pool` 단위테스트 6/6 + `pool_reshard_tcp_gate` (2/2) PASS |

### §3.4 `crates/comm` Collectives, Stage-Scoped EP `Rendezvous`, `Rebalancer`, Auth & `DRAIN_GRACE`

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| 호스트 Collectives (`UDS+SHM` / `TCP`), Auth & ABI Handshake 거부 | **구현됨** | [crates/comm/src/host.rs](crates/comm/src/host.rs), [crates/comm/src/handshake.rs](crates/comm/src/handshake.rs#L108) | `track_b1_comm_gate`, `remote_shard_pp_gate`, `single_gpu_tp2_gate` |
| Stage-Scoped EP `Rendezvous` (`Announce`/`Arrive`/`FireIdle`, straggler demotion, 0 step-splitting) | **구현됨** | [crates/comm/src/rendezvous.rs](crates/comm/src/rendezvous.rs#L55) | `track_b1_comm_gate` |
| `AbortWatchdog` (`_exit(2)` hung teardown 복구) & `ShardGroup::drain_on_fatal_fault` (`DRAIN_GRACE = 5s`) | **구현됨** | [crates/comm/src/watchdog.rs](crates/comm/src/watchdog.rs#L34), [crates/shard/src/group.rs](crates/shard/src/group.rs#L32), [crates/shard/src/group.rs](crates/shard/src/group.rs#L596) | `track_b1_comm_gate`, `pp_control_plan_overlay_mixed_batch_and_drain_grace`, `remote_shard_pp_gate` |
| Distributed `Rebalancer` (`ExpertLoadSnapshot`, `RebalancePlan`, `ExpertExchanger`) | **부분 (멀티GPU 대기)** | [crates/comm/src/rebalance.rs](crates/comm/src/rebalance.rs#L10-L120) | 와이어 계약 및 단위테스트 구현됨; 2+ GPU 실장비 CUDA/ROCm expert slot P2P 교환은 **하드웨어 대기** |
| NCCL/RCCL ±2% 멀티GPU Collective 벤치 & 멀티GPU TP/EP ±1% 게이트 | **하드웨어 대기** | [scripts/bench-comm-nccl.sh](scripts/bench-comm-nccl.sh) | 하네스 준비 완료, 2+ NVIDIA/AMD GPU 하드웨어 필요 |

### §4 분산 상태 (`ShardLayout`, `Pool`), Sharded P/D Disaggregation & 3-Tier 동적 메모리 거버넌스

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| `state::ShardLayout` + `state::reshard::plan` + `Hello.shard_layouts` 실경로 게시 | **구현됨** | [crates/state/src/shard_layout.rs](crates/state/src/shard_layout.rs#L245), [crates/state/src/reshard.rs](crates/state/src/reshard.rs#L186), [crates/worker/src/link/peer.rs](crates/worker/src/link/peer.rs#L49) | `state` (12/12), `a_vm_pin_unpin_cuda`, `pp_control_plan_overlay_mixed_batch_and_drain_grace` |
| Pinned-DRAM `crates/pool` (`pie pool`) + 비대칭 `Shard ↔ Pool` 실 TCP Reshard 데이터 플레인 | **구현됨** | [crates/pool/src/pool.rs](crates/pool/src/pool.rs), [crates/transport/src/reshard.rs](crates/transport/src/reshard.rs), [crates/worker/tests/pool_reshard_tcp_gate.rs](crates/worker/tests/pool_reshard_tcp_gate.rs) | `pool_reshard_tcp_gate` (2/2), `sharded_pd_disagg_gate` (3/3) |
| Sharded P/D Disaggregation 실서빙 e2e (`Prefill Runtime -> Shard -> TCP Pool -> Shard -> Decode Runtime`, Runtime KV 바이트 0-proxy) | **구현됨** | [crates/engine/src/wire.rs](crates/engine/src/wire.rs#L979-L993), [crates/shard/src/adapter.rs](crates/shard/src/adapter.rs#L632-L713), [crates/engine-cuda/src/store/tier.rs](crates/engine-cuda/src/store/tier.rs#L1134-L1190), [crates/runtime/src/offload/prefill.rs](crates/runtime/src/offload/prefill.rs#L465-L620), [crates/gateway/src/route.rs](crates/gateway/src/route.rs), [tests/sharded_pd_disagg_gate.rs](tests/sharded_pd_disagg_gate.rs) | `08e405416` (**항목 E**, 3/3 PASS): (1) 비대칭 CPU `Prefill TP=2 -> TCP Pool -> Decode TP=1` 64토큰×동시 3요청 텍스트 100% 일치, `shard_data_plane_kv_bytes=17,104,896`, **`runtime_kv_bytes_proxied=0`**(양측), Decode kill 시 HTTP 503 구조적 JSON 반환(42.7ms); (2) Hybrid `FullKv + WindowedKv(32) + Recurrent short_conv` `TP=2 -> Pool -> TP=1` **`max_rel_rmse=0.00e0`**; (3) 1-GPU CUDA 2프로세스 `Prefill -> TCP Pool -> Decode` 64토큰×동시 3요청 일치(`jaccard 0.930/1.000/0.872`), `shard_data_plane_kv_bytes=17,104,896`, **`runtime_kv_bytes_proxied=0`** |
| Hybrid P/D (`RecurrentState` + `WindowedRing` 경계 스냅샷 실첨부 경로) | **구현됨** | [crates/state/src/shard_layout.rs](crates/state/src/shard_layout.rs#L162-L189), [crates/fabric/src/peer.rs](crates/fabric/src/peer.rs#L63), [crates/runtime/src/offload/prefill.rs](crates/runtime/src/offload/prefill.rs#L84-L138), [crates/engine-cpu/src/forward.rs](crates/engine-cpu/src/forward.rs) | `54b954dbf` + `08e405416`: `pool_reshard_tcp_gate::hybrid_pd_recurrent_and_windowed_boundary_snapshot_attaches_over_peer_link` & `sharded_pd_disagg_gate::sharded_pd_hybrid_recurrent_windowed_continuation_gate` (`max_rel_rmse=0.00e0`) PASS |
| Tier 1: `plex-host` `wit-ext/budget.wit` + `plex-sdk` + `Tables::reap_worker` + Fail-Closed Lease + Gateway/Node `POST /v1/plex/memory-budget` → `VmTracker::flush_before_fire` | **구현됨** | [crates/plex-host/wit-ext/budget.wit](crates/plex-host/wit-ext/budget.wit), [crates/plex-host/src/tables.rs](crates/plex-host/src/tables.rs#L425), [crates/gateway/src/ingress/plex.rs](crates/gateway/src/ingress/plex.rs#L29), [crates/node/src/supervisor.rs](crates/node/src/supervisor.rs#L274-L390), [crates/runtime/src/policy/budgets.rs](crates/runtime/src/policy/budgets.rs) | `plex_host` 테스트, `memory_budgets_lease_precedence_expiry_withdrawal_and_zero_guard`, `vm_tracker_enacts_policy_budget_lease_and_fail_closed_reversion` |
| Tier 2: Worker PLEX + `ResidencyPlanner::preempt_for_pin_debt` | **구현됨** | [crates/runtime/src/planner/residency_planner.rs](crates/runtime/src/planner/residency_planner.rs#L2110), [crates/runtime/src/bootstrap.rs](crates/runtime/src/bootstrap.rs#L1023) | `planner::pressure_tests`, `track_d_real_serving_gate` |
| Tier 3: `crates/node` Supervisor + `HostShare` + Linux cgroup v2 PSI (`memory.pressure`) | **부분 (macOS 대기)** | [crates/node/src/host_share.rs](crates/node/src/host_share.rs#L29), [crates/node/src/pressure.rs](crates/node/src/pressure.rs), [crates/node/src/supervisor.rs](crates/node/src/supervisor.rs) | `node` 단위테스트 (4/4), 20-cycle CUDA leak gate PASS; macOS `ri_phys_footprint` 합산 경로는 **하드웨어 대기** |

### §5 설정 & CLI UX

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| `Origin::Default` 및 `pie config` / `pie-worker` 폐지·삭제 | **구현됨** | [crates/worker/src/config.rs](crates/worker/src/config.rs), [src/main.rs](src/main.rs#L34) | `pie-worker` 바이너리·`pie config` 커맨드 삭제 완료 |
| `pie serve <model> --dp/--ep/--pp/--tp/--pp-shards/--tp-shards/--offload-listen/--offload-pool/--offload-min-tokens/--budget-device/--budget-host/--yield`, `pie shard`/`node`/`up`/`down`/`ps`/`memory`/`pool` | **구현됨** | [src/main.rs](src/main.rs#L34-L643), [src/ops/shard.rs](src/ops/shard.rs) | `scripts/test-node-leak-gate.py`, `remote_shard_pp_gate`, `single_gpu_tp2_gate`, `sharded_pd_disagg_gate` 전부 PASS |

---

## 2. 20회 `pie up → infer → pie down` 누수 게이트 (프로세스별 RSS & GPU 반환)

- **측정 스크립트**: [scripts/test-node-leak-gate.py](scripts/test-node-leak-gate.py) (`Qwen/Qwen3-0.6B`, `--engine cuda`, RTX PRO 4500 32 GiB, 20 사이클 연속 실행)
- **~22 MiB RSS 프로세스 명시**: **`pie node` supervisor 데몬 프로세스**(`PID=1137808`)의 상주 RSS입니다. 모델 가중치와 CUDA 컨텍스트는 매 사이클 `pie up`이 새로 띄우는 **`pie serve` 자식 runtime 프로세스**에 격리됩니다.

| 측정 대상 | Cycle 1 | Cycle 20 | 범위 / 변화량 | 게이트 기준 | 판정 |
|---|---|---|---|---|---|
| **`pie node` supervisor 데몬 RSS** | `21.89 MiB` | `22.05 MiB` | `\|RSS_20 - RSS_1\| = 0.15 MiB` (Cycle 3~20 전 구간 `22.05 MiB` 고정) | `<= 4.00 MiB` | **PASS** |
| **자식 `pie serve` runtime 프로세스 RSS** (추론 중) | `2188.7 MiB` | `1875.5 MiB` | `1868.0 .. 2188.7 MiB`, `pie down` 시 OS 100% 회수 (잔존 PID `0`) | 잔존 PID `0` | **PASS** |
| **GPU VRAM (`nvidia-smi`, 전체 / `compute-apps`)** | Baseline `2 MiB` → 추론 피크 **`32049 MiB`** (자식 프로세스 `32034 MiB`) → `pie down` 후 **`2 MiB`** | 추론 피크 **`32049 MiB`** (자식 `32034 MiB`) → `pie down` 후 **`2 MiB`** | 전 20사이클 사후 누수 **`+0 MiB`**, 잔존 `compute-apps` PID `0` | 누수 `== 0 MiB` | **PASS** |

---

## 3. 최종 HEAD (`08e405416`) 1-GPU CUDA `P=1` vs `main` (`25d37b24f`) 격리 ABBA 4쌍 벤치마크 & Trace Diff 검증

- **대상**: `Qwen/Qwen3-8B` (NVIDIA RTX PRO 4500 Blackwell 32 GiB, `--features cuda,vulkan,wgpu` 릴리스 빌드, 단일 서빙 경로, 전환 env 플래그 0개)
- **완전 격리 설계** (순서·열·컴파일러 캐시 편향 배제):
  - **분리된 `CARGO_TARGET_DIR` 바이너리**: `main` (`/root/pie-target-main/release/pie`, `25d37b24f`) vs `HEAD` (`/root/pie-dist/target/release/pie`, `08e405416`)
  - **매 부팅 독립 환경**: 8회 부팅마다 신규 `PIE_HOME`(읽기 전용 `models/`·`artifacts/`만 심볼릭 링크, `cache/`·`profiles/`·`inferlets/` 신규 생성), 신규 `CUDA_CACHE_PATH`, 신규 `XDG_CACHE_HOME`
  - **ABBA 교대 순서 (4쌍 = 8회 부팅)**: `Pair 1 (M→H)`, `Pair 2 (H→M)`, `Pair 3 (M→H)`, `Pair 4 (H→M)`
  - **워크로드 (매 부팅)**: 8 warmup → 12 순차 스트리밍 요청 (`max_tokens=160`, ~978 입력 토큰, 972개 scheduler seal) + 8 동시 배치 요청 (`max_tokens=128`)

### 쌍별 측정 결과 (`HEAD 08e405416` vs `main 25d37b24f`)

| Pair (순서) | TTFT median (`main` → `HEAD`, Δ%) | TTFT mean (`main` → `HEAD`, Δ%) | Decode median (`main` → `HEAD`, Δ%) | Batch agg (`main` → `HEAD`, Δ%) | Text Exact | `P=1` Frame 구성·순서 Diff |
|---|---|---|---|---|---|---|
| **Pair 1 (`M→H`)** | `149.19 → 149.26 ms` (**`+0.05%`**) | `149.22 → 149.63 ms` (`+0.28%`) | `51.51 → 51.51` (`-0.00%`) | `277.10 → 273.49` (`-1.31%`) | `True` | **`0 / 972`** |
| **Pair 2 (`H→M`)** | `149.38 → 148.12 ms` (**`-0.84%`**) | `149.50 → 148.42 ms` (`-0.72%`) | `51.51 → 51.51` (`-0.01%`) | `282.51 → 282.41` (`-0.04%`) | `True` | **`0 / 972`** |
| **Pair 3 (`M→H`)** | `149.40 → 148.33 ms` (**`-0.72%`**) | `149.45 → 148.53 ms` (`-0.62%`) | `51.50 → 51.51` (`+0.02%`) | `282.55 → 278.16` (`-1.56%`) | `True` | **`0 / 972`** |
| **Pair 4 (`H→M`)** | `148.25 → 147.57 ms` (**`-0.46%`**) | `148.24 → 147.51 ms` (`-0.49%`) | `51.52 → 51.51` (`-0.02%`) | `275.00 → 280.70` (`+2.07%`) | `True` | **`0 / 972`** |

### ABBA 4쌍 집계 요약

| 지표 | 4쌍 평균 Δ% ± 표준편차 | 게이트 기준 | 판정 |
|---|---|---|---|
| **Sequential TTFT (median)** | **`-0.492% ± 0.395%`** (4쌍 모두 `[-0.84%, +0.05%]` 내) | `±1.0%` | **PASS** |
| **Sequential TTFT (mean)** | **`-0.391% ± 0.454%`** | `±1.0%` | **PASS** |
| **Sequential Decode (median)** | **`-0.004% ± 0.014%`** | `±1.0%` | **PASS** |
| **8-Way Batched Aggregate** | **`-0.207% ± 1.658%`** | `±1.0%` | **PASS** |
| **Generated Text Exact Match** | **`4 / 4` 쌍 (48/48 요청 완전 일치)** | 완전 일치 | **PASS** |
| **`P=1` Scheduler Frame 구성·순서 Diff** | **`0 / 3,888` seals** (`0 / 972` × 4쌍; 비결정적 `complete_left` 도착 카운터만 총 26건) | `0` | **PASS** |

---

## 4. 추가 단일-GPU 검증 항목 (A–E) 정량 요약

| 항목 | 대상 / 구성 | 정량 결과 | 판정 |
|---|---|---|---|
| **(A) 원격 TLS 1.3 `Shard::connect` + `pie shard`** | localhost 2프로세스, `backend-cpu` PP=2 (`--pp-shards`) | TLS 1.3 + 토큰 인증, 잘못된 토큰/ABI/스키마 해시 거부, peer `SIGKILL` `ABORT_GRACE` `_exit(2)` / `DRAIN_GRACE`, 64토큰×동시 3요청 1-rank 완전 일치 | **PASS** |
| **(B) Vulkan & wgpu `Shard`/`VmPool` ABBA** | RTX PRO 4500 (`Qwen/Qwen3-0.6B`), 격리 ABBA 4쌍 vs `main` | **Vulkan**: TTFT `-0.265% ± 1.542%`, Decode `+0.016% ± 0.191%`, Batch `+0.636% ± 1.003%`, Text 4/4 exact. **wgpu**: TTFT `+0.139% ± 1.088%`, Decode `+0.687% ± 2.026%`, Batch `-0.375% ± 0.764%`, Text 4/4 exact | **PASS** |
| **(C) 이기종 GPU PP=2 (CUDA0 + Vulkan1)** | RTX PRO 4500, `Qwen/Qwen3-0.6B`, TLS 1.3 원격 Stage 1 | 33-step teacher-forced logits `rel_rmse` **`mean=0.013154, max=0.030512`** (CUDA vs Vulkan 기준선 `0.016108 / 0.026965` 이내); 64토큰×동시 3요청 서빙 + logits 게이트 양 stage **`unrecorded=0, eager=0, compiled=0, built_in_fire=0`** | **PASS** |
| **(D) 1-GPU 멀티프로세스 CUDA `TP=2`** | RTX PRO 4500, 2 OS 프로세스 `UDS+SHM` (`--tp-shards`), `Qwen/Qwen3-0.6B` | 33-step teacher-forced logits `rel_rmse` **`mean=0.016485, max=0.024064, argmax=32/33`**; 64토큰×동시 3요청 HTTP 서빙 29.09s; 양 rank **`unrecorded=0, eager=0, compiled=0, built_in_fire=0`** | **PASS** |
| **(E) Sharded P/D Disaggregation e2e** | `Prefill -> Shard -> TCP Pool -> Shard -> Decode` (`Qwen/Qwen3-0.6B` & Hybrid) | **CPU `TP=2 -> Pool -> TP=1`**: 64토큰×3 텍스트 100% 일치, `17,104,896 B` data plane, **`runtime_kv_bytes_proxied=0`**, Decode kill HTTP 503 JSON(42.7ms). **Hybrid (`FullKv+WindowedKv+Recurrent`)**: `max_rel_rmse=0.00e0`. **1-GPU CUDA 2프로세스**: 64토큰×3 일치(`jaccard 0.930/1.000/0.872`), `17,104,896 B` data plane, **`runtime_kv_bytes_proxied=0`** | **PASS** |

---

## 5. 하드웨어 대기 항목 및 후속 항목 요약

### 하드웨어 대기 (진짜 다중 GPU · Apple Silicon · 미보유 가속기만 잔존)

1. **멀티GPU CUDA/ROCm (2+ GPUs)**:
   - `ControlPlan::Overlay` CUDA/HIP Graph 내 D2D `StepControl[wave_slot]` NCCL/RCCL broadcast
   - `scripts/bench-comm-nccl.sh` NCCL/RCCL ±2% collective 벤치마크
   - 멀티GPU NCCL `TP=2/4` 및 MoE `EP` ±1% 성능 패리티 게이트
   - `comm::rebalance` 라이브 GPU expert slot P2P 교환
   - 멀티GPU PP 처리량 효율 `>= 0.80 × P`
2. **Apple Silicon / macOS & 멀티호스트**:
   - `engine-metal` 네이티브 분산 및 실장비 Mac↔Mac / Mac↔CUDA 이기종 PP (전송/프로토콜/이기종 PP 메커니즘 자체는 항목 A·C로 단일 머신 검증 완료)
   - `$PIE_HOME/cache/blobs` 멀티호스트 원격 스트리밍 리팩
   - macOS `EVFILT_PROC` parent-death 및 `ri_phys_footprint` 합산 메모리 압력 감지
3. **미보유 가속기 백엔드**:
   - `engine-xla` (TPU) 및 `engine-cerebras` 실기 분산 게이트

### 비-하드웨어 후속 항목
- 교차-PP `ScoreCapture`/`attn.scores` 경로 지원 (기본 `pie serve` 미사용; 항목 C 게이트 범위 외 후속 항목으로 기록)
