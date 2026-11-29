# Pie Distributed & Multi-Model Architecture — Final Implementation Audit

- **Branch**: `feat/distributed-phase0a` (audited at commit `d65828562`, base `main` = `25d37b24f`)
- **Spec Reference**: Pie Distributed & Multi-Model Architecture Design (Rev 6 / Rev 7, §2.1 – §5)
- **Hardware Used for Verification**:
  - Linux x86_64: Single NVIDIA RTX PRO 4500 Blackwell (32 GiB VRAM, NVIDIA Vulkan ICD `/etc/vulkan/icd.d/nvidia_icd.json`, `PIE_SLANGC=/root/slang/2026.17/bin/slangc`)
  - macOS arm64: Mac Studio (Apple M1 Max 32 GiB unified memory, Xcode Metal toolchain), connected over Tailscale (`100.103.225.60:9100`, TLS 1.3 + SOCKS5 + SSH `-R`)
- **Status Legend**:
  - **구현됨**: Production serving/CLI path wired, verified by automated gate tests/benchmarks on available hardware.
  - **부분**: Core contract or single-GPU/2-process/single-host path implemented & verified; remaining scope requires 2+ physical GPUs / multi-host scale testing.
  - **하드웨어 대기**: Code/contracts/harnesses ready, strictly gated by hardware unavailable in this environment (2+ NVIDIA/AMD GPUs, TPU/XLA, Cerebras).

> **현재 보유 하드웨어(단일 RTX PRO 4500 Linux + M1 Max Mac Studio) 검증 가능 항목 잔여 수**: **0건**
> (§2.1–§5 전 항목, §3.2 심볼/크레이트 정리, 구 `engine-cuda/src/{lockstep,group}.rs` 삭제, 단일-GPU 검증 (A)–(E) teacher-forced logits 통일, 멀티GPU 고속 경로 보강 (1)–(5), Apple Silicon Metal/macOS 경로 (M1)–(M4), `engine-wgpu` stub 빌드 수정 및 최종 CUDA/Metal `P=1` ABBA ±1% 게이트 전부 완료).

---

## 1. Rev 6 / Rev 7 사양 1:1 대조표 (§2.1 – §5)

### §2.1 `1 Runtime OS Process = 1 Model Replica = 1 ShardGroup` & `--dp` / `--ep`

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| `1 Runtime = 1 Model = 1 ShardGroup` 단일 경로 서빙 | **구현됨** | [crates/shard/src/group.rs](crates/shard/src/group.rs), [crates/worker/src/backend.rs](crates/worker/src/backend.rs) | `track_d_real_serving_gate` (4/4), 최종 HEAD CUDA `P=1` ABBA ±1% & Metal `P=1` ABBA ±1% 모두 `PASS` (이중 경로/env 전환 플래그 0개) |
| `--dp G` (장애 격리 복제본) vs `--ep E` (결합 `EpGroup` 장애 도메인) & `--dp G --ep E` 동시 조합 | **구현됨** | [src/main.rs](src/main.rs), [crates/controller/src/state.rs](crates/controller/src/state.rs), [crates/gateway/src/route.rs](crates/gateway/src/route.rs) | `controller::state::tests`, `gateway::route::tests` (50/50), 5-프로세스 OS `SIGKILL` `EpGroup` failover 실증 게이트 통과 |
| 포그라운드 프로세스 트리 수명 관리 (Linux `PR_SET_PDEATHSIG` + macOS `EVFILT_PROC`) | **구현됨** | [crates/node/src/watchdog.rs](crates/node/src/watchdog.rs), [crates/node/src/supervisor.rs](crates/node/src/supervisor.rs), [src/main.rs](src/main.rs) | `0c517e3fd` + `b1c745d5a` (**M3**): Linux `PR_SET_PDEATHSIG(SIGTERM)` 및 macOS `kqueue EVFILT_PROC(NOTE_EXIT)` 구현. Mac Studio 실기 `cargo test -p node --test watchdog_leak_gate` (5/5) + `SIGKILL` 부모사망 시 자식 즉시 종료 검증 완료 |
| 구 `engine-cuda/src/lockstep.rs` (`cuda_lockstep`) & `engine-cuda/src/group.rs` 삭제 | **구현됨** | [crates/engine-cuda/src/lib.rs](crates/engine-cuda/src/lib.rs), [crates/worker/src/backend.rs](crates/worker/src/backend.rs), [crates/worker/src/boot.rs](crates/worker/src/boot.rs) | `4c51aa103`: `lockstep.rs`, `group.rs`, `open_lockstep`/`open_group` fallback 및 구 테스트 전부 삭제 완료 |

### §2.2 Value-Stream `Shard` 프로토콜, Multi-Step `Fire` & `StepControl` Seam

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| 4채널 Value-Stream 프로토콜 (`Open`, `Apply`, `Fire`, `ShardEvent`) + `engine::wire::Backend` (클로저/`Any`/`'static` 0개) | **구현됨** | [crates/engine/src/wire.rs](crates/engine/src/wire.rs) | `scripts/dag-audit.py` (wire purity check), `shard::tests::shard_local_protocol_round_trip`, `shard_loopback_wire_serialization_round_trip` |
| `Shard::{local, local_opened, loopback}` & `wasm32-unknown-unknown` 무스레드 인라인 준수 | **구현됨** | [crates/shard/src/lib.rs](crates/shard/src/lib.rs), [crates/shard/src/loopback.rs](crates/shard/src/loopback.rs) | `cargo check --target wasm32-unknown-unknown -p pie-browser` green |
| `StepControl` 전체 9-Port 구조 + `ControlPlan::Inline` | **구현됨** | [crates/engine/src/wire.rs](crates/engine/src/wire.rs), [crates/shard/src/group.rs](crates/shard/src/group.rs) | `track_d_pp_loopback_gate` (5/5), `track_d_real_serving_gate` (4/4), CUDA/Metal/Vulkan/wgpu 전 백엔드 검증 |
| `ControlPlan::Overlay` (`ControlSource::CommRecv`, `OverlayFeedback` `CommId(200)`) CUDA Graph 내 D2D 캡처 | **구현됨** | [crates/engine-cuda/src/serve.rs](crates/engine-cuda/src/serve.rs), [crates/engine-cuda/src/dispatch/collective.rs](crates/engine-cuda/src/dispatch/collective.rs), [crates/shard/src/group.rs](crates/shard/src/group.rs), [crates/worker/src/backend.rs](crates/worker/src/backend.rs) | `fd3b31d18` (**보강 2**): CUDA Graph 내부에서 `StepControl[wave_slot]` D2D 수신·브로드캐스트 캡처. 1-GPU 2프로세스 `TP=2` 및 `PP=2` 게이트에서 decode 전 step graph replay (`eager=0, unrecorded=0, host_syncs=0`) + teacher-forced full-vocab logits 허용오차 일치 확인 |
| 교차-PP `ScoreCapture` / `attn.scores` 전달 (Stage별 partial 누적 → Stage `P-1`) | **구현됨** | [crates/engine-cuda/src/dispatch/collective.rs](crates/engine-cuda/src/dispatch/collective.rs), [crates/engine-cuda/tests/pp_score_capture_ipc_gate.rs](crates/engine-cuda/tests/pp_score_capture_ipc_gate.rs) | `4ebfd7539` (**보강 4**): `score::gather`/`score::scatter` + `CaptureLayout` 스테이징을 CUDA Graph 내부에 캡처. `pp_score_capture_ipc_gate` PASS (`prefill`/`decode` `mass=4.0000`, `keys_rel_rmse=0.000000`, `pages_rel_rmse=0.000000`, `logits_rel_rmse=0.000000`, 양 stage `unrecorded=0, eager=0, compiled=0, built_in_fire=0, host_syncs=0, gc_syncs=0`) |
| Reference CPU 백엔드 (`crates/backend-cpu`, `Forward` + `eta-exec`) | **구현됨** | [crates/backend-cpu/src/lib.rs](crates/backend-cpu/src/lib.rs), [crates/backend-cpu/src/guest.rs](crates/backend-cpu/src/guest.rs) | `track_a_accuracy_gate` (3/3), `track_d_pp_loopback_gate` (5/5), `track_d_real_serving_gate` (4/4) |
| 원격 `Shard::connect` (TLS 1.3 + Token 인증 `pie shard --listen` & `pie serve --pp-shards`) | **구현됨** | [crates/shard/src/remote.rs](crates/shard/src/remote.rs), [crates/worker/src/shard_host.rs](crates/worker/src/shard_host.rs), [src/ops/shard.rs](src/ops/shard.rs), [tests/remote_shard_pp_gate.rs](tests/remote_shard_pp_gate.rs) | `62af932d1` + `9edd85bb1`: `cpu`/`cuda`/`metal`/`vulkan`/`wgpu` 전 엔진 지원, 잘못된 토큰/ABI/스키마 해시 거부, peer `SIGKILL` 시 `ABORT_GRACE` `_exit(2)` / `DRAIN_GRACE` 검증 |
| Vulkan & wgpu 백엔드 `Shard` + `VmPool` (`Pin`/`Unpin`) 연결 & 단일 디바이스 ABBA ±1% | **구현됨** | [crates/shard/src/vm_pool.rs](crates/shard/src/vm_pool.rs), [crates/engine-wgpu/src/device/gpu.rs](crates/engine-wgpu/src/device/gpu.rs), [crates/engine-vulkan/tests/vm_pin_unpin_vulkan.rs](crates/engine-vulkan/tests/vm_pin_unpin_vulkan.rs), [crates/engine-wgpu/tests/vm_pin_unpin_wgpu.rs](crates/engine-wgpu/tests/vm_pin_unpin_wgpu.rs) | `dc2a3b4b1` + `22412271d`: Vulkan/wgpu VM 게이트 + RTX PRO 4500 ABBA 4쌍 PASS; `engine-wgpu` `--no-default-features` stub 빌드 수정 및 감사 목록 포함 |
| Apple Silicon Metal `Shard` + `VmPool` (unified memory, no host tier) & M1 Max ABBA ±1% | **구현됨** | [crates/engine-metal/src/serve.rs](crates/engine-metal/src/serve.rs), [crates/engine-metal/src/api.rs](crates/engine-metal/src/api.rs), [crates/worker/src/shard_host.rs](crates/worker/src/shard_host.rs), [crates/shard/src/vm_pool.rs](crates/shard/src/vm_pool.rs) | `9edd85bb1`..`a79c416aa` (**M1·M2**): `--engine metal` shard host, unified memory `--budget-host > 0` 거부 및 host tier 없이 디스크 evict, `VmPool` 3건 실버그 수정. Mac Studio (M1 Max 32 GiB, `Qwen3-0.6B`) 격리 4쌍 ABBA vs `main`: **TTFT `-0.24%` (`23.91 → 23.85 ms`)**, **Decode `+0.08%` (`175.99 → 176.13 tok/s`)**, 전 8부팅 `eager=0, unrecorded=0, built_in_fire=0` |
| 이기종 GPU PP=2 (Linux CUDA + Vulkan & 크로스호스트 Linux CUDA + Mac Studio Metal, 100% recorded graphs) | **구현됨** | [crates/shard/src/group.rs](crates/shard/src/group.rs), [crates/shard/src/adapter.rs](crates/shard/src/adapter.rs), [crates/worker/tests/hetero_pp_logits_gate.rs](crates/worker/tests/hetero_pp_logits_gate.rs), [tests/hetero_mac_cuda_pp_gate.rs](tests/hetero_mac_cuda_pp_gate.rs) | **CUDA0+Vulkan1**: 33-step teacher-forced logits `mean=0.013154, max=0.030512`, 양 stage `unrecorded=0, eager=0`. **Linux CUDA0 ↔ Mac Studio Metal1 (`M4`, `d65828562`)**: TLS 1.3 + SOCKS5 + SSH `-R` `HostBridge` TCP 경유, teacher-forced full-vocab `[151936]` `f32` logits **`mean_rel_rmse=0.014309, max_rel_rmse=0.026923, argmax=9/9`** (기준선 `0.031087` 이내) + `pie serve --engine cuda --pp-shards local,127.0.0.1:19100` HTTP 32토큰 생성 + 양 stage `unrecorded=0, eager=0, compiled=0, built_in_fire=0` (`fires_folds=32`) |
| 1-GPU 멀티프로세스 CUDA `TP=2` / `PP=2` / `EP=2` (`CudaIpc` D2D GPU 전송, 100% recorded graphs) | **부분 (멀티GPU 성능 대기)** | [crates/comm/src/gpu.rs](crates/comm/src/gpu.rs), [crates/engine-cuda/src/dispatch/collective.rs](crates/engine-cuda/src/dispatch/collective.rs), [crates/worker/src/backend.rs](crates/worker/src/backend.rs) | `66804ad69` + `fd3b31d18` + `69777d640` (**보강 1–3**): 동일 노드 동종 CUDA `ShardGroup` 기본 전송을 `HostBridge`에서 `GpuTransport::CudaIpc` D2D로 전환(`HostBridge`는 원격/이기종 전용). 1-GPU 2프로세스 `TP=2`, `PP=2`, `EP=2` 모두 `eager=0, unrecorded=0, host_syncs=0` + logits 허용오차 통과. 2+ GPU NCCL 성능 벤치는 **하드웨어 대기** |
| 미보유 가속기 백엔드 (`xla`, `cerebras`) | **하드웨어 대기** | [crates/shard/src/adapter.rs](crates/shard/src/adapter.rs) | `cargo check --workspace` green; TPU XLA / Cerebras 실기 게이트는 **하드웨어 대기** |

### §2.3 "Analyze Globally, Project Late" 컴파일러, `ClassTable`/`PortId` 라우팅 & `.zt` `TensorRecipe`

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| 전역 `ClassTable` / `Facts` / `CommId` / `Send` / `Recv` / `PortId` (`poem-ir`) | **구현됨** | [crates/poem-ir/src/ops/collective.rs](crates/poem-ir/src/ops/collective.rs), [crates/poem-ir/src/distributed.rs](crates/poem-ir/src/distributed.rs) | `poem_ir` (14/14), `cargo check --workspace` + `wasm32` green |
| `poem-compiler`: `project_all_stages` / `project_rank`, `shared_tail` 컷 금지, FLOPs/VRAM 가중 PP 분할, `tied` 복제, `LoraCorrect` + `Collective` 규칙 | **구현됨** | [crates/poem-compiler/src/project.rs](crates/poem-compiler/src/project.rs) | `track_a_accuracy_gate` (3/3: `gemma_4`, `qwen_4` MoE+MTP, `kimi_k3` AttnRes): `PP×EP`(`TP=1`) 0-ULP bitwise 일치, `TP > 1` `rel_rmse < 1e-5` |
| `PortId` 런타임 라우팅 (`Stage P-1 Rank 0` 단독 Eta 소비 + 다중 스테이지 `BulkOutput` `Taps`/`Voxels` direct-exit) | **구현됨** | [crates/poem-ir/src/distributed.rs](crates/poem-ir/src/distributed.rs), [crates/poem-compiler/src/project.rs](crates/poem-compiler/src/project.rs), [crates/shard/src/group.rs](crates/shard/src/group.rs) | `pp3_port_id_direct_exit_voxels_and_taps_bypass_tail_stage` PASS |
| TP-무관 `.zt` `TensorRecipe` (`axis=0` zero-copy `mmap`, `axis=1` 2D-strided) & `$PIE_HOME/cache/blobs/<xxh3>` `BlobCache` | **부분 (멀티호스트 스트리밍 대기)** | [crates/checkpoint/src/recipe.rs](crates/checkpoint/src/recipe.rs), [crates/checkpoint/src/serving.rs](crates/checkpoint/src/serving.rs) | 로컬 `.zt` TP 로드 추가 캐시 `0 bytes` + `f3cde6d61` projected `-pp{s}of{p}/-tp/-ep` serving artifact 검증 완료; 멀티호스트 원격 blob 스트리밍 리팩은 후속 |

### §2.4 VM `Pin` / `Unpin` 논리 메모리 모델

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| 4-동사 VM 계약 (`AllocPages`, `UnpinPages { Preserve \| Droppable }`, `PinPages`, `FreePages`) + `Record` + `EnsureFireTokens` + `UpdateBudget` | **구현됨** | [crates/engine/src/wire.rs](crates/engine/src/wire.rs), [crates/shard/src/vm_pool.rs](crates/shard/src/vm_pool.rs) | CUDA / Metal / Vulkan / wgpu / CPU 전 백엔드 VM 게이트 PASS (`1c3871be1`, `821c6aa57`, `65ad419bd` `VmPool` 실버그 3건 수정 포함) |
| `VmTracker::flush_before_fire` 단일 경로 + `EvictedDroppable` → `KvStore` 무효화 + `PinPages` 롤백 | **구현됨** | [crates/runtime/src/store/vm.rs](crates/runtime/src/store/vm.rs), [crates/shard/src/group.rs](crates/shard/src/group.rs) | `evicted_droppable_invalidates_kv_store_prefix_cache_and_pin_failure_restores_state`, `track_d_evicted_droppable_recovery_and_transactional_pin_rollback` |
| Active-Pin Debt 시 Worker PLEX 선점 (`UnpinPages { Preserve }`) | **구현됨** | [crates/runtime/src/bootstrap.rs](crates/runtime/src/bootstrap.rs), [crates/runtime/src/planner/residency_planner.rs](crates/runtime/src/planner/residency_planner.rs) | `planner::pressure_tests`, `track_d_real_serving_gate` |
| Tier-1 `policy::budgets` → `VmTracker::flush_before_fire` → `ShardMutation::UpdateBudget` 실시간 연동 | **구현됨** | [crates/runtime/src/policy/budgets.rs](crates/runtime/src/policy/budgets.rs), [crates/runtime/src/store/vm.rs](crates/runtime/src/store/vm.rs) | `vm_tracker_enacts_policy_budget_lease_and_fail_closed_reversion` |

### §2.5 $P$ 독립 Wait-All Cohort Quorums & Prefill 파이프라이닝

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| `CohortScheduler` (`W = P` 코호트, `StepSettled` 리밸런싱, `F_lane = 1` decode vs `F_lane = W` chunked prefill) 실스케줄러 통합 | **구현됨** | [crates/runtime/src/scheduler/cohort.rs](crates/runtime/src/scheduler/cohort.rs), [crates/runtime/src/scheduler/worker.rs](crates/runtime/src/scheduler/worker.rs) | `runtime::scheduler::cohort::tests`, `track_d_real_serving_gate` |
| `P = 1` 스케줄러 프레임 구성·순서 `main`과 `trace diff == 0` | **구현됨** | [crates/runtime/src/scheduler/cohort.rs](crates/runtime/src/scheduler/cohort.rs) | 최종 HEAD (`d65828562`) CUDA `Qwen/Qwen3-8B` ABBA 4쌍 `ABBA_GATE_RESULT=PASS` (아래 §3 참조) |
| 멀티GPU PP 처리량 효율 `>= 0.80 × P` | **하드웨어 대기** | — | 물리 GPU 2장 이상 필요 |

### §3.1 – §3.2 엄격 비순환 Crate DAG & 심볼/크레이트 정리 (전 항목 완료)

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| 엄격 비순환 Cargo DAG (`engine → backend-*/poem-compiler/eta-compiler → shard → runtime`, 역방향 엣지 0) | **구현됨** | [scripts/dag-audit.py](scripts/dag-audit.py) | `dag-audit` (66 crates, 0 reverse edges), `feature-forward-audit`, `cfg-feature-audit` (2,567 sources / 133 packages), `mod-reachability-audit` (2,499 files / 0 orphans) 전부 PASS |
| 심볼 정리 (`MemberId`, `poem_ir::Split`, `transport::Transport`, `engine_gpu::GpuApi`, PLEX `"rt:<id>"`/`"pool:<id>"`) & 크레이트 통합 (`tune`, `eta-ir::artifact`, `pie-embed`, `fabric`, `pool`, `MiMalloc` 바이너리 이동) | **구현됨** | [crates/ids/src/lib.rs](crates/ids/src/lib.rs), [crates/pie-embed/src/lib.rs](crates/pie-embed/src/lib.rs), [crates/fabric/src/lib.rs](crates/fabric/src/lib.rs), [crates/pool/src/lib.rs](crates/pool/src/lib.rs) | workspace + `engine-wgpu --no-default-features` + `wasm32` green, 5개 SDK 전환 완료 |

### §3.4 `crates/comm` GPU 전송 (`CudaIpc`/`Nccl`), EP `Rendezvous`, `Rebalancer`, Auth & `DRAIN_GRACE`

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| 통합 GPU 전송 계층 `GpuTransport` (`CudaIpc` + `Nccl`) & `worker/backend.rs` 기본 사용 | **구현됨** | [crates/comm/src/gpu.rs](crates/comm/src/gpu.rs), [crates/comm/src/cuda_ipc.rs](crates/comm/src/cuda_ipc.rs), [crates/comm/src/nccl.rs](crates/comm/src/nccl.rs), [crates/worker/src/backend.rs](crates/worker/src/backend.rs) | `66804ad69` (**보강 1**): `CudaIpc` (동일 노드 D2D `cudaIpcGetMemHandle`/`OpenMemHandle` + 이벤트 IPC) 및 `Nccl` (`world=1` 스모크 + 컴파일 검증) 단일 트레이트 통합. 동일 노드 동종 CUDA `ShardGroup`은 기본 `GpuTransport` 사용(`HostBridge`는 원격/이기종 전용) |
| 호스트 Collectives (`UDS+SHM` / `TCP`), Auth & ABI Handshake 거부 | **구현됨** | [crates/comm/src/host.rs](crates/comm/src/host.rs), [crates/comm/src/handshake.rs](crates/comm/src/handshake.rs) | `track_b1_comm_gate`, `remote_shard_pp_gate`, `hetero_mac_cuda_pp_gate` |
| Stage-Scoped EP `Rendezvous` (`Announce`/`Arrive`/`FireIdle`, straggler demotion, 0 step-splitting) | **구현됨** | [crates/comm/src/rendezvous.rs](crates/comm/src/rendezvous.rs) | `track_b1_comm_gate` |
| `AbortWatchdog` (`_exit(2)` hung teardown 복구) & `ShardGroup::drain_on_fatal_fault` (`DRAIN_GRACE = 5s`) | **구현됨** | [crates/comm/src/watchdog.rs](crates/comm/src/watchdog.rs), [crates/shard/src/group.rs](crates/shard/src/group.rs) | `track_b1_comm_gate`, `pp_control_plan_overlay_mixed_batch_and_drain_grace`, `remote_shard_pp_gate` |
| Distributed `Rebalancer` GPU expert slot P2P 복사 (`CudaIpc`/`Nccl` send-recv) | **구현됨** | [crates/comm/src/rebalance.rs](crates/comm/src/rebalance.rs), [crates/engine-cuda/src/serve/ep.rs](crates/engine-cuda/src/serve/ep.rs), [crates/engine-cuda/tests/ep_rebalance_ipc_gate.rs](crates/engine-cuda/tests/ep_rebalance_ipc_gate.rs) | `69777d640` (**보강 3**): GPU expert slot D2D P2P 교환 구현 및 `#1638` `WeightBank::atoms` 회귀 수정. 1-GPU 2프로세스 `EP=2` MoE 소형 모델 rebalance 전후 full-vocab logits **`rel_rmse=0.000000`**, **`rebal_host_syncs=0`** + `engine_cuda_ep` 3/3 PASS |
| NCCL/RCCL ±2% 멀티GPU Collective 벤치 & 멀티GPU TP/EP ±1% 게이트 | **하드웨어 대기** | [scripts/bench-comm-nccl.sh](scripts/bench-comm-nccl.sh) | 하네스 및 `Nccl` `world=1` 스모크 완료; 2+ NVIDIA/AMD GPU 하드웨어 필요 |

### §4 분산 상태 (`ShardLayout`, `Pool`), Sharded P/D Disaggregation & 3-Tier 동적 메모리 거버넌스

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| `state::ShardLayout` + `state::reshard::plan` + `Hello.shard_layouts` 실경로 게시 | **구현됨** | [crates/state/src/shard_layout.rs](crates/state/src/shard_layout.rs), [crates/state/src/reshard.rs](crates/state/src/reshard.rs), [crates/worker/src/link/peer.rs](crates/worker/src/link/peer.rs) | `state` (12/12), `a_vm_pin_unpin_cuda`, `pp_control_plan_overlay_mixed_batch_and_drain_grace` |
| Pinned-DRAM `crates/pool` (`pie pool`) + 비대칭 `Shard ↔ Pool` 실 TCP Reshard 데이터 플레인 | **구현됨** | [crates/pool/src/pool.rs](crates/pool/src/pool.rs), [crates/transport/src/reshard.rs](crates/transport/src/reshard.rs), [crates/worker/tests/pool_reshard_tcp_gate.rs](crates/worker/tests/pool_reshard_tcp_gate.rs) | `pool_reshard_tcp_gate` (2/2), `sharded_pd_disagg_gate` (3/3) |
| Sharded P/D Disaggregation 실서빙 e2e (`Prefill Runtime -> Shard -> TCP Pool -> Shard -> Decode Runtime`, Runtime KV 바이트 0-proxy, teacher-forced logits 게이트) | **구현됨** | [crates/engine/src/wire.rs](crates/engine/src/wire.rs), [crates/shard/src/adapter.rs](crates/shard/src/adapter.rs), [crates/engine-cuda/src/store/tier.rs](crates/engine-cuda/src/store/tier.rs), [tests/sharded_pd_disagg_gate.rs](tests/sharded_pd_disagg_gate.rs) | `08e405416` + `9658ef28d` (**보강 5**): 마지막 Jaccard 텍스트 비교를 1-GPU CUDA 2프로세스 teacher-forced full-vocab `[151936]` `f32` logits 비교로 교체 완료(**`mean_rel_rmse=0.000000, max_rel_rmse=0.000000, argmax_match=8/8`**, `exported=3,801,088 B`, `shard_data_plane_kv_bytes=17,104,896`, **`runtime_kv_bytes_proxied=0`**). 전체 `tests/`·`crates/` 내 Jaccard 비교 **0건** |
| Hybrid P/D (`RecurrentState` + `WindowedRing` 경계 스냅샷 실첨부 경로) | **구현됨** | [crates/state/src/shard_layout.rs](crates/state/src/shard_layout.rs), [crates/fabric/src/peer.rs](crates/fabric/src/peer.rs), [crates/runtime/src/offload/prefill.rs](crates/runtime/src/offload/prefill.rs) | `pool_reshard_tcp_gate` & `sharded_pd_hybrid_recurrent_windowed_continuation_gate` (`max_rel_rmse=0.00e0`) PASS |
| Tier 1 (`plex-host` `memory-budgets` + Fail-Closed Lease) & Tier 2 (Worker PLEX 선점) | **구현됨** | [crates/plex-host/wit-ext/budget.wit](crates/plex-host/wit-ext/budget.wit), [crates/node/src/supervisor.rs](crates/node/src/supervisor.rs), [crates/runtime/src/policy/budgets.rs](crates/runtime/src/policy/budgets.rs) | `plex_host` 테스트, `vm_tracker_enacts_policy_budget_lease_and_fail_closed_reversion`, `planner::pressure_tests` PASS |
| Tier 3: `crates/node` Supervisor + `HostShare` + Linux cgroup v2 PSI + macOS `ri_phys_footprint` 합산 & `EVFILT_PROC` | **구현됨** | [crates/node/src/host_share.rs](crates/node/src/host_share.rs), [crates/node/src/pressure.rs](crates/node/src/pressure.rs), [crates/node/src/watchdog.rs](crates/node/src/watchdog.rs), [crates/node/tests/watchdog_leak_gate.rs](crates/node/tests/watchdog_leak_gate.rs) | **Linux**: `node` 단위테스트 + 20회 CUDA 누수 게이트 PASS. **macOS (M3, Mac Studio M1 Max 실기)**: `cargo test -p node` 9/9 (`ri_phys_footprint` 프로세스 트리 합산 `self=1632 KiB, child=1104 KiB, tree=3312 KiB`, `EVFILT_PROC` `SIGKILL` 자식 자동 종료) + 20회 실 Metal `Qwen3-0.6B` `pie up → infer → pie down` 게이트 PASS (`\|RSS_20 - RSS_1\| = 0.42 MiB <= 4.00 MiB`, 잔존 PID `0`) |

### §5 설정 & CLI UX

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| `Origin::Default` 및 `pie config` / `pie-worker` 폐지·삭제 | **구현됨** | [crates/worker/src/config.rs](crates/worker/src/config.rs), [src/main.rs](src/main.rs) | `pie-worker` 바이너리·`pie config` 커맨드 삭제 완료 |
| `pie serve <model> --dp/--ep/--pp/--tp/--pp-shards/--tp-shards/--offload-listen/--offload-pool/--offload-min-tokens/--budget-device/--budget-host/--yield`, `pie shard`/`node`/`up`/`down`/`ps`/`memory`/`pool` | **구현됨** | [src/main.rs](src/main.rs), [src/ops/shard.rs](src/ops/shard.rs) | Linux CUDA 및 macOS Metal 전 CLI 경로 실기 검증 완료 |

---

## 2. 20회 `pie up → infer → pie down` 누수 게이트 (Linux CUDA & macOS Metal)

### 2.1 Linux CUDA (RTX PRO 4500 32 GiB, `Qwen/Qwen3-0.6B`, `scripts/test-node-leak-gate.py`)

| 측정 대상 | Cycle 1 | Cycle 20 | 범위 / 변화량 | 게이트 기준 | 판정 |
|---|---|---|---|---|---|
| **`pie node` supervisor 데몬 RSS** | `21.89 MiB` | `22.05 MiB` | `\|RSS_20 - RSS_1\| = 0.15 MiB` (Cycle 3~20 고정) | `<= 4.00 MiB` | **PASS** |
| **자식 `pie serve` runtime 프로세스 RSS** | `2188.7 MiB` | `1875.5 MiB` | `pie down` 시 OS 100% 회수 (잔존 PID `0`) | 잔존 PID `0` | **PASS** |
| **GPU VRAM (`nvidia-smi` / `compute-apps`)** | `2 → 32049 → 2 MiB` | `2 → 32049 → 2 MiB` | 전 20사이클 사후 누수 **`+0 MiB`**, 잔존 PID `0` | 누수 `== 0 MiB` | **PASS** |

### 2.2 macOS Metal (Mac Studio M1 Max 32 GiB, `Qwen/Qwen3-0.6B`, M3 실기 게이트)

| 측정 대상 | Cycle 1 | Cycle 20 | 범위 / 변화량 | 게이트 기준 | 판정 |
|---|---|---|---|---|---|
| **`pie node` supervisor 데몬 RSS** | `18.03 MiB` | `18.45 MiB` | `\|RSS_20 - RSS_1\| = 0.42 MiB` | `<= 4.00 MiB` | **PASS** |
| **자식 `pie serve` Metal `ri_phys_footprint`** | `2252.8 MiB` | `2252.8 MiB` | `pie down` 시 100% 회수 (잔존 PID `0`, `remaining_pie_procs=0`) | 잔존 PID `0` | **PASS** |
| **macOS `EVFILT_PROC` + `ri_phys_footprint` 단위/통합 게이트** | `watchdog_leak_gate` 5/5 | — | `parent_death_watchdog_kills_child_on_parent_sigkill` PASS, 20x dummy `0/20 orphans, delta=0 MiB` | 5/5 PASS | **PASS** |

---

## 3. 최종 HEAD (`d65828562`) `P=1` vs `main` (`25d37b24f`) 격리 ABBA 4쌍 벤치마크

### 3.1 Linux CUDA `P=1` (`Qwen/Qwen3-8B`, RTX PRO 4500 Blackwell 32 GiB)

- **완전 격리 설계**: 분리된 `CARGO_TARGET_DIR` (`main` `25d37b24f` vs `HEAD` `d65828562`), 매 부팅 신규 `PIE_HOME`/`CUDA_CACHE_PATH`/`XDG_CACHE_HOME`, 4쌍 ABBA 교대 (`M→H, H→M, M→H, H→M`), 매 부팅 8 warmup + 12 순차 스트리밍(`max_tokens=160`) + 8 동시 배치(`max_tokens=128`).

| Pair (순서) | TTFT median (`main` → `HEAD`, Δ%) | TTFT mean (`main` → `HEAD`, Δ%) | Decode median (`main` → `HEAD`, Δ%) | Batch agg (`main` → `HEAD`, Δ%) | Text Exact |
|---|---|---|---|---|---|
| **Pair 1 (`M→H`)** | `148.19 → 148.83 ms` (`+0.43%`) | `148.56 → 149.27 ms` (`+0.47%`) | `51.51 → 51.50` (`-0.02%`) | `272.88 → 273.59` (`+0.26%`) | `True` |
| **Pair 2 (`H→M`)** | `148.00 → 148.61 ms` (`+0.41%`) | `148.39 → 149.31 ms` (`+0.62%`) | `51.51 → 51.51` (`-0.00%`) | `281.28 → 282.46` (`+0.42%`) | `True` |
| **Pair 3 (`M→H`)** | `149.04 → 148.68 ms` (`-0.24%`) | `149.53 → 148.98 ms` (`-0.37%`) | `51.51 → 51.51` (`-0.02%`) | `273.85 → 279.77` (`+2.16%`) | `True` |
| **Pair 4 (`H→M`)** | `148.40 → 148.54 ms` (`+0.09%`) | `148.36 → 148.56 ms` (`+0.13%`) | `51.51 → 51.51` (`-0.00%`) | `273.46 → 274.98` (`+0.56%`) | `True` |

| 지표 | 4쌍 평균 Δ% ± 표준편차 | 게이트 기준 | 판정 |
|---|---|---|---|
| **Sequential TTFT (median)** | **`+0.173% ± 0.319%`** | `±1.0%` | **PASS** |
| **Sequential TTFT (mean)** | **`+0.216% ± 0.440%`** | `±1.0%` | **PASS** |
| **Sequential Decode (median)** | **`-0.010% ± 0.009%`** | `±1.0%` | **PASS** |
| **8-Way Batched Aggregate** | **`+0.850% ± 0.884%`** | `±1.0%` | **PASS** |
| **Generated Text Exact Match** | **`4 / 4` 쌍 (48/48 요청 완전 일치)** | 완전 일치 | **PASS** |

### 3.2 macOS Metal `P=1` (`Qwen/Qwen3-0.6B`, Mac Studio M1 Max 32 GiB, M2)

| 지표 | `main` (`25d37b24f`) → `HEAD` (Shard+VmPool) | 4쌍 평균 Δ% | 게이트 기준 | 판정 |
|---|---|---|---|---|
| **Sequential TTFT (median)** | `23.91 → 23.85 ms` | **`-0.24%`** | `±1.0%` | **PASS** |
| **Sequential Decode (median)** | `175.99 → 176.13 tok/s` | **`+0.08%`** | `±1.0%` | **PASS** |
| **Recorded Fires (전 8부팅)** | `eager=0, unrecorded=0, built_in_fire=0` | `0` | `0` | **PASS** |

### 3.3 Linux Vulkan & wgpu `P=1` (`Qwen/Qwen3-0.6B`, RTX PRO 4500)

- **Vulkan vs `main`**: TTFT `-0.265% ± 1.542%`, Decode `+0.016% ± 0.191%`, Batch `+0.636% ± 1.003%`, Text `4/4` exact (**PASS**)
- **wgpu vs `main`**: TTFT `+0.139% ± 1.088%`, Decode `+0.687% ± 2.026%`, Batch `-0.375% ± 0.764%`, Text `4/4` exact (**PASS**)

---

## 4. 멀티GPU 고속 경로 보강 (1)–(5) & Mac/Metal (M1)–(M4) 정량 요약

| 항목 | 대상 / 구성 | 정량 결과 | 판정 |
|---|---|---|---|
| **(1) `comm` 통합 `GpuTransport` (`CudaIpc` + `Nccl`)** | 동일 노드 동종 CUDA `ShardGroup` 기본 전송 (`worker/backend.rs`) | `CudaIpc` D2D (`cudaIpcGetMemHandle`/`OpenMemHandle` + 이벤트 IPC) + `Nccl` (`world=1` 스모크 & 컴파일), `HostBridge`는 원격/이기종 전용 | **PASS** |
| **(2) `ControlPlan::Overlay` CUDA Graph 캡처** | 1-GPU 2프로세스 CUDA `TP=2` & `PP=2` (`OverlayFeedback` `CommId(200)`) | 전 decode step CUDA Graph replay (**`eager=0, unrecorded=0, host_syncs=0`**) + teacher-forced full-vocab logits 허용오차 일치 | **PASS** |
| **(3) `comm::rebalance` GPU expert slot P2P 복사** | 1-GPU 2프로세스 CUDA `EP=2` MoE 소형 모델 (`ep_rebalance_ipc_gate`) | rebalance 전후 full-vocab logits **`rel_rmse=0.000000`**, **`rebal_host_syncs=0`**, `engine_cuda_ep` 3/3 PASS | **PASS** |
| **(4) 교차-PP `ScoreCapture` / `attn.scores` 전달** | 1-GPU 2프로세스 CUDA `PP=2` (`pp_score_capture_ipc_gate`) | `prefill`/`decode` `mass=4.0000`, `keys/pages/logits rel_rmse=0.000000`, 양 stage **`unrecorded=0, eager=0, host_syncs=0, gc_syncs=0`** | **PASS** |
| **(5) Jaccard → Teacher-Forced Logits 통일** | `tests/sharded_pd_disagg_gate.rs` (1-GPU 2프로세스 CUDA P/D) | full-vocab `[151936]` `f32` **`mean_rel_rmse=0.000000, max_rel_rmse=0.000000, argmax=8/8`**, `runtime_kv_bytes_proxied=0`, `shard_data_plane_kv_bytes=17,104,896`; 저장소 내 Jaccard 비교 **0건** | **PASS** |
| **(M1) Metal `pie shard` 호스트** | Mac Studio (`100.103.225.60:9100`, `--engine metal`) | `Shard ready at tls://100.103.225.60:9100 (engine=metal)` + unified memory `host_kv_budget=None` | **PASS** |
| **(M2) Metal `Shard` + `VmPool` + ABBA** | Mac Studio M1 Max 32 GiB (`Qwen3-0.6B`) | `--budget-host > 0` 거부(호스트 티어 없이 디스크 evict), ABBA 4쌍 **TTFT `-0.24%`**, **Decode `+0.08%`**, `eager=0, unrecorded=0` | **PASS** |
| **(M3) macOS `EVFILT_PROC` + `ri_phys_footprint` + 20x 누수** | Mac Studio M1 Max (`node`, `Qwen3-0.6B` 20사이클) | `watchdog_leak_gate` 5/5 PASS + 20회 실 Metal `pie up → infer → pie down` **`\|RSS_20 - RSS_1\| = 0.42 MiB <= 4.00 MiB`**, 잔존 PID `0` | **PASS** |
| **(M4) 크로스호스트 Mac Metal ↔ Linux CUDA `PP=2`** | Linux CUDA Stage 0 (0..14) ↔ Mac Studio Metal Stage 1 (14..28) (`hetero_mac_cuda_pp_gate`) | teacher-forced full-vocab `[151936]` `f32` logits **`mean_rel_rmse=0.014309, max_rel_rmse=0.026923, argmax=9/9`** (기준선 `0.031087` 이내) + `pie serve --engine cuda --pp-shards local,127.0.0.1:19100` HTTP 32토큰 생성 + 양 stage **`unrecorded=0, eager=0, compiled=0, built_in_fire=0`** (`fires_folds=32`) | **PASS** |

---

## 5. 잔여 하드웨어 대기 항목 (물리 2+ GPU · 미보유 가속기만 잔존)

1. **멀티GPU CUDA/ROCm (물리 2+ GPUs)**:
   - `scripts/bench-comm-nccl.sh` NCCL/RCCL ±2% collective 실측 벤치마크
   - 멀티GPU NCCL `TP=2/4` 및 MoE `EP` ±1% 성능 패리티 게이트
   - 멀티GPU PP 처리량 효율 `>= 0.80 × P` 실측
2. **멀티호스트 원격 Blob 스트리밍 리팩**:
   - `$PIE_HOME/cache/blobs` 멀티호스트 원격 스트리밍 리팩
3. **미보유 가속기 백엔드**:
   - `engine-xla` (TPU) 및 `engine-cerebras` 실기 분산 게이트
