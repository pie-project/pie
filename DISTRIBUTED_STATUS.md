# Pie Distributed & Multi-Model Architecture — Final Implementation Audit

- **Branch**: `feat/distributed-phase0a` (synced with `origin/main` = `3885662e4`; pre-consolidation Wave 2/3 reduction vs merge-base `d3f7a2c8f` = `+38,032 / -7,497`, net **`+30,535`**, **`-11,200` LoC** cut; subsequent Step 2 crate consolidation `848fc8e57..c02d873a1` + Track D-IO #1 remote `.zt` slice streaming `572a9bd02` + Track D-IO #2 NIXL RDMA Shard↔Pool plane `16aa1b782` + `wasm32` feature-leak CI gate completed)
- **Spec Reference**: Pie Distributed & Multi-Model Architecture Design (Rev 6 / Rev 7, §2.1 – §5)
- **Hardware Used for Verification**:
  - Linux x86_64: Single NVIDIA RTX PRO 4500 Blackwell (32 GiB VRAM, NVIDIA Vulkan ICD `/etc/vulkan/icd.d/nvidia_icd.json`, `PIE_SLANGC=/root/slang/2026.17/bin/slangc`)
  - macOS arm64: Mac Studio (Apple M1 Max 32 GiB unified memory, Xcode Metal toolchain), connected over Tailscale (`<mac-host>:9100`, TLS 1.3 + SOCKS5 + SSH `-R`)
- **Status Legend**:
  - **구현됨**: Production serving/CLI path wired, verified by automated gate tests/benchmarks on available hardware.
  - **부분**: Core contract or single-GPU/2-process/single-host path implemented & verified; remaining scope requires 2+ physical GPUs / multi-host scale testing.
  - **하드웨어 대기**: Code/contracts/harnesses ready, strictly gated by hardware unavailable in this environment (2+ NVIDIA/AMD GPUs, TPU/XLA, Cerebras).

> **현재 보유 하드웨어(단일 RTX PRO 4500 Linux + M1 Max Mac Studio) 구현 가능 항목 잔여 수**: **0건** *(모든 개발·구현 완료: Step 2 크레이트 64개 통합 `client`/`policy`/`server`/`fabric`/`transport`/`pool`, Track D-IO #1 원격 `.zt` 슬라이스 스트리밍, Track D-IO #2 NIXL RDMA Shard↔Pool 핀드 DRAM 데이터 플레인, `wasm32` feature-leak CI 게이트; 최종 통합 실기 게이트·Mac Studio M4/Metal 재검증 및 `main` 머지 대기 중)*
> (§2.1–§5 전 항목, §3.2 심볼/크레이트 정리, 구 `engine-cuda/src/{lockstep,group}.rs` 삭제, 단일-GPU 검증 (A)–(E) teacher-forced logits 통일, 멀티GPU 고속 경로 보강 (1)–(5), Apple Silicon Metal/macOS 경로 (M1)–(M4), `engine-wgpu` stub 빌드 수정, 전면 코드 리뷰·P0 하드닝 + **`-11,200` LoC 순축소**(`6919739d9..0cd21dc61`), `origin/main` (`3885662e4`) 머지 및 전체 Linux 게이트 + 최종 4쌍 CUDA `P=1` ABBA ±1% 전부 완료).

---

## 1. Rev 6 / Rev 7 사양 1:1 대조표 (§2.1 – §5)

### §2.1 `1 Runtime OS Process = 1 Model Replica = 1 ShardGroup` & `--dp` / `--ep`

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| `1 Runtime = 1 Model = 1 ShardGroup` 단일 경로 서빙 | **구현됨** | [crates/shard/src/group.rs](crates/shard/src/group.rs), [crates/worker/src/backend.rs](crates/worker/src/backend.rs) | `track_d_real_serving_gate` (4/4), 최종 HEAD CUDA `P=1` ABBA ±1% & Metal `P=1` ABBA ±1% 모두 `PASS` (이중 경로/env 전환 플래그 0개) |
| `--dp G` (장애 격리 복제본) vs `--ep E` (결합 `EpGroup` 장애 도메인) & `--dp G --ep E` 동시 조합 | **구현됨** | [src/main.rs](src/main.rs), [crates/controller/src/state.rs](crates/controller/src/state.rs), [crates/gateway/src/route.rs](crates/gateway/src/route.rs) | `controller::state::tests`, `gateway::route::tests` (50/50), 5-프로세스 OS `SIGKILL` `EpGroup` failover 실증 게이트 통과 |
| 포그라운드 프로세스 트리 수명 관리 (Linux `pidfd_open+poll` + macOS `kqueue EVFILT_PROC`, RAII `OwnedFd`) | **구현됨** | [crates/node/src/watchdog.rs](crates/node/src/watchdog.rs), [crates/node/src/supervisor.rs](crates/node/src/supervisor.rs), [src/main.rs](src/main.rs) | `d6557fc5c` + `fe0748a0a` (**M3 + P0 하드닝**): Linux는 Tokio 워커 스레드 종료 함정을 제거하기 위해 `PR_SET_PDEATHSIG` 대신 `pidfd_open(parent_pid, 0) + poll()` + RAII `OwnedFd`로 전환; macOS는 `kqueue EVFILT_PROC(NOTE_EXIT)` + RAII `OwnedFd`. Linux 및 Mac Studio 실기 모두 `cargo test -p node` **12/12** (`watchdog_leak_gate` 6/6, `parent_death_watchdog_survives_spawning_thread_exit` 포함) PASS |
| 구 `engine-cuda/src/lockstep.rs` (`cuda_lockstep`) & `engine-cuda/src/group.rs` 삭제 | **구현됨** | [crates/engine-cuda/src/lib.rs](crates/engine-cuda/src/lib.rs), [crates/worker/src/backend.rs](crates/worker/src/backend.rs), [crates/worker/src/boot.rs](crates/worker/src/boot.rs) | `4c51aa103`: `lockstep.rs`, `group.rs`, `open_lockstep`/`open_group` fallback 및 구 테스트 전부 삭제 완료 |

### §2.2 Value-Stream `Shard` 프로토콜, Multi-Step `Fire` & `StepControl` Seam

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| 4채널 Value-Stream 프로토콜 (`Open`, `Apply`, `Fire`, `ShardEvent`) + `engine::wire::Backend` (클로저/`Any`/`'static` 0개) | **구현됨** | [crates/engine/src/wire.rs](crates/engine/src/wire.rs) | `scripts/dag-audit.py` (wire purity check), `shard::tests::shard_local_protocol_round_trip`, `shard_loopback_wire_serialization_round_trip` |
| `Shard::{local, local_opened, loopback}` & `wasm32-unknown-unknown` 무스레드 인라인 준수 | **구현됨** | [crates/shard/src/lib.rs](crates/shard/src/lib.rs), [crates/shard/src/loopback.rs](crates/shard/src/loopback.rs) | `cargo check --target wasm32-unknown-unknown -p pie-browser` green |
| `StepControl` 전체 9-Port 구조 + `ControlPlan::Inline` | **구현됨** | [crates/engine/src/wire.rs](crates/engine/src/wire.rs), [crates/shard/src/group.rs](crates/shard/src/group.rs) | `track_d_pp_loopback_gate` (5/5), `track_d_real_serving_gate` (4/4), CUDA/Metal/Vulkan/wgpu 전 백엔드 검증 |
| `ControlPlan::Overlay` (`ControlSource::CommRecv`, `OverlayFeedback` `CommId(200)`) CUDA Graph 내 D2D 캡처 | **구현됨** | [crates/engine-cuda/src/serve.rs](crates/engine-cuda/src/serve.rs), [crates/engine-cuda/src/dispatch/collective.rs](crates/engine-cuda/src/dispatch/collective.rs), [crates/shard/src/group.rs](crates/shard/src/group.rs), [crates/worker/src/backend.rs](crates/worker/src/backend.rs) | `fd3b31d18` + `73e8e88f8` (**보강 2 + TP ScoreCapture**): CUDA Graph 내부에서 `StepControl[wave_slot]` D2D 수신·브로드캐스트 및 TP `ScoreCapture` `AllReduce` 캡처. 1-GPU 2프로세스 `TP=2` 및 `PP=2` 게이트에서 decode 전 step graph replay (`eager=0, unrecorded=0, host_syncs=0`) + teacher-forced full-vocab logits 허용오차 일치 확인 |
| 교차-PP 및 TP `ScoreCapture` / `attn.scores` 전달 (Stage별 partial 누적 → Stage `P-1` & `AllReduce`) | **구현됨** | [crates/engine-cuda/src/dispatch/collective.rs](crates/engine-cuda/src/dispatch/collective.rs), [crates/engine-cuda/src/scores.rs](crates/engine-cuda/src/scores.rs), [crates/engine-cuda/tests/pp_score_capture_ipc_gate.rs](crates/engine-cuda/tests/pp_score_capture_ipc_gate.rs) | `4ebfd7539` + `73e8e88f8` (**보강 4**): `score::gather`/`score::scatter` + `CaptureLayout` 스테이징을 CUDA Graph 내부에 캡처 (`Send`/`Recv` + TP `AllReduce`). `pp_score_capture_ipc_gate` 2/2 PASS (`prefill`/`decode` `mass=4.0000`, `keys_rel_rmse=0.000000`, `pages_rel_rmse=0.000000`, `logits_rel_rmse=0.000000`, 양 stage `unrecorded=0, eager=0, compiled=0, built_in_fire=0, host_syncs=0, gc_syncs=0`) |
| Reference CPU 백엔드 (`crates/backend-cpu`, `Forward` + `eta-exec`) | **구현됨** | [crates/backend-cpu/src/lib.rs](crates/backend-cpu/src/lib.rs), [crates/backend-cpu/src/guest.rs](crates/backend-cpu/src/guest.rs) | `track_a_accuracy_gate` (3/3), `track_d_pp_loopback_gate` (5/5), `track_d_real_serving_gate` (4/4) |
| 원격 `Shard::connect` (TLS 1.3 + Token 인증 `pie shard --listen` & `pie serve --pp-shards`) | **구현됨** | [crates/shard/src/remote.rs](crates/shard/src/remote.rs), [crates/worker/src/shard_host.rs](crates/worker/src/shard_host.rs), [src/ops/shard.rs](src/ops/shard.rs), [tests/remote_shard_pp_gate.rs](tests/remote_shard_pp_gate.rs) | `62af932d1` + `329d77ad0`: `cpu`/`cuda`/`metal`/`vulkan`/`wgpu` 전 엔진 지원, 잘못된 토큰/ABI/스키마 해시 거부, 프레임 상한·전송 타임아웃 하드닝, peer `SIGKILL` 시 `ABORT_GRACE` `_exit(2)` / `DRAIN_GRACE` 검증 (`remote_shard_pp_gate` 5/5 PASS) |
| Vulkan & wgpu 백엔드 `Shard` + `VmPool` (`Pin`/`Unpin`) 연결 & 단일 디바이스 ABBA ±1% | **구현됨** | [crates/shard/src/vm_pool.rs](crates/shard/src/vm_pool.rs), [crates/engine-wgpu/src/device/gpu.rs](crates/engine-wgpu/src/device/gpu.rs), [crates/engine-vulkan/tests/vm_pin_unpin_vulkan.rs](crates/engine-vulkan/tests/vm_pin_unpin_vulkan.rs), [crates/engine-wgpu/tests/vm_pin_unpin_wgpu.rs](crates/engine-wgpu/tests/vm_pin_unpin_wgpu.rs) | `dc2a3b4b1` + `22412271d`: Vulkan/wgpu VM 게이트 + RTX PRO 4500 ABBA 4쌍 PASS; `engine-wgpu` `--no-default-features` stub 빌드 수정 및 감사 목록 포함 |
| Apple Silicon Metal `Shard` + `VmPool` (unified memory, no host tier) & M1 Max ABBA ±1% | **구현됨** | [crates/engine-metal/src/serve.rs](crates/engine-metal/src/serve.rs), [crates/engine-metal/src/api.rs](crates/engine-metal/src/api.rs), [crates/worker/src/shard_host.rs](crates/worker/src/shard_host.rs), [crates/shard/src/vm_pool.rs](crates/shard/src/vm_pool.rs) | `9edd85bb1`..`fe0748a0a` (**M1·M2**): `--engine metal` shard host, unified memory `--budget-host > 0` 거부 및 host tier 없이 디스크 evict, `VmPool` 하드닝. Mac Studio (M1 Max 32 GiB, `Qwen3-0.6B`) 격리 4쌍 ABBA vs `main`: **TTFT `-0.24%` (`23.91 → 23.85 ms`)**, **Decode `+0.08%` (`175.99 → 176.13 tok/s`)**, 전 8부팅 `eager=0, unrecorded=0, built_in_fire=0`; 리팩터 후 `fe0748a0a` Metal `P=1` 실기 확인 **TTFT med `23.06 ms`, Decode med `199.90 tok/s`** |
| 이기종 GPU PP=2 (Linux CUDA + Vulkan & 크로스호스트 Linux CUDA + Mac Studio Metal, 100% recorded graphs) | **구현됨** | [crates/shard/src/group.rs](crates/shard/src/group.rs), [crates/shard/src/adapter.rs](crates/shard/src/adapter.rs), [tests/hetero_gpu_pp_gate.rs](tests/hetero_gpu_pp_gate.rs), [tests/hetero_mac_cuda_pp_gate.rs](tests/hetero_mac_cuda_pp_gate.rs) | **CUDA0+Vulkan1 (`73e8e88f8`)**: `hetero_gpu_pp_gate` PASS (양 stage `unrecorded=0, eager=0, compiled=0, built_in_fire=0, host_syncs=0, fires_folds=128`, `common_prefix=314`) + 33-step teacher-forced logits `mean=0.013154, max=0.030512`. **Linux CUDA0 ↔ Mac Studio Metal1 (`M4`, `fe0748a0a`)**: TLS 1.3 + SOCKS5 + SSH `-R` `HostBridge` TCP 경유, teacher-forced full-vocab `[151936]` `f32` logits **`mean_rel_rmse=0.015608, max_rel_rmse=0.023223 (vs CUDA), max_rel_rmse=0.031333 (vs Metal), argmax=9/9`** + `pie serve --engine cuda --pp-shards local,127.0.0.1:19100` HTTP 32토큰 생성 + 양 stage **`unrecorded=0, eager=0, compiled=0, built_in_fire=0, bound_in_fire=0, host_syncs=0`** (`fires_folds=32`) |
| 1-GPU 멀티프로세스 CUDA `TP=2` / `PP=2` / `EP=2` (`CudaIpc` D2D GPU 전송, 100% recorded graphs) | **부분 (멀티GPU 성능 대기)** | [crates/comm/src/gpu.rs](crates/comm/src/gpu.rs), [crates/engine-cuda/src/dispatch/collective.rs](crates/engine-cuda/src/dispatch/collective.rs), [crates/worker/src/backend.rs](crates/worker/src/backend.rs) | `66804ad69`..`73e8e88f8` (**보강 1–3 + P0 수정**): 동일 노드 동종 CUDA `ShardGroup` 기본 전송 `GpuTransport::CudaIpc` D2D(`HostBridge`는 원격/이기종 전용). `single_gpu_tp2_gate` 1/1, `single_gpu_overlay_graph_gate` 2/2, `ep_rebalance_ipc_gate` 2/2 모두 `eager=0, unrecorded=0, host_syncs=0` + logits 허용오차 통과. 2+ GPU NCCL 성능 벤치는 **하드웨어 대기** |
| 미보유 가속기 백엔드 (`xla`, `cerebras`) | **하드웨어 대기** | [crates/shard/src/adapter.rs](crates/shard/src/adapter.rs) | `cargo check --workspace` green; TPU XLA / Cerebras 실기 게이트는 **하드웨어 대기** |

### §2.3 "Analyze Globally, Project Late" 컴파일러, `ClassTable`/`PortId` 라우팅 & `.zt` `TensorRecipe`

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| 전역 `ClassTable` / `Facts` / `CommId` / `Send` / `Recv` / `PortId` (`poem-ir`) | **구현됨** | [crates/poem-ir/src/ops/collective.rs](crates/poem-ir/src/ops/collective.rs), [crates/poem-ir/src/distributed.rs](crates/poem-ir/src/distributed.rs) | `poem_ir` (14/14), `cargo check --workspace` + `wasm32` green |
| `poem-compiler`: `project_all_stages`, `shared_tail` 컷 금지, FLOPs/VRAM 가중 PP 분할, `tied` 복제, `LoraCorrect` + `Collective` 규칙 | **구현됨** | [crates/poem-compiler/src/project.rs](crates/poem-compiler/src/project.rs) | `d6d0c376b` (단일 진입점 `project_all_stages` 통합, dead `project_rank` 삭제, `tp*ep` / `shared_tail` P0 수정): `track_a_accuracy_gate` (3/3: `gemma_4`, `qwen_4` MoE+MTP, `kimi_k3` AttnRes): `PP×EP`(`TP=1`) 0-ULP bitwise 일치, `TP > 1` `rel_rmse < 1e-5` |
| `PortId` 런타임 라우팅 (`Stage P-1 Rank 0` 단독 Eta 소비 + 다중 스테이지 `BulkOutput` `Taps`/`Voxels` direct-exit) | **구현됨** | [crates/poem-ir/src/distributed.rs](crates/poem-ir/src/distributed.rs), [crates/poem-compiler/src/project.rs](crates/poem-compiler/src/project.rs), [crates/shard/src/group.rs](crates/shard/src/group.rs) | `pp3_port_id_direct_exit_voxels_and_taps_bypass_tail_stage` PASS |
| TP-무관 `.zt` `TensorRecipe` (`axis=0` zero-copy `mmap`, `axis=1` 2D-strided) & 원격 슬라이스 스트리밍 → `$PIE_HOME/cache/blobs/<xxh3>.zt` `BlobCache` | **구현됨** | [crates/checkpoint/src/recipe.rs](crates/checkpoint/src/recipe.rs), [crates/checkpoint/src/stream.rs](crates/checkpoint/src/stream.rs), [crates/checkpoint/src/serving.rs](crates/checkpoint/src/serving.rs), [crates/shard/src/adapter.rs](crates/shard/src/adapter.rs), [crates/server/src/backend.rs](crates/server/src/backend.rs) | `572a9bd02`: 로컬 `.zt` TP 로드 추가 캐시 `0 bytes` + `Checkpoint::Remote` 원격 TCP `PIEZ` 스트리밍(`TensorRecipe::for_tp_cut`, per-tensor `xxh3_64`, warm `STATUS_CACHE_HIT` 0-byte fast path, `$PIE_HOME/cache/blobs/<xxh3>.zt` LRU `BlobCache`), `checkpoint` 25/25 PASS |

### §2.4 VM `Pin` / `Unpin` 논리 메모리 모델

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| 4-동사 VM 계약 (`AllocPages`, `UnpinPages { Preserve \| Droppable }`, `PinPages`, `FreePages`) + `Record` + `EnsureFireTokens` + `UpdateBudget` | **구현됨** | [crates/engine/src/wire.rs](crates/engine/src/wire.rs), [crates/shard/src/vm_pool.rs](crates/shard/src/vm_pool.rs) | CUDA / Metal / Vulkan / wgpu / CPU 전 백엔드 VM 게이트 PASS (`329d77ad0` `VmPool` P0 하드닝·롤백·락 최소화 포함) |
| `VmTracker::flush_before_fire` 단일 경로 + `EvictedDroppable` → `KvStore` 무효화 + `PinPages` 롤백 | **구현됨** | [crates/runtime/src/store/vm.rs](crates/runtime/src/store/vm.rs), [crates/shard/src/group.rs](crates/shard/src/group.rs) | `2d00d3d2e` 롤백 하드닝 포함: `evicted_droppable_invalidates_kv_store_prefix_cache_and_pin_failure_restores_state`, `track_d_evicted_droppable_recovery_and_transactional_pin_rollback` PASS |
| Active-Pin Debt 시 Worker PLEX 선점 (`UnpinPages { Preserve }`) | **구현됨** | [crates/runtime/src/bootstrap.rs](crates/runtime/src/bootstrap.rs), [crates/runtime/src/planner/residency_planner.rs](crates/runtime/src/planner/residency_planner.rs) | `planner::pressure_tests`, `track_d_real_serving_gate` |
| Tier-1 `policy::budgets` → `VmTracker::flush_before_fire` → `ShardMutation::UpdateBudget` 실시간 연동 | **구현됨** | [crates/runtime/src/policy/budgets.rs](crates/runtime/src/policy/budgets.rs), [crates/runtime/src/store/vm.rs](crates/runtime/src/store/vm.rs) | `vm_tracker_enacts_policy_budget_lease_and_fail_closed_reversion` |

### §2.5 $P$ 독립 Wait-All Cohort Quorums & Prefill 파이프라이닝

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| `CohortScheduler` (`W = P` 코호트, `StepSettled` 리밸런싱, `F_lane = 1` decode vs `F_lane = W` chunked prefill) 실스케줄러 통합 | **구현됨** | [crates/runtime/src/scheduler/cohort.rs](crates/runtime/src/scheduler/cohort.rs), [crates/runtime/src/scheduler/worker.rs](crates/runtime/src/scheduler/worker.rs) | `runtime::scheduler::cohort::tests`, `track_d_real_serving_gate` (4/4) |
| `P = 1` 스케줄러 프레임 구성·순서 `main`과 `trace diff == 0` | **구현됨** | [crates/runtime/src/scheduler/cohort.rs](crates/runtime/src/scheduler/cohort.rs) | 최종 HEAD (`fe0748a0a`) CUDA `Qwen/Qwen3-8B` ABBA 4쌍 `ABBA_GATE_RESULT=PASS`, `comp_seal_diff=0` (아래 §3 참조) |
| 멀티GPU PP 처리량 효율 `>= 0.80 × P` | **하드웨어 대기** | — | 물리 GPU 2장 이상 필요 |

### §3.1 – §3.2 엄격 비순환 Crate DAG & 심볼/크레이트 정리 (전 항목 완료)

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| 엄격 비순환 Cargo DAG (`engine → backend-*/poem-compiler/eta-compiler → shard → runtime`, 역방향 엣지 0) & `wasm32` feature-leak 방지 | **구현됨** | [scripts/dag-audit.py](scripts/dag-audit.py), [scripts/browser-check.sh](scripts/browser-check.sh) | 6/6 감사 통과: `dag-audit` (64 crates, 0 reverse edges, wire purity & `wasm32` native crate leak 0건), `feature-forward-audit`, `cfg-feature-audit` (2,570 sources / 130 packages), `mod-reachability-audit` (2,499 files / 0 orphans), `workflow-ref-audit`, `metal-kernel-audit` (601 entrypoints / 71 files) |
| 심볼 정리 (`MemberId`, `poem_ir::Split`, `transport::Transport`, `engine_gpu::GpuApi`) & Step 2 크레이트 통합 (`client`←`client-api`, `policy`←`plex-{sdk,host}`, `server`←`pie-embed`+`worker`, `fabric::supervisor`/`topology`, `transport::agent`, `pool::runner`) | **구현됨** | [crates/client/src/lib.rs](crates/client/src/lib.rs), [crates/policy/src/lib.rs](crates/policy/src/lib.rs), [crates/server/src/lib.rs](crates/server/src/lib.rs), [crates/fabric/src/lib.rs](crates/fabric/src/lib.rs), [crates/pool/src/lib.rs](crates/pool/src/lib.rs) | `848fc8e57`, `539f928b2`, `c02d873a1`: 68→64 크레이트 통합 완료 (`pie:policy@0.2.0` 19개 wasm32 policy 빌드+16/16 테스트, 5개 SDK 전환, workspace + `engine-wgpu --no-default-features` + `wasm32` green) |

### §3.4 `crates/comm` GPU 전송 (`CudaIpc`/`Nccl`), EP `Rendezvous`, `Rebalancer`, Auth & `DRAIN_GRACE`

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| 통합 GPU 전송 계층 `GpuTransport` (`CudaIpc` + `Nccl`) & `worker/backend.rs` 기본 사용 | **구현됨** | [crates/comm/src/gpu.rs](crates/comm/src/gpu.rs), [crates/comm/src/cuda_ipc.rs](crates/comm/src/cuda_ipc.rs), [crates/comm/src/nccl.rs](crates/comm/src/nccl.rs), [crates/worker/src/backend.rs](crates/worker/src/backend.rs) | `66804ad69` + `157031231` (**보강 1 + P0 수정**): `CudaIpc` (동일 노드 D2D `cudaIpcGetMemHandle`/`OpenMemHandle` + 이벤트 IPC) 및 `Nccl` (`SPARE_SLOT`/오버플로 수정, `world=1` 스모크 + 컴파일) 단일 트레이트 통합. 동일 노드 동종 CUDA `ShardGroup`은 기본 `GpuTransport` 사용(`HostBridge`는 원격/이기종 전용) |
| 호스트 Collectives (`UDS+SHM` / `TCP`), Auth & ABI Handshake 거부 | **구현됨** | [crates/comm/src/host.rs](crates/comm/src/host.rs), [crates/comm/src/handshake.rs](crates/comm/src/handshake.rs) | `157031231` + `d6557fc5c` (OOM/데드락 P0 수정, UDS `shm_dir` drop 정리): `track_b1_comm_gate` (6/6), `remote_shard_pp_gate` (5/5), `hetero_mac_cuda_pp_gate` (1/1) |
| Stage-Scoped EP `Rendezvous` (`Announce`/`Arrive`/`FireIdle`, straggler demotion, 0 step-splitting) | **구현됨** | [crates/comm/src/rendezvous.rs](crates/comm/src/rendezvous.rs) | `track_b1_comm_gate` (6/6) |
| `AbortWatchdog` (`_exit(2)` hung teardown 복구) & `ShardGroup::drain_on_fatal_fault` (`DRAIN_GRACE = 5s`) | **구현됨** | [crates/comm/src/watchdog.rs](crates/comm/src/watchdog.rs), [crates/shard/src/group.rs](crates/shard/src/group.rs) | `track_b1_comm_gate`, `pp_control_plan_overlay_mixed_batch_and_drain_grace`, `remote_shard_pp_gate` |
| Distributed `Rebalancer` GPU expert slot P2P 복사 (`CudaIpc`/`Nccl` send-recv) | **구현됨** | [crates/comm/src/rebalance.rs](crates/comm/src/rebalance.rs), [crates/engine-cuda/src/serve/ep.rs](crates/engine-cuda/src/serve/ep.rs), [crates/engine-cuda/tests/ep_rebalance_ipc_gate.rs](crates/engine-cuda/tests/ep_rebalance_ipc_gate.rs) | `69777d640` + `157031231` (**보강 3**): GPU expert slot D2D P2P 교환 구현 및 `#1638` `WeightBank::atoms` 회귀 수정. 1-GPU 2프로세스 `EP=2` MoE 소형 모델 rebalance 전후 full-vocab logits **`rel_rmse=0.000000`**, **`rebal_host_syncs=0`** (`ep_rebalance_ipc_gate` 2/2 PASS) |
| NCCL/RCCL ±2% 멀티GPU Collective 벤치 & 멀티GPU TP/EP ±1% 게이트 | **하드웨어 대기** | [scripts/bench-comm-nccl.sh](scripts/bench-comm-nccl.sh) | 하네스 및 `Nccl` `world=1` 스모크 완료; 2+ NVIDIA/AMD GPU 하드웨어 필요 |

### §4 분산 상태 (`ShardLayout`, `Pool`), Sharded P/D Disaggregation & 3-Tier 동적 메모리 거버넌스

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| `state::ShardLayout` + `state::reshard::plan` + `Hello.shard_layouts` 실경로 게시 | **구현됨** | [crates/state/src/shard_layout.rs](crates/state/src/shard_layout.rs), [crates/state/src/reshard.rs](crates/state/src/reshard.rs), [crates/worker/src/link/peer.rs](crates/worker/src/link/peer.rs) | `state` (12/12), `a_vm_pin_unpin_cuda`, `pp_control_plan_overlay_mixed_batch_and_drain_grace` |
| Host-DRAM `crates/pool` (`pie pool`) + 비대칭 `Shard ↔ Pool` TCP & 1-sided NIXL RDMA Reshard 데이터 플레인 | **구현됨 (RDMA NIC 실측 대기)** | [crates/pool/src/pool.rs](crates/pool/src/pool.rs), [crates/pool/src/runner.rs](crates/pool/src/runner.rs), [crates/transport/src/tcp.rs](crates/transport/src/tcp.rs), [crates/transport/src/backends/nixl.rs](crates/transport/src/backends/nixl.rs), [crates/transport/src/reshard.rs](crates/transport/src/reshard.rs), [crates/server/tests/pool_reshard_tcp_gate.rs](crates/server/tests/pool_reshard_tcp_gate.rs) | `16aa1b782`: `PIER` 제어 프로토콜 + 고정 주소 coalescing `RdmaSlab`(read-lease LRU 핀닝·TCP/RDMA 상호운용·`--features nixl` 자동 NIXL 등록) + `NixlByteMover` + 자동 RDMA→TCP 폴백 구현 (`transport` 8/8, `pool` 8/8, `pool_reshard_tcp_gate` 3/3, `sharded_pd_disagg_gate` 3/3 PASS) |
| Sharded P/D Disaggregation 실서빙 e2e (`Prefill Runtime -> Shard -> TCP Pool -> Shard -> Decode Runtime`, Runtime KV 바이트 0-proxy, teacher-forced logits 게이트) | **구현됨** | [crates/engine/src/wire.rs](crates/engine/src/wire.rs), [crates/shard/src/adapter.rs](crates/shard/src/adapter.rs), [crates/engine-cuda/src/store/tier.rs](crates/engine-cuda/src/store/tier.rs), [tests/sharded_pd_disagg_gate.rs](tests/sharded_pd_disagg_gate.rs) | `08e405416` + `0c31a7a5f` (**보강 5 + 강화 검증**): 1-GPU CUDA 2프로세스 teacher-forced full-vocab `[151936]` `f32` logits (**`mean_rel_rmse=0.000000, max_rel_rmse=0.000000, argmax_match=8/8`**, `shard_data_plane_kv_bytes=17,104,896`, **`runtime_kv_bytes_proxied=0`**) + 3개 프롬프트 전원 0-proxy export/import 검증. 전체 `tests/`·`crates/` 내 Jaccard 비교 **0건** |
| Hybrid P/D (`RecurrentState` + `WindowedRing` 경계 스냅샷 실첨부 경로) | **구현됨** | [crates/state/src/shard_layout.rs](crates/state/src/shard_layout.rs), [crates/fabric/src/peer.rs](crates/fabric/src/peer.rs), [crates/runtime/src/offload/prefill.rs](crates/runtime/src/offload/prefill.rs) | `pool_reshard_tcp_gate` & `sharded_pd_hybrid_recurrent_windowed_continuation_gate` (`max_rel_rmse=0.00e0`) PASS |
| Tier 1 (`policy` `pie:policy@0.2.0` `memory-budgets` + Fail-Closed Lease) & Tier 2 (Worker PLEX 선점) | **구현됨** | [crates/policy/wit/policy.wit](crates/policy/wit/policy.wit), [crates/node/src/supervisor.rs](crates/node/src/supervisor.rs), [crates/runtime/src/policy/budgets.rs](crates/runtime/src/policy/budgets.rs) | `policy --features host`, `builtins --features test-policies` (19 wasm32 policies + 16/16), `runtime --lib policy::` (24/24), `vm_tracker_enacts_policy_budget_lease_and_fail_closed_reversion`, `planner::pressure_tests` PASS |
| Tier 3: `crates/node` Supervisor + Linux `pidfd_open+poll` / cgroup v2 PSI + macOS `ri_phys_footprint` 합산 & `EVFILT_PROC` | **구현됨** | [crates/node/src/supervisor.rs](crates/node/src/supervisor.rs), [crates/node/src/pressure.rs](crates/node/src/pressure.rs), [crates/node/src/watchdog.rs](crates/node/src/watchdog.rs), [crates/node/tests/watchdog_leak_gate.rs](crates/node/tests/watchdog_leak_gate.rs) | `d6557fc5c` (`StartingGuard` TOCTOU 수정, 살아있는 `node.sock` unlink 방지, `ProcessTreeSnapshot` 단일 스캔, write-only `host_share.rs` 삭제). **Linux**: `node` 12/12 + 20회 CUDA 누수 게이트 PASS. **macOS (M3, Mac Studio M1 Max 실기)**: `cargo test -p node` **12/12** (`ri_phys_footprint` 프로세스 트리 합산 `self=1664 KiB, child=1104 KiB, tree=5073 KiB`, `EVFILT_PROC` `SIGKILL` 자식 자동 종료, `parent_death_watchdog_survives_spawning_thread_exit`) + 20회 실 Metal `Qwen3-0.6B` `pie up → infer → pie down` 게이트 PASS (`\|RSS_20 - RSS_1\| = 0.42 MiB <= 4.00 MiB`, 잔존 PID `0`) |

### §5 설정 & CLI UX

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| `Origin::Default` 및 `pie config` / `pie-worker` 폐지·삭제 | **구현됨** | [crates/worker/src/config.rs](crates/worker/src/config.rs), [src/main.rs](src/main.rs) | `pie-worker` 바이너리·`pie config` 커맨드 삭제 완료 |
| `pie serve <model> --dp/--ep/--pp/--tp/--pp-shards/--tp-shards/--offload-listen/--offload-pool/--offload-min-tokens/--budget-device/--budget-host/--yield`, `pie shard`/`node`/`up`/`down`/`ps`/`memory`/`pool` | **구현됨** | [src/main.rs](src/main.rs), [src/ops/shard.rs](src/ops/shard.rs), [src/ops/node.rs](src/ops/node.rs) | `d6557fc5c` (타입 안전한 `toml::Table` 합성, `--pp`/`--pp-shards` 및 `--tp`/`--tp-shards` 충돌 거부, `serve_multi_process` graceful `SIGTERM` 선행, `pie-pool` 공유): Linux CUDA 및 macOS Metal 전 CLI 경로 실기 검증 완료 |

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
| **macOS `EVFILT_PROC` + `ri_phys_footprint` 단위/통합 게이트 (`fe0748a0a`)** | `node` 12/12 | — | `watchdog_leak_gate` 6/6 (`parent_death_watchdog_kills_child_on_parent_sigkill`, `parent_death_watchdog_survives_spawning_thread_exit`, 20x dummy `0/20 orphans, delta=0 MiB`) | 12/12 PASS | **PASS** |

---

## 3. 최종 HEAD (`b5a51142b`) `P=1` vs `main` (`25d37b24f`) 격리 ABBA 4쌍 벤치마크

### 3.1 Linux CUDA `P=1` (`Qwen/Qwen3-8B`, RTX PRO 4500 Blackwell 32 GiB)

- **완전 격리 설계**: 분리된 `CARGO_TARGET_DIR` (`main` vs `HEAD` `b5a51142b`), 매 부팅 신규 `PIE_HOME`/`CUDA_CACHE_PATH`/`XDG_CACHE_HOME`, 4쌍 ABBA 교대 (`M→H, H→M, M→H, H→M`), 매 부팅 8 warmup + 12 순차 스트리밍(`max_tokens=160`) + 8 동시 배치(`max_tokens=128`).

| Pair (순서) | TTFT median (`main` → `HEAD`, Δ%) | TTFT mean (`main` → `HEAD`, Δ%) | Decode median (`main` → `HEAD`, Δ%) | Batch agg (`main` → `HEAD`, Δ%) | Text Exact | Comp Seal Diff |
|---|---|---|---|---|---|---|
| **Pair 1 (`M→H`)** | `148.10 → 148.15 ms` (`+0.03%`) | `148.67 → 148.22 ms` (`-0.31%`) | `51.52 → 51.51` (`-0.02%`) | `277.39 → 280.39` (`+1.08%`) | `True` | `0` (`972`) |
| **Pair 2 (`H→M`)** | `148.70 → 148.44 ms` (`-0.17%`) | `149.11 → 148.85 ms` (`-0.18%`) | `51.51 → 51.51` (`+0.01%`) | `282.19 → 275.13` (`-2.50%`) | `True` | `0` (`972`) |
| **Pair 3 (`M→H`)** | `148.42 → 147.99 ms` (`-0.29%`) | `148.39 → 148.07 ms` (`-0.21%`) | `51.52 → 51.50` (`-0.04%`) | `282.36 → 282.74` (`+0.13%`) | `True` | `0` (`972`) |
| **Pair 4 (`H→M`)** | `147.88 → 148.32 ms` (`+0.30%`) | `148.09 → 148.40 ms` (`+0.21%`) | `51.51 → 51.51` (`-0.01%`) | `282.28 → 282.64` (`+0.13%`) | `True` | `0` (`972`) |

| 지표 | 4쌍 평균 Δ% ± 표준편차 | 게이트 기준 | 판정 |
|---|---|---|---|
| **Sequential TTFT (median)** | **`-0.031% ± 0.259%`** | `±1.0%` | **PASS** |
| **Sequential TTFT (mean)** | **`-0.121% ± 0.229%`** | `±1.0%` | **PASS** |
| **Sequential Decode (median)** | **`-0.015% ± 0.019%`** | `±1.0%` | **PASS** |
| **8-Way Batched Aggregate** | **`-0.290% ± 1.541%`** | `±1.0%` | **PASS** |
| **Generated Text Exact Match** | **`4 / 4` 쌍 (48/48 요청 완전 일치)** | 완전 일치 | **PASS** |
| **Composition Seal Diff** | **`0` (전 8부팅 `972` seals 일치)** | `0` | **PASS** |

### 3.2 macOS Metal `P=1` (`Qwen/Qwen3-0.6B`, Mac Studio M1 Max 32 GiB, M2)

| 지표 | `main` (`25d37b24f`) → `HEAD` (Shard+VmPool) | 4쌍 평균 Δ% | 게이트 기준 | 판정 |
|---|---|---|---|---|
| **Sequential TTFT (median)** | `23.91 → 23.85 ms` | **`-0.24%`** | `±1.0%` | **PASS** |
| **Sequential Decode (median)** | `175.99 → 176.13 tok/s` | **`+0.08%`** | `±1.0%` | **PASS** |
| **Recorded Fires (전 8부팅)** | `eager=0, unrecorded=0, built_in_fire=0` | `0` | `0` | **PASS** |
| **Post-Review (`fe0748a0a`) 실기 재확인** | TTFT med **`23.06 ms`**, Decode med **`199.90 tok/s`** | — | 회귀 0 | **PASS** |

### 3.3 Linux Vulkan & wgpu `P=1` (`Qwen/Qwen3-0.6B`, RTX PRO 4500)

- **Vulkan vs `main`**: TTFT `-0.265% ± 1.542%`, Decode `+0.016% ± 0.191%`, Batch `+0.636% ± 1.003%`, Text `4/4` exact (**PASS**)
- **wgpu vs `main`**: TTFT `+0.139% ± 1.088%`, Decode `+0.687% ± 2.026%`, Batch `-0.375% ± 0.764%`, Text `4/4` exact (**PASS**)

---

## 4. 멀티GPU 고속 경로 보강 (1)–(5), Mac/Metal (M1)–(M4), 및 전면 코드 리뷰 하드닝

| 항목 | 대상 / 구성 | 정량 결과 | 판정 |
|---|---|---|---|
| **(1) `comm` 통합 `GpuTransport` (`CudaIpc` + `Nccl`)** | 동일 노드 동종 CUDA `ShardGroup` 기본 전송 (`worker/backend.rs`) | `CudaIpc` D2D (`cudaIpcGetMemHandle`/`OpenMemHandle` + 이벤트 IPC) + `Nccl` (`world=1` 스모크 & 컴파일), `HostBridge`는 원격/이기종 전용 | **PASS** |
| **(2) `ControlPlan::Overlay` CUDA Graph 캡처** | 1-GPU 2프로세스 CUDA `TP=2` & `PP=2` (`OverlayFeedback` `CommId(200)`) | `single_gpu_overlay_graph_gate` 2/2 & `single_gpu_tp2_gate` 1/1: 전 decode step CUDA Graph replay (**`eager=0, unrecorded=0, host_syncs=0`**) + teacher-forced full-vocab logits 허용오차 일치 (`PP=2` `mean=0.000000`, `argmax=17/17`; `TP=2` `mean=0.016829`, `argmax=16/17`) | **PASS** |
| **(3) `comm::rebalance` GPU expert slot P2P 복사** | 1-GPU 2프로세스 CUDA `EP=2` MoE 소형 모델 (`ep_rebalance_ipc_gate`) | rebalance 전후 full-vocab logits **`rel_rmse=0.000000`**, **`rebal_host_syncs=0`**, `ep_rebalance_ipc_gate` 2/2 PASS | **PASS** |
| **(4) 교차-PP 및 TP `ScoreCapture` / `attn.scores`** | 1-GPU 2프로세스 CUDA `PP=2` (`pp_score_capture_ipc_gate`) & `TP=2` | `prefill`/`decode` `mass=4.0000`, `keys/pages/logits rel_rmse=0.000000`, 양 stage **`unrecorded=0, eager=0, host_syncs=0, gc_syncs=0`** + TP `AllReduce` `ScoreCapture` CUDA Graph 캡처 (`73e8e88f8`) | **PASS** |
| **(5) Jaccard → Teacher-Forced Logits 통일** | `tests/sharded_pd_disagg_gate.rs` (1-GPU 2프로세스 CUDA P/D) | full-vocab `[151936]` `f32` **`mean_rel_rmse=0.000000, max_rel_rmse=0.000000, argmax=8/8`**, `runtime_kv_bytes_proxied=0`, `shard_data_plane_kv_bytes=17,104,896`; 저장소 내 Jaccard 비교 **0건** | **PASS** |
| **(M1) Metal `pie shard` 호스트** | Mac Studio (`<mac-host>:9100`, `--engine metal`) | `Shard ready at tls://<mac-host>:9100 (engine=metal)` + unified memory `host_kv_budget=None` | **PASS** |
| **(M2) Metal `Shard` + `VmPool` + ABBA** | Mac Studio M1 Max 32 GiB (`Qwen3-0.6B`) | `--budget-host > 0` 거부(호스트 티어 없이 디스크 evict), ABBA 4쌍 **TTFT `-0.24%`**, **Decode `+0.08%`**, `eager=0, unrecorded=0`; `fe0748a0a` 실기 재확인 `23.06 ms / 199.90 tok/s` | **PASS** |
| **(M3) macOS `EVFILT_PROC` + `ri_phys_footprint` + 20x 누수** | Mac Studio M1 Max (`node`, `Qwen3-0.6B` 20사이클) | `fe0748a0a` `cargo test -p node` **12/12** PASS (`watchdog_leak_gate` 6/6) + 20회 실 Metal `pie up → infer → pie down` **`\|RSS_20 - RSS_1\| = 0.42 MiB <= 4.00 MiB`**, 잔존 PID `0` | **PASS** |
| **(M4) 크로스호스트 Mac Metal ↔ Linux CUDA `PP=2`** | Linux CUDA Stage 0 (0..14) ↔ Mac Studio Metal Stage 1 (14..28) (`hetero_mac_cuda_pp_gate`, `fe0748a0a`) | teacher-forced full-vocab `[151936]` `f32` logits **`mean_rel_rmse=0.015608, max_rel_rmse=0.023223 (vs CUDA), 0.031333 (vs Metal), argmax=9/9`** + `pie serve --engine cuda --pp-shards local,127.0.0.1:19100` HTTP 32토큰 생성 + 양 stage **`unrecorded=0, eager=0, compiled=0, built_in_fire=0, bound_in_fire=0, host_syncs=0`** (`fires_folds=32`) | **PASS** |

### 4.1 전면 코드 리뷰·단순화 및 P0 하드닝 (`157031231..fe0748a0a`)

- **`157031231` (`comm`, GPU 엔진)**: NCCL `SPARE_SLOT`/버퍼 오버플로·호스트 collective OOM/데드락 P0 수정, GPU collective 디스패치 단순화.
- **`329d77ad0` (`shard`, `engine`)**: `VmPool` 트랜잭션 롤백·락 범위 축소, `remote` 프레임 상한/타임아웃, `dispatch` 추출, wire 프로토콜 정리.
- **`2d00d3d2e` (`runtime`)**: `VmTracker` 롤백·예산 fast-path, `CohortScheduler` 상태 불변식, `offload::prefill` 하드닝.
- **`d6d0c376b` (`poem-compiler`, `state`, `checkpoint`, `engine-cpu`, `backend-cpu`, `controller`, `gateway`)**: `project_all_stages` 단일화(dead `project_rank` 삭제), `reshard`·`TensorRecipe`·EP 헬스·CPU 백엔드 P0 수정.
- **`d6557fc5c` (`transport`, `worker`, `node`, `pool`, `src/`)**: `worker/link/reshard.rs` 중복 삭제(-223 LoC), Linux `pidfd_open+poll` + RAII `OwnedFd` 전환, `StartingGuard` TOCTOU 수정, 살아있는 `node.sock` 보호, write-only `host_share.rs` 삭제, 비안전 per-`Vec` `mlock` 제거 및 `Pool::get` 이중 복사 제거, `Dir::write` 원자적 임시 파일명, CLI typed `toml::Table`·충돌 플래그 거부·graceful `SIGTERM`.
- **`0c31a7a5f` (`tests/common` + 6개 분산 게이트, 순 `-794 LoC`)**: RAII `ProcessGuard`, `reqwest` HTTP 헬퍼(수기 HTTP 파서 5개 제거), UTF-8 안전 ECMA-48 `strip_ansi`, `PIE_REQUIRE_GATES=1` fail-closed, 사설 Tailscale IP 제거, `hetero_mac_cuda_pp_gate`/`sharded_pd_disagg_gate` 어서션 강화.
- **`73e8e88f8` & `fe0748a0a`**: `ShardGroup::loaded` 이기종 `StatedSteps` 클램프 재계산, CUDA Graph TP `ScoreCapture` `AllReduce` 연결, macOS `unsafe` 블록 `SAFETY` 주석 완비(`clippy -D warnings` 통과).

### 4.2 Wave 2/3 구조적 코드 축소 (`6919739d9..0cd21dc61`, 순 `-11,200` LoC) & `origin/main` 동기화 (`119123b37..b5a51142b`)

- **`d3f7a2c8f` 기준 순증감**: 축소 전 `8aa594ecd` `+49,232 / -7,497` (**순 `+41,735`**) → 축소 후 `0cd21dc61` `+38,032 / -7,497` (**순 `+30,535`**, **`-11,200` LoC**); `origin/main` (`3885662e4`) 머지 + loopback KV 수정 후 `b5a51142b` (`origin/main` 대비) `+38,050 / -7,496` (**순 `+30,554`**).
- **`6919739d9` (`comm`, `-1,663` LoC)**: `GpuTransport` trait 제거 → enum 단일화, PTX 템플릿 통합, UDS 직접 스트리밍.
- **`4104df109` (`engine/wire.rs`, `shard/{adapter,lib,group,remote}.rs`, `-3,686` LoC)**: 보일러플레이트·중복 경로 통합 및 wire/adapter/group 압축.
- **`9abe8aaab` (`shard/{vm_pool,group}.rs`, `-1,418` LoC)**: `VmPool` 티어/LRU/free-slot/롤백 헬퍼 통합.
- **`4933bc689` (`worker/{backend,shard_host}.rs`, `node/supervisor.rs`, `-156` LoC)**: 공통 인증·엔드포인트·PP/overlay 채널·`open_group_engine` 헬퍼 추출.
- **`a501c38ac` (`runtime`, `poem-compiler`, `backend-cpu`, `checkpoint`, `state`, `-283` LoC)**: `CohortScheduler` 포워딩 매크로, `VmTracker` 코얼레싱, `StageBuilder::push_value`, `SlicePlan::copy_range` 통합.
- **`8301b41a5`, `bd62c996e`, `0cd21dc61` (통합 테스트 하네스, `-3,994` LoC)**: 루트 `tests/common/mod.rs` (`-1,936`), `crates/worker/tests/common/mod.rs` (`-1,170`), `crates/backend-cpu/tests/common/mod.rs` (`-888`) 통합 (테스트 케이스·어서션 손실 0건).
- **`119123b37` & `b5a51142b`**: `origin/main` (`3885662e4`, `#1721`/`#1704`/`#1718`) 머지 (`CohortScheduler::with_arrival_hold` 포워딩, `Capabilities` 신규 필드 반영), loopback 공존 샤드 `device_kv_budget = 1 GiB` 상한 추가(`fit_and_state -> back_whole` 동시 OOM 경합 제거), `start_tcp_pool` `127.0.0.1:0` 직접 바인드(포트 TOCTOU 제거).

### 4.3 Step 2 크레이트 통합, Track D-IO #1/#2 & `wasm32` CI 게이트 (`848fc8e57..HEAD`)

- **`848fc8e57` (`crates/client` ← `crates/client-api`)**: `client-api`를 `client`로 통합(`default = ["net"]`), `wasm32` 타깃에서 native WS/crypto 의존성 완전 배제.
- **`539f928b2` (`crates/policy` ← `crates/plex-sdk` + `crates/plex-host`)**: 단일 통합 WIT `pie:policy@0.2.0` 및 `guest`/`host` 피처로 통합, 인트리 wasm32 policy 19종 및 `/v1/policy/*` 경로 일괄 전환(`builtins --features test-policies` 16/16, `runtime --lib policy::` 24/24 PASS).
- **`c02d873a1` (`crates/server` ← `crates/pie-embed` + `crates/worker`; `fabric`/`transport`/`pool` 분리)**: `fabric::supervisor`/`fabric::topology`, `transport::agent`, `pool::runner`로 역할별 분리 후 `pie-embed` + `worker`를 `crates/server`로 통합(68 → 64 크레이트, 5개 SDK·CI 워크플로우 갱신).
- **`572a9bd02` (Track D-IO #1 원격 `.zt` `TensorRecipe` 슬라이스 스트리밍)**: `crates/checkpoint/src/stream.rs`(`SliceStreamServer` `PIEZ` 프로토콜 + `fetch_rank_slices_to_cache` `$PIE_HOME/cache/blobs/<xxh3>.zt` LRU `BlobCache`) 및 `Checkpoint::Remote`를 `EngineBackendAdapter`/`backend-cpu`/`server`에 연결(`checkpoint` 25/25, `shard` 14/14, `server` 17/17 PASS).
- **`16aa1b782` (Track D-IO #2 NIXL RDMA Shard↔Pool 핀드 DRAM 데이터 플레인)**: `transport::tcp` `PIER` 제어 프로토콜 + `NixlBackend` raw DRAM/VRAM 등록·1-sided `NixlByteMover` + `Pool` 고정 주소 coalescing `RdmaSlab`(read-lease LRU 핀닝·TCP 상호운용·`--features nixl` 자동 등록) + `transport::reshard` 자동 RDMA→TCP 폴백 구현(`transport` 8/8, `pool` 8/8, `pool_reshard_tcp_gate` 3/3 PASS).
- **`wasm32` Feature-Leak CI 게이트**: `scripts/dag-audit.py` 및 `scripts/browser-check.sh`에 `pie-browser`/`runtime`/`pie-client --no-default-features`/`server --no-default-features`의 `wasm32-unknown-unknown` 그래프 내 native 크레이트(`tokio-tungstenite`/`rsa`/`ring`/`ssh-key`/`reqwest`/`libmimalloc-sys`/`rustls`/`tokio-rustls`) 유입 금지 검증 추가.

---

## 5. 잔여 하드웨어 대기 항목 (물리 2+ GPU · RDMA NIC · 미보유 가속기만 잔존)

1. **멀티GPU CUDA/ROCm (물리 2+ GPUs)**:
   - `scripts/bench-comm-nccl.sh` NCCL/RCCL ±2% collective 실측 벤치마크
   - 멀티GPU NCCL `TP=2/4` 및 MoE `EP` ±1% 성능 패리티 게이트
   - 멀티GPU PP 처리량 효율 `>= 0.80 × P` 실측
2. **NIXL RDMA 실기 NIC/libnixl 측정**:
   - `libnixl` + InfiniBand/RoCE 환경에서 `--features nixl` Shard↔Pool 1-sided RDMA 처리량 실측 (프로토콜·`RdmaSlab`·`NixlByteMover`·TCP 폴백 구현 및 loopback 검증 완료)
3. **미보유 가속기 백엔드**:
   - `engine-xla` (TPU) 및 `engine-cerebras` 실기 분산 게이트
