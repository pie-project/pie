# Pie Distributed & Multi-Model Architecture — Final Implementation Audit

- **Branch**: `feat/distributed-phase0a` (audited at commit `426d92dd9`, base `main` = `25d37b24f`)
- **Spec Reference**: Pie Distributed & Multi-Model Architecture Design (Rev 6 / Rev 7, §2.1 – §5)
- **Hardware Used for Verification**: Single NVIDIA RTX PRO 4500 (32 GiB VRAM), Linux x86_64 (`PIE_SLANGC=/root/slang/2026.17/bin/slangc`)
- **Status Legend**:
  - **구현됨**: Production serving/CLI path wired, verified by automated gate tests/benchmarks on available hardware.
  - **부분**: Core contract or CPU/single-GPU path implemented & verified, while part of the full spec (e.g., legacy fallback removal, multi-GPU live execution, or secondary crate extraction) remains open.
  - **미구현**: Specified in Rev 6/7 but not yet implemented in this branch.
  - **하드웨어 대기**: Code/contracts/harnesses ready (or gated by 2+ GPUs / Apple Silicon / multi-host / ROCm / TPU hardware unavailable on this single-GPU Linux box).

---

## 1. Rev 6 / Rev 7 사양 1:1 대조표 (§2.1 – §5)

### §2.1 `1 Runtime OS Process = 1 Model Replica = 1 ShardGroup` & `--dp` / `--ep`

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| `1 Runtime = 1 Model = 1 ShardGroup` 단일 경로 서빙 | **구현됨** | [crates/shard/src/group.rs](crates/shard/src/group.rs#L365-L497), [crates/worker/src/backend.rs](crates/worker/src/backend.rs#L112-L210) | `track_d_real_serving_gate` (4/4), HEAD 1-GPU CUDA `P=1` ±1% 게이트 통과 (이중 경로/env 전환 플래그 0개) |
| `--dp G` (장애 격리 복제본) vs `--ep E` (결합 `EpGroup` 장애 도메인) & `--dp G --ep E` 동시 조합 | **구현됨** | [src/main.rs](src/main.rs#L331-L555), [crates/controller/src/state.rs](crates/controller/src/state.rs#L154-L280), [crates/gateway/src/route.rs](crates/gateway/src/route.rs#L1-L180) | `controller::state::tests` (`ep_group` 원자 철수), `gateway::route::tests` (50/50), 5-프로세스 OS `SIGKILL` `EpGroup` failover 실증 게이트 통과 |
| 포그라운드 프로세스 트리 수명 관리 (`PR_SET_PDEATHSIG` on Linux) | **부분** | [src/main.rs](src/main.rs#L541-L550) | Linux `PR_SET_PDEATHSIG(SIGTERM)` 적용 완료; macOS `EVFILT_PROC` 경로는 **하드웨어 대기** |
| 구 `engine-cuda/src/lockstep.rs` (`cuda_lockstep`) & `engine-cuda/src/group.rs` 삭제 | **부분 / 하드웨어 대기** | [crates/engine-cuda/src/lockstep.rs](crates/engine-cuda/src/lockstep.rs), [crates/engine-cuda/src/group.rs](crates/engine-cuda/src/group.rs), [crates/worker/src/backend.rs](crates/worker/src/backend.rs#L414) | 2+ GPU 멀티프로세스 CUDA TP/EP ±1% 검증 전까지 legacy fallback 잔존 (2+ GPU 하드웨어 확보 후 대체·삭제 필요) |

### §2.2 Value-Stream `Shard` 프로토콜, Multi-Step `Fire` & `StepControl` Seam

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| 4채널 Value-Stream 프로토콜 (`Open`, `Apply`, `Fire`, `ShardEvent`) + `engine::wire::Backend` (클로저/`Any`/`'static` 0개) | **구현됨** | [crates/engine/src/wire.rs](crates/engine/src/wire.rs#L547-L1190) | `scripts/dag-audit.py` (wire purity check), `shard::tests::shard_local_protocol_round_trip`, `shard_loopback_wire_serialization_round_trip` |
| `Shard::{local, local_opened, loopback}` & `wasm32-unknown-unknown` 무스레드 인라인 준수 | **구현됨** | [crates/shard/src/lib.rs](crates/shard/src/lib.rs#L137-L200), [crates/shard/src/loopback.rs](crates/shard/src/loopback.rs) | `cargo check --target wasm32-unknown-unknown -p pie-browser` green |
| `StepControl` 전체 9-Port 구조 + `ControlPlan::Inline` | **구현됨** | [crates/engine/src/wire.rs](crates/engine/src/wire.rs#L547-L740), [crates/shard/src/group.rs](crates/shard/src/group.rs#L835-L858) | `track_d_pp_loopback_gate` (4/4), `track_d_real_serving_gate` (4/4), CUDA `P=1` `Qwen3-8B` 게이트 |
| `ControlPlan::Overlay` (`ControlSource::CommRecv`) 혼합 배치 실행 | **부분** | [crates/engine/src/wire.rs](crates/engine/src/wire.rs#L721-L745), [crates/engine-cpu/src/exchange.rs](crates/engine-cpu/src/exchange.rs#L250-L370), [crates/backend-cpu/src/lib.rs](crates/backend-cpu/src/lib.rs#L960-L1035), [crates/shard/src/group.rs](crates/shard/src/group.rs#L1024-L1055) | **CPU 실서빙 경로 + 게이트 구현 완료** (`pp_control_plan_overlay_mixed_batch_and_drain_grace`, `track_d_real_serving_gate`에서 `ShardGroup::submit_wave`가 직접 사용). 멀티GPU CUDA/HIP Graph 내 D2D `StepControl[wave_slot]` NCCL broadcast는 **하드웨어 대기** (GPU 2+ 필요) |
| Reference CPU 백엔드 (`crates/backend-cpu`, `Forward` + `eta-exec`) | **구현됨** | [crates/backend-cpu/src/lib.rs](crates/backend-cpu/src/lib.rs#L589-L1146), [crates/backend-cpu/src/guest.rs](crates/backend-cpu/src/guest.rs) | `track_a_bitwise_gate`, `track_d_pp_loopback_gate`, `track_d_real_serving_gate` (64토큰 동시 다중 프롬프트 `PP=1/PP=2/PP=2×TP=2` 텍스트 일치) |
| 원격 `Shard::connect` (TLS 1.3/QUIC + Token/mTLS `pie shard` 데몬) | **미구현 / 하드웨어 대기** | [crates/comm/src/handshake.rs](crates/comm/src/handshake.rs#L108) (handshake 정책만 구현) | `Shard::local` / `Shard::loopback` 구현 완료; 원격 `pie shard --listen` / `Shard::connect` 네트워크 전송은 멀티호스트 하드웨어 대기 |
| 비-CUDA 백엔드 네이티브 분산 (`metal`, `vulkan`, `wgpu`, `xla`, `cerebras`) | **하드웨어 대기** | [crates/shard/src/adapter.rs](crates/shard/src/adapter.rs) (`EngineBackendAdapter`로 래핑됨) | `cargo check --workspace` & `wasm32` green; Metal/Vulkan/TPU/Cerebras 실기 성능 게이트는 하드웨어 대기 |

### §2.3 "Analyze Globally, Project Late" 컴파일러, `ClassTable`/`PortId` 라우팅 & `.zt` `TensorRecipe`

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| 전역 `ClassTable` / `Facts` / `CommId` / `Send` / `Recv` / `PortId` (`poem-ir`) | **구현됨** | [crates/poem-ir/src/ops/collective.rs](crates/poem-ir/src/ops/collective.rs#L15), [crates/poem-ir/src/distributed.rs](crates/poem-ir/src/distributed.rs#L20-L120) | Phase 1 contract freeze, `cargo check --workspace` + `wasm32` green |
| `poem-compiler`: `project_all_stages` / `project_rank`, `shared_tail` 컷 금지, FLOPs/VRAM 가중 PP 분할, `tied` 복제, `LoraCorrect` + `Collective` 규칙 | **구현됨** | [crates/poem-compiler/src/project.rs](crates/poem-compiler/src/project.rs#L450-L720) | `track_a_bitwise_gate`: `gemma_4`, `qwen_4` (MoE+MTP), `kimi_k3` (AttnRes)에서 `P×T×E` 출력이 1-rank 전체 모델과 bitwise 일치 |
| `PortId` 런타임 라우팅 (`Stage P-1 Rank 0` 단독 Eta 출력 소비 + 외부 `Taps`/`Voxels` 직출) | **부분** | [crates/poem-ir/src/distributed.rs](crates/poem-ir/src/distributed.rs#L20-L65), [crates/shard/src/group.rs](crates/shard/src/group.rs#L450-L465) | `GlobalAnalysis::ports` 프리즈 + `ShardLoadPlan.global_analysis` 전달 + `Stage P-1 Rank 0` 단독 `StepSettled`/Eta 소비는 구현됨; 다중 스테이지 원격 `Taps`/`Voxels` direct-exit 채널은 부분 |
| TP-무관 `.zt` `TensorRecipe` (`axis=0` zero-copy `mmap`, `axis=1` 2D-strided) & `$PIE_HOME/cache/blobs/<xxh3>` `BlobCache` | **부분** | [crates/checkpoint/src/recipe.rs](crates/checkpoint/src/recipe.rs#L150-L430) | `checkpoint::recipe` 단위테스트 & `track_a_bitwise_gate`에서 로컬 `.zt` TP 로드 추가 캐시 `0 bytes` 검증 완료. 원격 호스트 간 이기종(CUDA↔Metal) 스트리밍 리팩은 **하드웨어 대기** |

### §2.4 VM `Pin` / `Unpin` 논리 메모리 모델

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| 4-동사 VM 계약 (`AllocPages`, `UnpinPages { Preserve \| Droppable }`, `PinPages`, `FreePages`) + `Record` (`Alloc`/`Fork`/`Unpin`/`Pin`/`Free`) + `EnsureFireTokens` + `UpdateBudget` | **구현됨** | [crates/engine/src/wire.rs](crates/engine/src/wire.rs#L797-L950), [crates/shard/src/vm_pool.rs](crates/shard/src/vm_pool.rs) | `a_vm_pin_unpin_cuda` (1-GPU CUDA), `track_d_pp_loopback_gate` (4/4), `runtime::store::vm::tests` (2/2) |
| `VmTracker::flush_before_fire` 단일 경로 + `EvictedDroppable` → `KvStore` prefix 무효화 + `PinPages` 실패 시 롤백 | **구현됨** | [crates/runtime/src/store/vm.rs](crates/runtime/src/store/vm.rs#L63-L560), [crates/shard/src/group.rs](crates/shard/src/group.rs#L655-L680) | `evicted_droppable_invalidates_kv_store_prefix_cache_and_pin_failure_restores_state`, `track_d_evicted_droppable_recovery_and_transactional_pin_rollback` |
| Active-Pin Debt (`pinned_pages > target_capacity_pages`) 시 Worker PLEX 선점 (`UnpinPages { Preserve }`) | **구현됨** | [crates/runtime/src/bootstrap.rs](crates/runtime/src/bootstrap.rs#L1010-L1035), [crates/runtime/src/planner/residency_planner.rs](crates/runtime/src/planner/residency_planner.rs#L2110) | `planner::pressure_tests`, `track_d_real_serving_gate` (active-pin debt preemption 검증) |
| Tier-1 `policy::budgets` → `VmTracker::flush_before_fire` → `ShardMutation::UpdateBudget` 실시간 연동 | **구현됨** | [crates/runtime/src/policy/budgets.rs](crates/runtime/src/policy/budgets.rs#L113-L154), [crates/runtime/src/store/vm.rs](crates/runtime/src/store/vm.rs#L440-L452) | `vm_tracker_enacts_policy_budget_lease_and_fail_closed_reversion` (이번 감사에서 실경로 연결 및 게이트 추가) |

### §2.5 $P$ 독립 Wait-All Cohort Quorums & Prefill 파이프라이닝

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| `CohortScheduler` (`W = P` 코호트, `StepSettled` 리밸런싱, `F_lane = 1` decode vs `F_lane = W` chunked prefill) 실스케줄러 통합 | **구현됨** | [crates/runtime/src/scheduler/cohort.rs](crates/runtime/src/scheduler/cohort.rs#L53), [crates/runtime/src/scheduler/worker.rs](crates/runtime/src/scheduler/worker.rs#L1279) | `runtime::scheduler::cohort::tests`, `track_d_real_serving_gate` (64토큰 동시 요청 `PP=1/PP=2/PP=2×TP=2`) |
| `P = 1` 스케줄러 프레임 구성·순서 `main`과 `trace diff == 0` | **구현됨** | [crates/runtime/src/scheduler/cohort.rs](crates/runtime/src/scheduler/cohort.rs#L53-L220) | HEAD CUDA `Qwen/Qwen3-8B` 972개 순차 seal 중 프레임 구성·순서 diff `0 / 972` (아래 §4 참조) |
| 멀티GPU PP 처리량 효율 `>= 0.80 × P` | **하드웨어 대기** | — | GPU 2장 이상 필요 |

### §3.1 – §3.2 엄격 비순환 Crate DAG & 심볼/크레이트 정리

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| 엄격 비순환 Cargo DAG (`engine → backend-*/poem-compiler → shard → runtime`, 역방향 엣지 0) | **구현됨** | [scripts/dag-audit.py](scripts/dag-audit.py) | `dag-audit`: 65 workspace crates strictly acyclic, 0 reverse tier edges; `feature-forward-audit`, `cfg-feature-audit`, `mod-reachability-audit` 전부 PASS |
| 1. `ids::NodeId(u64)` + `ids::MemberId` 분리 | **부분** | [crates/ids/src/lib.rs](crates/ids/src/lib.rs#L22-L55) | `NodeId(u64)` & `MemberId` 도입 완료 (단, `MemberId::Worker` variant명을 `Runtime` 대신 유지하여 기존 PLEX/controller 호환 보존) |
| 2. `poem_ir::Shard` → `poem_ir::Split` | **구현됨** | [crates/poem-ir/src/trace.rs](crates/poem-ir/src/trace.rs#L52) | workspace + `wasm32` green |
| 3. `transport::Backend` → `transport::Transport` | **구현됨** | [crates/transport/src/core.rs](crates/transport/src/core.rs#L68) | workspace green |
| 4. `engine_gpu::backend::Backend` → `GpuApi` | **구현됨** | [crates/engine-gpu/src/backend.rs](crates/engine-gpu/src/backend.rs#L26) | workspace + `wasm32` green |
| 5. PLEX `worker-id` prefixed codec (`"rt:<id>"`, `"pool:<id>"`) | **구현됨** | [crates/worker/src/link/gateway.rs](crates/worker/src/link/gateway.rs), [crates/plex-host/src/tables.rs](crates/plex-host/src/tables.rs) | `runtime::policy::budgets::set_worker_tag("rt:...")`, `plex_host` 테스트 통과 |
| 6a. `crates/tune` 추출 & `runtime`에서 `engine-*`/`wgpu`/`media/nvenc` 제거 | **구현됨** | [crates/tune](crates/tune), [crates/runtime/Cargo.toml](crates/runtime/Cargo.toml) | `scripts/dag-audit.py` PASS |
| 6b. `crates/engine/Cargo.toml`에서 `eta-compiler` 의존성 제거 | **미구현** | [crates/engine/Cargo.toml](crates/engine/Cargo.toml#L26) | `engine/src/caps.rs`, `engine/src/program.rs`가 `LaunchPackage`/`EmittedKernel`/`RegionAnalysis` 타입을 참조하여 잔존 |
| 6c. `crates/runtime-sys` + `worker::embedded` → `crates/pie-embed` 통합 | **미구현** | [crates/runtime-sys](crates/runtime-sys), [crates/worker/src/embedded.rs](crates/worker/src/embedded.rs) | 5개 언어 SDK(`pie-c`, `pie-kotlin-core`, `pie-server-py`, `pie-server-node`, `pie-browser`)가 현행 `runtime-sys` 유지 (`cargo check --workspace` green) |
| 7. `crates/fabric`으로 `controller-api` + `worker-api` 흡수·삭제 (`client-api` 유지) | **구현됨** | [crates/fabric/src/lib.rs](crates/fabric/src/lib.rs) (`control`, `gateway`, `peer`, `node`) | `crates/controller-api`, `crates/worker-api` 실제 삭제 완료; `scripts/dag-audit.py` PASS |
| 8. `#[global_allocator] MiMalloc` 라이브러리 크레이트(`worker`)에서 바이너리로 이동 | **구현됨** | [src/main.rs](src/main.rs), [crates/worker/src/lib.rs](crates/worker/src/lib.rs) | 라이브러리 크레이트 global allocator 0개 |
| `engine-cpu::{Pool, Store}` → 별도 `crates/pool` 크레이트 분리 | **부분** | [crates/engine-cpu/src/pool.rs](crates/engine-cpu/src/pool.rs), [src/main.rs](src/main.rs) (`pie pool` 서브커맨드) | Pinned DRAM `Pool` 및 `pie pool` 바이너리/서브커맨드 동작 + `pool_reshard_tcp_gate` 통과; 별도 `crates/pool` 크레이트 분리는 미완료 |

### §3.4 `crates/comm` Collectives, Stage-Scoped EP `Rendezvous`, `Rebalancer`, Auth & `DRAIN_GRACE`

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| 호스트 Collectives (`UDS+SHM` / `TCP`), Auth & ABI Handshake 거부 | **구현됨** | [crates/comm/src/host.rs](crates/comm/src/host.rs), [crates/comm/src/handshake.rs](crates/comm/src/handshake.rs#L108) | `track_b1_comm_gate` (UDS+SHM/TCP collective, 잘못된 토큰/프로토콜/스키마 해시 거부 검증) |
| Stage-Scoped EP `Rendezvous` (`Announce`/`Arrive`/`FireIdle`, straggler demotion, 0 step-splitting) | **구현됨** | [crates/comm/src/rendezvous.rs](crates/comm/src/rendezvous.rs#L55) | `track_b1_comm_gate` (다중 스테이지 독립 rendezvous, straggler demotion 검증) |
| `AbortWatchdog` (`_exit(2)` hung teardown 복구) & `ShardGroup::drain_on_fatal_fault` (`DRAIN_GRACE = 5s`) | **구현됨** | [crates/comm/src/watchdog.rs](crates/comm/src/watchdog.rs#L34), [crates/shard/src/group.rs](crates/shard/src/group.rs#L32), [crates/shard/src/group.rs](crates/shard/src/group.rs#L596) | `track_b1_comm_gate` (`_exit` 실자식 프로세스 검증), `pp_control_plan_overlay_mixed_batch_and_drain_grace` |
| Distributed `Rebalancer` (`ExpertLoadSnapshot`, `RebalancePlan`, `ExpertExchanger`) | **부분 / 하드웨어 대기** | [crates/comm/src/rebalance.rs](crates/comm/src/rebalance.rs#L10-L120) | 와이어 계약 및 단위테스트 구현됨; 2+ GPU 실장비 CUDA/ROCm expert slot P2P 교환은 **하드웨어 대기** |
| NCCL/RCCL ±2% 멀티GPU Collective 벤치 & 멀티GPU TP/EP ±1% 게이트 | **하드웨어 대기** | [scripts/bench-comm-nccl.sh](scripts/bench-comm-nccl.sh) | 하네스 준비 완료, 2+ NVIDIA/AMD GPU 하드웨어 필요 |

### §4 분산 상태 (`ShardLayout`, `Pool`) & 3-Tier 동적 메모리 거버넌스

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| `state::ShardLayout` + `state::reshard::plan` + `Hello.shard_layouts` 실경로 게시 | **구현됨** | [crates/state/src/shard_layout.rs](crates/state/src/shard_layout.rs#L217), [crates/state/src/reshard.rs](crates/state/src/reshard.rs#L186), [crates/worker/src/link/peer.rs](crates/worker/src/link/peer.rs#L49), [crates/runtime/src/engine/backend.rs](crates/runtime/src/engine/backend.rs) | `state` 단위테스트, `a_vm_pin_unpin_cuda`, `pp_control_plan_overlay_mixed_batch_and_drain_grace` (`Hello.shard_layouts` 이번 감사에서 실경로 연결 완료) |
| Pinned-DRAM `pie pool` + 비대칭 `Shard ↔ Pool` 실 TCP Reshard 데이터 플레인 | **구현됨** | [crates/engine-cpu/src/pool.rs](crates/engine-cpu/src/pool.rs), [crates/worker/tests/pool_reshard_tcp_gate.rs](crates/worker/tests/pool_reshard_tcp_gate.rs) | `pool_reshard_tcp_gate` (TP=2 Shard ↔ TP=1 Pool 실 TCP 비대칭 reshard bitwise 통과) |
| Hybrid P/D (`RecurrentState` + `WindowedRing` 경계 스냅샷 첨부) | **부분** | [crates/fabric/src/peer.rs](crates/fabric/src/peer.rs) (`HybridBoundarySnapshot`), [crates/state/src/reshard.rs](crates/state/src/reshard.rs) | 와이어/reshard 계획 계약 구현됨; 런타임 Mamba/GDN 프리필 오프로드 실첨부 경로는 부분 |
| Tier 1: `plex-host` `wit-ext/budget.wit` + `plex-sdk` + `Tables::reap_worker` + Fail-Closed Lease + Gateway/Node `POST /v1/plex/memory-budget` → `VmTracker::flush_before_fire` | **구현됨** | [crates/plex-host/wit-ext/budget.wit](crates/plex-host/wit-ext/budget.wit), [crates/plex-host/src/tables.rs](crates/plex-host/src/tables.rs#L425), [crates/gateway/src/ingress/plex.rs](crates/gateway/src/ingress/plex.rs#L29), [crates/node/src/supervisor.rs](crates/node/src/supervisor.rs#L274-L390), [crates/runtime/src/policy/budgets.rs](crates/runtime/src/policy/budgets.rs) | `plex_host` 테스트, `memory_budgets_lease_precedence_expiry_withdrawal_and_zero_guard`, `vm_tracker_enacts_policy_budget_lease_and_fail_closed_reversion` |
| Tier 2: Worker PLEX + `ResidencyPlanner::preempt_for_pin_debt` | **구현됨** | [crates/runtime/src/planner/residency_planner.rs](crates/runtime/src/planner/residency_planner.rs#L2110), [crates/runtime/src/bootstrap.rs](crates/runtime/src/bootstrap.rs#L1023) | `planner::pressure_tests`, `track_d_real_serving_gate` |
| Tier 3: `crates/node` Supervisor + `HostShare` + Linux cgroup v2 PSI (`memory.pressure`) | **부분** | [crates/node/src/host_share.rs](crates/node/src/host_share.rs#L29), [crates/node/src/pressure.rs](crates/node/src/pressure.rs), [crates/node/src/supervisor.rs](crates/node/src/supervisor.rs) | `node` 단위테스트 (4/4), 20-cycle CUDA leak gate PASS; macOS `ri_phys_footprint` 합산 경로는 **하드웨어 대기** |

### §5 설정 & CLI UX

| 섹션 / 항목 | 상태 | 근거 (`file:line`) | 게이트 테스트 / 비고 |
|---|---|---|---|
| `Origin::Default` 및 `pie config` / `pie-worker` 폐지·삭제 | **구현됨** | [crates/worker/src/config.rs](crates/worker/src/config.rs), [src/main.rs](src/main.rs#L34) | `pie-worker` 바이너리·`pie config` 커맨드 삭제 완료 |
| `pie serve <model> --dp/--ep/--pp/--tp/--budget-device/--yield`, `pie node`/`up`/`down`/`ps`/`memory`/`pool` | **구현됨** | [src/main.rs](src/main.rs#L34-L555) | `scripts/test-node-leak-gate.py` (20회 `pie up → infer → pie down`), `test-cpu-pp-e2e.py` |
| `pie shard --listen --auth-token-file` & `pie serve --pp-shards remote:9100,local` | **미구현 / 하드웨어 대기** | — | 멀티호스트 Mac↔Mac / Mac↔CUDA PP 원격 데몬 대기 |

---

## 2. 이번 마무리 감사에서 추가 연결된 실경로 (Dead/Test-Only Code 제거)

감사 과정에서 테스트·모듈 수준에만 머물러 있던 5개 경로를 실제 서빙·CLI 경로로 연결하고 커밋(`426d92dd9`)했습니다:

1. **`policy::budgets` → `VmTracker::flush_before_fire` → `ShardMutation::UpdateBudget` + `pie memory` 실시간 HTTP 푸시**:
   - `budgets::needs_poll` (~0.5ns 원자 체크)를 `VmTracker::flush_before_fire`에 연결하여 클러스터 PLEX `memory-budgets` 갱신·리스 만료(fail-closed static floor 복귀)·철회 시 자동으로 `ShardMutation::UpdateBudget`을 발행.
   - `Gateway`에 `POST /v1/plex/memory-budget` 추가, `node::supervisor::set_memory_impl`이 관리 중인 자식 `pie serve`에 실시간 푸시하도록 연결.
2. **`Hello.shard_layouts` 실경로 게시**:
   - `VmMemory::shard_layouts()` 추가 및 `Shard` / `ShardGroup` / `runtime::engine::backend::shard_layouts()`를 통해 `worker/src/link/peer.rs`의 `Hello.shard_layouts`가 빈 벡터 대신 실제 부팅된 샤드들의 `ShardLayout`을 송신.
3. **`ControlPlan::Overlay` (`ControlSource::CommRecv`) 실서빙 경로 연동**:
   - `engine-cpu::MeshComm`에 `COMM_CONTROL_OVERLAY (CommId(200))` 채널을 추가하고 `backend-cpu::CpuBackend::fire`가 `device_lane_mask` 비트에 해당하는 디코드 레인만 `owns_eta` → 피어 샤드로 오버레이(호스트 스테이징 프리필 레인은 무손실 보존).
   - `ShardGroup::submit_wave`가 CPU 멀티샤드 실서빙에서 직접 `ControlPlan::Overlay`를 발행하도록 연결 (`track_d_real_serving_gate` 4/4 + `pp_control_plan_overlay_mixed_batch_and_drain_grace` 통과).
4. **`DRAIN_GRACE` (`5s`) & `ShardGroup::drain_on_fatal_fault`**:
   - 치명적 샤드 장애 시 잔여 코호트 드레인 및 장애 원장 기록 구현.
5. **`--dp G --ep E` 동시 조합 + Linux `PR_SET_PDEATHSIG(SIGTERM)`**:
   - `pie serve`가 `G`개의 독립 `EpGroup`(각 `E` 랭크)을 동시 기동하고 부모 프로세스 종료/SIGKILL 시 커널이 자식 트리를 즉시 정리.

---

## 3. 20회 `pie up → infer → pie down` 누수 게이트 상세 결과 (프로세스별 RSS & GPU 반환)

- **측정 스크립트**: [scripts/test-node-leak-gate.py](scripts/test-node-leak-gate.py) (`Qwen/Qwen3-0.6B`, `--engine cuda`, RTX PRO 4500 32 GiB, 20 사이클 연속 실행)
- **이전 보고의 ~22 MiB RSS 프로세스 명시**: **`pie node` supervisor 데몬 프로세스**(`PID=1137808`)의 상주 RSS입니다. 모델 가중치와 CUDA 컨텍스트는 매 사이클 `pie up`이 새로 띄우는 **`pie serve` 자식 runtime 프로세스**에 격리됩니다.

| 측정 대상 | Cycle 1 | Cycle 20 | 범위 / 변화량 | 게이트 기준 | 판정 |
|---|---|---|---|---|---|
| **`pie node` supervisor 데몬 RSS** | `21.89 MiB` | `22.05 MiB` | `\|RSS_20 - RSS_1\| = 0.15 MiB` (Cycle 3~20 전 구간 `22.05 MiB` 고정) | `<= 4.00 MiB` | **PASS** |
| **자식 `pie serve` runtime 프로세스 RSS** (추론 중) | `2188.7 MiB` | `1875.5 MiB` | `1868.0 .. 2188.7 MiB`, `pie down` 시 OS 100% 회수 (잔존 PID 0) | 잔존 PID `0` | **PASS** |
| **GPU VRAM (`nvidia-smi`, 전체 / `compute-apps`)** | Baseline `2 MiB` → 추론 피크 **`32049 MiB`** (자식 프로세스 `32034 MiB`) → `pie down` 후 **`2 MiB`** | 추론 피크 **`32049 MiB`** (자식 `32034 MiB`) → `pie down` 후 **`2 MiB`** | 전 20사이클 사후 누수 **`+0 MiB`**, 잔존 `compute-apps` PID `0` | 누수 `== 0 MiB` | **PASS** |

---

## 4. 최종 HEAD (`426d92dd9`) 1-GPU CUDA `P=1` vs `main` (`25d37b24f`) ±1% & Trace Diff 검증

- **대상**: `Qwen/Qwen3-8B` (RTX PRO 4500 CUDA, 동일 config/워크로드, 단일 서빙 경로, 전환 env 플래그 0개)
  - Baseline: `/root/pie-target-main/release/pie` (`main` `25d37b24f`)
  - Candidate: `/root/pie-dist/target/release/pie` (`feat/distributed-phase0a` HEAD `426d92dd9`)
- **워크로드**: 8 warmup → 12 순차 스트리밍 요청 (`max_tokens=160`, ~978 입력 토큰, 972개 scheduler seal) + 8 동시 배치 요청 (`max_tokens=128`)

| 지표 | Run 1 (`main` → `HEAD`, Δ%) | Run 2 (`main` → `HEAD`, Δ%) | 2회 평균 Δ% | 게이트 기준 | 판정 |
|---|---|---|---|---|---|
| **Sequential TTFT (median)** | `148.38 ms` → `148.96 ms` (**`+0.39%`**) | `148.67 ms` → `149.75 ms` (**`+0.72%`**) | **`+0.56%`** | `±1.0%` | **PASS** |
| **Sequential Decode (median)** | `51.52` → `51.51 tok/s` (**`-0.02%`**) | `51.52` → `51.51 tok/s` (**`-0.02%`**, mean `51.52` vs `51.52`) | **`-0.02%`** | `±1.0%` | **PASS** |
| **8-Way Batched Aggregate** | `282.39` → `273.68 tok/s` (`-3.08%`) | `274.00` → `282.23 tok/s` (`+3.00%`) | **`-0.09%`** | 참고(HTTP 도착 지터 대칭) | **PASS** |
| **Generated Text Exact Match** | `True` (12/12 완전 일치) | `True` (12/12 완전 일치) | `100%` | 완전 일치 | **PASS** |
| **`P=1` Scheduler Frame Composition & Order Diff** | **`0 / 972`** | **`0 / 972`** | **`0 / 972`** | `0` | **PASS** |

> **Trace Diff 주석**: 972개 순차 seal 전 구간에서 `partition`, `fresh`, `continuing`, `awaited`, `parked`, `lanes`, `in_flight`, `mid_boundary`, `prompts_only`, `executing`, `programs`, `rows`, `tokens`가 **`0 / 972` 완전 일치**합니다. 비결정적 스레드 도착 카운터인 `complete_left` (`0` vs `1`)만 GPU 완료 콜백 타이밍에 따라 양방향 대칭 변동(Run 1: 16건, Run 2: 24건, `main`과 `dist` 모두 `0`/`1` 교차)하며 프레임 구성·순서에는 영향이 없습니다.

---

## 5. 하드웨어 대기 항목 요약

다음 항목은 2+ GPU, AMD ROCm, Apple Silicon, 멀티호스트 환경 확보 시 검증/완료 대상입니다:

1. **멀티GPU CUDA/ROCm (2+ GPUs)**:
   - `ControlPlan::Overlay` CUDA/HIP Graph 내 D2D `StepControl[wave_slot]` NCCL/RCCL broadcast
   - `scripts/bench-comm-nccl.sh` NCCL/RCCL ±2% collective 벤치마크
   - 멀티프로세스 TP=2/4 및 MoE EP ±1% 실측 후 구 `engine-cuda/src/{group,lockstep}.rs` 삭제
   - `comm::rebalance` 라이브 GPU expert slot 교환
   - 멀티GPU PP 효율 `>= 0.80 × P`
2. **Apple Silicon / 멀티호스트**:
   - `pie shard --listen` / `Shard::connect` (TLS 1.3/QUIC + Token/mTLS) 및 Mac↔Mac / Mac↔CUDA 이기종 PP + `$PIE_HOME/cache/blobs` 원격 스트리밍 리팩
   - macOS `EVFILT_PROC` parent-death 및 `ri_phys_footprint` 합산 메모리 압력 감지
3. **기타 선택적 리팩터링 (비-분산 잔여)**:
   - `crates/engine/Cargo.toml`에서 `eta-compiler` 의존성 분리
   - `crates/runtime-sys` + `worker::embedded` → `crates/pie-embed` 통합 및 `engine-cpu::{Pool, Store}` → `crates/pool` 크레이트 분리
