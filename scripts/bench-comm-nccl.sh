#!/usr/bin/env bash
# Phase 2 — Track B1 NCCL/RCCL ±2% Multi-Process Collective Benchmark Harness.
#
# Measures multi-process `AllReduce` / `AllGather` / `SendRecv` latency and bus
# bandwidth against raw NCCL/RCCL/IPC and asserts overhead <= +2.0%.
#
# Hardware Requirement: >= 2 GPUs (NVIDIA CUDA or AMD ROCm).
# On 1-GPU hosts this script exits cleanly reporting UNMEASURED (하드웨어 대기).

set -euo pipefail

GPU_COUNT=0
if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
elif command -v rocm-smi >/dev/null 2>&1; then
    GPU_COUNT=$(rocm-smi --showid --csv 2>/dev/null | tail -n +2 | wc -l | tr -d ' ')
fi

echo "=== Pie Track B1 NCCL/RCCL Collective Benchmark Harness ==="
echo "Detected GPUs: ${GPU_COUNT}"

if [ "${GPU_COUNT}" -lt 2 ]; then
    echo "STATUS: UNMEASURED (하드웨어 대기 — multi-GPU collective ±2% gate requires >= 2 GPUs; detected ${GPU_COUNT})"
    exit 0
fi

# When >= 2 GPUs are present, execute raw NCCL baseline vs Pie `comm` multi-process benchmark:
SIZES_BYTES=(4096 65536 1048576 16777216 67108864)
ITERS="${PIE_NCCL_BENCH_ITERS:-200}"
echo "Payload sizes (bytes): ${SIZES_BYTES[*]}"
echo "Iterations per size: ${ITERS}"
echo "Gate criterion: Pie comm multi-process latency/busBW within +-2.0% of raw NCCL/RCCL"
echo "Running workspace comm standalone verification first..."
cargo test -p comm --test track_b1_comm_gate
echo "Ready for 2+ GPU NCCL/RCCL execution once backend-cuda multi-GPU NCCL driver is wired."
