#!/bin/sh
# Bring up one Mac of a Thunderbolt 5 ring for `pie shard` / `pie serve
# --pp-shards` over TCP (and macOS RDMA over TB5) — run on every host after
# each boot: none of this survives a reboot.
#
#   sudo scripts/macos-tb5-ring.sh <port>=<addr/prefix> [<port>=<addr/prefix> ...]
#        [--alias <addr>] [--route <dest>=<gateway> ...]
#
# A ring of N Macs is N point-to-point cables, one subnet each. With three
# hosts A, B, C (example subnets; pick any private ones):
#   A: en1=10.77.1.1/24 en6=10.77.2.1/24 --alias 10.77.0.1
#   B: en1=10.77.1.3/24 en6=10.77.3.3/24 --route 10.77.0.1=10.77.1.1
#   C: en6=10.77.2.2/24 en1=10.77.3.2/24 --route 10.77.0.1=10.77.2.1
# `networksetup -listallhardwareports` names the "Thunderbolt N" devices;
# `system_profiler SPThunderboltDataType` shows which receptacle reaches
# which peer. The coordinator (the `pie serve` host, A) advertises one
# address to every stage, so give it a loopback alias every peer routes to
# through its own cable and serve with PIE_COMM_ADVERTISE_HOST=<alias>.
#
# What it does, and why:
# - Detaches the TB ports from bridge0 and takes bridge0 down. The default
#   "Thunderbolt Bridge" joins every TB port into one L2 segment; on a ring
#   that is a loop (frames return to their sender, IPv6 DAD fails). Turning
#   the service off in System Settings is not enough: bridge0 keeps its
#   members, and macOS has been seen to re-add them on its own — rerun this.
# - Assigns the static per-link addresses and the alias/routes.
# - Prints `rdma_ctl status` (enable RDMA from recoveryOS with
#   `rdma_ctl enable` once) and the ibverbs devices (rdma_enN per TB port).
#
# Then keep `pie shard` and `pie serve` attached to a live login or ssh
# session: macOS Local Network privacy refuses TCP to the TB subnets from a
# process detached from its session ("No route to host (os error 65)")
# unless the terminal has Local Network access.
set -eu

[ "$(id -u)" -eq 0 ] || { echo "run as root (sudo)" >&2; exit 1; }

for port in $(ifconfig bridge0 2>/dev/null | awk '/member:/{print $2}'); do
  ifconfig bridge0 deletem "$port"
done
ifconfig bridge0 down 2>/dev/null || true
networksetup -setnetworkserviceenabled "Thunderbolt Bridge" off 2>/dev/null || true

while [ $# -gt 0 ]; do
  case "$1" in
    --alias) ifconfig lo0 alias "$2/32"; shift 2 ;;
    --route)
      dest=${2%%=*}; gw=${2#*=}
      route -n delete -host "$dest" >/dev/null 2>&1 || true
      route -n add -host "$dest" "$gw"; shift 2 ;;
    *=*) ifconfig "${1%%=*}" inet "${1#*=}" up; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

echo "bridge0 members: $(ifconfig bridge0 2>/dev/null | grep -c 'member:' || true)"
printf 'rdma: '; rdma_ctl status 2>/dev/null || echo "rdma_ctl unavailable"
ibv_devices 2>/dev/null || true
