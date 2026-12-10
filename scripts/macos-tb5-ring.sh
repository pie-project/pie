#!/bin/sh
# Persistently set up one Mac of a Thunderbolt 5 ring for `pie shard` /
# `pie serve --pp-shards` over TCP (and macOS RDMA over TB5). Run once per
# host; the settings live in the network preferences and survive reboots.
#
#   sudo scripts/macos-tb5-ring.sh "Thunderbolt 1=10.77.1.1/24" "Thunderbolt 2=10.77.2.1/24"
#
# A ring of N Macs is N point-to-point cables, one subnet each. With three
# hosts A, B, C (example subnets; pick any private ones):
#   A: "Thunderbolt 1=10.77.1.1/24" "Thunderbolt 2=10.77.2.1/24"
#   B: "Thunderbolt 1=10.77.1.3/24" "Thunderbolt 2=10.77.3.3/24"
#   C: "Thunderbolt 2=10.77.2.2/24" "Thunderbolt 1=10.77.3.2/24"
# The names are hardware ports (`networksetup -listallhardwareports`);
# `system_profiler SPThunderboltDataType` shows which receptacle reaches
# which peer. Shard endpoints are the peers' addresses on these links
# (`--pp-shards local,10.77.2.2:9300,10.77.1.3:9300`); the coordinator hands
# each stage its own address on that stage's link, so no address needs to be
# reachable from every host.
#
# What it does (the same shape as exo's Thunderbolt setup, with static
# addresses instead of DHCP link-local so every link is its own subnet):
# - Removes the Thunderbolt Bridge: detaches and destroys bridge0, deletes it
#   from VirtualNetworkInterfaces in preferences.plist (backed up first), and
#   disables its service. The bridge joins every TB port into one L2 segment,
#   which on a ring is a loop (frames return to their sender, IPv6 DAD fails),
#   and disabling the service alone leaves bridge0 holding the ports.
# - Gives each named port its own network service, "PIE <port>", with the
#   static address, in the current location (Wi-Fi and VPN untouched).
# - Prints `rdma_ctl status` (enable RDMA once from recoveryOS with
#   `rdma_ctl enable`) and the ibverbs devices (rdma_enN per TB port).
#
# Undo: restore the printed preferences.plist backup and reboot, or remove
# the "PIE Thunderbolt N" services and re-enable "Thunderbolt Bridge".
#
# Keep `pie shard` and `pie serve` attached to a live login or ssh session:
# macOS Local Network privacy refuses TCP to the TB subnets from a process
# detached from its session ("No route to host (os error 65)") unless the
# terminal has Local Network access.
set -eu

[ "$(id -u)" -eq 0 ] || { echo "run as root (sudo)" >&2; exit 1; }
[ $# -gt 0 ] || { sed -n '2,20p' "$0" >&2; exit 2; }

PREFS=/Library/Preferences/SystemConfiguration/preferences.plist
BACKUP="$PREFS.pie-backup-$(date +%Y%m%d%H%M%S)"
cp "$PREFS" "$BACKUP"
echo "backed up $PREFS to $BACKUP"

if ifconfig bridge0 >/dev/null 2>&1; then
  for port in $(ifconfig bridge0 | awk '/member:/{print $2}'); do
    ifconfig bridge0 deletem "$port" 2>/dev/null || true
  done
  ifconfig bridge0 destroy 2>/dev/null || true
fi
/usr/libexec/PlistBuddy -c "Delete :VirtualNetworkInterfaces:Bridge:bridge0" "$PREFS" 2>/dev/null || true
networksetup -listallnetworkservices | grep -q "Thunderbolt Bridge" &&
  networksetup -setnetworkserviceenabled "Thunderbolt Bridge" off 2>/dev/null || true

for spec in "$@"; do
  port=${spec%%=*}
  cidr=${spec#*=}
  addr=${cidr%/*}
  bits=${cidr#*/}
  [ "$bits" = "$cidr" ] && bits=24
  mask=$(awk -v b="$bits" 'BEGIN { m = 0; for (i = 0; i < 32; i++) m = m * 2 + (i < b);
    printf "%d.%d.%d.%d", int(m / 16777216) % 256, int(m / 65536) % 256, int(m / 256) % 256, m % 256 }')
  service="PIE $port"
  networksetup -listallnetworkservices | grep -qx "\*\{0,1\}$service" ||
    networksetup -createnetworkservice "$service" "$port"
  networksetup -setnetworkserviceenabled "$service" on
  networksetup -setmanual "$service" "$addr" "$mask"
  networksetup -setv6automatic "$service" 2>/dev/null || true
  echo "$service: $addr/$bits"
done

sleep 2
echo "bridge0: $(ifconfig bridge0 >/dev/null 2>&1 && echo present || echo absent)"
for spec in "$@"; do
  dev=$(networksetup -listallhardwareports | awk -v p="${spec%%=*}" -F': ' '$1=="Hardware Port" {h=$2} $1=="Device" && h==p {print $2}')
  printf '%s (%s): %s\n' "${spec%%=*}" "$dev" "$(ifconfig "$dev" 2>/dev/null | awk '/inet /{print $2}')"
done
printf 'rdma: '; rdma_ctl status 2>/dev/null || echo "rdma_ctl unavailable"
ibv_devices 2>/dev/null || true
