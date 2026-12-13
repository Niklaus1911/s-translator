# System log for long GPU jobs, written so it survives a hard hang: one line per second, synced to disk.
# Usage: bash sys_log.sh DIR     (stops when DIR/stop exists)
#   DIR/sys.csv     GPU power/temperatures/load/clock, VRAM and GTT (VRAM spilled to system RAM), CPU package
#                   temperature and mean clock, RAM used, load average
#   DIR/kernel.log  the kernel log as it arrives (journalctl -k -f), synced per line
# Sensors are found by name: hwmon numbers change between boots.
D=${1:?usage: sys_log.sh DIR}
mkdir -p "$D"; rm -f "$D/stop"
G=/sys/class/drm/card1/device
GH=$(ls -d $G/hwmon/hwmon* | head -1)
CH=""
for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name)" = coretemp ] && CH=$h; done
F="$D/sys.csv" K="$D/kernel.log"
[ -s "$F" ] || echo "time,gpu_w,gpu_edge_c,gpu_junction_c,gpu_mem_c,gpu_busy_pct,gpu_sclk_mhz,vram_mb,gtt_mb,cpu_pkg_c,cpu_mhz,ram_used_mb,load1" > "$F"
journalctl -k -f -n 0 -o short-precise --no-pager 2>&1 | while IFS= read -r l; do
  printf '%s\n' "$l" >> "$K"; sync "$K"
  [ -e "$D/stop" ] && break
done &
J=$!
trap 'kill $J 2>/dev/null; pkill -P $$ journalctl 2>/dev/null; exit 0' TERM INT HUP  # stopped: take the follower along
while [ ! -e "$D/stop" ]; do
  mhz=$(awk -F: '/^cpu MHz/ {s += $2; n++} END {printf "%.0f", s / n}' /proc/cpuinfo)
  ram=$(awk '/^MemTotal/ {t = $2} /^MemAvailable/ {a = $2} END {printf "%.0f", (t - a) / 1024}' /proc/meminfo)
  echo "$(date +%T.%2N),$(( $(cat $GH/power1_average) / 1000000 )),$(( $(cat $GH/temp1_input) / 1000 )),$(( $(cat $GH/temp2_input) / 1000 )),$(( $(cat $GH/temp3_input) / 1000 )),$(cat $G/gpu_busy_percent),$(( $(cat $GH/freq1_input) / 1000000 )),$(( $(cat $G/mem_info_vram_used) / 1048576 )),$(( $(cat $G/mem_info_gtt_used) / 1048576 )),$(( $(cat $CH/temp1_input) / 1000 )),$mhz,$ram,$(cut -d' ' -f1 /proc/loadavg)" >> "$F"
  sync "$F"
  sleep 1
done
kill $J 2>/dev/null
