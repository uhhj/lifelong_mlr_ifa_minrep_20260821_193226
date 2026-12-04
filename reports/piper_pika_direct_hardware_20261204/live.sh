#!/bin/bash
set -euo pipefail
d=$1
old=$2
image=$3
cd "$d"
w=${PIPER_WORKSPACE:?Set the existing PiPER workspace containing the STOP binding and recorder lock}
verify_link() { (cd "$w/agilex_data_tools" && /usr/bin/python3 -B -c 'from stop_link import check_path; print(check_path(allow_listen_only=False)["ifindex"])'); }
exec 9<>"$w/synchronized_capture/recorder.lock"
flock -nx 9
test ! -e live.jsonl && test ! -e motion_phase_entered || exit 30
python3 -c 'import json; s=json.load(open("sim_summary.json")); assert s["simulated_cycles"]==20 and not s["false_zero"] and s["mit_writes"]==0'
[[ $(sha256sum official_gripper | cut -f1 -d' ') == ee64642be9eb3208b35e1d9dde24fb79109f6509aae529ce49e28b31da35bf7a ]]
test -s replay_ok
idx=$(verify_link)
[[ "$idx" == "$(cat /sys/class/net/can0/ifindex)" ]]
ttydev=$(readlink -e /dev/serial/by-id/usb-1a86_USB_Serial-if00-port0)
[[ "$ttydev" == /dev/ttyUSB0 ]]
if sudo -n fuser -s "$ttydev"; then echo 'Physical port busy'; exit 31; fi
dev=$(readlink -e /sys/class/tty/ttyUSB0/device)
while ! test -f "$dev/idVendor"; do dev=$(dirname "$dev"); [[ "$dev" != / ]]; done
[[ "$(cat "$dev/idVendor")/$(cat "$dev/idProduct")" == 1a86/7522 ]]
bus=$(cat "$dev/busnum")
addr=$(cat "$dev/devnum")
python3 -B "$old/check.py" axes none >axis_before.json
python3 -B "$old/check.py" usb_post none >usb_before.json
PYTHONPATH="$old" python3 -B -c 'import json; from strict_transport import width; s=json.load(open("usb_before.json")); assert all(73<=width(a)<=77 for a in s["range_rad"]);print("disabled starting width",width(s["last"][0]),flush=True)'
cat /sys/class/net/can0/statistics/tx_packets >can_tx_before
capture_job=""
guard_pid=""
isolated=0
finish() {
    rc=$?
    trap - EXIT INT TERM HUP
    set +e
    if test -s live.jsonl && grep -q '"enable_request"' live.jsonl; then
        if ! python3 -c 'import json; rows=[json.loads(l) for l in open("live.jsonl")]; a=[i for i,x in enumerate(rows) if x["event"]=="enable_request"]; b=[i for i,x in enumerate(rows) if x["event"]=="disabled_confirmed"]; assert b and b[-1]>a[-1]' >/dev/null 2>&1; then
            python3 -B -c 'import os;fd=os.open("/dev/ttyUSB0",os.O_WRONLY|os.O_NOCTTY|os.O_NONBLOCK);assert os.write(fd,bytes.fromhex("0a000000000d0a"))==7;os.close(fd)'
        fi
    fi
    touch watch_end
    if [[ -n "$guard_pid" ]]; then wait "$guard_pid" || rc=63; fi
    if [[ -f capture.pid ]]; then sudo -n /bin/kill -INT "$(cat capture.pid)" 2>/dev/null; fi
    if [[ -n "$capture_job" ]]; then wait "$capture_job"; fi
    if [[ "$isolated" == 1 ]]; then
        if [[ "$idx" == "$(cat /sys/class/net/can0/ifindex)" ]] && sudo -n /usr/sbin/ip link set dev can0 up && verify_link > restored_ifindex; then
            python3 -B "$old/check.py" axes none >axis_after.json || rc=70
        else rc=71; fi
    fi
    python3 -B "$old/check.py" usb_post none >usb_after.json || rc=72
    cat /sys/class/net/can0/statistics/tx_packets >can_tx_after
    echo "$rc" >host.exit
    exit "$rc"
}
trap finish EXIT
trap 'exit 73' INT TERM HUP
sudo -n /bin/bash -c 'echo $$ >"$1/capture.pid"; exec /usr/bin/tcpdump --immediate-mode -B 4096 -i "usbmon$2" -s 65535 -U -w - "link[11] = $3 and link[9] = 3 and (link[10] = 2 or link[10] = 130)"' bench "$d" "$bus" "$addr" >wire.pcap 2>capture.log &
capture_job=$!
for i in $(seq 1 100); do [[ $(stat -c %s wire.pcap) -ge 24 ]] && break; sleep .02; done
[[ $(stat -c %s wire.pcap) -ge 24 ]]
PYTHONPATH="$old" python3 -Bu wire_guard.py "$d" >guard.jsonl 2>guard.stderr &
guard_pid=$!
python3 - <<'PY'
from pathlib import Path
import time
ok=0
end=time.monotonic()+3
while time.monotonic()<end and ok<12:
    try: age=time.time()-Path("guard_ready").stat().st_mtime
    except FileNotFoundError: age=1
    ok=ok+1 if 0<=age<.025 else 0
    if Path("guard_stop").exists(): raise RuntimeError("Guard stopped before motion")
    time.sleep(.012)
assert ok==12,"Independent monitor not receiving fresh feedback"
PY
kill -0 "$guard_pid"
isolated=1
sudo -n /usr/sbin/ip link set dev can0 down
[[ "$(cat /sys/class/net/can0/operstate)" == down ]]
touch motion_phase_entered
set +e
sudo -n docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges -u "$(id -u):$(id -g)" --group-add "$(stat -c %g "$ttydev")" --device "$ttydev:/dev/ttyUSB60:rw" -e HOME=/tmp -e ROS_HOSTNAME=localhost -e ROS_MASTER_URI=http://localhost:11311 -v "$d:/trial" -v "$old/ws:/trial/ws:ro" --entrypoint /bin/bash "$image" -c 'source /opt/ros/noetic/setup.bash; source /trial/ws/devel/setup.bash; cd /trial; exec timeout --signal=TERM --kill-after=3 160 python3 -Bu direct_trial.py live' >live.console 2>&1
rc=$?
set -e
echo "$rc" >live.exit
tail -4 live.console
exit "$rc"
