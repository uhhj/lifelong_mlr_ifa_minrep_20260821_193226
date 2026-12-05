import json
import math
import sys
from pathlib import Path

def span_hz(times):
    return round((len(times)-1)*1e9/(times[-1]-times[0]),2) if len(times)>1 else None

def pct(values,fraction):
    return round(sorted(values)[math.ceil(len(values)*fraction)-1],2) if values else None

def audit(logs):
    rows=[]
    for path in logs:
        history=[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        h=next((row for row in history if row.get("event")=="preview"),None)
        if not h: continue
        preview=[row for row in history if row.get("event")=="prediction" and row.get("mode")=="preview"]
        command=[row for row in history if row.get("event")=="prediction" and row.get("mode")=="execute" and "sent" in row]
        ends=[row.get("detail") for row in history if row.get("event") in ("end","start_rejected")]
        events={key:sum(row.get("event")==key for row in history) for key in ("start_confirmed","start","gripper_stable","send_interrupted")}
        transport=h.get("gripper_transport",{})
        target_speed=[]; measured_speed=[]
        for left,right in zip(command,command[1:]):
            delta=(right["send_started_ns"]-left["send_started_ns"])/1e9
            if delta>0:
                target_speed.append(max(abs(math.degrees(b-a))/delta for a,b in zip(left["sent"][:6],right["sent"][:6])))
                measured_speed.append(max(abs(math.degrees(b-a))/delta for a,b in zip(left["measured_at_send"][:6],right["measured_at_send"][:6])))
        rows.append(dict(session=path.stem[:15], transport=transport.get("transport"),
                         policy_sha256=h.get("policy",{}).get("sha256"), profile_fps=h.get("policy",{}).get("fps"), preview_count=len(preview),
                         to_first_valid_prediction_s=round((preview[0]["mono_ns"]-h["mono_ns"])/1e9,2) if preview else None,
                         preview_hz=span_hz([row["stamp"] for row in preview]),
                         preview_p50_ms=pct([(r["mono_ns"]-r["stamp"])/1e6 for r in preview],0.5),
                         preview_p95_ms=pct([(r["mono_ns"]-r["stamp"])/1e6 for r in preview],0.95),
                         command_count=len(command), command_hz=span_hz([row["send_started_ns"] for row in command]),
                         can_target_p95_deg_s=pct(target_speed,.95),can_target_max_deg_s=pct(target_speed,1),
                         observed_feedback_p95_deg_s=pct(measured_speed,.95),
                         pika_position_writes=sum(bool(row.get("pika_write_sent")) for row in command),
                         starts=events, log_result=ends))
    return rows

if __name__=="__main__":
    logs_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../policy_runs")
    paths = sorted(logs_dir.glob("2026120[45]_*_B1-native-roi74-six-20261204.jsonl"))
    print(json.dumps(audit(paths),ensure_ascii=True))
