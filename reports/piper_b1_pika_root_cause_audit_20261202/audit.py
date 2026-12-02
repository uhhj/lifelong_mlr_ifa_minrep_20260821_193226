"""Offline audit of recorded Pika USB data, gripper motion and execution timing."""
import argparse
import base64
import bisect
import json
import re
import statistics
import struct
from collections import Counter
from pathlib import Path

MOTOR = re.compile(rb'\{\s*"motor"\s*:\s*\{')
DECODER = json.JSONDecoder()


def records(path):
    with path.open("rb") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def usable_motor(frame):
    raw = frame.get("usb_frame")
    if raw is None:
        raw = base64.b64decode(frame["raw_b64"])
    return json.loads(raw)


def brief(frame):
    obj = usable_motor(frame)
    return [frame["rx_ns"], frame["width_mm"], obj["motor"]["Current"],
            obj["motor"]["Speed"], obj["motor"]["Position"], obj["motorstatus"]["Voltage"],
            obj["motorstatus"]["Status"], obj["motorstatus"]["DriverTemp"],
            obj["motorstatus"]["MotorTemp"]]


def interval(numbers):
    return [round(min(numbers), 3), round(max(numbers), 3)] if numbers else None


def trajectory(samples, stop):
    pre = [v for v in samples if stop - 55_000_000 <= v[0] <= stop]
    onset = next(v for v in pre if v[2] > 500)
    prev = next(v for v in reversed(samples) if v[0] < onset[0])
    terminal = [v for v in samples if onset[0] <= v[0] <= stop]
    # Adjacent samples can arrive in the same host read. Integrate the device-reported
    # speeds on the host receipt times only as a consistency check, not as encoder truth.
    integral = sum((a[3]+b[3])/2*(b[0]-a[0])/1e9 for a,b in zip(terminal,terminal[1:]))
    def vals(v):
        return [round((v[0]-stop)/1e6,3),round(v[1],3),v[2],v[3]]
    return onset[0],dict(previous=vals(prev), first_above_500=vals(onset),
        last_before_stop=vals(terminal[-1]), n_complete_from_marker=len(terminal),
        integral_speed_rad=round(integral,4),
        encoder_delta_rad=round(terminal[-1][4]-onset[4],4),
        voltage_v=interval([v[5] for v in pre]), status=sorted({v[6] for v in pre}),
        driver_temp_c=interval([v[7] for v in pre]), motor_temp_c=interval([v[8] for v in pre]))


def manual(root):
    rows=[]
    for path in sorted(root.glob("sdk-*.json")):
        report=json.loads(path.read_bytes())
        goals=report.get("goals",[])
        row=dict(id=path.stem, goals=len(goals),
                 goals_with_observed_value=sum(g.get("observed_mm") is not None for g in goals))
        frames=[brief(v) for v in report.get("last_motion_frames",[])]
        row["frames"]=len(frames)
        if goals and frames:
            goal=goals[-1]
            stop=report.get("disable_requested_ns") or report.get("fault_or_stop_ns")
            if stop:
                during=[x for x in frames if goal["request_ns"] <= x[0] <= stop]
                after=[x for x in frames if stop < x[0] <= stop+120_000_000]
                together=during+after
                row.update(start=round(goal["start_mm"],3),target=goal["target_mm"],
                           duration_ms=round((stop-goal['request_ns'])/1e6,2),
                           before_width_mm=interval([x[1] for x in during]),
                           after_width_mm=interval([x[1] for x in after]))
                if during:
                    # Group isolated angle discontinuities by requiring BOTH neighbors near each other.
                    jumps=[x for a,x,b in zip(together,together[1:],together[2:])
                           if abs(a[1]-b[1])<1.5 and min(abs(x[1]-a[1]), abs(x[1]-b[1]))>=8]
                    row["isolated_spikes_mm"]=[round(v[1],3) for v in jumps]
                    # Save brief trajectory landmarks only; no raw payloads.
                    row["first_increase"] = next(([round((b[0]-goal["request_ns"])/1e6,2),
                        round(b[1],2),b[2],b[3]] for a,b in zip(during,during[1:])
                        if b[1]>goal["start_mm"]+1 and b[3]>0.3 and b[1]>a[1]),None)
                    row["last_samples"]=[[round((x[0]-stop)/1e6,2),round(x[1],2),x[2],x[3]]
                                         for x in during[-4:]+after[:4]]
        rows.append(row)
    return rows


def packets(path):
    with path.open("rb") as f:
        header=f.read(24)
        if header[:4]!=bytes.fromhex("d4c3b2a1") or struct.unpack_from("<I",header,20)[0]!=220:
            raise ValueError("Expected little-endian DLT_USB_LINUX_MMAPPED")
        while rec:=f.read(16):
            seconds,us,size,wire=struct.unpack("<IIII",rec)
            raw=f.read(size)
            if len(raw)!=size or size<64:
                raise ValueError("Short pcap record")
            yield (seconds*1_000_000+us)*1000,raw


def usb_window(pair,begin,end):
    wall,mono=map(int,(pair/"timeline.txt").read_text().split()[:2])
    stream=bytearray()
    offsets,times=[],[]
    tx=[]
    outstanding={}
    done=Counter()
    errors=Counter()
    for wall_ns,p in packets(pair/"pika.pcap"):
        t=wall_ns-wall+mono
        if t<begin-30_000_000: continue
        if t>end+30_000_000: break
        ep=p[8:11]
        in_window=begin<=t<=end
        status=struct.unpack_from("<i",p,28)[0]
        if in_window and p[8]==67 and status: errors[str(status)]+=1
        if ep==b"C\x03\x82" and len(p)>64:
            times.append(t)
            offsets.append(len(stream))
            stream.extend(p[64:])
        elif ep==b"S\x03\x02" and in_window:
            outstanding[p[:8]]=p[64:65].hex()
            if p[64:65]==b"\x16":
                assert len(p)==71 and p[-2:]==b"\r\n"
                tx.append((t,p[64:]))
        elif ep==b"C\x03\x02" and p[:8] in outstanding:
            op=outstanding.pop(p[:8]); done[op+":"+str(status)]+=1
    return bytes(stream),offsets,times,tx,dict(done),dict(errors),len(outstanding)


def segments(stream):
    markers=[m.start() for m in MOTOR.finditer(stream)]
    for a,b in zip(markers,markers[1:]):
        item=stream[a:b].strip()
        try:
            d,used=DECODER.raw_decode(item.decode("ascii"))
            complete=all(k in d["motor"] for k in ("Speed","Current","Position")) and all(
                k in d["motorstatus"] for k in ("Voltage","Status","DriverTemp","MotorTemp","BusCurrent"))
        except (KeyError,TypeError,UnicodeError,ValueError):
            complete=False
        yield a,b,complete


def can_feedback(pair,frames,stop):
    wall,mono=map(int,(pair/"timeline.txt").read_text().split()[:2])
    data=[]
    for line in (pair/"can.log").open():
        if "2A8#" not in line:
            continue
        stamp,_,message=line.split()
        sec,frac=stamp[1:-1].split(".")
        t=int(sec)*10**9+int(frac.ljust(9,"0"))-wall+mono
        if t>stop: break
        if t<stop-75_000_000: continue
        payload=bytes.fromhex(message.partition("#")[2])
        data.append((t,int.from_bytes(payload[:4],"big",signed=True)/1000,
                     int.from_bytes(payload[4:6],"big",signed=True)))
    # The CAN effort word and USB current use equal numerical codes in these records.
    # Check raw signed integers without assuming two independent physical sensors.
    usb=[r for r in frames if stop-75_000_000<=r[0]<=stop]
    high_usb=next(r for r in usb if r[2]>500)
    high_can=next(r for r in data if r[2]>500)
    matched=sum(any(abs(r[0]-t)<=18_000_000 and r[2]==code for t,_,code in data) for r in usb)
    brake=next((r for r in data if r[0]>high_can[0] and r[2]<-200),None)
    return dict(usb_samples=len(usb),usb_codes_seen_on_can_within18ms=matched,
                first_above_500_codes=[high_can[2],high_usb[2]],
                can_minus_usb_marker_ms=round((high_can[0]-high_usb[0])/1e6,3),
                can_width_at_marker_mm=round(high_can[1],3),can_last_width_mm=round(data[-1][1],3),
                can_first_braking_from_stop_ms=round((brake[0]-stop)/1e6,3) if brake else None,
                can_first_braking_raw=brake[2] if brake else None)


def stream_audit(pair,rows,onset,stop,policy):
    begin,end=rows[0]["mono_ns"],rows[-1]["mono_ns"]
    raw,offsets,times,tx,done,errors,pending=usb_window(pair,begin,end)
    if not tx:return None
    targets=[t for t,_ in tx]
    assert len(targets)==len(policy)
    arrival=[(event["mono_ns"]-t)/1e6 for event,t in zip(policy,targets)]
    app=b"".join(base64.b64decode(r["raw_b64"]) for r in rows if r["event"]=="pika_usb_read")
    counts=Counter()
    partial_end=[]
    for a,b,complete in segments(raw):
        t=times[bisect.bisect_right(offsets,b)-1]
        if not (targets[0] <= t <= stop): continue
        j=bisect.bisect_right(targets,t)-1
        near=t-targets[j]<=12_000_000
        group="within12ms" if near else "later"
        counts[group+"_all"]+=1
        if not complete:
            counts[group+"_partial"]+=1
            partial_end.append(t)
            # Include the start of the *next* motor, so an intact message that
            # merely shares a prefix cannot count as the identical interruption.
            needle=raw[a:MOTOR.match(raw,b).end()]
            if needle in app: counts["same_partial_in_app"]+=1
    prev_i=bisect.bisect_right(targets,onset)-1
    prev_t,prev_bytes=tx[prev_i]
    first_after=next((t for t in partial_end if t>=onset),None)
    last_before=next((t for t in reversed(partial_end) if t<onset),None)
    return dict(n_positions=len(tx),usb_out_completion=done,usb_error_completions=errors,
        usb_submit_to_app_write_end_ms=interval(arrival),
        median_usb_submit_to_app_write_end_ms=round(statistics.median(arrival),3),
        unmatched_out=pending,groups=dict(counts), last_write_to_current_ms=round((onset-prev_t)/1e6,3),
        previous_matching_payloads=sum(data==prev_bytes for t,data in tx[:prev_i]),
        precursor_contains_control_byte=any(c in (10,13,17,19) for c in prev_bytes[1:5]),
        preceding_partial_to_current_ms=round((onset-last_before)/1e6,3) if last_before else None,
        next_partial_after_current_ms=round((first_after-onset)/1e6,3) if first_after else None)


def stop_excerpt(row):
    stop=row["stop_requested_ns"]
    frames=[brief(f) for f in row["frames"] if f.get("usb_frame") and f["rx_ns"]<=stop]
    terminal=[v for v in frames if stop-75_000_000<=v[0]]
    if not terminal:
        return {"terminal_frames":0}
    result=dict(terminal_frames=len(terminal),end_width=round(terminal[-1][1],2),
                bounds=row.get("bounds_mm"),last75_width=interval([v[1] for v in terminal]))
    # A descriptive screen in historical excerpts, not a hardware fault classifier.
    result["opening_signature"]=any(a[2]>450 and b[3]>1 and c[3]>1 and
        a[1]<b[1]<c[1] and c[1]-a[1]>1 and c[0]-a[0]<=25_000_000
        for a,b,c in zip(terminal,terminal[1:],terminal[2:]))
    return result


def policy_inventory(folder):
    entries=Counter()
    excerpts=[]
    for f in sorted(folder.glob("20*.jsonl")):
        entries["root_event_logs"]+=1
        events=set()
        excerpt=None
        reason=""
        for r in records(f):
            events.add(r.get("event"))
            if r.get("event")=="pika_stop_trace":
                excerpt=stop_excerpt(r)
            if r.get("event")=="end":
                reason=r.get("reason") or r.get("detail") or ""
        if excerpt is not None:
            excerpts.append(dict(run=f.stem,outcome=reason.split("；")[0],**excerpt))
        for ev in sorted(k for k in events if k):
            entries["files_with_"+ev]+=1
    return dict(entries),excerpts


def analyze(workspace):
    folder=workspace/"policy_runs"
    pairs=sorted((workspace.parent/"diagnostics"/"pika_usb_evidence").glob("pair_*"))
    inventory,excerpts=policy_inventory(folder)
    inventory["archived_input_logs"]=sum(1 for _ in folder.glob("20*/inputs.jsonl"))
    result=[]
    for path in sorted(folder.glob("20*/pika.jsonl")):
        rows=list(records(path))
        frames=[brief(v) for r in rows for v in r.get("frames",[])]
        policy=[r for r in rows if r["event"]=="pika_target_write_end"]
        row=dict(run=path.parent.name,complete_frames=len(frames),streamed_targets=len(policy),
                 trace_footer=rows[-1].get("complete"), dropped_reads=rows[-1].get("dropped_reads"))
        result.append(row)
        if not policy:continue
        stop=next(r["mono_ns"] for r in rows if r["event"]=="stop_requested")
        onset,kin=trajectory(frames,stop)
        row["terminal"]=kin
        row["final_target_mm"]=round(policy[-1]["goal_mm"],3)
        again=next((r["mono_ns"] for r in policy if onset<r["mono_ns"]<stop),None)
        braking=next((v[0] for v in frames if onset<v[0]<stop and v[2]<-200),None)
        row["next_write_after_marker_ms"]=round((again-onset)/1e6,3) if again else None
        row["braking_after_marker_ms"]=round((braking-onset)/1e6,3) if braking else None
        inputs=list(records(path.parent/"inputs.jsonl"))
        for cam in ("wrist","external"):
            tm=[r["cameras"][cam]["host_monotonic_ns"] for r in inputs if
                (path.parent/r["images"]["scene"]).is_file()]
            near=min(tm,key=lambda t:abs(t-onset))
            row[cam+"_nearest_image_from_current_ms"]=round((near-onset)/1e6,3)
            row[cam+"_last_image_from_stop_ms"]=round((max(tm)-stop)/1e6,3)
        pair=next((p for p in reversed(pairs) if int((p/"timeline.txt").read_text().split()[1])<onset and
                   onset-int((p/"timeline.txt").read_text().split()[1])<900_000_000_000),None)
        row["usb"]=stream_audit(pair,rows,onset,stop,policy) if pair else None
        if row["usb"]:
            row["can_feedback"]=can_feedback(pair,frames,stop)
    return dict(inventory=inventory,traces=result,manual=manual(folder/"manual_gripper"),
                stop_excerpts=excerpts)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("workspace",type=Path)
    opts=p.parse_args()
    print(json.dumps(analyze(opts.workspace),indent=2,sort_keys=True,ensure_ascii=False))
