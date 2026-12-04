"""Build a diagnostics-only candidate from the existing passive receiver and runner."""
import argparse
from pathlib import Path

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("console source has changed")
    return text.replace(old,new,1)

def build(source, output):
    passive=(source/"passive_fingers.py").read_text(encoding="utf-8")
    runner=(source/"runner.py").read_text(encoding="utf-8")
    passive=replace_once(passive,"        self.error=None\n","        self.error=None\n        self.stop_frame=None\n        self.last_discarded=None\n")
    passive=replace_once(passive,'                    try:\n                        j=json.loads(bytes(buf[a.start():b.start()]))',
        '                    raw=bytes(buf[a.start():b.start()])\n                    try:\n                        j=json.loads(raw)')
    passive=replace_once(passive,'''                        valid=(0<=rad<=1.67 and 21<=float(s["Voltage"])<=27 and math.isfinite(current) and math.isfinite(float(m["Speed"])))
                        sample=(now,width(rad),status if valid else -1,current)
                    except (KeyError,ValueError,TypeError,OverflowError):
                        continue
                    with self.lock: self.queue.append(sample)''','''                        voltage=float(s["Voltage"])
                        speed=float(m["Speed"])
                        invalid_fields=[]
                        if not 0<=rad<=1.67: invalid_fields.append("Position")
                        if not 21<=voltage<=27: invalid_fields.append("Voltage")
                        if not math.isfinite(current): invalid_fields.append("Current")
                        if not math.isfinite(speed): invalid_fields.append("Speed")
                        sample=(now,width(rad),status if not invalid_fields else -1,current)
                    except (KeyError,ValueError,TypeError,OverflowError) as exc:
                        with self.lock:
                            self.last_discarded=(now,raw,type(exc).__name__,str(exc))
                        continue
                    with self.lock:
                        self.queue.append((sample,raw,rad,voltage,speed,status,invalid_fields))''')
    passive=replace_once(passive,'''                row=self.queue.popleft()
                if state.active and (row[2]!=0 or not 64<=row[1]<=68):
                    raise ValueError("预演中夹爪偏离 66 mm 或失能反馈异常")
                state.widths.append(row)''','''                row,raw,rad,voltage,speed,status,invalid_fields=self.queue.popleft()
                if state.active and (row[2]!=0 or not 64<=row[1]<=68):
                    if invalid_fields:
                        reason="invalid_feedback"
                    elif status & 0x40:
                        reason="unexpected_enabled"
                    elif status:
                        reason="nonzero_drive_status"
                    else:
                        reason="opening_outside_64_68_mm"
                    self.stop_frame=(row,raw,rad,voltage,speed,status,invalid_fields,
                                     reason,time.monotonic_ns(),self.last_discarded)
                    raise ValueError("Pika 只读反馈保护："+reason)
                state.widths.append(row)

    def stop_evidence(self):
        if self.stop_frame is None:
            return None
        row,raw,rad,volts,speed,status,invalid,reason,detected,last_discarded=self.stop_frame

        def json_number(value):
            return value if math.isfinite(value) else str(value)

        previous=None
        if last_discarded is not None and last_discarded[0]<=row[0]:
            stamp,raw_previous,error,detail=last_discarded
            previous=dict(source_mono_ns=stamp,raw_hex=raw_previous.hex(),error=error,detail=detail)
        return dict(event="pika_passive_feedback_stop",clock="CLOCK_MONOTONIC",
                    source_mono_ns=row[0],detected_mono_ns=detected,reason=reason,
                    raw_hex=raw.hex(),raw_size=len(raw),
                    position_rad=json_number(rad),opening_mm=json_number(row[1]),
                    speed_rad_s=json_number(speed),voltage_v=json_number(volts),
                    current_ma=json_number(row[3]),status_hex=hex(status),
                    invalid_fields=invalid,last_discarded=previous)''')
    runner=replace_once(runner,'            if was_active and session.checked_usb:\n                # Motor I/O',
'''            if was_active and session.six:
                try:
                    evidence = gripper.stop_evidence()
                    if evidence is not None:
                        log(dict(evidence,stop_requested_ns=stop_at))
                        file.flush()
                        os.fsync(file.fileno())
                except Exception as exc:
                    result += f"；保存只读 Pika 停机触发帧失败：{exc}"
            if was_active and session.checked_usb:
                # Motor I/O''')
    output.mkdir(parents=True,exist_ok=True)
    (output/"passive_fingers.py").write_text(passive,encoding="utf-8")
    (output/"runner.py").write_text(runner,encoding="utf-8")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path)
    ap.add_argument("output",type=Path)
    build(**vars(ap.parse_args()))
