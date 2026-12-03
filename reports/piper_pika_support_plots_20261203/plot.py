"""Draw the two incident plots from archived files. No hardware access."""
import argparse
import base64
from bisect import bisect_right
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "piper_b1_pika_root_cause_audit_20261202"))
from audit import packets
from replacement_audit import FRAME, read_motor, sdk_width


def read_trace(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def position(payload):
    assert len(payload) == 7 and payload[0] == 0x16 and payload[-2:] == b"\r\n"
    return sdk_width(struct.unpack_from("<f", payload, 1)[0])


def motor_sample(obj):
    m, s = obj["motor"], obj["motorstatus"]
    return (sdk_width(m["Position"]), m["Speed"], m["Current"], int(s["Status"], 16))


def field(folder):
    trace = read_trace(folder / "pika.jsonl")
    assert trace[-1]["complete"] and not trace[-1]["dropped_reads"]
    stop = next(r["mono_ns"] for r in trace if r["event"] == "stop_requested")
    wall, mono = map(int, (folder / "timeline.txt").read_text().split()[:2])
    stream, ends, stamps, targets, disable, pending = bytearray(), [], [], [], [], {}
    completed = Counter()
    for stamp, pkt in packets(folder / "pika.pcap"):
        ns = stamp - wall + mono
        if not trace[0]["mono_ns"] <= ns <= trace[-1]["mono_ns"] + 300_000_000:
            continue
        t = (ns - stop) / 1e6
        urb = pkt[:8]
        if pkt[8:11] == b"S\x03\x02":
            payload = pkt[64:]
            assert urb not in pending
            pending[urb] = payload[0]
            if payload[0] == 0x16:
                targets.append((t, position(payload), payload.hex()))
            elif payload[0] == 0x0a:
                disable.append(t)
        elif pkt[8:11] == b"C\x03\x02" and urb in pending:
            assert struct.unpack_from("<i", pkt, 28)[0] == 0
            completed[pending.pop(urb)] += 1
        elif pkt[8:11] == b"C\x03\x82" and len(pkt) > 64:
            stream.extend(pkt[64:])
            ends.append(len(stream))
            stamps.append(t)
    assert not pending and completed == {0x0b: 1, 0x16: 41, 0x0a: 1}
    sdk = [r["goal_mm"] for r in trace if r["event"] == "pika_target_write_end" and r["outcome"] == "sent"]
    assert len(targets) == len(sdk)
    max_difference = max(abs(t[1] - v) for t,v in zip(targets,sdk))
    assert max_difference < .020
    samples = [(stamps[bisect_right(ends, m.end()-1)], *motor_sample(json.loads(m.group())))
               for m in FRAME.finditer(stream)]
    last = [r for r in samples if r[0] < 0][-1]
    terminal = [base64.b64decode(f["raw_b64"]) for r in trace for f in r.get("frames", [])
                if stop-60_000_000 < f["rx_ns"] < stop]
    assert terminal and all(frame in stream for frame in terminal)
    assert round(last[1], 2) == 78.91 and round(targets[-1][1], 2) == 58.91
    assert len(disable) == 1
    return targets, samples, disable[0], max_difference


def bench(folder):
    trace = read_trace(folder / "trace.jsonl")
    writes = [r for r in trace if r["kind"] == "write_return"]
    targets = [r for r in writes if r["op"] == "position"]
    assert len(targets) == 2
    origin = targets[-1]["t"]
    commands = [((r["t"]-origin)*1000, position(bytes.fromhex(r["hex"])), r["hex"]) for r in targets]
    raw = read_motor((folder / "raw.bin").read_bytes())
    rx = [r for r in trace if r["kind"] == "rx"]
    assert len(raw) == len(rx) == 695
    samples = []
    for r, frame in zip(rx,raw):
        for key in ("width", "speed", "current", "status"):
            assert abs(r[key]-frame[key]) < 1e-8
        samples.append(((r["t"]-origin)*1000,frame["width"],frame["speed"],frame["current"],frame["status"]))
    disable, = [(r["t"]-origin)*1000 for r in writes if r["op"] == "disable"]
    return commands, samples, disable


BLUE, TEAL, RED, GRAY = "#185cb3", "#007e70", "#ac3823", "#445365"


def draw(name, title, subtitle, targets, samples, disable, lower, upper, x_label, notes, path):
    first_disabled = next(r for r in samples if r[0] >= disable and r[4] == 0)
    visible = [r for r in samples if lower <= r[0] <= upper]
    previous = [c for c in targets if c[0] < lower]
    commands = [(lower,previous[-1][1])] if previous else []
    commands += [(c[0],c[1]) for c in targets if lower <= c[0] <= upper]
    commands.append((disable, commands[-1][1]))
    fig, axes = plt.subplots(3,1,sharex=True,figsize=(9.8,7.8),gridspec_kw={"height_ratios":[2.35,1,1]})
    fig.subplots_adjust(top=.79,bottom=.21,left=.117,right=.964,hspace=.14)
    fig.text(.065,.945,title,fontsize=22,weight="bold",color="#152b40")
    fig.text(.065,.895,subtitle,fontsize=12,color=GRAY)
    fig.legend(handles=[
        Line2D([],[],color=BLUE,lw=2.4,drawstyle="steps-post",label="下发目标开度"),
        Line2D([],[],color=TEAL,lw=2.2,marker="o",ms=4,label="夹爪开度反馈"),
        Line2D([],[],color=RED,ls="--",label="主机发出失能"),
        Line2D([],[],color=GRAY,ls=":",label="首次回报失能 0x00")],
        loc="center left",bbox_to_anchor=(.056,.847),ncol=4,frameon=False,fontsize=10,columnspacing=1.5)
    ts=[r[0] for r in visible]
    for ax,i,unit,color in zip(axes,(1,2,3),("开度 (mm)","转速 (rad/s)","回报电流 (mA)"),(TEAL,"#405575","#705077")):
        ax.plot(ts,[r[i] for r in visible],color=color,lw=1.7,marker="o",ms=3,clip_on=True)
        if i > 1:
            ax.axhline(0,color="#9ba7b0",lw=.65)
        ax.axvline(disable,color=RED,ls="--",lw=1.5)
        ax.axvline(first_disabled[0],color=GRAY,ls=":",lw=1.5)
        ax.set_ylabel(unit,fontsize=10)
        ax.set_xlim(lower,upper)
        ax.grid(axis="y",color="#e0e6e9",lw=.7)
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["left","bottom"]].set_color("#adb8c1")
        ax.tick_params(labelsize=10,length=3,color="#98a7b3")
        ax.margins(y=.16)
    tgoal,wgoal=zip(*commands)
    axes[0].step(tgoal,wgoal,where="post",color=BLUE,lw=2.2)
    inside=[c for c in targets if lower <= c[0] <= upper]
    axes[0].scatter([c[0] for c in inside],[c[1] for c in inside],s=25,color=BLUE,zorder=4,marker="s")
    axes[-1].set_xlabel(x_label,fontsize=11,labelpad=7)
    fig.text(.065,.106,notes[0],fontsize=11,color="#24374b",weight="bold")
    fig.text(.065,.065,notes[1],fontsize=10,color=GRAY)
    fig.savefig(path/name,dpi=160,facecolor="white",metadata={"Software":"Matplotlib"})
    plt.close(fig)
    return first_disabled


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field",type=Path,help="pika.pcap, timeline.txt, pika.jsonl")
    parser.add_argument("bench",type=Path,help="trace.jsonl and raw.bin")
    parser.add_argument("--font",help="Chinese font family with regular and bold faces",default="Microsoft YaHei")
    args=parser.parse_args()
    font_manager.findfont(args.font,fallback_to_default=False)
    plt.rcParams.update({"font.family":args.font,"axes.unicode_minus":False})
    cmd,rx,off,delta = field(args.field)
    last=[r for r in rx if r[0]<0][-1]
    disabled=draw("01-rlmi-usb.png","目标收小，夹爪却加速张开",
        "rlmi 原夹爪   /   2026-12-02 23:13:46 北京时间   /   Pika 1.3.4 · USB 0x16",
        cmd,rx,off,-170,180,"相对执行台请求整臂 STOP 的时间 (ms)",
        (f"最后下发 {cmd[-1][1]:.2f} mm。STOP 前最后一帧回报 {last[1]:.2f} mm，转速 +{last[2]:.2f} rad/s。",
         "两条开度曲线均由 USB 抓包中的电机角换算。方点表示实际下发，圆点表示完整回包到达主机。"), HERE)
    print("field",len(cmd),cmd[-1],last,off,disabled,"max command difference",delta)
    cmd,rx,off=bench(args.bench)
    disabled=draw("02-replacement-single-command.png","单发张开指令后，反馈越过目标",
        "替换夹爪   /   2026-12-03 15:11:34 北京时间   /   Pika 1.3.4 · USB 0x16",
        cmd,rx,off,-32,195,"相对最后一条位置指令写完的时间 (ms)",
        (f"请求 60.00 mm。主机在 +{off:.2f} ms 写完失能，夹爪在接近全开处回报约 88.88 mm。",
         "目标取自串口实际写完的字节，反馈取自原始串口回包。正转速表示张开，电流为驱动器回报值。"), HERE)
    print("bench",len(cmd),cmd[-1],off,disabled)
    for folder, names in ((args.field,("pika.pcap","timeline.txt","pika.jsonl")),(args.bench,("trace.jsonl","raw.bin"))):
        for f in names:
            print(f,hashlib.sha256((folder/f).read_bytes()).hexdigest())


if __name__=="__main__":
    main()
