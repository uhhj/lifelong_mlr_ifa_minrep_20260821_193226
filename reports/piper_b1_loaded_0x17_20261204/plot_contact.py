"""Render the physical USB target and motor feedback from a private Pika capture."""
from pathlib import Path
import math
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def render(capture, reports, output):
    sys.path.insert(0, str(reports / "piper_pika_three_way_20261204"))
    from compare import collect, width
    writes, frames, _ = collect(capture)
    position, = [entry for entry in writes if entry.raw[0] == 0x17]
    off = next(entry for entry in writes if entry.raw[0] == 0x0a)
    end = off.t + 130_000_000
    valid = [(t, v) for t, v in frames if position.t-100_000_000 <= t <= end and
             0 <= v["motor.Position"] <= 1.67 and abs(v["motor.Current"]) <= 10000]
    trip = next(t for t,v in valid if t >= position.t and abs(v["motor.Current"]) >= 1000)
    disabled = next(t for t,v in valid if t > trip and v["motorstatus.Status"] == "0x00")
    series = [(t, width(v["motor.Position"]), v["motor.Current"]) for t,v in valid]
    fig, (left,right) = plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    times = [(t-position.t)/1e9 for t,_,_ in series]
    left.plot(times,[w for _,w,_ in series],color="#21748b",label="Reported width")
    left.hlines(35,0,(off.t-position.t)/1e9,linestyle="--",color="#8054a5",label="USB target")
    left.axvline((trip-position.t)/1e9,linestyle=":",color="#a32c43",label="Host current trip")
    left.set(xlabel="Time after close request (s)",ylabel="Jaw width (mm)",title="First loaded closure")
    left.legend(fontsize=8)
    zoom=[((t-trip)/1e6,w,c) for t,w,c in series if t>=trip-100_000_000]
    x,w,c=zip(*zoom)
    width_line,=right.plot(x,w,"o-",ms=2.5,color="#21748b",label="Reported width")
    right.set(xlabel="Time from first 1 A sample (ms)",ylabel="Jaw width (mm)",title="Command and drive status")
    current=right.twinx()
    curr_line,=current.plot(x,c,".-",alpha=.7,color="#9b551a",label="Reported current")
    current.set_ylabel("Reported motor current (mA)",color="#9b551a")
    disable=right.axvline((off.t-trip)/1e6,color="#a32c43",ls="--",label="USB disable")
    status=right.axvline((disabled-trip)/1e6,color="#454e64",ls=":",label="First disabled report")
    right.legend(handles=[width_line,curr_line,disable,status],fontsize=7,loc="lower right")
    for a in (left,right):a.grid(axis="x",alpha=.2)
    fig.savefig(output,dpi=150)
    plt.close(fig)

if __name__=="__main__":
    render(*map(Path,sys.argv[1:]))
