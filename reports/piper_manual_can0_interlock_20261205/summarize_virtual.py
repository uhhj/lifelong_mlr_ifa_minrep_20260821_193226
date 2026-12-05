"""Export and plot the target coordinates and speed fields from three vcan runs."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build(directory):
    runs = [json.loads((directory / f"round{i}.json").read_text()) for i in range(1, 4)]
    fig, axes = plt.subplots(4, 1, figsize=(8.7, 8.1), sharex=True, layout="constrained",
                             gridspec_kw={"height_ratios":[1,1,1,.56]})
    palette = ["#0e69b8", "#b44326", "#158068", "#6a5388", "#bf8432", "#455463"]
    lines = []
    small = []
    with (directory / "virtual_can_frames.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["run","elapsed_monotonic_ns","can_id","payload_hex"])
        for run in runs:
            writer.writerows((run["run"],ts,f"0x{cid:x}",data) for ts,cid,data in run["raw_can_frames"])
    with (directory / "virtual_can_targets.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["run","target_time_s","mode_time_s","speed_pct",
                         *[f"J{i}_target_deg" for i in range(1,7)],"max_step_deg"])
        for axis,run in zip(axes[:3],runs):
            groups, modes = run["target_groups"], run["speed_modes"]
            start = groups[0]["t_s"]
            t = [r["t_s"]-start for r in groups]
            target = [[val/1000 for val in r["target_mdeg"]] for r in groups]
            assert len(t)==len(modes) and all(m["speed_pct"]==1 for m in modes)
            assert run["max_target_step_deg"]<=.5 and run["idle_s"]==30 and run["idle_frames"]==0
            assert "0x471" not in run["frames_by_id"] and not run["physical_interface_present"]
            for r,m,values in zip(groups,modes,target):
                writer.writerow([run["run"],r["t_s"],m["t_s"],m["speed_pct"],*values,r["step_mdeg"]/1000])
            for j, values in enumerate(zip(*target),1):
                line,=axis.plot(t,values,color=palette[j-1],label=f"J{j}",lw=1.8)
                if run["run"]==1:
                    lines.append(line)
            axis.set_ylabel("Target (deg)")
            axis.set_title(f"Run {run['run']} | {len(t)} joint target groups",loc="left",fontsize=11)
            axis.grid(alpha=.18)
            axes[3].step(t,[m["speed_pct"] for m in modes],where="post",color=palette[run["run"]-1])
            small.append({k:v for k,v in run.items() if k not in ("target_groups","speed_modes","raw_can_frames")})
        axes[3].set_ylim(0,2)
        axes[3].set_yticks([0,1,2])
        axes[3].set_ylabel("Speed (%)")
        axes[3].set_xlabel("Seconds since first target group")
        axes[3].grid(alpha=.18)
        axes[0].legend(handles=lines,loc="upper left",ncol=6,frameon=False)
        fig.suptitle("PiPER manual joint targets | isolated virtual CAN",x=.09,ha="left",fontsize=14)
    fig.savefig(directory/"virtual_can_targets.png",dpi=165)
    notes=dict(virtual_runs=small,nonzero_initial_test=json.loads((directory/"nonzero.json").read_text()),
               os_lock=json.loads((directory/"flock_final.json").read_text()),
               test_hardware_writes=0)
    (directory/"virtual_can_summary.json").write_text(json.dumps(notes,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    build(Path(sys.argv[1]))
