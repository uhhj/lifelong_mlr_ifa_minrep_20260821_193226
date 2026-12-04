"""Plot archived field and expert trajectories and the preprocessed expert replay."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root=Path(sys.argv[1])
report=json.loads((root/"replay.json").read_bytes())
with np.load(root/"private_trace.npz") as z:
    ft,et,field,expert,raw,teach,pred=(z[k] for k in ("field_time","expert_time","field","expert","raw",
                                                  "pred_expert","expert_command"))
side=report["first_differences"]["elapsed_side"]["sec"]
height=report["first_differences"]["elapsed_z"]["sec"]
low=report["field_lowest"]["sec"]
fig, ax=plt.subplots(3,2,figsize=(11.2,8),layout="constrained",sharex="col")
tag=("Lateral to block (mm)","TCP height (mm)","Jaw opening (mm)")
for j,(l,r) in enumerate(ax):
    approaching=et<=report["expert_self"]["contact_s"]+.25
    l.plot(et[approaching],expert[approaching,j],color="#36608b",label="Expert through contact")
    l.plot(ft,field[:,j],color="#bb582a",label="Dec 4 field feedback")
    l.plot(ft,raw[:,j],color="#e18b58",ls="--",lw=.95,label="Field raw ODE command")
    l.axvline(height,color="#8b570d",ls=":",lw=1.3)
    l.axvline(side,color="#5d429f",ls=":",lw=1.3)
    l.axvline(low,color="#526864",ls=":",lw=1.1)
    l.set_xlim(0,5.24)
    l.set_ylabel(tag[j])
    r.plot(et[7:],pred[:,j],color="#36608b",label="Expert command")
    r.plot(et[7:],teach[:,j],color="#bb582a",ls="--",label="ODE on expert history")
    r.axvline(report["expert_self"]["close_command_s"],color="#666",ls=":",lw=1.3)
    r.set_xlim(0,4.1)
    for a in (l,r):
        a.grid(alpha=.25)
ax[0,0].set_title("Time-aligned approach")
ax[0,1].set_title("ODE replay on the original demonstration")
ax[0,0].legend(fontsize=8,loc="upper left")
ax[0,1].legend(fontsize=8,loc="upper left")
ax[-1,0].set_xlabel("Seconds from start")
ax[-1,1].set_xlabel("Seconds at predicted endpoint")
fig.savefig(root/"comparison.png",dpi=160)
