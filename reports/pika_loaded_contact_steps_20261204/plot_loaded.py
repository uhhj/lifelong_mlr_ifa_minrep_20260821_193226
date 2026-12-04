"""Plot archived command and feedback for both measured contact settings."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
a,b,reports,out=map(Path,sys.argv[1:])
sys.path.insert(0,str(reports/"piper_pika_three_way_20261204"))
from compare import collect,width
import struct
fig,axes=plt.subplots(2,2,figsize=(10,5.6),sharex="col",layout="constrained")
for col,(p,label) in enumerate(((a,"38 mm trial"),(b,"41 mm trial"))):
    writes,frames,_=collect(p/"wire.pcap")
    targets=[w for w in writes if w.raw[0]==23]
    off=next(w for w in writes if w.raw[0]==10 and w.t>targets[0].t)
    zero=targets[0].t;end=off.t+350_000_000
    valid=[(t,r) for t,r in frames if zero-100_000_000<=t<=end and r["motorstatus.Status"] in ("0x00","0x40")
           and 0<=r["motor.Position"]<=1.67 and abs(r["motor.Current"])<=10000]
    xx=[(t-zero)/1e9 for t,_ in valid]
    axes[0,col].plot(xx,[width(r["motor.Position"]) for _,r in valid],color="#176b80",label="Reported opening")
    for i,w in enumerate(targets):
        r=targets[i+1].t if i+1<len(targets) else off.t
        axes[0,col].hlines(width(struct.unpack_from("<f",w.raw,1)[0]),(w.t-zero)/1e9,(r-zero)/1e9,
                           color="#7a51aa",linestyle="--",label="USB target" if i==0 else None)
    axes[1,col].plot(xx,[r["motor.Current"] for _,r in valid],color="#196f64",linewidth=.95)
    axes[1,col].axhline(-1000,color="#8b5668",linewidth=.8,linestyle=":")
    for ax in axes[:,col]:
        ax.axvline((off.t-zero)/1e9,color="#c33d37",linestyle=":",label="Disable write")
        ax.grid(alpha=.18)
    axes[0,col].set_title(label)
    axes[1,col].set_xlabel("Time since close command (s)")
axes[0,0].set_ylabel("Reported opening (mm)")
axes[1,0].set_ylabel("Motor current field (mA)")
axes[0,1].legend(loc="center left",fontsize=8)
fig.savefig(out,dpi=145)
