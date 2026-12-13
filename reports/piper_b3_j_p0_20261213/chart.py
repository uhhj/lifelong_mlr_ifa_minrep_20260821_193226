"""Redraw the diagnostic figure from aggregate metrics only."""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.lines import Line2D

P = Path(__file__).resolve().parent
e = json.loads((P/"evidence.json").read_bytes())
for f in [Path("C:/Windows/Fonts/msyh.ttc"), Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")]:
    if f.exists():
        fm.fontManager.addfont(str(f))
        mpl.rcParams["font.family"] = fm.FontProperties(fname=str(f)).get_name()
        break
ink, gray, border = "#182E43", "#49637A", "#DDE6EC"
green, blue, red, ochre = "#037C68", "#3E67AF", "#BA493B", "#AA6612"
mpl.rcParams.update({"text.color": ink, "xtick.color":gray, "ytick.color":ink,
                     "axes.unicode_minus":False, "font.size":11})
r = e['field']['results']
models = [("J35", red, r["J35"]["primary"]), ("J-P0 35", blue, r["P0_35"]["primary"]),
          ("J-P0 10", green, r["selected"]["primary"])]
fig = plt.figure(figsize=(12,7.6),dpi=130,facecolor="white")
fig.text(.048,.924,"J-P0 第 10 轮闭爪后没有重开，外拉在 1.47 秒后才超过 5 mm",fontsize=19,weight="bold")
fig.text(.048,.878,"B3   /   12 月 13 日 19:13:52 场次    ·    185 步原始观测    ·    每 8 步重算，回填各模型自己的夹爪决策",fontsize=11,color=gray)
fig.text(.048,.798,"01    夹爪目标",weight="bold",fontsize=13)
fig.text(.231,.798,"彩色为闭爪或保持，浅灰为张开或释放",color=gray,fontsize=10.5)
a = fig.add_axes([.15,.606,.68,.158])
for i,(name,c,z) in zip([2,1,0],models):
    a.barh(i,185,height=.55,color="#E7EDF2")
    for start,end in z["close_runs"]:
        a.barh(i,end-start+1,left=start,height=.55,color=c)
    a.text(189,i,f"重开 {z['total_reopens']} 次",va="center",fontsize=11,weight="bold",color=c)
a.set_xlim(0,185)
a.set_yticks([2,1,0],[m[0] for m in models])
a.set_xticks([0,32,64,96,128,160,184],["0","32","64","96","128","160","184 步"])
a.tick_params(length=0,pad=7)
a.spines[:].set_visible(False)
fig.text(.048,.497,"02    每个完整动作块的第 8 步外拉预测",weight="bold",fontsize=13)
b = fig.add_axes([.112,.163,.813,.286])
b.axvspan(4.44,5.5,color="#E1F4EA")
b.axhline(0,color=gray,lw=1)
b.axhline(5,color=ochre,ls=(0,(4,3)),lw=1.2)
b.text(5.995,5.8,"+5 mm",ha="right",color=ochre,fontsize=10)
for name,c,z in models:
    d = z["diagnostics"]
    b.plot([x["at"] for x in d],[x["out"] for x in d],lw=2.2,color=c,marker="o",ms=6,
           markeredgecolor='white',markeredgewidth=.8,label=name)
b.text(4.97,9.05,"连续 4 块达标",ha="center",color=green,fontsize=10.5,weight="bold")
b.set_xlim(3.14,6.01)
b.set_ylim(-13,11)
b.set_yticks([-10,-5,0,5,10],["−10","−5","0","+5","+10"])
b.set_xticks([x['at'] for x in d],[f"{x['at']:.2f}" for x in d])
b.text(.99,-.23,"重算时刻（秒）",transform=b.transAxes,ha="right",color=gray,fontsize=10)
b.set_ylabel("投影（mm）",labelpad=9,color=gray)
b.tick_params(length=0,pad=6)
b.spines[:].set_visible(False)
b.set_axisbelow(True)
b.grid(axis="y",color=border,lw=.7)
b.legend(loc="lower right",bbox_to_anchor=(1.01,1.052),ncol=3,frameon=False,fontsize=10.5,columnspacing=1.4)
fig.text(.048,.037,"正值向外，负值向里。每块从当时的实测姿态重新计算，不能累加成抽屉位移。最后一块只用到 1 步，已排除。",fontsize=10.4,color=gray)
fig.savefig(P/"replay.png",dpi=135)
