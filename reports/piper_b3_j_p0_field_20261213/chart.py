"""Draw only relative kinematic and model diagnostics, no camera images."""
import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
P=Path(__file__).resolve().parent
e=json.loads((P/'evidence.json').read_bytes())
for f in [Path("C:/Windows/Fonts/msyh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")]:
    if f.exists():
        fm.fontManager.addfont(str(f))
        mpl.rcParams["font.family"]=fm.FontProperties(fname=str(f)).get_name()
        break
ink, muted,green,blue,red,gold="#19334D","#50657C","#04795F","#2C60B0","#B94532","#AD6910"
mpl.rcParams.update({"text.color":ink,"xtick.color":muted,"ytick.color":muted,"axes.unicode_minus":False,"font.size":10.5})
fig=plt.figure(figsize=(11.8,5.65),dpi=135)
fig.text(.05,.909,"B3    闭爪之前，三次实测都已沿同一侧偏移",fontsize=18,weight='bold')
fig.text(.05,.84,"以训练示范的外拉轴为参考，横向正负表示相反的两侧。第三轮的实际起姿另有异常。",color=muted,fontsize=11)
fig.text(.05,.738,"实测前 48 步的横向位移（mm）",weight='bold',fontsize=12)
fig.text(.555,.738,"相同输入下，前 6 个动作块的平均横向预测（mm）",weight='bold',fontsize=11.5)
a=fig.add_axes([.093,.238,.357,.437])
b=fig.add_axes([.593,.238,.346,.437])
for ax in (a,b):
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis='y',color='#DFE6EE',lw=.7)
    ax.axhline(0,color=muted,lw=.9)
for idx,(c,s) in enumerate(zip([green,blue,gold,red],e['runs'])):
    x,y=zip(*s["early_profile"])
    a.plot(x,y,color=c,marker='o',ms=5,lw=2,markeredgecolor="white",markeredgewidth=.5,label='J35' if not idx else f'第 {idx} 轮')
    a.text(49,y[-1]+[0,-.2,2.8,-3.1][idx],f"{s['side_shift48']:+.1f}",va='center',color=c,weight='bold',fontsize=9.7)
a.set_xlim(0,48)
a.set_xticks(x)
a.set_ylim(-39,51)
a.set_yticks([-30,-15,0,15,30,45])
a.legend(ncol=4,loc='upper center',bbox_to_anchor=(.49,-.16),frameon=False,columnspacing=.85,handlelength=1.25,fontsize=9.7)
for n,(key,c,label) in enumerate([('J35',green,'原 J35'),('P10',blue,'新 J-P0 第 10 轮')]):
    for i,row in enumerate(e['models']['comparison'][key]['runs'][1:]):
        value=row['mean_6'][1]
        at=i+(n-.5)*.34
        b.bar(at,value,width=.3,color=c,label=label if not i else None)
        b.text(at,value+(1 if value>0 else -1.3),f"{value:+.2f}",color=c,va='center',ha='center',fontsize=9.3,weight='bold')
b.set_xticks(range(3),['第一轮','第二轮','第三轮'])
b.set_ylim(-16,11)
b.set_yticks([-15,-10,-5,0,5,10])
b.legend(loc="upper center",ncol=2,bbox_to_anchor=(.5,-.16),frameon=False,fontsize=9.7)
fig.text(.05,.041,"左图根据六轴反馈估计各自相对起点的位移。右图每次从归档姿态出发，只比较单块末点方向，不代表换模型后实际能走到的位置。",fontsize=9.8,color=muted)
fig.savefig(P/'approach.png',dpi=135)
