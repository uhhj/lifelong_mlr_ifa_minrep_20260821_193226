"""Compare the paired test records and the archived J35 replan projections."""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
D=Path(__file__).resolve().parent
e=json.loads((D/'evidence.json').read_bytes())
for path in [Path('C:/Windows/Fonts/msyh.ttc'),Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')]:
    if path.exists():
        fm.fontManager.addfont(str(path))
        mpl.rcParams["font.family"]=fm.FontProperties(fname=str(path)).get_name()
        break
ink,grey,teal,amber,blue='#1A3048','#53657A','#007A67','#C26A20','#355DBC'
mpl.rcParams.update({'text.color':ink,'xtick.color':grey,'ytick.color':grey,'axes.unicode_minus':False,'font.size':10.4})
s=e['selection']['test']
f=e['field']['results']
fig=plt.figure(figsize=(11.6,7.5),dpi=130)
fig.text(.06,.928,'B3 分阶段训练   /   接近由 J35 负责，闭爪后比较两种标签',fontsize=17,weight='bold')
fig.text(.06,.867,'八条留出示范按相同时间窗口配对。下半图单独检验现场抓住后斜扳的记录。',color=grey,fontsize=11)
a=fig.add_axes([.12,.56,.79,.20])
b=fig.add_axes([.12,.153,.79,.213])
for ax in (a,b):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis='y',lw=.8,color='#DFE7ED')
    ax.set_axisbelow(True)
    ax.set_ylabel('毫米',color=grey,rotation=0,labelpad=23)
fig.text(.06,.804,'01   持握段连续 32 步的末端位置误差',fontsize=12,weight='bold')
leg=[]
for k,c,name in [('CMD',amber,'指令'),('OBS',teal,'实测')]:
    j=0 if k=='CMD' else 1
    y=[r['drift32'] for r in e['episodes'][k]]
    leg.append((k,c,name))
    a.bar([n+(j-.5)*.35 for n in range(8)],y,width=.32,label=name+'标签 · 第 '+str(s[k]['epoch'])+' 轮',color=c)
    for n,h in enumerate(y):
        a.text(n+(j-.5)*.35,h+1.4,f'{h:.1f}',color=c,fontsize=9,ha='center',va='bottom')
a.set_ylim(0,a.get_ylim()[1]*1.16)
a.set_xticks(range(8),['示范 '+str(n+1) for n in range(8)])
a.legend(loc='lower right',bbox_to_anchor=(1.026,1.04),ncol=2,frameon=False)
fig.text(.06,.426,'02   19:13:52 抓住把手后，各次重算的第八步外拉投影',weight='bold',fontsize=12)
b.axhline(5,ls=(0,(3,3)),color=grey,lw=1.2)
b.axhline(0,color=grey,lw=.85)
for k,c,name in [('J35',grey,'J35'),('splice',blue,'直接交接'),*leg]:
    vals=f[k][0]['onset']
    times=[r['at'] for r in vals]
    y=[r['d8'] for r in vals]
    b.plot(times,y,color=c,label=name,lw=2)
    for t,h,r in zip(times,y,vals):
        b.scatter(t,h,color=c if r['closed'] else 'white',edgecolor=c,s=28,linewidth=1.35,zorder=3)
b.set_xticks(times,[f'{t:.2f}' for t in times])
b.legend(loc='lower right',bbox_to_anchor=(1.055,1.046),ncol=4,frameon=False,columnspacing=1.18,handlelength=1.5,fontsize=9.6)
b.text(1,-.25,'重算时刻（秒）',transform=b.transAxes,ha='right',color=grey,fontsize=9.4)
fig.text(.06,.043,'实心点表示整块都要求闭爪或保持，虚线是 +5 mm 统计线。观测固定，分块预测不能相加为抽屉实际行程。',fontsize=10.4,color=grey)
fig.savefig(D/'paired.png',dpi=135)
