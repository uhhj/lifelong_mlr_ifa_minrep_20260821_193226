"""Plot offline episode outcomes; archive photo overlay is for local review only."""
import json,sys
import subprocess
from pathlib import Path
from decimal import Decimal
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle,Polygon
import numpy as np
from scipy.spatial import ConvexHull


def read(p):return json.loads(p.read_bytes())


def plot_table(g,out):
    fig,axes=plt.subplots(1,2,figsize=(12.2,4.6),sharex=True,sharey=True)
    data=np.array([r['xy_mm'][::-1] for r in g['train']])
    a,b=axes
    for ax in axes:
        v=data[ConvexHull(data).vertices]
        ax.add_patch(Polygon(v,facecolor='#e9f1e9',edgecolor='#508963',lw=1.6,zorder=0))
        ax.set_aspect('equal',adjustable='box');ax.grid(ls=':',lw=.7,alpha=.55)
        ax.set_xlabel('基座 Y（mm）');ax.tick_params(labelsize=9)
    a.set_ylabel('基座 X（mm）')
    for i,rr,color,marker in [(0,data[:50],'#286aa4','o'),(1,data[50:],'#b56310','^')]:
        a.scatter(*rr.T,c=color,marker=marker,s=31,alpha=.82,label=['11 月 23 日（50 条）','12 月 2 日（24 条）'][i])
        v=rr[ConvexHull(rr).vertices];a.plot(*np.vstack([v,v[0]]).T,color=color,ls=':',lw=1)
    c=g['center']['10'];a.scatter(*c['xy_mm'][::-1],s=165,c='#7b245a',marker='*',zorder=5,label='训练最密集摆位（10 个近邻）')
    f=np.array([s['xy_mm'][::-1] for s in g['field'].values()])
    a.scatter(*f[0],s=90,marker='x',color='#cf2837',linewidths=2,zorder=5,label='21:59 实测')
    a.scatter(*f[1],s=80,marker='o',facecolors='none',edgecolors='#cf2837',linewidths=1.6,zorder=5,label='22:40 实测')
    a.set_title('74 条训练示范与两轮实测');b.set_title('16 对未入训换位（同一比例）')
    cmap=plt.get_cmap('tab20')
    for i in range(1,17):
        pair=[s for s in g['holdout'] if s['pair']==i]
        assert len(pair)==2
        v=np.array([s['xy_mm'][::-1] for s in pair]);co=cmap((i-1)%20)
        b.plot(*v.T,'-',color=co,alpha=.75,lw=1.15)
        for j,pt in enumerate(v):
            b.scatter(*pt,s=27,marker='o' if j==0 else 's',color=co,zorder=3)
        # pair index at the first endpoint
        b.annotate(str(i),v[0],xytext=(3,3 if i%2 else -10),textcoords='offset points',fontsize=7,color='#262a30')
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.25),ncol=2,fontsize=9,frameon=False)
    b.legend(handles=[Line2D([],[],color='#508963',label='74 条训练的凸包'),
                      Line2D([],[],color='#627282',marker='o',label='同色线连接同一对木块摆位')],loc='upper center',bbox_to_anchor=(.5,-.25),frameon=False,fontsize=9)
    fig.suptitle('B1 木块在桌面上的位置',fontsize=16)
    fig.subplots_adjust(bottom=.23,top=.9,wspace=.12)
    fig.savefig(out/'table_xy.png',dpi=155,bbox_inches='tight',pad_inches=.18);plt.close(fig)


def plot_j6(g,out):
    fig,ax=plt.subplots(figsize=(8,3.6))
    for i,(subset,color,name) in enumerate([(g['train'][:50],'#286aa4','11 月 23 日'),(g['train'][50:],'#b56310','12 月 2 日')]):
        v=np.array([x['j6_delta_deg'] for x in subset]); y=i+1
        ax.boxplot(v,positions=[y],vert=False,widths=.32,showfliers=False,manage_ticks=False,
                   medianprops={'color':color,'linewidth':2},boxprops={'color':color})
        ax.scatter(v,y+np.random.default_rng(3).uniform(-.10,.10,len(v)),color=color,alpha=.65,s=19)
    for val in [-5.383,-5.208]:
        ax.axvline(val,ls='--',color='#c73d4e',lw=1)
    ax.axvline(0,c='#777',lw=.8);ax.set_yticks([1,2],['11 月 23 日 · 50 条','12 月 2 日 · 24 条'])
    ax.set_xlabel('从起姿到收爪的 J6 反馈变化（°）');ax.set_title('两批示范的 J6 变化，红虚线为两轮实测起姿到低位的变化')
    ax.grid(axis='x',ls=':',alpha=.5);fig.tight_layout();fig.savefig(out/'j6.png',dpi=145);plt.close(fig)


def crop_review(work,g,out):
    diag=work/'offline_diagnostics'
    sys.path.insert(0,str(diag/'b1_vision_contrasts_20261124'))
    from assess import reviewed
    keep={p['id'] for p in g['holdout'] if min(p['margin_mm'],p['margin_alt_mm'])>=0}
    observations=[]
    # Native RGB eval: x=[16,560), y=[96,448). Old equivalent bounds include bottom padding.
    # Native training union: x=[0,576),y=[80,464); intersection: x=[32,544),y=[112,432).
    b=(16,96,560,448); old=(37.5,98.75,562.5,480)
    refrects={'hole':(480,158,528,196), 'pink_tray_far_rim':(204,177,338,194),
              'desk_seam_central':(160,96,550,114), 'red_paper_lower_corner':(297,375,336,408),
              'purple_front_edge':(396,443,495,458),'proximal_arm_edge':(0,347,43,477)}
    def frac(q,b):
        x,y,xx,yy=q;a,c,d,e=b
        return float(max(0,min(xx,d)-max(x,a))*max(0,min(yy,e)-max(y,c))/((xx-x)*(yy-y)))
    def inspect(eid,image):
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        # Approximate the arm's visible dark silhouette, exclude table seam and hole.
        m=np.zeros_like(gray);m[146:,0:390]=255*(gray[146:,0:390]<62)
        n,labels,stats,_=cv2.connectedComponentsWithStats(m)
        i=1+np.argmax(stats[1:,cv2.CC_STAT_AREA]);mask=labels==i
        return dict(id=eid,dark_component_native_fraction=float(mask[96:448,16:560].sum()/mask.sum()),
                    dark_component_old_fraction=float(mask[99:480,38:563].sum()/mask.sum()))
    pics=[]
    for row in reviewed(work,diag/'b1_vision_contrasts_20261124'):
        if row['episode'] not in keep:continue
        p=sorted((row['folder']/'episode0/camera/color/overhead').glob('*.jpg'),key=lambda f:Decimal(f.stem))
        im=cv2.imread(str(p[row['first']+row['close']-18]))
        observations.append(inspect(row['episode'],im))
        if not pics:pics.append(('11 月 23 日 · 域内未入训示范',im))
    from glob import glob
    for run in ['215921','224036']:
        file=next((work/'policy_runs').glob('20261202_'+run+'*_B1-pure-ode74-*.jsonl'))
        records=[json.loads(x) for x in (file.with_suffix('')/'inputs.jsonl').open('rb')]
        record=next(r for r in records if r['mode_at_query']=='execute')
        im=cv2.imread(str(file.with_suffix('')/record['images']['scene']))[:,:640]
        if run=='215921':pics.append(('12 月 2 日 · 21:59 归档',im))
    # Only the private copy uses actual demonstration images.
    fig,ax=plt.subplots(2,2,figsize=(10,6.8))
    for j,(label,im) in enumerate(pics):
        rgb=im[:,:,::-1];ax[j,0].imshow(rgb)
        ax[j,0].add_patch(Rectangle(b[:2],544,352,fill=False,edgecolor='#14ff8c',lw=2))
        ax[j,0].add_patch(Rectangle(old[:2],old[2]-old[0],old[3]-old[1],fill=False,edgecolor='#ffab35',linestyle='--',lw=1.5))
        ax[j,0].set_title(label+' · 原图')
        actual=cv2.resize(rgb[80:464,:576],(288,192),interpolation=cv2.INTER_AREA)[8:-8,8:-8]
        ax[j,1].imshow(actual);ax[j,1].set_title('新版俯视网络实际输入（272×176）')
        for a in ax[j]:a.axis('off')
    fig.suptitle('绿色为新版实际视野，橙色虚线为弱本体版原图中的可见范围');fig.tight_layout()
    fig.savefig(out/'private_crop.png',dpi=145);plt.close(fig)
    return dict(original_hw=[480,640],native_eval=b,old_eval_visible=old,
            landmarks={k:dict(box_native=v,native=frac(v,b),weak=frac(v,old)) for k,v in refrects.items()},
            component_summary={k:np.percentile([v[k] for v in observations],[10,50,90]).tolist() for k in ('dark_component_native_fraction','dark_component_old_fraction')},count=len(observations))


if __name__=='__main__':
    w,out=map(Path,sys.argv[1:3])
    face=subprocess.check_output(['fc-match','-f','%{file}','Noto Sans CJK SC'],text=True).strip()
    font_manager.fontManager.addfont(face)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=face).get_name(),'axes.unicode_minus':False})
    g=read(out/'geometry.json');plot_table(g,out);plot_j6(g,out)
    (out/'crop.json').write_text(json.dumps(crop_review(w,g,out),indent=2)+'\n')
