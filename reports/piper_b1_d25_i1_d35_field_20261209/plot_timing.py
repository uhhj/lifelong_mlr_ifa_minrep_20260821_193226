"""Draw goal-hold intervals from actual gripper USB writes, relative to execution start."""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def draw(root):
    def read(file):
        return json.loads((root/file).read_bytes())
    records=read('telemetry.json')
    times={i:t[11:19] for i,t,_ in read('execution_times.json')}
    outcomes={v['time']:v['final_task_success'] for v in read('b1_visual.json')['execution_rows']}
    outcomes.update({v['session_clock']:v['outcome']=='success' for v in read('i1_visual.json')['episodes']})
    plt.rcParams['font.family']='sans-serif'
    plt.rcParams['font.sans-serif']=['Noto Sans CJK JP','Microsoft YaHei','DejaVu Sans']
    colors={70:'#b3cbd6',30:'#984726'}
    fig,axes=plt.subplots(2,1,figsize=(9.1,6.2),sharex=True,gridspec_kw={'height_ratios':[4,7]})
    fig.subplots_adjust(left=.15,right=.94,bottom=.13,top=.85,hspace=.35)
    for ax,(task,title) in zip(axes,[('B1','B1 D25 · 左侧蓝碟'),('I1','I1 D35 · 中间粉碟')]):
        rows=[r for r in records if r['profile'].startswith(task+'-')]
        ax.set_title(title,loc='left',fontsize=12,weight='bold')
        for i,row in enumerate(rows):
            moves=row['gripper_goal_changes']; end=row['wall_execution_s']
            stops=[m['t'] for m in moves[1:]]+[end]
            for m,stop in zip(moves,stops):
                ax.barh(i,stop-m['t'],left=m['t'],height=.49,color=colors[m['target']],zorder=2)
            ok=outcomes[row['time']]
            ax.text(end+.08,i,'落盘' if ok else '未落盘',va='center',fontsize=9,color='#105344' if ok else '#4a5258')
        ax.set_yticks(range(len(rows)),[times[r['time']] for r in rows],fontsize=9)
        ax.set_ylim(len(rows)-.45,-.65);ax.set_xlim(0,7.16)
        ax.set_axisbelow(True);ax.grid(axis='x',color='#e3e8e9',lw=.7)
        ax.spines[['right','top','left']].set_visible(False)
        ax.spines['bottom'].set_color('#afbbbf');ax.tick_params(length=0,pad=5)
    axes[-1].set_xlabel('距实际开始执行的时间（秒）',fontsize=11)
    fig.legend(handles=[Patch(color=colors[70],label='开爪目标 70 mm'),Patch(color=colors[30],label='收爪目标 30 mm')],
               loc='upper center',bbox_to_anchor=(.5,.985),ncol=2,frameon=False)
    fig.savefig(root/'gripper_timing.png',dpi=160,facecolor='white')

if __name__=='__main__':draw(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
