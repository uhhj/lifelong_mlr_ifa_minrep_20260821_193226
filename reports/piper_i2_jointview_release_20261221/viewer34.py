"""Build a private standalone timeline from archived paired views. Never publish its populated output."""
from timing34 import *
import sys
LABELS=[
{0:'开始 · 要求张开 55',16:'反馈持续增大',30:'接近 89 mm',42:'越界前最后一帧'},
{140:'闭爪拉把手',300:'达到本轮参考开口的 90%',560:'首次要求松爪',561:'JointView 接管',600:'补发 55 mm',611:'开度增加约 1 mm',624:'超过 50 mm',735:'短暂抓块',788:'再次抓块',855:'木块已抬起',879:'结束时仍持块'},
{135:'首次闭爪',189:'松开重试',214:'再次抓把手',340:'达到本轮参考开口的 90%',437:'角度停止变化',898:'结束前仍保持'},
{126:'闭爪拉把手',202:'达到参考开口的 90%',210:'要求松爪',241:'开度已超过 50 mm',360:'抓块',474:'放块',527:'关抽屉阶段',703:'成功记录末帧'}]
STORIES=[
['第一轮 · 开度异常','目标保持在 55 mm，夹爪却继续张大。最后一次发送后反馈达到 100.28 mm，触发原有越界中止。','用腕图核对两片夹指的实际间距。'],
['第二轮 · 等了 8.70 秒才要求松爪','按本轮松手前开口的 90% 计，约 10.01 秒已经达到，18.71 秒才要求张开。20.16 秒补发一次，实测到 50 mm 已是 21.00 秒。','转入抓块阶段发生在 18.75 秒，早于夹指实际张开。最后已抓起木块，计时结束时仍未发出放块指令。'],
['第三轮 · 外拉后没有松爪','6.34 秒的张开用于重试。7.17 秒重抓后一直要求 5 mm。14.61 秒起，六轴角度连续 15.38 秒没有变化。','俯视图显示抽屉开口比第二轮小。末段仍然在收取新图像和反馈，未进入第四阶段。'],
['M7 · 成功对照','约 6.85 秒达到本次松手前参考开口的 90%，7.14 秒要求松爪。约 0.92 秒后反馈达到 50 mm。','这次为 12 月 17 日的 ODE 历史实测。它与当前模型的起姿、场景和训练方式不完全相同。']]
def produce(dst):
    db=images();data=[]
    for i in range(4):
        r=Trial(i);a,b=smooth(i)
        end=[0,560,898,210][i]
        trace=[]
        for j in range(r.n):
            margin=None if i==3 or r.active[j] else round(float(r.jaw[j,2]-max(r.jaw[j,:2])),4)
            gap=None if j>end or not np.isfinite(b[j])else round(float(b[j]),2)
            phase='M7' if i==3 else 'JointView' if r.active[j] else 'Steady' if r.arm[j]=='steady'else 'Settle / Sustain'
            trace.append([round(float(r.t[j]),4),round(float(r.cam[j]),4),int(r.goal[j]),round(float(r.w[j]),3),
                int(r.ma[j]),gap,margin,phase,round(float(r.us[j]),5),round(float(r.g[j]),5)])
        raw={int(k.split('_')[1]):v for k,v in db.items()if k.startswith(str(i)+'_')}
        assert set(LABELS[i]).issubset(raw)
        for j,img in raw.items():
            assert 0<=j<r.n and get(db,i,j).shape==(480,1280,3)
        marks={}
        for j in LABELS[i]:
            if (i,j) in [(1,300),(2,340),(3,202)]:tag,value='图像',r.cam[j]
            elif (i,j) in [(1,611),(1,624),(3,241)]:tag,value='反馈',r.g[j]
            elif r.us[j]>0:tag,value='USB',r.us[j]
            else:tag,value='决策',r.t[j]
            marks[j]=[tag,round(float(value),5)]
        data.append(dict(marks=marks,start=r.month,info=STORIES[i],focus=[42,560,437,210][i],samples=trace,labels=LABELS[i],frames=raw))
    html=Path('replay34.html').read_text(encoding='utf8')
    assert html.count('__PRIVATE_PAIRS__')==1
    result=html.replace('__PRIVATE_PAIRS__',json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False))
    dst.write_text(result,encoding='utf8',newline='\n')
    print(sum(len(t['frames'])for t in data),sum(len(t['samples']) for t in data),dst.stat().st_size)
if __name__=='__main__':produce(Path(sys.argv[1]))
