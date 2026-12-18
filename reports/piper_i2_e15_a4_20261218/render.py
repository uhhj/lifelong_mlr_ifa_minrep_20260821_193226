"""Build a self-contained paired replay report with two selectable stage routes."""
from review import *
import sys
from html.parser import HTMLParser
def stamp(x):return x[:2]+':'+x[2:4]+':'+x[4:]
def table(head,rows,cls=''):
    top=''.join(f'<th>{x}</th>'for x in head)
    body=''.join('<tr>'+''.join(f'<td>{x}</td>'for x in row)+'</tr>'for row in rows)
    return f'<div class="scroll"><table class="{cls}"><thead><tr>{top}</tr></thead><tbody>{body}</tbody></table></div>'
def compare_table(rows):
    return table(['指标','A2 · E23','A4 · E18'],rows,'scores')
def pill(v):return '<span class="ok">保持张开</span>' if v else '<span class="warn">未通过</span>'
def mini(a,b,c):
    return f'<div class="bar"><strong>{a}</strong><div class="track"><i style="width:{100*b/c:.2f}%"></i></div><span>{b} ms</span></div>'
def panel(ver):
    matched=ver=='matched'
    calc=[field(n,ver)for n in MODELS]
    res=[read('field_'+m+'_'+ver)for m in MODELS]
    z=[r['totals']for r in res]
    t=[read('timing_'+m)[ver]for m in MODELS]
    dur=[read('durations_'+m)[ver]for m in MODELS]
    demos=[read('demonstrations')['test'][m][ver]['counts']for m in MODELS]
    fmt=lambda v,p=None:[q[v] if p is None else q[v][p] for q in calc]
    time=fmt('reclose_ms')
    labels=[stamp(q['window']) for q in read('field_index')['logs']]
    notes=['首闭前约 867 ms 已开始持续闭合，两个模型相同。',
           '提前窗口少 8 个，A4 仍连续提前约 667 ms。',
           '提前闭爪减少 3 个窗口。前三条仅评价接近把手。',
           '现场确认原 M7 成功。两组放块后约 533 ms 都重闭，A4 在接近时还多了 2 个提前窗口。',
           '木块重闭从 3 个窗口减至 1 个，首次重闭距下一计划闭爪约 1.27 秒。',
           'A4 的放块重闭仅比下一计划闭爪早 33 ms，两组在搬运末端仍提前约 66 ms 松爪。',
           'A4 消除了参考松把手前约 100 ms 的误松和木块重闭，两次释放都通过。仍有提前闭爪。',
           'A4 的把手误松集中在这条，首次约早 367 ms。放块后仍重闭，首次约早 1.17 秒。']
    detail=[];bars=[]
    for i,label in enumerate(labels):
        pair=[r['records'][i]for r in res]
        rows=[['提前闭爪窗口',*[x['early']for x in pair]],
              ['最长连续提前闭合',*[f"{a[i]['longest_ms']:.0f} ms"for a in t]],
              ['首闭前目标切换次数',*[x['switches']for x in pair]]]
        if i>=3:
            block=[a[(i-3)*2+1]['post']for a in dur]
            rows+=[['把手 / 木块误松次数',*[f"{x['handle']['lost']} / {x['block']['lost']}"for x in pair]],
                ['松把手且稳定',*[pill(x['handle']['strict'])for x in pair]],
                ['松木块且稳定',*[pill(x['block']['strict'])for x in pair]],
                ['木块重闭次数 / 窗口',*[f"{x['episodes']} / {x['rows']}"for x in block]],
                ['首次重闭距下次计划闭爪',*[f"{q[i]['block']['before_next_ms']:.0f} ms"
                  if q[i]['block']['before_next_ms']is not None else '无重闭'for q in t]]]
            bars.append(f'<div class="barcase"><b>{label}</b>'+''.join(mini(k,round(a['ms_total']),350)
                        for k,a in zip(MODELS,block))+'</div>')
        l,r=[x['early']for x in pair]
        mark=f"{l} → {r} 个提前窗口"if i<3 else f"{block[0]['rows']} → {block[1]['rows']} 个重闭窗口"
        detail.append(f'<details><summary><b>{label}</b><span>{mark}</span></summary><p>{notes[i]}</p>'+compare_table(rows)+'</details>')
    score=compare_table([
         ['有提前闭爪的记录 /8',*[q['episodes_with_early']for q in z]],
         ['提前闭爪窗口 /990',*fmt('early')],['排除首闭前最后 6 个窗口后仍提前',*fmt('outside6')],
         ['首次参考闭合前的目标切换',*fmt('switches')],
         ['抓取窗口漏发闭爪 /10',*[q['handle']['missed']+q['block']['missed']for q in z]],
         ['外拉正确保持 /334',*[q['handle']['held']for q in z]],
         ['搬运正确保持 /480',*[q['block']['held']for q in z]],
         ['夹持阶段误松次数',*fmt('lost')],['夹持时错误闭合档位的窗口',*fmt('wrong')],
         ['有效主动松爪 /10',*fmt('active')],['主动松爪且稳定 /10',*fmt('strict')],
         ['放块后发生重闭的记录 /5',*[q['block']['all_reverse']for q in z]],
         ['重闭区间数',*fmt('reclose_spans')],['重闭窗口',*fmt('reclose_rows')],
         ['后续计划闭爪持续命中 /10',*fmt('next')],
         ['两次主动释放都稳定 /5',*fmt('both')],['含接近的两段均通过 /5',*[q['full_both']for q in z]]])
    recovery_table=compare_table([
         ['误设上一目标后补闭并保持 /10',*fmt('retry_close',1)],
         ['误设上一目标后补松并保持 /10',*fmt('retry_release',1)],
         ['模拟漏发后 6 个窗口内补闭 /50',*fmt('probe_close',0)],
         ['补闭并保持至检查结束 /50',*fmt('probe_close',2)],
         ['模拟漏发后 6 个窗口内补松 /50',*fmt('probe_release',0)],
         ['补松并保持至检查结束 /50',*fmt('probe_release',2)],
         ['其中木块补松并保持 /25',*[sum(u['release'][2]for b in group[1::2]for u in b['levels'])for group in dur]],
         ['测试示范纠错命中 /82',*[q['hit']for q in demos]],
         ['测试示范纠错并保持 /82',*[q['kept']for q in demos]],
         ['测试有效位置目标错误 /3,317',*[q['errors']for q in demos]],
         ['测试示范达标抓放段 /16',*[q['segment']for q in demos]],
         ['测试示范两段均通过 /8',*[q['full']for q in demos]]])
    note=('沿用原日志的 5/30 mm 档位映射。测试示范沿用原对象区间，便于复核上一轮。' if matched else
          '用各自过去的目标更新原 M3 阶段估计，重新选择 5/30 mm。两组各有 2 个夹持档位错误窗口。')
    cards=[('提前闭爪','101 → 89','8 条都还有提前闭爪'),('重闭累计',f'{time[0]} → {time[1]} ms',
             f'按记录时间戳累计，减少 {(1-time[1]/time[0])*100:.0f}%'),('夹持期误松',f"3 → {calc[1]['lost']} 次",'A4 涉及两条记录')]
    tiles=''.join(f'<article><small>{x}</small><strong>{y}</strong><p>{z}</p></article>'for x,y,z in cards)
    return f"""
<div class="mode {ver}"><p class="hint">{note}</p>
<div class="cards">{tiles}</div>
<section><span class="label">01　主指标</span><h2>纠错得以保留，完整通过仍为零</h2>
{score}<p>有效主动松爪要求抓取时给出正确目标、夹持期持续保持，并在冻结开度时先于原开度增加 1 mm 发出新的张开指令。稳定还要求两种反馈回放中均不重闭。</p></section>
<section><span class="label">02　放块后重闭</span><h2>五条长记录的闭合目标持续时间</h2>
<div class="bars">{''.join(bars)}</div>
<p>时间为目标覆盖的观测间隔之和。20:42:32 仅剩一次比下一次计划闭爪早 33 ms 的反转。20:45:46 的两次松爪都通过，接近把手时仍提前闭爪。</p></section>
<section><span class="label">03　逐条核对</span><h2>展开查看每条记录</h2>{''.join(detail)}</section>
<section><span class="label">04　纠错与留出示范</span><h2>补发成功后，能否保持到检查结束</h2>
{recovery_table}<p>五档模拟在 10 个事件上各重复 5 次。新增 5 个稳定补松机会有 4 个来自 20:45:46。稳定补闭有 3 处改善、1 处退步。原 82 个测试纠错机会中，保持结果逐项相同。</p></section>
</div>"""

def html():
    return """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>I2 · A2 与 A4 夹爪策略回放对照</title><style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f3;color:#193230;font-family:'Segoe UI','Microsoft YaHei',sans-serif;line-height:1.65;font-variant-numeric:tabular-nums}
main{max-width:1010px;margin:auto;padding:32px 22px 60px}
header,section,article{border:1px solid #d9e3df;background:#fff;border-radius:18px}
header{background:#133e3b;color:white;padding:28px 36px;margin-bottom:24px}
p{font-size:14px;color:#526969;margin:12px 0 0}header p{color:#d5e8e4;font-size:16px;max-width:770px}
h1,h2{line-height:1.36;letter-spacing:.01em}h1{font-size:clamp(25px,3.2vw,34px);margin:10px 0}
h2{font-size:22px;margin:3px 0 15px}
.label,header div{font-size:13px;letter-spacing:.08em;font-weight:650;color:#157468}header div{color:#a7d9cb}
input{position:absolute;opacity:0}label{display:inline-block;user-select:none;font-weight:600;background:#dfe8e5;border-radius:8px;font-size:14px;cursor:pointer;padding:8px 17px;margin-right:4px}
input:checked+label{color:white;background:#116d62}input:focus-visible+label{outline:3px solid #a16128}
.mode{display:none}#m:checked~.matched,#c:checked~.causal{display:block}.hint{margin:8px 0 16px}
.cards{display:grid;grid-template-columns:1fr 1.15fr 1fr;gap:12px}
article{padding:17px 23px}article strong{display:block;font-size:clamp(21px,2.6vw,28px);line-height:1.3;color:#0e6f61}
small{font-size:14px;color:#3e5555;display:block;margin-bottom:5px;font-weight:600}article p{margin-top:5px;font-size:13px}
section{margin-top:16px;padding:23px 30px}.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;text-align:right;font-size:15px}
th,td{padding:8px 14px;border-bottom:1px solid #e6edea}
td:first-child,th:first-child{text-align:left;width:57%}td:last-child{font-weight:600;background:#f4faf7}
th{background:#edf3f0;color:#476260;font-size:14px}th:not(:first-child){min-width:104px}
tbody tr:hover td{background:#e0f2ed}
.bars{display:grid;grid-template-columns:1fr 1fr;gap:8px 28px}
.barcase{padding:8px 0}.barcase b{font-size:14px}.bar{display:grid;grid-template-columns:26px 1fr 66px;align-items:center;font-size:13px;gap:6px}
.bar span{text-align:right}.track{height:10px;background:#edf1f0;border-radius:5px;overflow:hidden}.track i{display:block;height:100%;background:#829795;border-radius:5px}
.bar:last-child .track i{background:#008677}.bar:last-child{color:#00685b;font-weight:bold}
details{padding:10px 6px;border-top:1px solid #dbe5e1}summary{cursor:pointer}summary span{float:right;color:#33625f;font-size:14px}
details p{margin:8px 0 14px}.ok{color:#00786b}.warn{color:#984521}
footer{padding:14px 8px;font-size:13px;color:#516460}a{color:#12665e}
@media(max-width:710px){.cards,.bars{grid-template-columns:1fr}article{padding:12px 18px}main{padding:12px}section,header{padding:18px 14px}label{font-size:12px;padding:7px 9px}
th,td{font-size:13px;padding:6px 8px}th:not(:first-child){min-width:74px}h2{font-size:19px}summary span{font-size:12px}}
@media print{body{background:white}main{padding:0}label{display:none}section,article{break-inside:avoid}*{print-color-adjust:exact}td,th{font-size:12px;padding:4px 8px}}
</style></head><body><main><header><div>2026.12.18　/　I2 · E15 六轴冻结　/　夹爪 5 · 30 · 55 mm</div>
<h1>A4 缩短了重闭时间，仍会提前闭爪</h1>
<p>8 条实测记录 · 3,913 个执行窗口 · A2 第 23 轮对照 A4 第 18 轮。只有 5 条记录覆盖两次抓放，其中 1 条通过两次稳定释放。固定输入回放无法给出真机成功率。</p></header>
<input type="radio" name="route" id="m" checked><label for="m">沿用原阶段映射</label>
<input type="radio" name="route" id="c"><label for="c">用自身历史重算阶段</label>
"""+panel('matched')+panel('causal')+"""
<section><span class="label">05　动作分歧</span><h2>辅助分支看到了什么</h2>
<p>3 次明显提前重闭时，阶段分支均将画面识别为刚发出松爪、仍在等待木块脱离。辅助开合分支均偏向张开，最终三分类仍输出闭合。这两个辅助输出只用于训练与诊断。</p>
<p>接近把手时，辅助分支在 990 个窗口中有 977 个判断应张开，主分支为 901 个。搬运时辅助分支只在 419/480 个窗口判断应闭合，主分支为 478/480。直接采用辅助分支会牺牲夹持表现。</p></section>
<section><span class="label">06　有效窗口复核</span><h2>第 8 条测试示范的抓木块事件无法评分</h2>
<p>参考闭爪后遇到 53.106 ms 帧间隔，原数据窗口规则排除了整个 12 帧评分段。A2 与 A4 在之后首个有效位置均给出 30 mm。原指标为 15/16，按有有效输入的事件计算为 15/15。两组均有 4 个严格抓放段通过，原分母 16，有效分母 15。</p></section>
<footer>本地离线报告　·　未操作硬件，未部署，未新增执行条件　·　主指标与逐条数据来自同一批锁定后的回放。</footer>
</main></body></html>"""
def audit(text):
    class Check(HTMLParser):
        def __init__(self):
            super().__init__();self.stack=[]
        def handle_starttag(self,k,attrs):
            assert k not in {'script','iframe','embed','object','img','link'}
            assert not any(n in ('href','src')or n.startswith('on') for n,_ in attrs)
            if k not in ('meta','input'):self.stack.append(k)
        def handle_endtag(self,k):assert self.stack.pop()==k
    p=Check();p.feed(text);p.close()
    assert not p.stack and text.count('<details>')==16 and text.count('<table')==20
    assert '800 → 333 ms' in text and '800 → 399 ms' in text
if __name__=='__main__':
    page=html()
    audit(page)
    Path(sys.argv[1]).write_text(page,encoding='utf8')
