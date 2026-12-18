"""Self-contained, offline comparison. Run with one destination HTML file."""
from review import *
import sys
from html.parser import HTMLParser
def stamp(s):
    return s[:2]+':'+s[2:4]+':'+s[4:]
def ms(x):
    return f'{x:.0f} ms'
def matrix(lines):
    h='<table><thead><tr><th>指标</th>'+''.join(f'<th>{x}</th>'for x in MODELS)+'</tr></thead><tbody>'
    for name,v in lines:
        assert len(v)==4
        h+='<tr><td>'+name+'</td>'+''.join(f'<td>{s}</td>'for s in v)+'</tr>'
    return h+'</tbody></table>'

def block(version):
    rows=[read('field_'+k+'_'+version)for k in MODELS]
    totals=[r['totals']for r in rows]
    stats=[field(k,version)for k in MODELS]
    dur=[read('durations_'+k)[version]for k in MODELS]
    test=[read('demonstrations')['test'][m][version]['counts']for m in MODELS]
    summary=matrix([
        ('首闭前提前窗口 / 990',[s['early']for s in stats]),
        ('忽略首闭前最后 6 个窗口后仍提前',[s['outside6']for s in stats]),
        ('接近把手时开合切换次数',[s['switches']for s in stats]),
        ('抓取窗漏发正确闭爪目标 / 10',[t['handle']['missed']+t['block']['missed']for t in totals]),
        ('外拉正确保持 / 334',[s['handle']['held']for s in totals]),
        ('搬运正确保持 / 480',[s['block']['held']for s in totals]),
        ('夹持期误松次数',[s['lost']for s in stats]),
        ('夹持期闭合档位不对的窗口',[s['wrong']for s in stats]),
        ('合格主动松爪 / 10',[s['active']for s in stats]),
        ('其中重新闭合',[f"{s['qualified_reverse']}/{s['active']}"for s in stats]),
        ('合格松爪后保持张开 / 10',[s['strict']for s in stats]),
        ('松木块后发生重闭的记录 / 5',[s['block']['all_reverse']for s in totals]),
        ('下一次计划闭爪出现连续正确目标 / 10',[s['next']for s in stats]),
        ('两次合格松爪均稳定 / 5',[s['strict_both']for s in totals])])
    bars=[]
    for key,label in [('reclose_rows','两类释放后重闭窗口'),('reclose_wood_rows','其中木块重闭窗口')]:
        body=''.join(f"""<div class="barrow"><b>{k}</b><span class="track"><i style="width:{100*s[key]/40:.1f}%"></i></span>
            <span class="number">{s[key]}</span></div>""" for k,s in zip(MODELS,stats))
        bars.append('<div><h3>'+label+'</h3>'+body+'</div>')
    order=[stamp(v['window'])for v in read('field_index')['logs']]
    cases=''
    for i,t in enumerate(order):
        detail='★'if i==3 else ''
        for j,k in enumerate(MODELS):
            row=rows[j]['records'][i]
            if i>=3:
                handle=row['handle']
                wood=row['block']
                a,b=[v['post']for v in dur[j][(i-3)*2:(i-2)*2]]
                def release(q):
                    if not q['active']:return '夹持未通过'
                    if q['normal']['reverse']:return ms(q['normal']['after_ms'])+' 后重闭'
                    return '<strong>稳定张开</strong>'
                extra=f"""<td>{handle['lost']+wood['lost']}</td><td>{release(handle)}</td>
                  <td>{release(wood)}</td><td>{b['rows']} 帧 · {ms(b['ms_total'])}</td>"""
            else:extra='<td colspan="4">未覆盖完整抓放，只评价接近把手</td>'
            first=f'<td rowspan="4">{detail}{t}</td>'if j==0 else ''
            cases+=f'<tr>{first}<td>{k}</td><td>{row["early"]}</td>'+extra+'</tr>'
    retry=matrix([
        ('强制上一目标错误后补闭 / 10',[s['retry_close'][0]for s in stats]),
        ('强制上一目标错误后补松 / 10',[s['retry_release'][0]for s in stats]),
        ('补松后保持到短窗结束 / 10',[s['retry_release'][1]for s in stats]),
        ('五档漏发后 6 窗口内补闭 / 50',[s['probe_close'][0]for s in stats]),
        ('补闭并保持至长窗结束 / 50',[s['probe_close'][2]for s in stats]),
        ('五档漏发后 6 窗口内补松 / 50',[s['probe_release'][0]for s in stats]),
        ('补松并保持至长窗结束 / 50',[s['probe_release'][2]for s in stats]),
        ('测试示范补对 / 82',[s['hit']for s in test]),
        ('测试示范补对且保持 / 82',[s['kept']for s in test]),
        ('测试示范严格通过抓放段 / 16',[s['segment']for s in test]),
        ('测试示范两次抓放均通过 / 8',[s['full']for s in test])])
    note=('实测回放复用归档中的阶段选择 5 或 30 mm，测试示范沿用原评价中的对象映射。这组数据便于与上轮核对。'
          if version=='matched' else '每组分别用自己过去的目标更新原阶段估计器，由预测阶段选择 5 或 30 mm。没有把示范中的未来对象提供给模型。')
    return f"""
<div class="content {version}">
<p class="read">{note}</p>
<section><div class="sub">01　八条实测记录回放</div><h2>误松、主动松爪与重闭分开统计</h2>
<div class="scroll">{summary}</div>
<p class="muted">合格主动松爪要求按时给出正确目标、在夹持期保持，并在冻结开度的回放分支中于原开度增加 1 mm 前发出松爪。稳定要求原反馈和冻结反馈下都未重闭。</p></section>
<section><div class="sub">02　释放后持续时间</div><h2>每组在 5 条木块记录里都重新闭合</h2>
<div class="pair">{''.join(bars)}</div>
<div class="scroll">{matrix([
 ('两类释放后重闭段数',[s['reclose_spans']for s in stats]),
 ('两类重闭窗口累计覆盖时间',[ms(s['reclose_ms'])for s in stats]),
 ('其中木块重闭段数',[s['reclose_wood_spans']for s in stats]),
 ('木块重闭覆盖时间',[ms(sum(v['post']['ms_total'] for v in a if v['key']=='block'))for a in dur])])}</div>
<p class="muted">这里统计全部 10 个释放阶段，包含夹持未通过的阶段。以相邻图像时间差计时。累计时间反映目标序列，无法量出夹指真实运动或夹持力。</p>
<details><summary>逐条查看 8 次回放的差异</summary><div class="scroll"><table class="each">
<thead><tr><th>窗口打开</th><th>组别</th><th>提前窗口</th><th>误松次数</th><th>把手释放</th><th>木块释放</th><th>木块重闭累计</th></tr></thead>
<tbody>{cases}</tbody></table></div>
<p class="muted">★ 为确认成功的原 M7 现场记录。间隔从预测首次张开算到下一次重新闭合。夹持未通过的段落仍计入末列。</p></details></section>
<section><div class="sub">03　故障注入和留出示范</div><h2>补发成功后，还要继续保持</h2>
<div class="scroll">{retry}</div>
<p class="muted">五档漏发延迟为 0、3、6、9、12 个窗口，10 个事件各重复 5 次。长窗最多 45 个窗口，松爪分支在下一计划闭爪前 6 个窗口结束。50 次和 82 次均是重复探针，不能看作独立真机试验。</p></section>
</div>"""
def html():
    page=TOP + block('matched') + block('causal') + """
<section><div class="sub">04　固定预算与选模</div><h2>同一份采样序列，各更新 2,430 次</h2>
<div class="scroll"><table><thead><tr><th>方案</th><th>夹爪头</th><th>选中轮次</th><th>验证完整通过</th><th>验证分</th></tr></thead>
<tbody>"""
    for k,name,epoch in zip(MODELS,['前次基线','动作历史与开度变化','加入自身递推','递推、GRU 与阶段辅助监督'],[18,23,23,7]):
        val=read('demonstrations')['val'][k]['causal']
        page+=f"<tr><td>{k}</td><td>{name}</td><td>{epoch}</td><td>{val['counts']['full']}/8</td><td>{val['score']:.4f}</td></tr>"
    page+="""</tbody></table></div>
<p class="muted">A0 为历史选定模型，按本轮指标重算验证分。三组从相同的上一版第 14 轮开始。每组使用 50 条训练、8 条验证、8 条测试示范。权重锁定后才读取测试示范和实测回放。</p></section>
<footer>离线对照 · 未修改策略台、E15、夹爪档位或执行条件 · 2026 年 12 月 18 日</footer>
</main></body></html>"""
    return page

TOP="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>I2 夹爪回放 · A0 至 A3</title>
<style>
:root{--ink:#102e36;--slate:#506871;--green:#086e5d;--hair:#dbe5e3;--paper:#fff}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:#eef3f1;font:16px/1.62 "Microsoft YaHei","PingFang SC",system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1112px;padding:36px 38px;margin:auto}
header{border-radius:15px;padding:25px 34px;background:#15383e;color:white;margin-bottom:20px}
header p{color:#d9eae7;font-size:16px;margin:0;max-width:870px}header div{font-weight:bold;color:#96e6cd;letter-spacing:1px}
h1{font-size:clamp(26px,4vw,42px);line-height:1.26;margin:14px 0}
h2{margin:5px 0 16px;line-height:1.4;font-size:clamp(20px,2.6vw,27px)}h3{font-size:16px;margin:0 0 12px}
section{padding:24px 32px;border:1px solid var(--hair);border-radius:14px;background:var(--paper);margin:16px 0}
.sub,strong{color:var(--green);font-weight:bold}.sub{font-size:13px;letter-spacing:1px}
.muted,.read,footer{font-size:14px;color:var(--slate);margin:14px 0 0}
footer{text-align:center;padding:12px 0}
label{display:inline-block;border:1px solid #779892;background:white;color:#184f47;padding:9px 18px;cursor:pointer;border-radius:10px;margin-right:7px;font-weight:bold;font-size:14px}
input{position:absolute;width:1px;height:1px;opacity:0}
input:checked+label{background:var(--green);border-color:var(--green);color:white}
input:focus-visible+label,summary:focus-visible{outline:3px solid #a84e26;outline-offset:2px}
#matched:checked~.causal,#causal:checked~.matched{display:none}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:15px}
th,td{padding:9px 13px;text-align:right;border-bottom:1px solid #e0e9e7}
th{color:#375561;background:#eff5f4;font-size:14px}
th:first-child,td:first-child{text-align:left}
tr:hover td{background:#f3f7f6}
table:not(.each) td:not(:first-child){min-width:88px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-bottom:20px}
.pair>div{border:1px solid var(--hair);border-radius:10px;padding:18px 22px}
.barrow{display:grid;align-items:center;grid-template-columns:30px 1fr 28px;gap:10px;font-size:14px;line-height:2.2}
.number{text-align:right} .track{background:#e5ecea;border-radius:2px} .track i{display:block;height:12px;background:#118473;border-radius:2px}
.barrow:first-of-type i{background:#65838c}.barrow:last-of-type i{background:#bf6044}
details{margin-top:18px;border-top:1px solid var(--hair)}summary{padding:14px 0 0;cursor:pointer;font-weight:bold;color:var(--green)}
.each{font-size:13px}.each tbody tr:nth-child(4n+1){border-top:2px solid #9eb6b3}
@media(max-width:750px){main{padding:16px 12px}section,header{padding:20px 16px}.pair{grid-template-columns:1fr}
label{font-size:13px;padding:8px 10px}th,td{padding:8px 9px}table{font-size:14px}.read,.muted,footer{font-size:13px}}
@media print{body,main{background:white;padding:0}*{print-color-adjust:exact}section{break-inside:avoid}label{display:none}
table{font-size:12px}.scroll{overflow:visible}table:not(.each) td:not(:first-child){min-width:49px}th,td{padding:5px 8px}}
</style></head><body><main>
<header><div>I2　/　MLR+IFA · E15 六轴固定　/　5 · 30 · 55 mm</div>
<h1>纠错能补回，放块后仍会重闭</h1>
<p>8 条归档，共 3,913 个执行窗口。A1 的重闭时间最短，A3 的夹持误松最少。三组都没有改善首次提前闭爪，五条长记录也都没有通过两次连续稳定释放。</p></header>
<input id="matched" type="radio" name="mode" checked><label for="matched">沿用原阶段映射</label>
<input id="causal" type="radio" name="mode"><label for="causal">由自身历史重算阶段</label>
"""
def audit_page(page):
    class Check(HTMLParser):
        def __init__(self):
            super().__init__()
            self.stack=[]
        def handle_starttag(self,k,attrs):
            assert k not in {'script','iframe','embed','object','img','link'}
            assert all(n not in ['href','src']and not n.startswith('on')for n,v in attrs)
            if k not in ['meta','input']:self.stack.append(k)
        def handle_endtag(self,k):
            assert self.stack.pop()==k
    p=Check()
    p.feed(page);p.close()
    assert not p.stack and page.count('<table')==9 and page.count('<details>')==2
    assert '20:50:40' in page and '22:27:36' in page
if __name__=='__main__':
    page=html()
    audit_page(page)
    Path(sys.argv[1]).write_text(page,encoding='utf8')
