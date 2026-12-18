"""Render the local Chinese dashboard from reviewed JSON. Self-contained HTML."""
from pathlib import Path
import json, sys
ROOT = Path(__file__).resolve().parent
def data(k):
    return json.loads((ROOT/(k+'.json')).read_bytes())
def tstamp(v):
    return v[:2]+':'+v[2:4]+':'+v[4:]
def pc(a,b):
    return f'{100*a/b:.1f}%'
def bar(u,v):
    return f'<div class="meter"><b style="width:{pc(u,v)}"></b></div>'
def chart():
    r = data('response')
    t = data('interventions')
    d = data('durations')['field']
    h = data('history')['field']['chain']['all']
    m = data('push_review')
    stamps = [tstamp(item['window']) for item in data('verification')['logs']]
    order={(v["i"],v["tag"]):v for v in data("ordering")}
    times=[]
    release = []
    early = []
    for x in r['field']:
        i=x['index']
        a=t[i]['approach']['natural']
        n=d[i]['before']
        early.append(f"""<tr><td>{stamps[i]}</td><td>{'E1' if i<2 else 'E100' if i==2 else 'M7'}</td>
        <td>{a['frames']} / {n}</td><td>{a['starts']}</td><td>{max(d[i]['early_runs'])}</td>
        <td>{a['early_ms']:.0f} ms</td><td>{a['distance']:.1f} mm</td></tr>""")
        if i<3:continue
        for tag,name in [('handle','把手'),('block','木块')]:
            y=x[tag]
            b=y['chain']
            if not b['qualifies']:continue
            first=y['one']
            rev=b['ms_from_usb']
            dt=b['open_until_close_ms']
            def point(k,ms,title):
                return f'<span class="point {k}" title="{title} {ms:.0f} ms" style="left:{pc(ms,1100)}"></span>'
            z0=order[i,tag]
            opened=z0['first']['image']
            marks=point('rise',first,'实测开度开始增加')+point('open',opened,'预测松爪')
            if rev is not None:
                marks+=point('bad',rev,'预测重闭')
                times.append(f"""<tr><td>{stamps[i]} · {name}</td><td>{opened:.0f} → {rev:.0f}</td>
                <td>{z0['first']['decision_proxy']:.0f} → {z0['reverse']['decision_proxy']:.0f}</td>
                <td>{first:.0f}</td><td>{z0['reverse']['before_rise']:.0f}</td></tr>""")
                marks+=f'<i class="stripe" style="left:{pc(opened,1100)};width:{pc(dt,1100)}"></i>'
                note=f'<em>{dt:.0f} ms</em> 后重闭'
            else:
                note='<strong>保持张开</strong>'
            z='★ ' if i==3 else ''
            release.append(f"""<div class="line"><span>{z}{stamps[i]} · {name}</span>
              <div class="track">{marks}</div><span class="right">{first:.0f} ms</span>
              <span class="right">{note}</span></div>""")
    assert len(release)==7
    jaw=[]
    for key,label in [('original','原版第 18 轮'),('change_mean','去掉直接视觉变化信息'),
                      ('change_l3','平滑双路变化'),('both_l3','平滑双路现值与变化'),
                      ('wrist_l3','只平滑腕图'),('overhead_l3','只平滑俯视图')]:
        a=data('ablation')[key]
        v=[x[k] for x in a[3:]for k in ['handle','cube']]
        active=sum(x['active']for x in v)
        reverse=sum(x['reclose']for x in v)
        jaw.append(f"""<tr><td>{label}</td><td>{sum(x['early']for x in a)}</td><td>{sum(x['switch']for x in a)}</td>
        <td>{sum(x['lost']for x in v)}</td><td>{active}/10</td><td>{reverse}/{active}</td><td>{active-reverse}/10</td></tr>""")
    motion=[]
    for k,label in [('seen','六轴训练的 10 条'),('other','其余 40 条训练示范'),
                    ('val','验证示范 8 条'),('test','测试示范 8 条'),('field','M7 归档 5 条')]:
        u=sum(a['motion']['stroke']['modal']for a in m[k])
        v=sum(a['motion']['stroke']['n']for a in m[k])
        motion.append(f'<div class="motion"><span>{label}</span>{bar(u,v)}<b>{pc(u,v)}</b><small>{u} / {v}</small></div>')
    views=data('cross_views')
    state=data('cross_state')
    swaps=[]
    for kind,k,label in [('orig','','原始输入'),('views','overhead','俯视图'),('views','wrist','腕图'),
                         ('state','width','夹爪开度'),('state','arm','六轴角度历史'),('state','offset','对齐末帧角度，保留变化'),
                         ('state','trend','仅换角度变化，保留末帧'),('state','full','六轴与开度')]:
        vals=[]
        for key in ['val','test','field']:
            entry=views[key]
            if kind=='orig':u=entry['reference']
            elif kind=='views':u=entry['donors']['seen']['counts'][k]
            else:u=state[key]['counts'][k]
            vals.append(f'<td>{pc(u[1],u[0])}</td>')
        swaps.append('<tr><td>'+label+'</td>'+''.join(vals)+'</tr>')
    ab=data('screen')
    ranks=[]
    for num,item in sorted(ab['val'].items(),key=lambda kv:-kv[1]['score']):
        p=item['totals']['push'];z=item['totals']['retract']
        def score(tag):
            if num in ab[tag]:return f"{ab[tag][num]['score']:.3f}"
            return '—'
        ranks.append(f"""<tr><td>E{num}</td><td>{p[1]}/{p[0]}</td><td>{p[2]}/{p[0]}</td>
            <td>{z[1]}/{z[0]}</td><td>{item['score']:.3f}</td><td>{score('test')}</td><td>{score('field')}</td></tr>""")
    return HEADER + f"""
<div class="top"><div><b>I2</b> &nbsp; / &nbsp; PiPER · MLR+IFA</div><span>2026.12.18　离线复核</span></div>
<h1>为什么松爪后又闭合，<br>抽屉也推不稳？</h1>
<p class="intro">夹爪容易在等待松开时重闭。关抽屉时，六轴在行程中段最容易偏离推进方向。</p>
<div class="band">
<div><b>93<span> / 990</span></b>接近把手时提前闭爪的窗口</div>
<div><b>5<span> / 7</span></b>合格主动松爪后又重闭</div>
<div><b>46.6<span>%</span></b>在 M7 记录上推进方向正确</div>
</div>
<p class="caption">固定输入回放 · 8 条记录 / 3,913 个窗口 · E15 六轴冻结 / 夹爪续训第 18 轮 · 5 / 30 / 55 mm。重叠窗口的比例不能换算成实机成功率。</p>
<section>
<div class="eyebrow">01　松爪时序</div>
<h2>5 次重闭均早于原记录中夹爪张开 1 mm</h2>
<p>以原 M7 写入 55 mm 的 USB 时间为零点。图中预测取回放窗口的图像时刻，实测取原 M7 的反馈时间。两条时间线不会互相改变。</p>
<div class="legend"><span><i class="icon open"></i>预测松爪</span><span><i class="icon bad"></i>预测重新闭爪</span>
<span><i class="icon rise"></i>原记录开度增加 1 mm</span></div>
<div class="scroll"><div class="timeline">
<div class="line axis"><span>窗口时间与对象</span><div class="ticks"><span>0</span><span>275</span><span>550</span><span>825</span><span>1,100 ms</span></div>
<span class="right">反馈时刻</span><span class="right">松爪后经过</span></div>
{''.join(release)}
</div></div>
<p class="caption">★ 原 M7 已确认成功。另 3 个阶段在规定夹持期已提前松开，被单独统计。两次木块分别早 33、66 ms，一次把手早 367 ms。</p>
<div class="two">
<div><h3>开度反馈延迟</h3>
<p>只改开度数值，按示范中位时延开始变化仍重闭 5/7 次。下一次反馈直接改成 55 mm，仍重闭 4/7 次。画面和受力未随之变化。</p></div>
<div><h3>上一目标的作用</h3>
<p>只把上一目标分别换成 5、30、55 mm，{h['invariant']:,} / {h['n']:,} 个窗口最终开合相同。17 次提前闭爪和 5 次重闭均偏向闭合。</p></div>
</div>
<details><summary>核对 5 次重闭的图像和发送时间</summary><div class="scroll"><table>
<thead><tr><th>窗口与对象</th><th>图像时刻</th><th>发送开始时刻</th><th>反馈时刻</th><th>重闭早于反馈</th></tr></thead>
<tbody>{''.join(times)}</tbody></table></div>
<p class="caption">单位为毫秒。箭头从回放首次松爪指向首次重闭。发送开始取原 M7 同一窗口的时间，仅用于估计时序。E15 未在这些回放中连接硬件。</p></details>
<details><summary>逐条查看接近把手的提前量</summary>
<div class="scroll"><table><thead><tr><th>打开时刻</th><th>记录来源</th><th>提前窗口</th><th>段数</th><th>最长连续帧</th><th>首次提前</th><th>末端位置差</th></tr></thead>
<tbody>{''.join(early)}</tbody></table></div>
<p class="caption">相对原记录第一次闭爪指令统计。位置差由名义正运动学估算，表示两时刻的末端距离，无法量出夹指到把手的真实间隙。</p></details>
<details><summary>比较平滑与去掉视觉变化信息后的整段回放</summary>
<div class="scroll"><table><thead><tr><th>直接输入分类头的特征</th><th>提前帧</th><th>接近切换</th><th>夹持误开</th><th>主动松爪</th><th>随后重闭</th><th>松后稳定</th></tr></thead>
<tbody>{''.join(jaw)}</tbody></table></div>
<p class="caption">用最近 3 帧均值替换相应输入。松后稳定要求正确夹持、主动释放且原记录反馈下没有重闭。各项均为诊断，策略台保持原设置。</p></details>
</section>
<section><div class="eyebrow">02　关抽屉方向</div><h2>推进时，训练过和没训练过的轨迹差距很大</h2>
<p>在放块后向前行程中，取未来 6 次末端反馈沿 +Y 前进超过 4 mm 的窗口，检查 E15 首选动作的方向。每行给出正确窗口数与总窗口数。</p>
<div class="motions">{''.join(motion)}</div>
<p class="caption">六轴增量模型只用过最前 10 条。夹爪分类头使用全部 50 条。M7 按推进行程分成三段，方向正确的窗口分别为 54/110、8/72、48/54。</p>
<h3>按行程配对，替换一类输入后再回放</h3>
<div class="scroll"><table><thead><tr><th>替换的输入</th><th>验证集</th><th>测试集</th><th>M7 归档</th></tr></thead><tbody>{''.join(swaps)}</tbody></table></div>
<p class="caption">将每个原窗口与 10 条六轴训练示范中进度最接近的窗口分别配对。更新特征时保留原位姿作为动作增量的起点。配对用到了整段行程，仅供解释依赖关系，无法直接在线使用。</p>
<details><summary>查看 13 个轮次的关抽屉对照</summary><div class="scroll"><table>
<thead><tr><th>轮次</th><th>验证正向</th><th>验证轴向主导</th><th>验证回撤</th><th>验证分</th><th>测试分</th><th>M7 分</th></tr></thead>
<tbody>{''.join(ranks)}</tbody></table></div><p class="caption">验证分按每条记录等权，推进轴向主导占 65%，回撤方向占 35%。只复测原 E15 和验证分最高的 E40。表内横线表示未复测。</p></details>
</section>
<section><div class="eyebrow">03　下一轮实验</div><h2>先验证夹爪时序，再单独评估关抽屉</h2>
<ol><li><b>保留现有 E15 前段。</b>给夹爪头补充最近一次开合方向、切换后经过的时间、开度变化与当前阶段。用模型自己的历史训练连续片段。</li>
<li><b>保留真实纠错能力。</b>分别测正常响应、慢响应、漏发与真实夹空。检查纠正后能否稳定保持，以及能否完成下一次正常闭爪。</li>
<li><b>分开检验末段方向。</b>对照相对位姿、推进行程和候选动作排序，分别衡量起推、持续推进和换向回撤。验证通过后再考虑现场试验。</li></ol>
</section>
<footer>仅离线诊断　·　没有改动训练权重、策略台、USB 控制或执行限制</footer>
</main></body></html>
"""
HEADER="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>I2 · E15 夹爪时序与推进方向</title>
<style>
:root{--ink:#172d39;--muted:#526b72;--teal:#086d62;--line:#d9e1e0;--red:#b53625;--blue:#325cb0}
*{box-sizing:border-box}
body{margin:0;background:#eff3f1;color:var(--ink);font:16px/1.7 "Microsoft YaHei","PingFang SC",system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1170px;margin:0 auto;padding:42px 58px 32px}
.top,.legend,.ticks{display:flex;justify-content:space-between;align-items:center}
.top{border-bottom:1px solid #c5d5d3;padding-bottom:12px;font-size:14px;color:var(--muted)}
.top b{color:var(--teal);font-size:19px}
h1{font-size:clamp(30px,4.3vw,52px);letter-spacing:-.025em;line-height:1.21;margin:34px 0 16px}
h2{font-size:clamp(22px,2.6vw,29px);line-height:1.36;margin:10px 0 12px}h3{font-size:18px;margin:0 0 6px}.caption+h3{margin-top:24px}
p{margin:5px 0 14px} .intro{font-size:18px;max-width:850px;color:var(--muted);margin-bottom:26px}
.band{background:#183641;border-radius:14px;color:#eef5f2;display:grid;grid-template-columns:repeat(3,1fr);padding:24px 6px}
.band div{padding:0 24px;font-size:14px}.band div+div{border-left:1px solid #4b6671}
.band b{display:block;font-size:36px;color:#a8ebce;line-height:1.23;margin-bottom:6px}.band span{font-size:.57em;color:#cfdfdf}
section{background:#fff;border:1px solid var(--line);border-radius:14px;padding:30px 36px;margin:20px 0}
.caption,small,footer{font-size:13px;color:var(--muted)}.caption{margin:12px 0 0}
.eyebrow{color:var(--teal);font-weight:700;letter-spacing:.09em;font-size:14px}
.legend{justify-content:flex-start;gap:10px 22px;flex-wrap:wrap;font-size:13px;margin:20px 0 10px}
.icon,.point{display:inline-block;width:10px;height:10px;border-radius:50%}
.icon{margin-right:7px}.open{background:var(--blue)}.bad{background:var(--red);border-radius:1px;transform:rotate(45deg)}.rise{background:var(--teal)}
.scroll{overflow-x:auto}.timeline{min-width:745px}
.line{display:grid;grid-template-columns:158px 1fr 92px 126px;align-items:center;min-height:45px;border-bottom:1px solid #e8edec;font-size:14px}
.axis{color:var(--muted);font-size:12px;min-height:32px}.right{text-align:right}
.track{background:linear-gradient(to right,#dbe1e1 1px,transparent 1px) 0 0 / 25% 100%,linear-gradient(#dfe7e5,#dfe7e5) center/100% 2px no-repeat;height:25px;position:relative;border-right:1px solid #dbe1e1}
.point{position:absolute;top:7px;margin-left:-5px;z-index:2;box-shadow:0 0 0 1px white}
.track i{background:#e4a8a0;height:4px;position:absolute;top:10px;z-index:1}
em{color:var(--red);font-style:normal;font-weight:bold}strong{color:var(--teal)}
.two{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:24px 0}
.two div{border-left:3px solid #308c7c;background:#f2f7f5;padding:16px 18px;font-size:15px}.two p{margin:0}
details{border-top:1px solid var(--line)}summary{font-size:15px;padding:14px 0;color:var(--teal);cursor:pointer;font-weight:bold}
details[open]{padding-bottom:16px}table{width:100%;white-space:nowrap;font-size:14px;border-collapse:collapse}
th,td{text-align:right;padding:10px;border-bottom:1px solid #e6ecea}th{font-size:13px;color:var(--muted);background:#f3f6f6}
td:first-child,th:first-child{text-align:left}.motions{margin:22px 0 30px}
.motion{display:grid;grid-template-columns:175px 1fr 65px 90px;gap:12px;align-items:center;font-size:15px;min-height:38px}
.motion b,.motion small{text-align:right}.meter{background:#e7eeec;border-radius:3px}
.meter b{background:#188374;border-radius:3px;display:block;height:13px}.motion:first-child .meter b{background:#4f7080}
.motions .motion:last-child .meter b{background:#c76342}ol{padding-left:22px;margin-bottom:0}li{margin:13px 0}li::marker{color:var(--teal);font-weight:bold}
footer{text-align:center;padding:12px 0}
@media(max-width:740px){main{padding:22px 14px}.top{font-size:12px}.band,.two{grid-template-columns:1fr}.band{padding:10px 18px}
.band div{padding:12px 0}.band b{font-size:28px}.band div+div{border-left:0;border-top:1px solid #4b6671}section{padding:22px 17px}
.motion{grid-template-columns:125px 1fr 56px;gap:8px;font-size:13px}.motion small{display:none}body{font-size:15px}.intro{font-size:16px}}
@media print{body,main{background:white;padding:0}*{print-color-adjust:exact}section{padding:18px 12px;break-inside:avoid}.scroll{overflow:visible}details:not([open]){display:none}.timeline{min-width:660px}.line{font-size:12px}th,td{font-size:12px;padding:6px}}
</style></head><body><main>"""
if __name__=='__main__':
    output=Path(sys.argv[1])
    output.write_text(chart(),encoding='utf8')
