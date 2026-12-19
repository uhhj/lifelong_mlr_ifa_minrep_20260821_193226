"""Render the verified comparison locally, with no network calls or external JavaScript."""
import json
import sys
from pathlib import Path
from review import audit, data


def payload():
    audit()
    models = []
    for name, entry in data("comparison")["models"].items():
        item = dict(name=name, epoch=entry["epoch"], score=entry["score"], val=entry["counts"]["full"])
        for group in ("causal", "matched"):
            m = entry[group]
            h, b = m["handle"], m["block"]
            item[group] = dict(early=m["early"], lost=h["lost"] + b["lost"], repeat=b["all_reverse"],
                               held=h["held"] + b["held"], both=m["full_both"], close=sum(m["close"]),
                               release=sum(m["release"]))
        models.append(item)
    active = data("active_A23")["records"]
    direction = data("arm_diagnostic")["items"]
    poses = data("geometry")["field"]
    logs = []
    for t in data("trials")["records"]:
        i = t["index"]
        one = dict(time=":".join(t["clock"][k:k+2] for k in (0,2,4)), n=t["n"],
                   near=round(poses[i]["at_mm"],1), model=["E1","E1","E100"][i] if i<3 else "M7",
                   hold=sum(t[k]["hold"] for k in ("handle","block")) if i>=3 else None,
                   arm=[direction[i-3][k] for k in ("correct","n")] if i>=3 else None)
        for mode in ("real","frozen"):
            one[mode] = [[z[mode]["ms"],z[mode]["hit"]] for z in active if z["i"]==i]
        logs.append(one)
    parts={}
    for name,b in data("fixed_splits").items():
        c=b["counts"]
        parts[name]=dict(n=b["index"]["episodes"],valid=b["index"]["valid"],
                         entries=[[k,q["segment"],q["full"],q["early_frames"],q["hold_bad"],
                                   q["kept"],q["opportunity"],q["errors"]] for k,q in c.items()],
                         press=[[x["offset"],x["stable"],x["lost"]] for x in b["push"]],
                         joint=[int(all(y["segment"] for y in b["objects"][2*i:2*i+2]))
                                for i in range(b["index"]["episodes"])])
    sig = data("packaging/signal")
    return dict(models=models, logs=logs, parts=parts, stages=sig["stages"],
                delays=data("packaging/local_delay")["evidence"], flips=data("packaging/switch")["pairs"])


PAGE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>I2 抽屉放块 · E15 + A23 离线验收</title>
<style>
:root{--ink:#152d40;--sub:#516678;--faint:#e0e7eb;--bg:#f2f5f6;--sea:#006859;--mint:#e5f5ef;--warn:#8d4908;--sand:#fcf1dc;--navy:#113047;--blue:#235480}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,"Microsoft YaHei","PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main,header>div{width:min(1180px,94%);margin:0 auto}
header{background:var(--navy);color:white;padding:25px 0 53px}
.top,.line,.tools{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
.top{color:#a3c7d5;font-size:13px;font-weight:600;letter-spacing:.05em}
.sq{color:#86dccc;font:700 16px system-ui;margin-right:6px}
h1{font-size:clamp(26px,3.3vw,36px);letter-spacing:.01em;line-height:1.2;margin:18px 0 10px}
h2,h3{line-height:1.35;font-size:21px;margin:0}
h3{font-size:17px}
p{margin:0}
header p{color:#d6e8ed}
.status{background:#184942;color:#b1f6e2;border:1px solid #38736a;border-radius:18px;padding:4px 14px;font-size:13px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);background:white;margin-top:-32px;border:1px solid var(--faint);border-radius:15px;padding:20px 0;box-shadow:0 5px 13px #193a4f06}
.card{padding:0 23px;color:var(--sub);font-size:14px}
.card+.card{border-left:1px solid var(--faint)}
.card b{display:block;font-size:32px;line-height:1.35;color:var(--sea);letter-spacing:-.04em}
.card:last-child b{color:var(--warn)}
.card b span{font-size:21px;letter-spacing:0}
.card small{display:block;font-size:13px;color:var(--sub)}
nav{display:flex;gap:26px;margin:14px 0;border-bottom:1px solid #d1dce2;overflow:auto}
button,select{font:inherit;color:inherit;cursor:pointer}
button:focus-visible,select:focus-visible{outline:3px solid #3997ba;outline-offset:2px}
nav button{border:none;border-bottom:3px solid transparent;background:none;font-weight:650;white-space:nowrap;color:var(--sub);padding:10px 2px 11px}
nav button.on{border-color:var(--sea);color:var(--sea)}
.sheet{background:white;border-radius:14px;border:1px solid var(--faint);padding:22px 24px;min-width:0}
.info, .hint{font-size:14px;color:var(--sub);margin:7px 0 12px}
.hint{margin-bottom:0}
.tools{gap:10px;font-size:14px}
label{display:inline-flex;align-items:center;gap:7px}
select{background:#fff;border:1px solid #bfced7;border-radius:7px;padding:6px 10px}
.scroll{overflow:auto}
table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right;font-size:14px}
th,td{padding:8px 11px;border-bottom:1px solid #e7edf0}
th{font-size:13px;color:var(--sub);font-weight:650;background:#f1f6f8}
td:first-child,th:first-child{text-align:left}
td:first-child{font-weight:600}
tbody tr:last-of-type td{border-bottom:0}
tbody tr:hover{background:#f5fafd}
table .best{background:#e6f6ef;color:var(--sea);font-weight:700}
tr.old{background:#f2f6fa}
.sub{font-size:12px;color:var(--sub);margin-left:7px;font-weight:400}
.good,.warn,.dim{font-weight:600}
.good{color:var(--sea)}
.warn{color:var(--warn)}
.dim{color:#80909e;font-weight:400}
.delay{display:inline-block;min-width:64px;border-radius:4px;padding:2px 7px;border-bottom:2px solid transparent;background:linear-gradient(to right,#d7eee9 var(--w),#f1f7f7 var(--w))}
.delay.slow{background:linear-gradient(to right,#f9e6c3 var(--w),#fdf7eb var(--w));color:#7e3d00}
.note{margin:15px 0 0;padding:13px 16px;border-radius:8px;background:#f0f7f6;border-left:3px solid #54a999;font-size:14px}
.note.amber{background:#fdf6e9;border-left-color:#dfa248}
.note strong{margin-right:9px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:16px}
.pair>div{min-width:0}
.blurb{padding:17px 19px;border:1px solid var(--faint);background:#fafcfc;border-radius:12px}
.blurb p{margin-top:6px;font-size:14px;color:var(--sub)}
.markers{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}
.tag{display:block;text-align:center;min-width:72px;flex:1;font-size:13px;border-radius:7px;padding:8px 6px;background:var(--mint);color:var(--sea)}
.tag b{display:block;font-size:17px}
.tag.no{color:var(--warn);background:var(--sand)}
#lag{display:flex;flex-wrap:wrap;gap:5px;margin:14px 0}
#lag button{padding:6px 11px;border:1px solid #bfced7;background:white;border-radius:6px}
#lag button.hot{background:var(--sand);color:var(--warn)}
#lag button.on{background:var(--navy);color:white}
#change{font-weight:650;min-height:32px}
footer{display:flex;justify-content:space-between;gap:12px;color:var(--sub);font-size:13px;padding:16px 0 24px;flex-wrap:wrap}
@media(max-width:800px){
body{font-size:14px}.cards{grid-template-columns:1fr 1fr;row-gap:16px;padding:14px 0}
.card{padding:0 12px;font-size:13px}.card small,header p{text-wrap:balance}.card small{font-size:12px}.card b{font-size:26px}.card b span{font-size:17px}.card:nth-child(3){border-left:0}
nav{gap:16px}.sheet{padding:16px 13px}
td:first-child,th:first-child{position:sticky;left:0;background:#fff;border-right:1px solid var(--faint);z-index:1}
th:first-child{background:#f1f6f8}.best td:first-child{background:#e6f6ef}.old td:first-child{background:#f2f6fa}
.scroll{scrollbar-width:thin}.sheet:has(.scroll) .info::after{content:"　左右滑动查看整张表 →";color:var(--sea);font-size:12px}
header p{margin-top:8px}.pair{grid-template-columns:1fr}
h2{font-size:19px}header{padding:16px 0 47px}.top{font-size:12px}
td,th{padding:7px 9px}.line{gap:8px}.tools{font-size:13px;gap:8px}.note{font-size:13px}.status{font-size:12px}
}
@media print{header{background:#fff;color:#000;padding:0 0 48px}.top,header p{color:#222}nav,select{display:none}main,header>div{width:100%}th,td{padding:4px 6px;font-size:11px}body{background:#fff}.sheet{padding:12px}}
</style>
</head>
<body>
<header><div>
<div class="top"><span><span class="sq">I2</span> / 抽屉放块　·　离线验收</span><span>2026.12.19　复核</span></div>
<div class="line"><h1>E15 六轴 + A23 夹爪第 13 轮</h1><span class="status">已备妥试测包　·　尚未安装</span></div>
<p>拉开抽屉、放入木块、关上抽屉　·　Pika USB 0x17　·　<span style="white-space:nowrap">5 / 30 / 55 mm　·　30 秒</span></p>
</div></header>
<main>
<div class="cards">
<div class="card">首次闭爪前误闭<b>0 <span>/ 990</span></b><small>A2 有 101 个提前窗口</small></div>
<div class="card">拉动和搬运保持<b>814 <span>/ 814</span></b><small>误松从 3 次降至 0 次</small></div>
<div class="card">长记录两次抓放通过<b>5 <span>/ 5</span></b><small>放块后重闭从 5 条降至 0 条</small></div>
<div class="card">关抽屉方向一致<b>110 <span>/ 236</span></b><small>E15 推进方向仍有偏差</small></div>
</div>
<nav aria-label="查看不同评估"><button data-view="field">实测回放</button><button data-view="split">示范评估</button><button data-view="signal">开度与六轴</button><button data-view="models">模型对比</button></nav>
<section class="sheet" id="panel" aria-live="polite"></section>
<footer><span>仅用归档和模拟反馈预测。画面、机械臂、物体没有随新动作变化。</span><span>离线结果不能换算为实机成功率。硬件指令 0 条。</span></footer>
</main>
<script>
"use strict";
const d=__DATA__;
const $=id=>document.getElementById(id), panel=$("panel");
function option(id,title,items){
 return '<label>'+title+'<select id="'+id+'">'+items.map(x=>'<option value="'+x[0]+'">'+x[1]+'</option>').join("")+'</select></label>';
}
function heading(title,tools,desc){
 return '<div class="line"><h2>'+title+'</h2><div class="tools">'+tools+'</div></div><p class="info">'+desc+'</p>';
}
function table(names,rows){
 return '<div class="scroll"><table><thead><tr>'+names.map(h=>'<th scope="col">'+h+'</th>').join("")+'</tr></thead><tbody>'+rows.map(([a,cls])=>'<tr class="'+(cls||'')+'">'+a.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
}
const tag=(s,k)=>'<span class="'+k+'">'+s+'</span>';
const note=(s,t,a=false)=>'<div class="note'+(a?' amber':'')+'"><strong>'+s+'</strong>'+t+'</div>';
const fmt=(v,l=2)=>v.toFixed(l);
function field(){
 panel.innerHTML=heading("相对原指令的切换延迟",option("feed","开度",[['real','原始反馈'],['frozen','切换前冻结']])+option("units","单位",[['0','毫秒'],['1','窗口']]),
 "按 12 月 17 日北京时间的窗口打开时刻识别。正值表示晚于原指令。前三条提前结束，仅评首次收爪。")+
 '<div id="events"></div><div id="timing"></div>'+
 '<div class="pair"><div class="blurb"><h3>补发并保持</h3><p>5 条长记录内模拟延续上一目标 0、3、6、9、12 个窗口。补闭和补松各通过 48/50，A2 分别为 45/50、35/50。重复扰动来自同一批事件。</p></div>'+
 '<div class="blurb"><h3>怎样读最后两列</h3><p>推前收爪统计 5 mm 目标切换，推进同向比较 E15 和原实测向内运动的方向。20:50:40 是已确认成功的 M7，E15 在该记录中只有 19/53 同向。</p></div></div>';
 function draw(){
  const u=Number($("units").value),f=$("feed").value;
  const rows=d.logs.map((r,i)=>{
   const values=Array.from({length:5},(_,j)=>{
    const t=r[f][j];
    if(!t)return tag("—","dim");
    if(t[u]===null)return tag("未触发","warn");
    return '<span class="delay'+(t[1]>=6?' slow':'')+'" style="--w:'+Math.min(100,t[0]/3.5)+'%" title="'+fmt(t[0],1)+' ms · '+t[1]+' 个窗口">'+Math.round(t[u])+'</span>';
   });
   return [[r.time+tag(r.model,"sub"),r.n,r.near.toFixed(1),...values,r.arm?r.arm.join('/'):tag("—","dim")],i===3?"old":""];
  });
  $("events").innerHTML=table(['时刻 · 原策略','窗口数','距示范 mm','抓把手','松把手','抓木块','松木块','推前收爪','推进同向'],rows);
  $("timing").innerHTML='<p class="hint">距示范为原首闭时的末端位置与最近训练抓把手位置间的距离。色条表示耗时，橙色表示偏移达到 6 个窗口。'+(f==="frozen"?'每个切换点分别冻结数字开度，图像保持原样。':'列出模型各阶段首次给出目标的时刻。')+'</p>'+
  note("第三条无法判断漏抓","原指令后只剩 8 个窗口，末端偏离训练抓点 103.6 mm。A23 未收爪，不能证明继续运行会怎样。",true);
 }
 $("feed").onchange=$("units").onchange=draw;draw();
}
function split(){
 panel.innerHTML=heading("两次抓放与最后收爪分开评估",option("part","数据",[["test","原测试 · 8 条"],["reserve","额外留出 · 6 条"],["val","验证 · 8 条"]]),"双段通过要求接近、抓取、夹持和释放均符合参考时序。推抽屉前闭爪另行评分。原测试和实测记录已用于历史诊断。")+
 '<div id="scores"></div><div id="cases"></div>';
 function draw(){
  const v=$("part").value,x=d.parts[v];
  $("scores").innerHTML=table(['夹爪版本','达标单段','两段均通过','提前闭爪行数','夹持错误行数','纠错并保持','错误 / 有效窗口'],x.entries.map(([name,s,f,e,h,c,n,w])=>
     [[name,s+'/'+(2*x.n),f+'/'+x.n,e,h,c+'/'+n,w+'/'+x.valid],name==="A23"?"best":name==="A2"?"old":""]));
  let n=x.press.filter(r=>r[1]).length;
  $("cases").innerHTML='<div class="blurb" style="margin-top:16px"><h3>A23　推前闭爪及时且保持　'+n+'/'+x.n+'</h3><p>各条首次收至 5 mm 相对推抽屉参考点的行数。允许 −6 到 +11 行，检查持续保持。仅用于离线评分。</p><div class="markers">'+x.press.map(([offset,ok,lost],i)=>'<div class="tag'+(ok?'':' no')+'">第 '+(i+1)+' 条<b>'+(offset>0?'+':'')+offset+'</b>'+(lost?'又松开':ok?'保持':'较晚')+'</div>').join("")+'</div></div>'+
   (v==='test'?note("第 5、8 条未通过两次抓放","第 5 条抓把手早 2 行。第 8 条抓木块的前 12 行因断帧无法评分，偏移 +13 行时首次可评，目标正确。完整口径 6/8，可评分口径 6/7。",true)+note("纠错速度","原测试无额外延迟时，前 6 个窗口补对并保持从 36/41 降至 31/41。放宽至 12 个窗口，A2 为 37/41，A23 为 38/41。原评分不变。"):
    v==='reserve'?note("额外留出","6 条均未参加本轮训练及选模。第 3 条推抽屉示范里有一轮重新张开再闭合，模型首次收爪晚 21 行。",true):
    note("验证集用于选模","8 条均通过两次抓放和推前收爪，无法由此推断在新摆位执行时的成功率。"));
 }
 $("part").onchange=draw;draw();
}
function signal(){
 const stageNames=["接近把手","抓住并外拉","松把手后","抓块并搬运","放块后撤手","推抽屉"];
 panel.innerHTML=heading("模拟开度变化对六轴目标的影响","","每条长记录借用其余 4 条的开度响应，20 组共 13,668 个窗口。差值比较相同姿态下，原反馈与替换开度后 E15 的单步末端目标。")+
 table(["参考阶段","窗口数","P95 / mm","P99 / mm","最大 / mm","分支变化","夹爪目标变化"],d.stages.map((a,j)=>[[stageNames[j],a.n,fmt(a.tip_mm[1],4),fmt(a.tip_mm[2],4),tag(fmt(a.tip_mm[3],4),j===4?'warn':''),a.component_changed,a.goal_changed],j===4?'old':'']))+
 note("最大差异来自同一时刻","20:50:40 那条记录的第 505 个窗口，预测松木块后约 0.87 秒。两个组合都从分支 1 切到 2，竖直目标多约 8.02 mm，相邻窗口差异均低于 0.1 mm。",true)+
 '<div class="blurb" style="margin-top:15px"><h3>在同一条记录里改变反馈延迟</h3><p>点击延迟值（毫秒），查看中心窗口的开度与单步目标变化。橙色表示有分支切换，深色为当前选项。</p><div id="lag"></div><div id="change"></div><p>采用更早的完整八帧开度历史，其余输入固定。结果仅对这个时刻有效。延迟不能视为通用控制阈值。</p></div>';
 const items=d.delays.filter(v=>!v.bias);
 $("lag").innerHTML=items.map((v,i)=>'<button data-idx="'+i+'" class="'+(v.center_flip?'hot':'')+'">'+Math.round(v.lag_ms)+'</button>').join("");
 const draw=i=>{
  [...$("lag").children].forEach((b,k)=>{b.classList.toggle('on',i===k);b.setAttribute('aria-pressed',i===k)});
  const v=items[i];
  $("change").innerHTML='开度 '+fmt(v.width_mm)+' mm　·　'+tag(v.center_flip?'分支切换':'分支不变',v.center_flip?'warn':'good')+'　·　末端目标差 '+fmt(v.delta_mm[2],4)+' mm　·　ΔZ '+(v.delta_z_mm>0?'+':'')+fmt(v.delta_z_mm,4)+' mm';
 };
 [...$("lag").children].forEach((b,i)=>b.onclick=()=>draw(i));draw(8);
}
function models(){
 panel.innerHTML=heading("夹爪模型对比",option("mapping","阶段",[['causal','自身历史'],['matched','原记录映射']])+option("sort","排序",[['id','版本顺序'],['score','验证分'],['both','长记录通过数'],['retry','纠错总数']]),"A2、A4 为原有对照。A5～A24 每组新增 2,430 次更新，每组按验证集选轮次。表中最后两列各有 50 个模拟条件。")+
 '<div id="variants"></div>'+note("选 A23 的原因","验证与长记录两次抓放合计 13/13，首次闭爪前无误闭。推前收爪 13/13 及时且稳定，累计提前 0 个窗口，A22 提前 4 个窗口。A23 验证分略低于 A22。");
 function draw(){
  const f=$("mapping").value,k=$("sort").value;
  const value=r=>k==='score'?r.score:k==='both'?r[f].both:k==='retry'?r[f].close+r[f].release:-Number(r.name.slice(1));
  let a=[...d.models].sort((x,y)=>value(y)-value(x));
  $("variants").innerHTML=table(['版本','轮次','验证分','验证 /8','提前 /990','误松次数','重闭 /5','抓放 /5','补闭 /50','补松 /50'],a.map(row=>{
   let v=row[f];
   return [[row.name+(row.name==='A23'?tag('选中','sub'):''),row.epoch,fmt(row.score,4),row.val,v.early,v.lost,v.repeat,v.both,v.close,v.release],row.name==='A23'?'best':row.name==='A2'?'old':''];
  }));
 }
 $("mapping").onchange=$("sort").onchange=draw;draw();
}
const pages={field,split,signal,models};
function display(){
 let key=location.hash.slice(1);
 if(!Object.keys(pages).includes(key))key='field';
 document.querySelectorAll('nav button').forEach(b=>{b.classList.toggle('on',b.dataset.view===key);b.setAttribute('aria-pressed',b.dataset.view===key)});
 pages[key]();
}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{location.hash=b.dataset.view});
window.addEventListener('hashchange',display);display();
</script>
</body>
</html>
'''


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "report.html")
    if out.suffix.lower() != ".html":
        raise ValueError("Specify an HTML output file")
    encoded = json.dumps(payload(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    doc = PAGE.replace("__DATA__", encoded.replace("<", r"\u003c"))
    out.write_text(doc, encoding="utf-8")
    print("Rendered", out.name, len(doc.encode("utf-8")), "bytes")
