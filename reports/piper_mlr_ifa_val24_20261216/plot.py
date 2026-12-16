"""Render the validation measures from the checked, aggregate episode scores."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
epochs=['70','79','85','91','97','100']
d=json.loads((HERE/'scores.json').read_bytes())['metrics']
a=[d[k]['all']for k in epochs]
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1056" height="596" viewBox="0 0 1056 596">',
   '<rect fill="#f8fafc" width="1056" height="596"/>',
   '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#142c3f">',
   '<text x="36" y="38" font-size="21" font-weight="700">B1、I1、B3　24 条验证示范</text>',
   '<text x="1018" y="38" text-anchor="end" font-size="14">4,392 个窗口　·　47 次示教切换</text>']
panels=[
    ('验证负对数似然（越低越好）',[z['nll'] for z in a],2,'#146377',False),
    ('六轴平均绝对误差（度，越低越好）',[z['mae'] for z in a],4,'#146377',False),
    ('±100 ms 内匹配的切换（共 47 次）',[z['total']['hit100']for z in a],0,'#386143',True),
    ('未匹配的预测切换（次，越少越好）',[z['excess']for z in a],0,'#9c492b',False)]
for j,(title,values,digits,color,higher) in enumerate(panels):
    x=28+508*(j%2)
    y=60+246*(j//2)
    bottom = min(values)
    top = max(values)
    span = max(1e-5,top-bottom)
    xs=[x+46+79*i for i in range(6)]
    ys=[y+172-96*(v-bottom)/span for v in values]
    best=top if higher else bottom
    s += [f'<rect x="{x}" y="{y}" width="492" height="232" rx="10" fill="#fff" stroke="#d9e2e8"/>',
          f'<text x="{x+19}" y="{y+30}" font-size="17" font-weight="600">{title}</text>']
    for yp in [76,124,172]:
        s.append(f'<path d="M{x+23},{y+yp}h446" stroke="#e3e9ee"/>')
    pts=' '.join(f'{u},{v:.1f}'for u,v in zip(xs,ys))
    s.append(f'<polyline points="{pts}" stroke="{color}" fill="none" stroke-linejoin="round" stroke-width="2.3"/>')
    for ep,xp,yp,val in zip(epochs,xs,ys,values):
        weight=700 if val==best else 400
        fill=color if val==best else 'white'
        s.extend([f'<circle cx="{xp}" cy="{yp:.1f}" r="4.8" stroke="{color}" stroke-width="2" fill="{fill}"/>',
                  f'<text x="{xp}" y="{yp-12:.1f}" text-anchor="middle" font-size="14" font-weight="{weight}" fill="{color}">{val:.{digits}f}</text>',
                  f'<text x="{xp}" y="{y+208}" font-size="14" text-anchor="middle" fill="#496072">{ep}</text>'])
s += ['<text x="36" y="579" font-size="14" fill="#44576a">横轴等距列出模型轮次。各图纵轴按数据范围独立缩放，实心点标出该指标的最优值。未匹配预测包含超出 ±500 ms 的切换。</text>',
      '</g></svg>']
output=HERE/'validation.svg'
data=('\n'.join(s)+'\n').encode('utf-8')
if output.exists():
    assert data==output.read_bytes()
else:
    output.write_bytes(data)
