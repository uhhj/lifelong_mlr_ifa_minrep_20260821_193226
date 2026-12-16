"""Compare the 20 checkpoints using confirmed summary metrics only."""
import json
from pathlib import Path
from xml.etree import ElementTree as ET

HERE=Path(__file__).resolve().parent
scores=json.loads((HERE/'scores.json').read_bytes())['metrics']
epochs=sorted((k for k in scores if k!='0'),key=int)
assert len(epochs)==20
rows=[scores[k]['all'] for k in epochs]
panels=[
    ('验证负对数似然', '越低越好', [v['nll'] for v in rows], 2, '#10627c', min),
    ('六轴平均绝对误差', '度，越低越好', [v['mae'] for v in rows], 4, '#09695c', min),
    ('夹爪切换在 ±100 ms 内命中的次数', '共 47 次，越高越好', [v['total']['hit100'] for v in rows], 0, '#47509d', max),
    ('未配对的预测切换', '次，越少越好', [v['excess'] for v in rows], 0, '#9e5021', min)]
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1220" height="940" viewBox="0 0 1220 940">',
   '<rect width="1220" height="940" fill="#f2f5f7"/>',
   '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#162c3a">',
   '<text x="32" y="42" font-weight="700" font-size="25">PiPER 三任务预训练　｜　20 个已保存模型</text>',
   '<text x="1184" y="41" font-size="16" text-anchor="end">24 条验证示范　·　4,392 个窗口　·　47 次示教切换</text>']
for idx,(title,unit,values,digits,color,choose) in enumerate(panels):
    y=66+202*idx
    x=[68+57*i for i in range(20)]
    lo,hi=min(values),max(values)
    top=choose(values)
    ys=[y+137-71*(v-lo)/(hi-lo) for v in values]
    s+=[f'<rect x="25" y="{y}" width="1170" height="192" fill="#fff" rx="12" stroke="#dce4e8"/>',
        f'<text x="49" y="{y+29}" font-weight="600" font-size="18">{title}</text>',
        f'<text x="1170" y="{y+27}" font-size="15" fill="#455668" text-anchor="end">{unit}</text>',
        f'<path d="M{(x[4]+x[5])//2} {y+41}v134" fill="none" stroke="#94a5b6" stroke-dasharray="4 5"/>']
    for t in (66,102,137):
        s.append(f'<path d="M49 {y+t}h1122" stroke="#e6eaed"/>')
    pts=' '.join(f'{i},{j:.2f}' for i,j in zip(x,ys))
    s.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="2.4" stroke-linejoin="round" fill="none"/>')
    for k,i,j,v in zip(epochs,x,ys,values):
        weight=700 if v==top else 400
        fill=color if v==top else '#ffffff'
        s.extend([f'<circle cx="{i}" cy="{j:.2f}" r="5.2" fill="{fill}" stroke="{color}" stroke-width="2"/>',
                  f'<text x="{i}" y="{j-12:.2f}" font-size="13" fill="{color}" text-anchor="middle" font-weight="{weight}">{v:.{digits}f}</text>',
                  f'<text x="{i}" y="{y+170}" font-size="15" fill="#3c5063" text-anchor="middle">{k}</text>'])
s+=['<text x="36" y="896" font-size="15" fill="#364b61">横轴按实际保存的轮次等距排列。虚线左侧为本次补测，右侧为上次 15 个模型。各图按数据范围独立缩放，实心点为最优值。</text>',
    '<text x="36" y="922" font-size="15" fill="#364b61">未配对预测包含超出 ±500 ms 的切换。时间均相对示教指令计算，仅反映离线预测。</text>',
    '</g></svg>']
data=('\n'.join(s)+'\n').encode('utf-8')
assert len(ET.fromstring(data).findall('.//{http://www.w3.org/2000/svg}circle'))==80
output=HERE/'validation.svg'
if output.exists():
    assert output.read_bytes()==data
else:
    output.write_bytes(data)
