"""Check the public summary against its saved training trace and render a two-panel SVG."""
from pathlib import Path
import math
import json

BASE = Path(__file__).resolve().parent


def render(d):
    raw = d['epochs']
    y = [r[2] for r in raw]
    assert all(math.isfinite(n) for n in y)
    assert len(y) == 100 and [r[0] for r in raw] == list(range(1,101))
    assert all(i * 2696 == n for i, n, _, _ in raw)
    assert d['finished']['updates'] == 269600 and d['scheduler_step'] == 269600
    assert d['next_lr'] == [0.0] and d['parameters_finite_equal'] and d['optimizer_finite']
    assert d['sampled_peak_process_mib'] < 24576*0.9
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="406" viewBox="0 0 1040 406">',
           '<rect width="1040" height="406" fill="#fff"/>',
           '<g font-family="Segoe UI, Microsoft YaHei, sans-serif" font-size="13" fill="#183045">']
    for start, left, low, high, ticks, color in [
            (1, 68, -24, -4, [1,20,40,60,80,100], '#136c82'),
            (80, 581, -22.6, -20.1, [80,85,90,95,100], '#985020')]:
        X = lambda i: left + 390*(i-start)/(100-start)
        Y = lambda v: 69 + 241*(high-v)/(high-low)
        out.append(f'<text x="{left}" y="34" font-weight="600" font-size="17">第 {start} 至 100 轮</text>')
        for n in range(6):
            v = low + n * (high-low)/5
            h = Y(v)
            out.extend([f'<path stroke="#d8e2ea" d="M{left} {h:.1f}h390"/>',
                        f'<text x="{left-10}" y="{h+5:.1f}" text-anchor="end">{v:.1f}</text>'])
        for i in ticks:
            out.append(f'<text x="{X(i):.1f}" y="334" text-anchor="middle">{i}</text>')
        pts = ' '.join(f'{X(i):.2f},{Y(y[i-1]):.2f}' for i in range(start,101))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.6" stroke-linejoin="round"/>')
        for i in (start,100):
            x,h=X(i),Y(y[i-1])
            out.append(f'<circle cx="{x}" cy="{h:.2f}" r="4" fill="{color}"/>')
            dx, anchor = (10, 'start') if i == start else (-5, 'end')
            out.append(f'<text x="{x+dx}" y="{h-12:.1f}" fill="{color}" text-anchor="{anchor}" font-weight="600">{y[i-1]:.3f}</text>')
    out.extend(['<text x="68" y="380" font-size="14">横轴为训练轮次，纵轴为每轮样本平均负对数似然（NLL）。右图放大最后 21 轮，纵轴刻度不同。</text>',
                '</g></svg>'])
    return '\n'.join(out)+'\n'


if __name__ == '__main__':
    data = json.loads((BASE/'verification.json').read_bytes())
    dest = BASE/'loss.svg'
    b = render(data).encode('utf-8')
    if dest.exists():
        assert dest.read_bytes() == b
    else:
        dest.write_bytes(b)
    ys = [r[2] for r in data['epochs']]
    print('Epoch-to-epoch decreases', sum(a>b for a,b in zip(ys,ys[1:])))
    print('Mean decline over ten intervals', (ys[-11]-ys[-1])/10)
