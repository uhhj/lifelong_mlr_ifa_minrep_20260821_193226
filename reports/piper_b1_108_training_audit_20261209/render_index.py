"""Render reviewed source-row ranges for the collection team."""
import json
from pathlib import Path
import sys

def span(v):
    return '—' if not v else f'{v[0]}–{v[1]}'

def main(folder):
    rows=json.loads((folder/'episode_audit.json').read_bytes())
    lines=['# B1 逐条分组与源行清单','',
           '以本轮最近的成功示范为 1 号。所有区间为原始 alignment.jsonl 的零基闭区间。保留区间仅在入选时给出，暂缓条目的建议首尾同样列出。开头缺目标与额外静止分列，尾段合并重叠标注。','',
           '| 倒序 | 开始时间 | 分组 | 入训 | 原帧 | 无效目标 | 额外开头静止 | 建议裁去尾段 | 保留区间 | 保留帧 | 普通 8+8 窗 | 暂缓间隔左行 |',
           '|---:|---|---|---|---:|---|---|---|---|---:|---:|---|']
    for r in rows:
        m=r['mask'];ok=r['decision']=='accepted'
        h=r['episode'].split('_')[1];t=h[:2]+':'+h[2:4]+':'+h[4:]
        vals=[r['reverse_rank'],t,r['group'],'入选' if ok else '暂缓',r['raw_pairs'],
              ', '.join(span(s) for s in m['ranges']['invalid_target_all']) or '—',
              span(r['trim']['initial_idle']),', '.join(span(s) for s in m['ranges']['trim_tail']) or '—',
              span(r['training_rows_inclusive']),m['counts']['kept_rows'] if ok else 0,
              m['counts']['strict8x8_windows'] if ok else 0,', '.join(map(str,r['retained_long_gap_left'])) or '—']
        lines.append('| '+' | '.join(map(str,vals))+' |')
    (folder/'episode_index.md').write_bytes(('\n'.join(lines)+'\n').encode())

if __name__=='__main__':main(Path(sys.argv[1]))
