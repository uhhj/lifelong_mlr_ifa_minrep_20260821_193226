"""I2 audit metadata. Only read archived QC results. No device or training access."""
import argparse
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = '拉开抽屉，放入木块，关上抽屉'
# Review decisions use the two cameras together. Pixel offsets are evidence
# about the final pose in this batch, not a calibrated translation threshold.
GAP_AT_END = '183314'
NEAR = '182405'
OBSERVATIONS = {
    '181814': '木块在松爪后已脱离两指，409、440、467 行仍在抽屉内。实测松爪仅约 37.9 mm。',
    '182052': '短间隔异常或跳号共 9 处，采样应排除跨越这些边界的窗口。',
    '182329': '夹住把手附近 J5 在约 20 ms 内变化 +0.713°，命中原持位筛查。',
    '182405': '首帧已接近把手，缺少常规远距离接近段。开、放、关三个阶段均有。',
    '182711': '起始夹爪开度低于 45 mm，不能直接用首次低于 45 mm 定位夹把手。',
    '183314': '末段第 545 和 564 行仍见抽屉上沿留缝。仅凭视频无法确定机械限位状态。',
    '184454': '起始夹爪开度低于 45 mm，不能直接用首次低于 45 mm 定位夹把手。',
    '184723': '松开把手附近 J4 在约 20 ms 内变化 −0.878°，命中原持位筛查。',
}
LABEL = {'normal': '常规候选', 'near': '近把手候选', 'hold': '暂缓·关节', 'gap': '暂缓·留缝',
         'failed': '失败', 'aborted': '中止', 'review': '待复核'}


def lines(p):
    return [json.loads(s) for s in p.read_bytes().splitlines() if s.strip()]


def expand(spans):
    return {k for a, b in spans for k in range(a, b+1)}


def spanstr(spans):
    return '、'.join(str(a) if a == b else f'{a}–{b}' for a, b in spans) or '—'


def assemble(folder):
    bus = {r['id']: r for r in lines(folder/'bus.jsonl')}
    ends = {name: (delta, score) for name, delta, score in json.loads((folder/'ends.json').read_bytes())}
    vis = {r['name']: r for r in lines(folder/'visual.jsonl')}
    for r in lines(folder/'technical2.jsonl'):
        if r['task'] != 'I2' or r['description'] != TASK:
            continue
        name = r['episode']
        key = name[9:15]
        n = r['pairs']
        streams = r['streams']
        assert name in vis and len(streams) == 4
        assert all(s['checked'] == n and s['indexes_ok'] and not s['repeated_pixels_rows']
                   and not s['bad_rows'] for s in streams.values())
        item = dict(episode=name, outcome=r['outcome'], pairs=n, valid_targets=r['valid_targets'],
                    valid_feedback=r['valid_feedback'], alignment_sha256=r['source_alignment_sha256'],
                    summary_sha256=r['source_summary_sha256'], duration_s=r['duration'],
                    max_gap_ms=r['pair_gap_max_ms'], skew_ms=r['camera_skew_max_ms'],
                    image_review=[i for _, i in vis[name]['marks']], errors=r['errors'],
                    note=OBSERVATIONS.get(key, ''), decision=r['outcome'])
        if item['outcome'] == 'success':
            b = bus[name]
            q, can = b['independent'], b['passive']
            assert q['alignment_sha256'] == item['alignment_sha256']
            assert q['feedback_exact'] == q['feedback_present'] == n
            assert q['target_exact'] == q['target_present'] == item['valid_targets']
            assert can['errors'] == can['status_faults'] == 0 and can['status_frames'] > 0
            assert any(h and h['tested'] for h in can['hold'])
            flags = [h['flags'] if h else 0 for h in can['hold']]
            hold = bool(b.get('held')) or any(flags)
            ranges = r['mask']['ranges']
            item.update(usable_span=r['bounds'], trim=r['trim'], gaps_after=r['gap_after_rows'],
                        quiet=ranges['quiet'], negative=ranges['gripper_negative'],
                        terminal=ranges['gripper_terminal'], strict=ranges['strict8x8'],
                        optional_start=r['mask']['startup_anchor'], can_verified=True,
                        status_frames=can['status_frames'], hold_flags=flags,
                        hold_events=[{k: ev[k] for k in ('axis','at_s','window_ms','jump_deg',
                                     'before_error_deg','after_error_deg')} for ev in b.get('held', [])],
                        final_xy_shift_px=ends[name][0], template_score=ends[name][1])
            if r['errors'] or r['gaps_active'] or r['internal_invalid_targets']:
                item['decision'] = 'review'
            elif hold:
                item['decision'] = 'hold'
            elif key == GAP_AT_END:
                item['decision'] = 'gap'
            else:
                item['decision'] = 'near' if key == NEAR else 'normal'
        yield item


def summarize(entries):
    assert len({r['episode'] for r in entries}) == len(entries)
    groups = Counter(r['decision'] for r in entries)
    out = dict(counts=dict(groups), episodes=len(entries), total_pairs=sum(r['pairs'] for r in entries))
    for key, cat in [('success', None), ('recommended', ('normal','near')), ('normal', ('normal',))]:
        group = [r for r in entries if r['outcome']=='success' and (not cat or r['decision'] in cat)]
        totals = Counter()
        for r in group:
            lo, hi = r['usable_span']
            n = r['pairs']
            assert r['can_verified'] and r['valid_feedback']==n and not r['errors']
            lead = n - r['valid_targets']
            assert r['trim']['leading_no_target'] == ([0, lead-1] if lead else None)
            assert 0 <= lead <= lo < hi < n and r['max_gap_ms'] <= 80
            bad = set(r['gaps_after'])
            quiet = expand(r['quiet'])
            flags = expand(r['negative']) | expand(r['terminal'])
            anchors = {i for i in range(lo+7, hi-6)
                       if i not in quiet and not bad.intersection(range(i-7, i+7))}
            assert anchors and anchors == expand(r['strict'])
            clean = {i for i in anchors if not flags.intersection(range(i, i+8))}
            totals.update(episodes=1, pairs=n, targets=r['valid_targets'], feedback=r['valid_feedback'],
                          head_null=lead, head_idle=lo-lead, tail_idle=n-1-hi, retained=hi-lo+1,
                          skipped_edges=len(bad), episodes_with_gaps=int(bool(bad)),
                          gaps_in_span=sum(lo <= i < hi for i in bad), windows=len(anchors),
                          optional_start=int(r['optional_start'] is not None), no_flag_windows=len(clean),
                          negative_rows=len(expand(r['negative'])), terminal_rows=len(expand(r['terminal'])),
                          status_frames=r['status_frames'])
        out[key] = dict(totals, max_gap_ms=max(r['max_gap_ms']for r in group),
                        max_skew_ms=max(r['skew_ms']for r in group))
    return out


def table(items):
    yield '# I2 逐条复核'
    yield ''
    yield '北京时间，原始行从 0 开始，区间含两端。跳号或间隔超过 50 ms 的记录列出边界左行。仅候选列出建议范围及连续 8 帧历史、8 步目标的普通窗口数。夹爪栏依次列出负目标和终段稳定偏差的原行号。'
    yield ''
    yield '|开始|建议|帧对|建议范围|跳帧边界|夹爪负值 / 终段|普通窗口|复核备注|'
    yield '|---|---|---:|---|---|---|---:|---|'
    for r in items:
        k = r['episode'][9:15]
        d = r['decision']
        yes = d in ('normal','near')
        span = spanstr([r['usable_span']]) if yes else '—'
        edges = '、'.join(map(str,r.get('gaps_after', []))) or '—'
        flags = ' / '.join(spanstr(r.get(f, [])) for f in ('negative','terminal'))
        num = len(expand(r['strict'])) if yes else '—'
        yield (f"|{k[:2]}:{k[2:4]}:{k[4:]}|{LABEL[d]}|{r['pairs']}|{span}|{edges}|"
               f"{flags}|{num}|{r['note']}|")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', type=Path, help='Folder with private technical, CAN and visual audit outputs')
    args = ap.parse_args()
    path = HERE/'episodes.jsonl'
    if args.source:
        items = list(assemble(args.source))
        path.write_bytes(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in items).encode('utf-8'))
    items = lines(path)
    summary = json.dumps(summarize(items),indent=2,ensure_ascii=False)+'\n'
    outputs = {'summary.json':summary, 'index.md':'\n'.join(table(items))+'\n'}
    for fname, content in outputs.items():
        if args.source:
            (HERE/fname).write_bytes(content.encode('utf-8'))
        else:
            assert (HERE/fname).read_text(encoding='utf-8') == content
    print(summary)


if __name__ == '__main__':
    main()
