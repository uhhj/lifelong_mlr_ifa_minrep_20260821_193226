from pathlib import Path
import statistics,json
a=json.loads(Path(__file__).with_name('evidence.json').read_bytes())
runs=a['runs']
assert len(runs)==9 and sum(v['n']for v in runs)==5506
assert all(v['stop'] and not v['closed']for v in runs)
for budget,count,pulled,inside in [(23,3,2,2),(30,6,5,3)]:
    group=[v for v in runs if v['budget']==budget]
    assert len(group)==count and sum(v['drawer_open']for v in group)==pulled
    assert sum(v['block_inside']for v in group)==inside
loaded=[r for r in runs if r['block_inside']]
assert statistics.median(r['to50_s']for r in loaded)==2.045
assert all(abs(r['at50_s']-r['open_s']-r['to50_s'])<.002 and r['at50_s']<23 for r in loaded)
assert [r['rise'][2] for r in loaded]==[111.7,115.8,6.7,89.1,26.4]
assert a['reference_50_rise_start_end_p10_median_p90'][1][0]==177.7
assert [(r['rail_px']['23'],r['rail_px']['30']) for r in loaded[2:]]==[(190,189),(143,143),(188,179)]
assert sum(v['budget']==30 and v['reason']=='timer'for v in runs)==2
e=runs[5]['fault']
assert e['axis']=='J5' and abs(e['previous']-e['measured']-e['gap'])<1e-6 and e['gap']>e['tracking_limit']
print('9 executions, 5 loaded releases, no verified full closure')
