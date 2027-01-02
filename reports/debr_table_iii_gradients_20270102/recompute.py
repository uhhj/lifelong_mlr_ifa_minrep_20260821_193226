"""Recompute the manuscript Table III gradient diagnostic from scalar evidence.

Standard library only. --check is read-only. No models, servers or training runs
are needed. For provenance of the selected records see filter_records.py.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

R=Path(__file__).resolve().parent
SUITES=('OBJECT','GOAL')
SEEDS=(41,42,43)
SELECTORS=('Random','KCenter','RA')
TRANSITIONS=(7,8,9)
CASES=[a+'_'+str(j) for a in SUITES for j in SEEDS]
KEYFILES={'cadl_targets.json':'ff1f8971f66239cbb50bda5526219a83f9cd7a42b16b0128de47d02263f05157',
          'cadl_binding.jsonl':'18e1f3d0e467946e0204e6d29517f8b4e0625c6caa3067888382508488a289b0',
          'outcomes.jsonl':'0ac6b4d590d269f7b8468275d31822546545bc242d085ee70416c15a5e889288',
          'verify_cadl.py':'66974ab748b2d23c35d2430adba4a725cd5cc5e7c0b23105669bca487eef9860',
          'diagnose.py':'f8edd3eb5131df0c627b01f4d2bd1de0920778fb5eabb8dab14224f63d08cf20'}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def pack(v):
    return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def verify_keyfiles():
    for name,sha in KEYFILES.items():
        assert digest((R/name).read_bytes().replace(b'\r\n',b'\n'))==sha,name


def lines(f):
    return [json.loads(s) for s in Path(f).read_bytes().splitlines()]


def keys(row):
    return row['id'],row['transition'],row['sel']


def close(x,y):
    assert math.isclose(float(x),float(y),rel_tol=2e-10,abs_tol=2e-12),(x,y)


def index(items,by):
    out={tuple(r[k] for k in by):r for r in items}
    assert len(out)==len(items)
    return out


def outcome(bits):
    assert len(bits)==200 and set(bits)=={'0','1'}
    it=iter(map(int,bits))
    score={(u,k):sum(next(it) for _ in range(20))*5 for u in range(6,10) for k in range(6,u+1)}
    return dict(FWT=mean(score[k,k] for k in range(6,10)),
                NBT=mean(mean(score[k,k]-score[u,k] for u in range(k+1,10)) for k in range(6,9)),
                AUC=mean(mean(score[u,k] for u in range(k,10)) for k in range(6,10)))


def manuscript():
    # Table III, numbers in the order FWT, NBT, AUC and change relative to
    # the same selector in the aligned block of Table II.
    paper={
      ('OBJECT','Random'):[79.6,9.0,-2.2,7.7,81.,4.9,-1.2],
      ('OBJECT','KCenter'):[76.7,4.7,-8.1,6.8,80.3,1.2,2.8],
      ('OBJECT','RA'):[81.2,2.5,-8.1,2.4,85.,3.1,7.3],
      ('GOAL','Random'):[82.1,6.9,6.7,12.8,78.6,4.3,-1.2],
      ('GOAL','KCenter'):[79.6,1.9,7.6,19.4,75.9,8.,-5.4],
      ('GOAL','RA'):[85.,8.2,5.6,2.2,82.5,7.1,2.9]}
    outcomes=index(lines(R/'outcomes.jsonl'),['id','sel'])
    assert len(outcomes)==18
    table=[]
    gains={}
    for (a,s),expected in paper.items():
        z=[]
        for seed in SEEDS:
            q=a+'_'+str(seed)
            raw=outcomes[q,s]
            v=outcome(raw['bits'])
            base=outcome(raw['noex_bits'])['AUC']
            gains[q,s]=v['AUC']-base
            z.append(dict(**v,base=base,gain=gains[q,s]))
        row=dict(suite=a,sel=s)
        for m in ('FWT','NBT','AUC'):
            row[m]=mean(n[m] for n in z)
            row[m+'_sd']=stdev(n[m] for n in z)
        row['gain']=mean(n['gain'] for n in z)
        assert [round(v,1) for v in list(row.values())[2:]]==expected, (a,s,row)
        row['gain_42_43']=mean(n['gain'] for n in z[1:])
        for j,n in zip(SEEDS,z):
            row['gain_'+str(j)]=n['gain']
        table.append(row)
    return outcomes,table,gains


def provenance():
    verify_keyfiles()
    outcomes,table,gains=manuscript()
    old=json.loads((R/'cadl_targets.json').read_bytes())
    proof=index(lines(R/'cadl_binding.jsonl'),['id','stage'])
    assert len(proof)==24
    coverage=[]
    for q in CASES:
        a,seed=q.split('_')
        for u in range(6,10):
            test=proof[q,u]
            expected=old[q][str(u)]
            assert outcomes[q,'RA']['checkpoints'][u-6]==expected['sha256']==test['archived']
            assert test['order_hash']==expected['sampler0']
            if u<9:
                assert (test['serialized']==expected['sha256'])==test['match']
            if u>6:
                assert (test['old_digest']==expected['old_order'])==test['old_exact']
                assert test['old_count']==expected['old_size']
        for t in TRANSITIONS:
            w=proof[q,t-1]
            v=proof[q,t]
            weights=w['serialized']==w['archived']
            old_match=v['old_exact']
            new_match=v['new_exact']==v['new_total']
            targets=v['valid']==v['label_matches']
            valid=weights and old_match and new_match and targets and v['scale_exact']
            scope='balanced' if valid and seed!='41' else ('additional' if valid else 'excluded')
            coverage.append(dict(suite=a,seed=int(seed),task=t,stage=t-1,scope=scope,
                archive_weights=int(weights),current_files=int(new_match),old_rows=int(old_match),
                scale=int(v['scale_exact']),labels=int(targets),new_matching=v['new_exact'],
                new_total=v['new_total'],old_valid=v['old_count']))
    allowed={(r['suite']+'_'+str(r['seed']),r['task']):r['scope'] for r in coverage if r['scope']!='excluded'}
    assert len(allowed)==13 and allowed['GOAL_41',7]=='additional'
    assert sum(v=='balanced' for v in allowed.values())==12
    return allowed,proof,outcomes,coverage,table,gains


def unpack(v,part='all'):
    assert len(v)==9
    i,n,m=v[:3]
    assert all(type(k)==int for k in (i,n,m)) and i>=0 and 0<n and 0<m and n+m<=10
    if part=='all':
        a,b,d=[math.fsum((v[k],v[k+3])) for k in (3,4,5)]
    elif part=='head':
        a,b,d=v[6:9]
    else:
        assert part=='decoder'
        a,b,d=v[3:6]
    assert a>0 and b>0 and all(map(math.isfinite,(a,b,d)))
    c=d/math.sqrt(a*b)
    assert abs(c)<=1+1e-10
    ratio=.1*(n+m)/n*math.sqrt(b/a)
    projection=.1*(n+m)/n*d/a
    close(c*ratio,projection)
    assert (d<0)==(c<0)
    return (c,ratio,projection)


def summarize(vs,part='all'):
    z=[unpack(v,part) for v in vs]
    cs=[v[0] for v in z]
    return dict(n=len(cs),neg=sum(c<0 for c in cs),mean_cos=mean(cs),conflict=100*mean(c<0 for c in cs),
          below_m01=100*mean(c<-.01 for c in cs),below_m05=100*mean(c<-.05 for c in cs),
          near=100*mean(abs(c)<.01 for c in cs),ratio_median=median(v[1] for v in z),
          max_opposition=max(max(0,-v[2]) for v in z),reversals=sum(v[2]<-1 for v in z))


def aggregate(z):
    a={k:mean(v[k] for v in z) for k in ('mean_cos','conflict','below_m01','below_m05','near','ratio_median')}
    a.update(max_opposition=max(v['max_opposition'] for v in z),reversals=sum(v['reversals'] for v in z),
             n=sum(v['n']for v in z),neg=sum(v['neg']for v in z))
    a['pooled']=100*a['neg']/a['n']
    return a


def fixed(vs):
    for r in vs:
        c,n,e,d=r['all']
        assert n>0 and e>0
        close(c,d/n/e)
        for j in (1,2):
            close(math.hypot(r['decoder'][j],r['head'][j]),r['all'][j])
        close(r['decoder'][3]+r['head'][3],d)
    return mean(r['all'][0] for r in vs)

def measure():
    allowed,proof,outs,coverage,table,gains=provenance()
    audit=json.loads((R/'runs.json').read_bytes())
    raw=(R/'measurements.jsonl').read_bytes().replace(b'\r\n',b'\n')
    assert digest(raw)==audit['selected_sha256']
    rows=index(lines(R/'measurements.jsonl'),('id','transition','sel'))
    assert set(rows)=={(q,t,s)for q,t in allowed for s in SELECTORS}
    cells=[]
    controls=[]
    pairs=[]
    export=[]
    for (q,t),scope in allowed.items():
        a,j=q.split('_')
        one={s:rows[q,t,s]for s in SELECTORS}
        ref=one['Random']
        meta=dict(suite=a,seed=int(j),task=t,scope=scope)
        pure={r['state']:r for r in one.values()}
        assert len(pure)==(1 if t==7 else 3)
        positions=[v[0] for v in ref['values']]
        assert positions==sorted(set(positions)) and min(positions)>=0 and max(positions)<ref['total']
        picked=set(sorted(positions,key=lambda i:digest(pack(['check-v1',q,t,i])))[:64])
        common={triple[0][0] for triple in zip(*(r['values']for r in one.values())) if len({v[2]for v in triple})==1}
        assert common
        for s,r in one.items():
            assert r['scope']==scope and r['paper_checkpoint']==outs[q,s]['checkpoints'][t-7]
            assert r['paired']==len(positions)==len(r['values']) and r['paired']<=r['eligible']<=r['total']
            assert r['new_plan']==ref['new_plan'] and r['common']==ref['common'] and r['labels']==ref['labels']
            assert [v[:2] for v in r['values']]==[v[:2] for v in ref['values']]
            assert r['whole']['n']==proof[q,t]['valid']
            if s=='RA':
                binding=proof[q,t-1]
                assert r['source_checkpoint']==binding['available'] and r['state']==binding['state']
                assert r['paper_checkpoint']==binding['serialized']==binding['archived']
                assert r['manifest']==proof[q,t]['source_manifest'] and r['whole']['m']==proof[q,t]['old_count']
            else:
                assert r['source_checkpoint']==r['paper_checkpoint']
            rawstats=summarize(r['values'])
            cell=dict(**meta,sel=s,**rawstats,full_cos=fixed([r['whole']]),equal_old=len(common),
                      total=r['total'],eligible=r['eligible'],valid_new=r['whole']['n'],valid_old=r['whole']['m'])
            cells.append(cell)
            for v in r['values']:
                c,ratio,proj=unpack(v)
                export.append(dict(**meta,sel=s,batch=v[0],new=v[1],old=v[2],cos=c,neg=int(c<0),
                                   ratio=ratio,projection=proj,same_old=int(v[0]in common)))
            def add(panel,summary):
                controls.append(dict(**meta,sel=s,panel=panel,**summary))
            add('native',rawstats)
            add('equal_old',summarize([v for v in r['values']if v[0]in common]))
            for part in ('decoder','head'):
                add(part,summarize(r['values'],part))
            sw={y['state']:y['values'] for y in r['fixed']}
            assert sw.keys()==pure.keys()
            fixed_rows=[]
            equal_rows=[]
            for key,owner in pure.items():
                vs=sw[key]
                assert [v[:3] for v in vs]==[v[:3] for v in r['values']]
                # New-task inputs are identical in all three memories under this weight.
                for v,w in zip(vs,owner['values']):
                    for k in (3,6):
                        close(v[k],w[k])
                fixed_rows.append(summarize(vs))
                equal_rows.append(summarize([v for v in vs if v[0]in common]))
            # First average over weight origins. The stage-6 state appears only once.
            add('fixed',aggregate(fixed_rows))
            add('fixed_equal_old',aggregate(equal_rows))
            if scope=='balanced':
                sub=[v for v in r['values'] if v[0]in picked]
                assert len(sub)==len(r['dropout'])==64
                assert [v[:3] for v in sub]==[v[:3] for v in r['dropout']]
                add('eval64',summarize(sub))
                add('dropout64',summarize(r['dropout']))
            else:
                assert r['dropout'] is None
        for s in ('Random','KCenter'):
            first=one[s]['values']
            second=one['RA']['values']
            neg=lambda v: v[5]+v[8]<0
            both=sum(neg(x) and neg(y) for x,y in zip(first,second))
            added=sum(not neg(x) and neg(y) for x,y in zip(first,second))
            removed=sum(neg(x) and not neg(y) for x,y in zip(first,second))
            n=len(first)
            delta=100*(added-removed)/n
            close(delta,summarize(second)['conflict']-summarize(first)['conflict'])
            pairs.append(dict(**meta,base=s,n=n,both=both,added=added,removed=removed,
                              neither=n-both-added-removed,delta_pp=delta))
    return dict(coverage=coverage,table_iii=table,cells=cells,discordance=pairs),controls,export,gains


def tables():
    out,controls,export,gains=measure()
    per_seed=[]
    summary=[]
    panels=[]
    contrasts=[]
    for a in SUITES:
        for s in SELECTORS:
            main=[r for r in out['cells'] if r['suite']==a and r['sel']==s and r['scope']=='balanced']
            assert len(main)==6
            for j in (42,43):
                vals=[r for r in main if r['seed']==j]
                assert len(vals)==3
                per_seed.append(dict(suite=a,seed=j,sel=s,**aggregate(vals),full_cos=mean(v['full_cos']for v in vals),
                    gain=gains[a+'_'+str(j),s]))
            byseed=per_seed[-2:]
            summary.append(dict(suite=a,sel=s,**aggregate(main),full_cos=mean(v['full_cos'] for v in main),
                    conflict_seed_sd=stdev(r['conflict'] for r in byseed),cos_seed_sd=stdev(r['mean_cos']for r in byseed),
                    gain=mean(r['gain'] for r in byseed)))
            for panel in ('native','fixed','equal_old','fixed_equal_old','eval64','dropout64','decoder','head'):
                vs=[r for r in controls if r['suite']==a and r['sel']==s and r['scope']=='balanced' and r['panel']==panel]
                assert len(vs)==6
                panels.append(dict(suite=a,sel=s,panel=panel,mean_cos=mean(v['mean_cos'] for v in vs),
                    conflict=mean(v['conflict'] for v in vs),below_m05=mean(v['below_m05']for v in vs)))
        for b in ('Random','KCenter'):
            groups=[z for z in out['discordance'] if z['scope']=='balanced' and z['base']==b and z['suite']==a]
            assert len(groups)==6
            c={z['sel']:z for z in summary if z['suite']==a}
            close(mean(z['delta_pp'] for z in groups),c['RA']['conflict']-c[b]['conflict'])
            contrasts.append(dict(suite=a,contrast='RA-minus-'+b,delta_cos=c['RA']['mean_cos']-c[b]['mean_cos'],
                     delta_pp=mean(z['delta_pp']for z in groups),lower=sum(z['delta_pp']<0 for z in groups),
                     tie=sum(z['delta_pp']==0 for z in groups),higher=sum(z['delta_pp']>0 for z in groups),
                     removed=sum(z['removed']for z in groups),added=sum(z['added']for z in groups)))
    out.update(seeds=per_seed,summary=summary,controls=panels,contrasts=contrasts)
    return out,export


def encoded(rows):
    buffer=io.StringIO(newline='')
    writer=csv.DictWriter(buffer,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k:format(v,'.12g') if isinstance(v,float) else v for k,v in row.items()})
    return buffer.getvalue().encode()


def main():
    assert __debug__
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--build',action='store_true')
    args=parser.parse_args()
    out,raw=tables()
    for name,rows in out.items():
        data=encoded(rows)
        file=R/(name+'.csv')
        if args.build:
            file.write_bytes(data)
        assert file.read_bytes().replace(b'\r\n',b'\n')==data,file
        print(name,len(rows),digest(data))
    for r in out['summary']:
        print(r['suite'],r['sel'],'%.7f %.5f%% (%d/%d)'%(r['mean_cos'],r['conflict'],r['neg'],r['n']))
    print('All checks passed. Eligible gradient pairs:',len(raw))


if __name__=='__main__':
    main()
