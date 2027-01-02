"""Reduce completed read-only measurements to Table III-comparable cells only.

Given private outputs full.jsonl, matched.jsonl, swap.jsonl and dropout.jsonl
from diagnose.py (EXRESULT prefix removed), verify their bindings and write
only eligible scalar moments. Run in a private workspace, before publication.
"""
from pathlib import Path
import sys, json
from recompute import (R,provenance,lines,digest,pack,SELECTORS,CASES,keys)

def select(source):
    allowed,proof,outs,*_=provenance()
    targets=json.loads((R/'cadl_targets.json').read_bytes())
    archives={}
    status={}
    groups={}
    inputs={}
    code=(R/'diagnose.py').read_bytes().replace(b'\r\n',b'\n')
    original=code[:code.index(b'def matching_batches(')]+code[code.index(b'def run_checkpoint('):]
    early=code.replace(b"if mode=='dropout':\n        # Uniform", b"if mode in ('dropout','swap'):\n        # Uniform")
    for mode in ('matched','full','swap','dropout'):
        src=source/(mode+'.jsonl')
        rows=lines(src)
        first,last=rows[0],rows[-1]
        assert first['mode']==last['mode']==mode
        assert first['kind']=='begin' and last['kind']=='finish'
        assert first['sha'] in (digest(code),digest({'matched':early,'full':original}.get(mode,code)))
        ids=first['keys']
        reported=[r['id'] for r in rows if r['kind']=='ready']
        assert set(ids)=={k for k in CASES if not (mode=='dropout' and k.endswith('41'))}
        assert ids==reported and last['count']==len(ids) and first['parameters']==21633611
        assert [(r['id'],r['timing']) for r in rows if r['kind']=='stage_done']==[(q,t) for q in ids for t in range(6,10)]
        status[mode]=dict(file=digest(src.read_bytes()),program=first['sha'],device=first['device'],
                          torch=first['torch'],inputs=first['files'],parameters=first['parameters'],cases=ids)
        assert status[mode]['inputs']==status['matched']['inputs']
        records={}
        for r in rows:
            kind=r['kind']
            if kind=='inputs':
                q=r['id']
                identity={k:v for k,v in r.items() if k!='seconds'}
                assert inputs.setdefault(q,identity)==identity
            if kind=='checkpoint_set':
                q,u=r['id'],r['timing']
                d={b:h for h,group in zip(r['signatures'],r['groups'])for b in group}
                assert len(d)==6
                assert groups.setdefault((q,u),d)==d
            if kind not in ('batches','full') or r['timing']!='start':
                continue
            q,t,s=keys(r)
            if (q,t) not in allowed:
                continue
            for owner in SELECTORS:
                if owner+'_EX' not in r['weights'] or (mode!='swap' and s!=owner):
                    continue
                if mode=='full' and r['rule']!='native':
                    continue
                if mode!='full':
                    assert r['schedule']==mode and r['rule']==('common' if mode=='swap' else 'native')
                k=q,t,s,owner
                assert k not in records
                records[k]=r
        archives[mode]=records
    out=[]
    for (q,t),scope in sorted(allowed.items()):
        inp=inputs[q]
        mg=inp['metadata']
        archive=proof[q,t-1]
        assert archive['state']==groups[q,t-1]['RA_EX']
        assert archive['available']==mg['RA_EX']['cp'][t-7]
        assert proof[q,t]['source_manifest']==mg['RA_EX']['manifest'][t-6]
        for s in SELECTORS:
            record=mg[s+'_EX']
            control=mg[s+'_BC']
            assert control['manifest']==record['manifest']
            assert control['acceptance']==outs[q,s]['noex_acceptance']
            assert control['cp'][-1]==outs[q,s]['noex_stage9']
            if s!='RA':
                assert record['cp']==outs[q,s]['checkpoints']
                assert record['acceptance']==outs[q,s]['acceptance']
            ref=archives['matched'][q,t,s,s]
            full=archives['full'][q,t,s,s]
            assert full['n']==int(inp['valid'][str(t)]) and full['m']==inp['old_counts'][str(t)][s]
            if s=='RA':
                assert full['m']==proof[q,t]['old_count']
                assert digest(pack(inp['native'][str(t)][s]))==targets[q][str(t)]['scale']
            sweeps=[]
            for owner in SELECTORS:
                alt=archives['swap'][q,t,s,owner]
                for field in ('plan','new_plan','total','paired','eligible'):
                    assert alt[field]==ref[field]
                if not any(r['state']==groups[q,t-1][owner+'_EX'] for r in sweeps):
                    sweeps.append(dict(state=groups[q,t-1][owner+'_EX'],values=alt['values']))
            sub=None
            if scope=='balanced':
                sub=archives['dropout'][q,t,s,s]['values']
            out.append(dict(id=q,transition=t,sel=s,scope=scope,state=groups[q,t-1][s+'_EX'],
                source_checkpoint=record['cp'][t-7],paper_checkpoint=outs[q,s]['checkpoints'][t-7],
                manifest=record['manifest'][t-6],labels=inp['labels'][t-6],native=inp['native'][str(t)][s],
                common=inp['common'][str(t)],total=ref['total'],eligible=ref['eligible'][s],
                plan=ref['plan'],new_plan=ref['new_plan'],paired=ref['paired'],values=ref['values'],
                fixed=sweeps,dropout=sub,whole={k:full[k] for k in ('decoder','head','all','n','m')}))
    assert len(out)==39
    serialized=b''.join(pack(z)+b'\n' for z in out)
    (R/'measurements.jsonl').write_bytes(serialized)
    (R/'runs.json').write_bytes(pack(dict(sources=status,selected_sha256=digest(serialized)))+b'\n')
    print('Retained',len(out),'cells in',len(serialized),'bytes')


if __name__=='__main__':
    assert __debug__
    select(Path(sys.argv[1]))
