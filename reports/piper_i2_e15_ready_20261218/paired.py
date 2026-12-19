"""Regression only. Every checkpoint is fixed by the original demonstration validation function."""
from optimize import *
import stress as probe
import compare as prior
from compare import extended
@torch.inference_mode()
def regression(s,keys):
    src.ch.setup()
    audit(s)
    ctx=init_stage(s)
    teacher=a4.reload(ctx).requires_grad_(False)
    manifest=read(A4DIR/'field_index.json')
    assert prior.state_audit()==manifest['lock']
    ref=read(src.CHAIN/'comparison.json')['chain']
    inputs=[]
    for i,meta in enumerate(manifest['logs']):
        db=convert(teacher,database(i,True))
        assert digest(array(db['arm']))==meta['arm_sha']
        inputs.append(db)
    for name in keys:
        u=Runner(model(ctx,name))
        paths={};stress={};extra={}
        report=dict(index=sha(A4DIR/'field_index.json'),weights=sha(ROOT/(name+'.pt')),code=sha(Path(__file__)))
        for variant in ['matched','causal']:
            matched=variant=='matched'
            stress[variant]=[];extra[variant]=[];rows=[]
            for i,db in enumerate(inputs):
                record,g=field.evaluate_record(u,db,i,matched,ref)
                meta=manifest['logs'][i]
                assert set(g)<={5,30,55} and len(g)==meta['length'] and digest(array(db['arm']))==meta['arm_sha']
                if not matched:
                    other=paths['matched'+str(i)]
                    record['changes']=int((g!=other).sum())
                    record['binary_changes']=int(((g==55)!=(other==55)).sum())
                rows.append(record)
                paths[variant+str(i)]=g
                info,tests=extended(db,u,g,matched,i,record)
                extra[variant].append(info)
                stress[variant].extend(tests)
            stats=dict(records=rows,totals=field.aggregate(rows))
            k='field_'+name+'_'+variant
            save(k,stats)
            report[variant]=sha(ROOT/(k+'.json'))
            v=stats['totals']
            print(name,variant,'early',v['early'],'strict',v['handle']['strict'],v['block']['strict'],'lost',
                  v['handle']['lost'],v['block']['lost'],'reverse',v['block']['all_reverse'],'full',v['full_both'],flush=True)
        for label,obj in [('durations',stress),('timing',extra)]:
            save(label+'_'+name,obj)
            report[label]=sha(ROOT/(label+'_'+name+'.json'))
        p=ROOT/('private_'+name+'.npz')
        np.savez(p,**paths)
        report['paths']=sha(p)
        save('regression_'+name,report)
    audit(s)
    print('done',flush=True)
if __name__=='__main__':regression(Path(sys.argv[1]),sys.argv[2:])
