from common import *
def check():
    t=snapshot()
    src={r['episode']:r for r in rd(i2/'audit/source_fingerprints.json')}
    ep=rd(i2/'cache/metadata.json')['episodes']
    assert len(ep)==len(marks)==len(set(m['episode_id']for m in ep))==66
    assert len(F)==len(ref6)==9
    assert all(sha(f)==g['sha']for f,g in zip(F,ref6))
    assert all(a['stop']==b['start'] for a,b in zip(ep,ep[1:]))
    assert len(state)==len(images)==len(command)==ep[-1]['stop']
    assert np.isfinite(state).all() and np.isfinite(command[:,:6]).all()
    ids={k:[] for k in splits}
    for m,v in zip(marks,ep):
        assert (m['rank'],m['split'],m['start'],m['stop'])==(v['reverse_rank'],v['split'],v['start'],v['stop'])
        name=v['episode_id'];root=s.parent/'recordings'/name
        meta=rd(root/'episode_summary.json')
        assert meta['task']=='I2' and meta['outcome']=='success'
        assert sha(root/'episode_summary.json')==src[name]['summary_sha256']
        assert sha(root/'alignment.jsonl')==src[name]['alignment_sha256']
        z=indices(m)
        assert m['start']<m['second'][-1]<m['push']<m['stop'] and len(z)>0
        assert (np.diff(z)>0).all() and z.min()-7>=m['start'] and z.max()+8<m['stop']
        ids[m['split']].append(z)
    assert [len(ids[k])for k in splits]==[50,8,8]
    t.update(episodes=[len(ids[k])for k in splits],anchors=[sum(map(len,ids[k]))for k in splits],index_sha=[digest(np.concatenate(ids[k]).tolist())for k in splits],field_n=[r['n']for r in ref6],labels=sha(i2/'variants/J/phase_marks.json'))
    put('preflight.json',t);print(t)
if __name__=='__main__':check()
