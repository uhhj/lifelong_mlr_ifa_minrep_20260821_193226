"""Freeze on validation only and compare checksums before test/field scoring."""
from rank5 import *
RANK=['ranked','rank_separation','rank_confirm']
def lock():
    init();state()
    assert not (D/'choice.json').exists()
    assert get('audit')['artifacts']==hashes()
    allr=[]
    names=[]
    for f in RANK:
        v=get(f);assert v['sp']=='val'
        names+=v['boards']
        for item in v['rows']:
            assert item['sha']==sha(model_file(item['name'],item['step']))
            assert np.isclose(item['ranking'],cost(item,item['trial'],item['stress']))
            allr.append(item)
    assert len(set(names))==len(names)
    allr.sort(key=lambda a:-a['ranking'])
    winner=allr[0]
    tag=winner['name'];j=winner['step']
    count=sum(len(get(k)['rows'])for k in names)
    choice=dict(tag=tag,step=j,sha=winner['sha'],criteria=winner['ranking'],split='val',
          n=count,shortlist=len(allr),boards=names,anchors=sha(D/'center.json'),stability=sha(D/'stability.json'),
          source=sha(D/'audit.json'),valid={k:sha(D/(k+'.json'))for k in RANK+names})
    assert all(get(k)['sp']=='val'for k in names)
    assert not any((D/f'{k}_test.npz').exists()for k in ['prefix','place'])
    out('choice',choice)
    emit('LOCK',tag,j,winner['ranking'],count,len(allr),choice['sha'])
if __name__=='__main__':lock()
