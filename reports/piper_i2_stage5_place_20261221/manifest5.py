"""Checksum and re-evaluate an offline result; create a new metadata sidecar only."""
from recheck5 import *
from short5 import check as response_check
def generate():
    init()
    frozen=get('reviewed')
    def canonical(v):return json.dumps(v,sort_keys=True,default=js,allow_nan=False)
    fresh=source_check()
    for k in ['inputs','checks','counts','head','package','updates','ranks']:
        assert canonical(frozen[k])==canonical(fresh[k])
    for j in range(3):
        assert canonical(one(j))==canonical(frozen['rechecks'][j])
        assert get('release_field')['records'][j]['candidate_sha']==get('release_forward')['records'][j]['vector']
    for j in range(2):
        assert canonical(response_check(j))==canonical(get('local_response')[j])
    assert get('scope')['unchanged']==state()
    assert get('consistency')['wins']
    p=get('sealed')
    sources={k:sha(D/(k+'.json'))for k in ['audit','choice','reviewed','sealed','release_forward','release_field','release_hold',
       'transport','scope','release_sim','local_response','eye','consistency','rawcheck','joint_val','history_val']}
    v=dict(artifact=KEY+'.pt',sha256=p['package'],entry='release5.OfflinePredictor',mode='offline',source_files=fresh['scripts'],
        checksums=sources,classification=p['head'],policy=p['settings'],station=state(),fingerprints=hashes(),
        verified=datetime.now(timezone.utc).isoformat(timespec='seconds'))
    assert not (D/'offline_manifest.json').exists()
    out('offline_manifest',v)
    emit('verified',v['entry'],len(fresh['scripts']),v['sha256'])
if __name__=='__main__':generate()
