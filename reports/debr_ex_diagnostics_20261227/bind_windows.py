"""Cross-check rematerialized window bindings against the archived per-task input identities."""
from pathlib import Path
import json,hashlib
def js(p):
    return json.loads(p.read_bytes())
def sig(x,keys):
    return hashlib.sha256(json.dumps([[r[k]for k in keys]for r in x],separators=(',',':')).encode()).hexdigest()
def main():
    b=Path('debr_align_1224')
    for key in sorted(js(b/'reference.json')):
        audit=js(b/'shared'/key/'INPUT_AUDIT.json')
        for t in range(6,10):
            parents=js(b/'refs'/key/('manifest%d.json'%t))
            old={j['sample']:j for j in parents if j['task']==t}
            mask=js(b/'cases'/(key+'_RA')/'manifests'/('task%d.json'%t))['rows']
            n=[r for r in mask if r['task']==t]
            cols=['task','sample','demo','u','bc_valid']
            assert len(n)==len(old)==audit[str(t)]['total']
            assert all(all(old[j['sample']][k]==j[k]for k in cols)for j in n)
            matches=sum(old[j['sample']]['sha256']==j['sha256']for j in n)
            assert audit[str(t)]['historical_file_sha_matches']==matches
            assert audit[str(t)]['label_sha_matches']==audit[str(t)]['valid']
            print(json.dumps(dict(case=key,stage=t,source_windows=len(n),file_matches=matches,valid_labels=audit[str(t)]['label_sha_matches'],
                                  stage_identity=sig(mask,cols),current_identity=sig(n,cols),current_files=sig(n,['sha256']),
                                  old_files=sig([old[j['sample']]for j in n],['sha256']))))
if __name__=='__main__':main()

