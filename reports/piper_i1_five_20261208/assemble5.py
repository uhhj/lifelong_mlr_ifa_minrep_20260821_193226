import json,pathlib,base64,subprocess,io

P=pathlib.Path
def read(n):return json.loads(P(n+'.out').read_bytes())
f=read('field_v1_fetch_all');s=read('smooth_field_fetch_all');raw=read('raw8');imgs=read('oldviews_res')
for x in imgs: assert base64.b64decode(x,validate=True).hex().startswith("ffd8ff") and base64.b64decode(x).hex().endswith("ffd9")
runs=[]
for i,r in enumerate(raw):
 a=dict(time=f['C'][i]['time_s'],q=[x['q'] for x in r['rows']])
 assert len(a['time'])==len(a['q'])==[53,65][i]
 for g in 'BC':
  a[g]={}
  for k,j in [('bounded','bounded'),('own','recursive')]:
   a[g][k]={m:f[g][i]['modes'][m][j]['trajectory'] for m in ['field','open70','demo_open']}
   a[g][k]['both']=s[g][i]['both'][k]['trajectory']
   for v in a[g][k].values():assert 0<len(v)<=len(a['q']) and all(len(row)==7 for row in v)
 runs.append(a)
html=P('trajectory_template.html').read_text(encoding='utf8').replace('__DATA__',json.dumps(runs,allow_nan=False)).replace('__IMAGES__',json.dumps(imgs))
js=html.split('<script>')[1].split('</script>')[0]
setup="""let els={}; let document={getElementById(id){return els[id]??={value:({mode:'bounded',session:'0',compare:'C'})[id],add(){}}}};function Option(){};"""
verify="""for(let n of [0,1])for(let j=0;j<7;j++)for(let m of ['bounded','own'])for(let c of ['C','B','BC']){E('session').value=n;E('joint').value=j;E('mode').value=m;E('compare').value=c;paint();let svg=E('chart').innerHTML;if(/undefined|NaN|Infinity/.test(svg)||svg.split('<polyline').length!==6)throw Error('bad chart');}"""
subprocess.run(['node','-'],input=(setup+js+verify).encode(),check=True)
P('I1-五项复核与轨迹.html').write_text(html,encoding='utf8')
print('84 views verified',len(html))
