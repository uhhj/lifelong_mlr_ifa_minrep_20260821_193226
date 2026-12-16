import inputs as u,prepare as p
import yaml
for name,h in u.read(u.ROOT/'upstream_sha.json').items():
    data=(u.ROOT/name).read_bytes()
    assert u.hashlib.sha1(('blob %s\0'%len(data)).encode()+data).hexdigest()==h
    assert yaml.safe_load(data)
print('upstream YAML verified')
p.main()
u.main()
print('inputs OK')