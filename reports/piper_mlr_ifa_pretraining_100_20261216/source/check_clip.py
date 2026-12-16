from frozen import *
s=original_clip()
print(len(s),list(s)[:2],list(s)[-2:])
dump('clip_base_sha256.json',digest_tensors(s))