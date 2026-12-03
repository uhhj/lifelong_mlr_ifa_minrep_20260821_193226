"""Derive an independent native-ROI, ImageNet-initialized training recipe."""
import hashlib
from pathlib import Path
import sys


def checked(path,sha):
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==sha,path.name
    return raw.decode()


def once(text,before,after):
    assert text.count(before)==1,before
    return text.replace(before,after)


def main(work,dest):
    prev=work/'offline_diagnostics/b1_reduced_proprio74_20261203'
    assert dest.resolve()!=prev.resolve() and dest.is_dir()
    for name in ('code','coverage.json','manifest.json','supervision.npz','prepare.py'):
        path=dest/name
        if not path.exists(): path.symlink_to(prev/name)
        assert path.resolve()==(prev/name).resolve()
    s=checked(prev/'spatial74_policy.py','f63a634951d7d730cc848ebf8060ec3762faad5d6e537770e86971e34f750dc1')
    s=once(s,'from ode_policy_adapter import', 'from native_view import ROI, SIZE, CROP\nfrom pretrained import initialize_views\nfrom ode_policy_adapter import')
    a=s.index('        if name == "overhead":',s.index('    def _crop'))
    b=s.index('        history =',a)
    s=s[:a]+'''        h, w = image.shape[-2:]
        if name == "overhead":
            if (w,h)!=SIZE:
                raise ValueError("Expected a native overhead ROI, preprocessed before archive downsampling")
            cw,ch=CROP
        else:
            if (w,h)!=(128,128):
                raise ValueError("Expected the original wrist cache")
            ch,cw=crop.crop_height,crop.crop_width
'''+s[b:]
    s=once(s,'scale = grid.new_tensor([x1-x0, y1-y0]) / 128.','scale = grid.new_tensor([2/5, 2/5])')
    s=once(s,'grid.new_tensor([x0,y0]) - .5','grid.new_tensor([x0/5,(y0+80)/5]) - .5')
    s=once(s,'model.workspace_roi = (0, 30, 120, 122)','model.workspace_roi = ROI\n    initialize_views(model)')
    s=once(s,'axis = torch.arange(0, config["crop_size"], 4, dtype=torch.float32)\n    y, x = torch.meshgrid(axis, axis, indexing="ij")',
           'y, x = torch.meshgrid(torch.arange(0, CROP[1], 4, dtype=torch.float32),\n                          torch.arange(0, CROP[0], 4, dtype=torch.float32), indexing="ij")')
    (dest/'spatial74_policy.py').write_text(s)
    t=checked(prev/'train74.py','1afc8a34b8e5a625e3794ea5f631bf79dc30c546696a1b8871f7c48a0c646a68')
    t=once(t,'B1 measured-state anchor, shared temporal crop and fixed workspace ROI','B1 native table ROI and ImageNet initialized dual ResNet18')
    (dest/'train74.py').write_text(t)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(__file__).resolve().parent)
