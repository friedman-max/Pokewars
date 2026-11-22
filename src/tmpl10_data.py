"""tmpl10g GPU dataset additions (kaggle/tgpu/ds): masks.npz := out/tmpl9/assets masks (tmpl5 + tmpl8 + tmpl9 masks; tmpl5/tmpl8
masks are a prefix, so all old variant ids are unchanged) and cls_var_new.json = per class the NEW variant ids used by tmpl9
(tmpl8_lib.variants8: Gen I-V game-version sprites, + tmpl9_lib.variants9('sg_rg,sg_rb,sg_gs'): Sugimori watercolors).
Used by kernel jobs with option V1 (src/tgpu_kernel.py big()).   python -I tmpl10_data.py"""
import os, sys, json, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from tmpl4_lib import P
from tmpl8_lib import variants8
from tmpl9_lib import variants9, a9

if __name__ == '__main__':
    out = P('kaggle', 'tgpu', 'ds'); c8, M8 = variants8(); c9, M9 = variants9('sg_rg,sg_rb,sg_gs')
    M5 = np.load(os.path.join(out, 'masks.npz'))['masks']
    assert np.array_equal(M9[:len(M5)], M5) and np.array_equal(M9[:len(M8)], M8)
    cv = [[int(v) for v in c8[c] + c9[c]] for c in range(1025)]
    json.dump(cv, open(os.path.join(out, 'cls_var_new.json'), 'w'))
    shutil.copy(os.path.join(a9(), 'masks.npz'), os.path.join(out, 'masks.npz'))
    print('masks', M9.shape, 'classes with new variants', sum(1 for x in cv if x), 'new variants', sum(len(x) for x in cv))
