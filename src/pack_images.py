"""Pack competition PNGs (read straight from the zip, no extraction) into uint8 arrays.
Usage: python -I src/pack_images.py ZIP OUTDIR"""
import sys, zipfile, io, numpy as np
from PIL import Image
z = zipfile.ZipFile(sys.argv[1]); out = sys.argv[2]
for split in ['train', 'test']:
    names = sorted(n for n in z.namelist() if f'/{split}/' in n and n.endswith('.png'))
    X = np.zeros((len(names), 32, 32), np.uint8); bad = 0
    for k, n in enumerate(names):
        im = Image.open(io.BytesIO(z.read(n)))
        if k == 0: print(split, im.mode, im.size)
        a = np.asarray(im.convert('L'))
        if a.shape != (32, 32): bad += 1; continue
        X[k] = a
    np.save(f'{out}/{split}_u8.npy', X)
    np.savetxt(f'{out}/{split}_names.txt', [n.split('/')[-1] for n in names], fmt='%s')
    print(split, len(names), 'bad', bad, flush=True)
