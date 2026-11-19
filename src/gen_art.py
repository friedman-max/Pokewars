"""Grayscale-artwork luminance maps aligned exactly like the silhouette masks (build_masks.py: alpha>0.5 bbox, square pad, 96 px LANCZOS)."""
import json, numpy as np
from PIL import Image
A = '/home/user/Pokewars/out/provenance/assets'; SD = '/home/user/Pokewars/out/provenance/sprites_full'
META = json.load(open(f'{A}/variants_meta.json'))['meta']


def lum(vid, S=96):
    m = META[vid]; im = Image.open(f"{SD}/{m['kind']}_{m['pokemon_id']}.png"); im.load()
    a = np.array(im.convert('RGBA')).astype(np.float32) / 255; al = a[..., 3]
    L = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]) * al
    ys, xs = np.where(al > 0.5); sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    out = []
    for c in (L[sl], al[sl]):
        h, w = c.shape; Lm = max(h, w); z = np.zeros((Lm, Lm), np.float32); z[(Lm - h) // 2:(Lm - h) // 2 + h, (Lm - w) // 2:(Lm - w) // 2 + w] = c
        out.append(np.array(Image.fromarray(z, 'F').resize((S, S), Image.LANCZOS)))
    return np.clip(out[0], 0, 1), np.clip(out[1], 0, 1)    # premultiplied luminance, alpha
