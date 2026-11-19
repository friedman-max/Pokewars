"""Penultimate-layer (GAP, pre-fc) embeddings with flip TTA for all train+test images, CPU.
  python knn_embed.py --tag cnn2b --w 96 [--n 2000 benchmark]
-> out/knn/<tag>_{train,test}_emb.npy (float16, mean of orig+flip features), plus <tag>_<split>_self_top32.npz (the net's own softmax, sanity check). bf16 autocast (~130 img/s w96 with flip, 2 threads)."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[v] = '2'
import argparse, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(2)
from pipeline import P

def bn(c): return nn.BatchNorm2d(c)
class Block(nn.Module):
    def __init__(s, i, o, st):
        super().__init__(); s.c1 = nn.Conv2d(i, o, 3, st, 1, bias=False); s.b1 = bn(o); s.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.b2 = bn(o)
        s.sh = nn.Sequential() if st == 1 and i == o else nn.Sequential(nn.Conv2d(i, o, 1, st, bias=False), bn(o))
    def forward(s, x): return F.relu(s.b2(s.c2(F.relu(s.b1(s.c1(x))))) + s.sh(x))
class Net(nn.Module):
    def __init__(s, w=64, nb=(2, 2, 2, 2)):
        super().__init__(); s.stem = nn.Sequential(nn.Conv2d(1, w, 3, 1, 1, bias=False), bn(w), nn.ReLU())
        L = []; i = w
        for k, n in enumerate(nb):
            o = w * 2 ** k
            for j in range(n): L.append(Block(i, o, 2 if (j == 0 and k > 0) else 1)); i = o
        s.L = nn.Sequential(*L); s.fc = nn.Linear(i, 1025); s.dp = nn.Dropout(0.2)
    def feat(s, x): return F.adaptive_avg_pool2d(s.L(s.stem(x)), 1).flatten(1)
def prep(x): return (x.float()[:, None] / 255. - 0.7) / 0.25

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--tag', default='cnn2b'); ap.add_argument('--w', type=int, default=96)
    ap.add_argument('--n', type=int, default=0); ap.add_argument('--bs', type=int, default=512)
    g = ap.parse_args()
    net = Net(g.w); net.load_state_dict(torch.load(P('out', g.tag, 'net.pt'), map_location='cpu', weights_only=True)); net.eval()
    net = net.to(memory_format=torch.channels_last)
    for split in ['train', 'test']:
        X = np.load(P('data', 'images', f'{split}_u8.npy'), mmap_mode='r')
        n = g.n or len(X); E = np.zeros((n, net.fc.in_features), np.float16); t0 = time.time()
        TI = np.zeros((n, 32), np.int16); TL = np.zeros((n, 32), np.float16)
        with torch.inference_mode(), torch.autocast('cpu', dtype=torch.bfloat16):
            for k in range(0, n, g.bs):
                x = prep(torch.from_numpy(np.ascontiguousarray(X[k:min(n, k + g.bs)])))
                x = torch.cat([x, torch.flip(x, [3])]).contiguous(memory_format=torch.channels_last)
                f = net.feat(x); b = len(f) // 2
                f = f.float(); E[k:k + b] = ((f[:b] + f[b:]) / 2).numpy()
                lo = net.fc(f).float().log_softmax(1); lo = ((lo[:b] + lo[b:]) / 2).log_softmax(1)
                v, i = lo.topk(32, 1); TI[k:k + b] = i.numpy(); TL[k:k + b] = v.numpy()
                if k % (g.bs * 40) == 0: print(split, k, f'{time.time() - t0:.0f}s', flush=True)
        print(split, n, f'{time.time() - t0:.1f}s', flush=True)
        if g.n: continue
        np.save(P('out', 'knn', f'{g.tag}_{split}_emb.npy'), E)
        np.savez(P('out', 'knn', f'{g.tag}_{split}_self_top32.npz'), idx=TI, logp=TL)
