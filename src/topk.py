"""Compress a dense (n, 1025) log-prob array to top-k indices + log-probs, chunked (low memory)."""
import numpy as np, sys
def topk(src, dst, k=32, chunk=8000):
    P = np.load(src, mmap_mode='r'); n = P.shape[0]
    I = np.zeros((n, k), np.int16); L = np.zeros((n, k), np.float16)
    for s in range(0, n, chunk):
        x = np.asarray(P[s:s+chunk], dtype=np.float32)
        idx = np.argpartition(-x, k, axis=1)[:, :k]
        v = np.take_along_axis(x, idx, 1)
        o = np.argsort(-v, 1); I[s:s+chunk] = np.take_along_axis(idx, o, 1); L[s:s+chunk] = np.take_along_axis(v, o, 1)
    np.savez_compressed(dst, idx=I, logp=L); print(dst, n)
if __name__ == '__main__':
    topk(sys.argv[1], sys.argv[2])
