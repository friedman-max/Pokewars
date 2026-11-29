"""t23: shared base for battle-generator reverse engineering. Species index = class index (0..1024)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from feat import species_table, E, ROOT
dex, S, t1, t2, hw = species_table(); N = 1025
HID = np.load(os.path.join(ROOT, 'out', 't22', 'hidden5_full.npy'))
def labeled():
    tr = pd.read_csv(os.path.join(ROOT, 'data', 'train.csv')).dropna(subset=['pokemon_id1'])
    return tr.pokemon_id1.values.astype(int) - 1, tr.pokemon_id2.values.astype(int) - 1, tr.result.values / 10
def stats(L=100, iv=31, ev=0):
    HP = np.floor((2 * S[:, 0] + iv + ev // 4) * L / 100) + L + 10
    o = [np.floor((2 * S[:, k] + iv + ev // 4) * L / 100) + 5 for k in range(1, 6)]
    return HP, o
def eff(k, z): return E[k, t1[z]] * np.where(t2[z] > 0, E[k, t2[z]], 1)
