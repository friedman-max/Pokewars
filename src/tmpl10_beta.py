"""tmpl10: held truth-proxy grid over the template weight beta / clip / bk on the tmpl9 fits (feats loaded once).
  python tmpl10_beta.py [--cfg a2sg100r2]"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from tmpl_lib import pooled
import tmpl5_eval
from tmpl9_lib import vkind9
tmpl5_eval.vkind5 = vkind9
import tmpl7_eval as t7
from tmpl4_eval import proxy
ap = argparse.ArgumentParser(); ap.add_argument('--root', default='tmpl9'); ap.add_argument('--cfg', default='a2sg100r2')
ap.add_argument('--grid', default='0.5:7:2,0.6:7:2,0.7:7:2,0.8:7:2,0.6:9:2,0.7:9:2,0.7:12:2,0.6:7:1,0.7:7:1,0.7:9:4')
g = ap.parse_args(); d = pooled()
Fd = t7.feats7('held', g.root, g.cfg, 1.2, [0, 0, 2, 2, 0, 0, 0, 1, 1, 0, 0], 'as_=200')
for gr in g.grid.split(','):
    b, c, k = map(float, gr.split(':')); IR, LR = t7.build7('held', d, b, c, Fd, 0.9, 1.0, bk=k)
    print(f'beta {b} clip {c} bk {k}:', proxy(d, IR, LR), flush=True)
