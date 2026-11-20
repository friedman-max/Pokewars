"""tmpl8 source builder = tmpl7_eval.py (same args) with the tmpl8 variant kinds (tmpl8_lib.vkind8: kinds 7/8 = game-version
front/back sprites; give their penalties as the last two --newpen entries, e.g. --newpen 0,0,0,2,2).
  python tmpl8_eval.py --root tmpl8 --cfg a2nv --tag tmpl8a --lam 1.2 --beta 0.5 --clip 7 --bt 0.9 --bk 2 --pen as_=200 --newpen 0,0,0,2,2 [--held_only]"""
import os, sys, runpy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tmpl5_eval
from tmpl8_lib import vkind8
tmpl5_eval.vkind5 = vkind8
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tmpl7_eval.py'), run_name='__main__')
