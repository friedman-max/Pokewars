"""tmpl9 source builder = tmpl7_eval.py (same args) with the tmpl9 variant kinds (tmpl9_lib.vkind9: 7/8 tmpl8 version sprites,
9/10 tmpl9 sources front/back; --newpen gives kinds 4.. e.g. --newpen 0,0,0,1,1,1,1).
  python tmpl9_eval.py --root tmpl9 --cfg a2nv9 --tag tmpl9a --lam 1.2 --beta 0.5 --clip 7 --bt 0.9 --bk 2 --pen as_=200 --newpen 0,0,0,1,1,1,1 [--held_only]"""
import os, sys, runpy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tmpl5_eval
from tmpl9_lib import vkind9
tmpl5_eval.vkind5 = vkind9
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tmpl7_eval.py'), run_name='__main__')
