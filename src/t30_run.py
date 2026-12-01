"""t30: run a src/ script that relies on the script dir being on sys.path under python -I: python -I t30_run.py SCRIPT.py args..."""
import os, sys, runpy
d = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, d)
sys.argv = sys.argv[1:]; runpy.run_path(os.path.join(d, sys.argv[0]), run_name='__main__')
