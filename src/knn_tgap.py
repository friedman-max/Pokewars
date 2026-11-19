"""Run tgap2.py with extra tags whose top-32 files live in out/knn/ instead of probs/ (no copying needed).
  python knn_tgap.py fit|held ... --tags cnn1,cnn2a,cnn2b,cnn3a,knn2b   (same args as tgap2.py)"""
import os, sys, runpy
import pipeline, pool2
_P = pipeline.P
def P2(*a):
    if len(a) == 2 and a[0] == 'probs' and not os.path.exists(_P(*a)) and os.path.exists(_P('out', 'knn', a[1])):
        return _P('out', 'knn', a[1])
    return _P(*a)
pool2.P = P2; pipeline.P = P2
sys.argv = ['tgap2.py'] + sys.argv[1:]
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tgap2.py'), run_name='__main__')
