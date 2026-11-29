"""python build.py jobs.json -> kernel.py (JOBS inlined)."""
import sys, json, os
d = os.path.dirname(os.path.abspath(__file__))
J = json.load(open(sys.argv[1]))
open(os.path.join(d, 'kernel.py'), 'w').write(open(os.path.join(d, 'kernel_tmpl.py')).read().replace('__JOBS__', repr(J)))
print(len(J), 'jobs')
