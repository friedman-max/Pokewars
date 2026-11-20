#!/bin/bash
# Build kaggle/tgpu/kernel.py = src/tgpu_lib.py (inlined as LIB_SRC) + src/tgpu_kernel.py with default JOBS=$1.
#   bash kaggle/tgpu/build.sh "refit:held:s,refit:test:s"  &&  kaggle kernels push -p kaggle/tgpu
cd "$(dirname "$0")/../.."
python -I - "$1" <<'PY'
import sys
lib = open('src/tgpu_lib.py').read(); drv = open('src/tgpu_kernel.py').read()
assert "'''" not in lib
drv = drv.replace("'__JOBS__'", repr(sys.argv[1]))
open('kaggle/tgpu/kernel.py', 'w').write('LIB_SRC = ' + repr(lib) + '\n' + drv)
print('kernel.py built, JOBS =', sys.argv[1])
PY
