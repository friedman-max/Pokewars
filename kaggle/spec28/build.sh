#!/bin/bash
# Build kaggle/spec28/kernel.py = src/t28_lib.py (inlined as LIB_SRC) + kaggle/spec28/driver.py with default CFGS=$1 (json).
cd "$(dirname "$0")/../.."
python -I - "$1" <<'PY'
import sys
lib = open('src/t28_lib.py').read(); drv = open('kaggle/spec28/driver.py').read()
drv = drv.replace("'__CFGS__'", repr(sys.argv[1]))
open('kaggle/spec28/kernel.py', 'w').write('LIB_SRC = ' + repr(lib) + '\n' + drv)
print('kernel.py built, CFGS =', sys.argv[1])
PY
