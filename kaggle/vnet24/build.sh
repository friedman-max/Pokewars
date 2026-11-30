#!/bin/bash
# Build kaggle/vnet24/kernel.py = src/t24_lib.py (inlined as LIB_SRC) + kaggle/vnet24/driver.py with default CFGS=$1 (json).
cd "$(dirname "$0")/../.."
python -I - "$1" <<'PY'
import sys
lib = open('src/t24_lib.py').read(); drv = open('kaggle/vnet24/driver.py').read()
drv = drv.replace("'__CFGS__'", repr(sys.argv[1]))
open('kaggle/vnet24/kernel.py', 'w').write('LIB_SRC = ' + repr(lib) + '\n' + drv)
print('kernel.py built, CFGS =', sys.argv[1])
PY
