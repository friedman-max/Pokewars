"""One memory-heavy CPU research assessment at a time; OS releases on process exit."""
import contextlib,errno,json,os,time
from pathlib import Path
import msvcrt
from durable_research_io import json_write
ROOT=Path(__file__).resolve().parent

@contextlib.contextmanager
def exclusive_cpu_research(label,timeout=43200):
    path=ROOT/'artifacts/cpu_research_assessment.lock';start=time.time()
    with path.open('a+b') as handle:
        handle.seek(0,2)
        if handle.tell()==0:handle.write(b'0');handle.flush()
        while True:
            handle.seek(0)
            try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1);break
            except OSError as exc:
                if exc.errno not in [errno.EACCES,errno.EAGAIN,errno.EDEADLK] and getattr(exc,'winerror',None) not in [32,33,36]:raise
                if time.time()-start>timeout:raise TimeoutError('Finite CPU assessment lock wait') from exc
                time.sleep(10)
        try:
            json_write(ROOT/'artifacts/CURRENT_CPU_RESEARCH.json',dict(pid=os.getpid(),label=label,acquired_unix=time.time(),phase='running'))
            yield
        finally:
            json_write(ROOT/'artifacts/CURRENT_CPU_RESEARCH.json',dict(pid=os.getpid(),label=label,released_unix=time.time(),phase='released'))
            handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
