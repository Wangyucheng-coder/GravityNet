"""Finite numerical checks. The proofs in the notes do not use data fitting."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import sys,time,math,platform,json,hashlib
from pathlib import Path
t0=time.perf_counter();cpu=time.process_time()
import numpy as np, scipy,psutil
if not __debug__:raise RuntimeError("Use Python without -O")
def digest(n):return hashlib.sha256(Path(n).read_bytes()).hexdigest()
def save(tag,d,extra=()):
    dst=Path(tag+".json")
    if dst.exists():raise FileExistsError("Use a fresh directory")
    d["files"]={q:digest(q) for q in (tag+".py","fd.py")+tuple(extra)}
    d["env"]=[platform.system(),platform.machine(),platform.python_version(),np.__version__,scipy.__version__,psutil.__version__]
    d["resources"]=[time.perf_counter()-t0,time.process_time()-cpu,getattr(psutil.Process().memory_info(),"peak_wset",None)]
    data=(json.dumps(d,allow_nan=False,separators=(',',':'))+"\n").encode('ascii')
    tmp=dst.with_suffix('.tmp');tmp.write_bytes(data);tmp.rename(dst)
    print("RESULT",tag,len(data),hashlib.sha256(data).hexdigest(),flush=True)

def diff(x,dx,degree=1,order=4,axis=-1):
    def roll(s):return np.roll(x,-s,axis=axis)
    if order==2:
        if degree==1:return (roll(1)-roll(-1))/(2*dx)
        return (roll(-1)+roll(1)-2*x)/dx**2
    if degree==1:return (8*(roll(1)-roll(-1))-(roll(2)-roll(-2)))/(12*dx)
    return (16*(roll(1)+roll(-1))-(roll(2)+roll(-2))-30*x)/(12*dx**2)
def peak(x):return float(np.max(np.abs(x)))
