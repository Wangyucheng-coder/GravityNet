"""Remote-only numerical comparison of centered phases to the exact modular update.
Independent checks of the physical tensor and the unprojected longitudinal block.
"""
import os
for key in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import time, math, hashlib, json, platform
from pathlib import Path
start=time.perf_counter(); cpu=time.process_time()
import numpy as np
import scipy, psutil
from scipy import fft
from scipy.linalg import block_diag
if not __debug__: raise RuntimeError("Use normal Python")
dt=0.5

def step_matrix(K,V):
    n=len(K)
    I=np.eye(n); O=np.zeros((n,n))
    k=np.block([[I,O],[-dt*V/2,I]])
    return k@np.block([[I,dt*K],[O,I]])@k

def shift(psi,rot,free):
    # Spatial indices centered on zero. Multipliers use FFT frequency order.
    f=fft.fftn(psi*rot,workers=1,overwrite_x=True)
    f*=free
    return fft.ifftn(f,workers=1,overwrite_x=True)*rot

def grids(d):
    h=math.sqrt(2*math.pi/d)
    x=h*(np.arange(d)-d//2)
    p=np.fft.ifftshift(x)
    return h,x,p

def tensor():
    rec=[]
    for d,b in ((1613,16),(14479,48),(102953,128),(411779,256)):
        h,x,p=grids(d)
        psi0=np.exp(-x*x/2); psi0/=np.linalg.norm(psi0)
        rot=np.exp(-1j*dt*x*x/2)
        free=np.exp(-1j*dt*p*p/2)
        psi=psi0
        for _ in range(2):
            psi=shift(psi,rot.conj(),free.conj())
        obs=[]
        ref=math.exp(-37/256)
        for m in (b,b+1):
            got=np.vdot(psi,psi*np.exp(1j*m*h*x))
            ideal=math.exp(-37/256*(m*h)**2)
            assert abs(got-ideal)<1e-9
            obs.append(float(got.real))
        for _ in range(2): psi=shift(psi,rot,free)
        er=float(np.linalg.norm(psi-psi0))
        assert er<1e-9
        rec.append(dict(d=d,b=b,outputs=obs,target=ref,adjacent=abs(obs[1]-obs[0]),echo=er))
    assert rec[-1]["adjacent"]<.002 and rec[0]["adjacent"]>.01
    return rec

def longitudinal(d):
    # q parallel to the third axis, s=2. Coordinates (t, u=h_33, chi)
    # and momenta (r=pi_11+pi_22, l=pi_33, p). No constraints removed.
    s=2.
    K=np.array([[.5,0,1],[0,1,1],[1,1,2]])
    V=np.diag([-2*s,0,.5+s])
    S=step_matrix(K,V)
    red=step_matrix(np.array([[2.]]),np.array([[(1+s)/2]]))
    width=d**(-.25)
    R=np.array([[1.,0,-.5],[0,1.,0],[0,0,1.]])
    A=R.T@np.diag([1/width**2,width**2,1])@R
    orig=block_diag(np.linalg.inv(A),A)/2
    h,x,p=grids(d)
    X,Y,Z=x[:,None,None],x[None,:,None],x[None,None,:]
    psi0=np.exp(-.5*(((X-Z/2)/width)**2+(Y*width)**2+Z**2))
    psi0/=np.linalg.norm(psi0)
    rot=np.exp(-1j*dt/2*(-s*X**2+(.5+s)*Z**2/2))
    r,l,b=p[:,None,None],p[None,:,None],p[None,None,:]
    free=np.exp(-1j*dt*(r*r/4+l*l/2+b*(r+l)+b*b))
    psi=psi0; result=[]
    for n in range(1,7):
        psi=shift(psi,rot,free)
        if n not in (1,2,3,6): continue
        weight=np.sum(np.abs(psi)**2,axis=(0,1))
        assert abs(np.sum(weight)-1)<1e-9
        v=np.sum(weight*np.exp(1j*x))
        R6=np.linalg.matrix_power(S,n)
        R2=np.linalg.matrix_power(red,n)
        cov=R6@orig@R6.T
        pred=math.exp(-cov[2,2]/2)
        physical=math.exp(-float(R2[0]@R2[0])/4)
        result.append([n,float(v.real),pred,physical,float(abs(v-pred)),float(abs(v-physical))])
    for _ in range(6):
        psi=shift(psi,rot.conj(),free.conj())
    er=float(np.linalg.norm(psi-psi0))
    assert er<1e-9
    return dict(d=d,charge_width_parameter=width,observations=result,echo=er)

def main():
    dst=Path("centered.json")
    if dst.exists(): raise FileExistsError("Use a fresh directory")
    print("START_CENTERED",os.getpid(),flush=True)
    out=dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        env=[platform.system(),platform.machine(),platform.python_version(),np.__version__,
             scipy.__version__,psutil.__version__],
        tensor=tensor(),
        columns=["n","finite","real_full","physical_scalar","discretization","total"],
        longitudinal=[longitudinal(d) for d in (27,49,81,125)])
    out["resources"]=dict(wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,
                          peak_working_set=getattr(psutil.Process().memory_info(),"peak_wset",None))
    data=(json.dumps(out,indent=2,allow_nan=False)+"\n").encode("ascii")
    tmp=dst.with_suffix(".tmp"); tmp.write_bytes(data); tmp.rename(dst)
    print("END_CENTERED",len(data),hashlib.sha256(data).hexdigest(),flush=True)
if __name__=="__main__": main()
