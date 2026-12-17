"""One-polarization Hamiltonian propagated from boundary flux on the remote PC.
Coordinates z in [-8,8], Dirichlet endpoints, no source or fit from observations.
"""
import os
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import time, math, hashlib, platform, json
from pathlib import Path
start=time.perf_counter(); cpu=time.process_time()
import numpy as np
import scipy, psutil
from scipy.linalg import solveh_banded

if not __debug__: raise RuntimeError("Assertions required")
def maxi(a): return float(np.max(np.abs(a)))
def pad(a): return np.concatenate(([0.],a,[0.]))
class Slab:
    def __init__(self,n):
        self.n=n
        self.x=np.linspace(-8.,8.,n+2)[1:-1]
        self.d=16./(n+1)
        self.mat=np.empty((2,n))
        self.mat[1,:]=-1/self.d**2
        self.mat[1,-1]=0
        self.worst=0.; self.min_lapse=1.
        self.iters=0
    def lin(self,v):
        return (2*v-np.roll(v,1)-np.roll(v,-1))/self.d**2
    def solve(self,potential,rhs):
        # Positive definiteness is checked by the Hermitian band solver.
        self.mat[0,:]=2/self.d**2+potential
        return solveh_banded(self.mat,rhs,lower=True,check_finite=True)
    def field(self,y,linear=False):
        h,u=y; d=self.d
        delta=np.diff(pad(h)); g=delta/d
        V=(g[:-1]**2+g[1:]**2)/32
        if linear:
            dh=2*u
            du=np.diff(g)/d/2
            du[0]+=g[0]/(4*d); du[-1]-=g[-1]/(4*d)
            return np.array([dh,du]),d*float(np.sum(V+u*u/4))/(2*math.pi)
        ue=pad(u); ue=(ue[1:]+ue[:-1])/2
        c=np.cumsum(ue*delta)[:-1]; c-=np.mean(c)
        S=u**2/4+3*c**2/16
        # Write psi = 1+w to measure a small boundary derivative accurately.
        w=self.solve(-V,V+S)
        for jt in range(10):
            psi=1+w
            assert np.min(psi)>0
            residual=(2*w-pad(w)[2:]-pad(w)[:-2])/d**2-V*psi-S/psi**7
            tangent=-V+7*S/psi**8
            if maxi(residual)<2e-12: break
            w-=self.solve(tangent,residual)
        assert maxi(residual)<2e-12
        self.iters=max(self.iters,jt)
        self.worst=max(self.worst,maxi(residual))
        energy=float(w[0]+w[-1])/(2*math.pi*d)
        vol=d*float(np.sum(V*psi+S/psi**7))/(2*math.pi)
        assert abs(energy-vol)<1.e-9
        phi=1+self.solve(tangent,-tangent)
        self.min_lapse=min(self.min_lapse,float(min(phi/psi)))
        A=phi*psi; B=phi/psi**7
        f=3*c*B/8; f-=np.mean(f)
        # Transpose of the centered indefinite sum in the momentum constraint.
        coef=np.concatenate((np.cumsum(f[::-1])[::-1],[0.]))
        ae=pad(A)
        flux=(ae[:-1]+ae[1:])*g/16+d*coef*ue
        Fh=-np.diff(flux)/d
        Fu=B*u/2+(coef[:-1]*delta[:-1]+coef[1:]*delta[1:])/2
        return np.array([4*Fu,-4*Fh]),energy
    def gradient(self):
        x=self.x
        y=np.array([.34*np.exp(-.9*x*x),.25*np.sin(2*x)*np.exp(-x*x)])
        rhs,E=self.field(y)
        rng=np.random.default_rng(9571)
        errs=[]
        for i in range(8):
            z=rng.normal(size=y.shape)*np.exp(-.4*x*x)
            w=1.e-6
            dE=(self.field(y+w*z)[1]-self.field(y-w*z)[1])/(2*w)
            exact=self.d/(8*math.pi)*float(np.sum(rhs[0]*z[1]-rhs[1]*z[0]))
            errs.append(abs(dE-exact)/(1+abs(exact)))
        assert max(errs)<1.e-6
        return max(errs)
    def evolve(self,y,dt,count,linear,keep=False):
        y=y.copy(); E0=self.field(y,linear)[1]
        drift=0.; picard=0; snapshots=[]
        amp=float(np.max(y[0])); stride=(self.n+1)//64
        for i in range(count):
            g=y.copy()
            for j in range(25):
                a=y+dt*self.field((y+g)/2,linear)[0]
                defect=maxi(a-g)
                g=a
                if defect<4.e-13: break
            assert defect<4.e-13
            picard=max(picard,j+1)
            y=g
            energy=self.field(y,linear)[1]
            drift=max(drift,abs(energy/E0-1))
            if keep and i+1 in (count//2,count):
                snapshots.append([float(round(v,8)) for v in y[0,(self.n//2)::stride]/amp])
        return y,drift,E0,picard,snapshots

def run(n,amp,linear=False,reverse=False):
    slab=Slab(n)
    x=slab.x; y=np.array([amp*np.exp(-x*x),np.zeros_like(x)])
    dt=slab.d/4; count=int(round(3/dt))
    end,drift,E,maxpic,shots=slab.evolve(y,dt,count,linear,n==511)
    top=np.argmax(end[0,n//2:])+n//2
    left,mid,right=end[0,top-1:top+2]
    loc=float(x[top]+slab.d*(right-left)/(2*(2*mid-left-right)))
    analytic=(np.exp(-(x-3)**2)+np.exp(-(x+3)**2))/2
    data=dict(n=n,amplitude=amp,linear=linear,dt=dt,steps=count,initial_energy=E,
              peak_position=loc,peak_over_amplitude=float(mid/amp),
              max_abs_vs_continuum_free=maxi(end[0]/amp-analytic),
              energy_relative_drift=drift,symmetry_error=maxi(end[0]-end[0,::-1])/amp,
              max_picard=maxpic,max_elliptic_residual=slab.worst,max_newton=slab.iters,
              min_lapse=slab.min_lapse,samples=shots)
    if reverse:
        back=slab.evolve(end,-dt,count,linear)[0]
        data["echo"]=maxi(back-y)/amp
        assert data["echo"]<1.e-7
    assert data["symmetry_error"]<1.e-7 and np.isfinite(drift)
    print("DONE",n,amp,linear,flush=True)
    return data,end[0]/amp
def main():
    dst=Path("wave.json")
    if dst.exists(): raise FileExistsError("Use a fresh directory")
    print("START_WAVE",os.getpid(),flush=True)
    out={"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         "env":[platform.system(),platform.machine(),platform.python_version(),np.__version__,
                scipy.__version__,psutil.__version__],
         "gradient_error":Slab(127).gradient(),
         "samples_z":"z=0,0.25,...,7.75, for t=1.5, 3, even h divided by initial amplitude",
         "cases":[]}
    for a,lin in ((1.,True),(.01,False),(.5,False)):
        prev=None
        for n in (127,255,511):
            data,y=run(n,a,lin,n==255 and a==.5)
            if prev is not None:
                data["max_abs_vs_coarse"]=maxi(y[1::2]-prev)
            prev=y; out["cases"].append(data)
    out["resources"]=dict(wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,
                          peak_working_set=getattr(psutil.Process().memory_info(),"peak_wset",None))
    data=(json.dumps(out,indent=2,allow_nan=False)+"\n").encode("ascii")
    tmp=dst.with_suffix(".tmp"); tmp.write_bytes(data); tmp.rename(dst)
    print("END_WAVE",len(data),hashlib.sha256(data).hexdigest(),flush=True)
if __name__=="__main__":main()
