"""Energy accounting in a finite path-matching Hamiltonian.
The clock is an effective auxiliary boundary channel. The example tests its
consequences, not the naturalness of making all interactions use this clock.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import math,sys,platform,hashlib,json,time
from pathlib import Path
start=time.perf_counter();cpu=time.process_time()
import numpy as np, scipy, psutil
from scipy.linalg import eigh,solveh_banded
if not __debug__: raise RuntimeError("Assertions required")
def paths(R,alpha,eta):
    # Original path graph: two adjacent cells, each with five exits.
    single=[(l,0) for l in range(R+1)]+[(l,f) for l in range(1,R+1) for f in range(1,6)]
    open_pairs=[(a,b) for a in single for b in single]
    closed=list(range(1,R+1,2))
    states=open_pairs+closed
    ids={v:i for i,v in enumerate(states)}
    n=len(states);H=np.zeros((n,n)); F=np.zeros(n)
    def join(i,j,r):
        H[i,i]+=r/(1+r);H[j,j]+=1/(1+r)
        H[i,j]=H[j,i]=-math.sqrt(r)/(1+r)
    for i,ab in enumerate(open_pairs):
        for k,(l,tip) in enumerate(ab):
            F[i]+=bool(tip)
            if tip or l>=R:continue
            for f in range(6):
                t=list(ab);t[k]=(l+1,f)
                join(i,ids[tuple(t)],1/(6*(eta if f else 1)))
    for l in closed:join(ids[((l,0),(0,0))],ids[l],alpha/eta**2)
    return H,np.diag(F)
def lowest(H,k=0):
    return float(eigh(H,subset_by_index=[k,k],eigvals_only=True)[0])
def check(R,alpha,eta,strength):
    P,B=paths(R,alpha,eta)
    H=strength*P+B
    n=len(B)
    eig,vec=eigh(H,subset_by_index=(0,1))
    E=eig[0];v=vec[:,0]
    UB=float(v@(B@v));UR=float(strength*(v@(P@v)))
    assert E>0 and abs(E-UB-UR)<1.e-9
    # One Cartesian momentum axis, continuous time, unit proper lattice spacing.
    # The squared lattice momentum is exactly 4 sin^2(k/2).
    def band(p):
        z=(np.sin(p)-1j*(1-np.cos(p)))*np.eye(n)
        return lowest(np.block([[H,z],[z.conj(),-H]]),n)
    def curvature(dx):
        return (band(dx)+band(-dx)-2*E)/(dx*dx)
    dp=.025*min(1.,E)
    inertia=float(3/(4*curvature(dp/2)-curvature(dp)))
    assert abs(inertia/E-1)<1.e-5,(R,alpha,eta,E,inertia)
    # Uniform backgrounds with all shape parameters evaluated in proper units.
    # External potential s=Phi/c^2. The physical one-center lapse is (1+s/2)/(1-s/2).
    N=lambda s:(1+s/2)/(1-s/2)
    def passive(lam):
        def val(s):return lowest((1+lam*(N(s)-1))*strength*P+N(s)*B)
        def diff(d):return (val(d)-val(-d))/(2*d)
        return (4*diff(.0005)-diff(.001))/3
    mp0=passive(0.);mp1=passive(1.)
    assert abs(mp0-UB)<1.e-7 and abs(mp1-E)<1.e-7
    # Check a projected clock flag in the entire internal Hilbert space.
    t=.3; nu=(1-t)/(1+t)
    f=np.array([1.,math.sqrt(t)])/math.sqrt(1+t)
    c=np.outer(f,f);Z=np.diag([1.,-1.]);gamma=10.
    trial=gamma*np.kron(np.eye(2)-c,np.eye(n))+np.kron(c@Z@c,H)
    assert np.max(abs(c@Z@c-nu*c))<1.e-12 and abs(lowest(trial)-nu*E)<1.e-9
    # No projection: the upper clock branch leaks into the measured energy.
    def unprojected(s):
        f=np.array([1.,math.sqrt(-s/2)])/math.sqrt(1-s/2)
        return lowest(gamma*(np.eye(2)-np.outer(f,f))+E*Z)
    e=.0001
    slope_bad=(3*unprojected(0.)-4*unprojected(-e)+unprojected(-2*e))/(2*e)
    assert abs(slope_bad/E-1/(1-2*E/gamma))<2.e-7
    return {"R":R,"n":n,"alpha":alpha,"eta":eta,"strength":strength,
            "rest":float(E),"gap":float(eig[1]-E),"boundary":UB,"reconnection":UR,
            "naive_grav_over_rest":UB/E,"passive_boundary":mp0,"passive_full":mp1,
            "inertia":inertia,"inertia_rel_error":abs(inertia/E-1),
            "unprojected_ratio":float(slope_bad/E)}

def slab():
    # Unit horizontal coordinate area in the isolated chart; horizontal widths
    # rescale as u^{-2}. No assertion of global asymptotic flatness for a slab.
    N=159
    def calc(ext,power):
        half=4/ext**2
        z=np.linspace(-half,half,N+2)[1:-1]
        d=2*half/(N+1);y=z*ext**2
        h=.3*np.exp(-y*y)
        dh=-2*y*h*ext**2
        v=.06*np.sin(2*y)*np.exp(-y*y)
        # c' = v h' at reference scale; homogeneous factor applied to both components.
        c=np.cumsum(v*(-2*y*h))*8/(N+1); c-=c.mean()
        V=dh**2/16;S=(v*v/4+3*c*c/16)*ext**(2*power)
        yy=np.full(N,ext)
        for _ in range(15):
            lap=np.diff(np.r_[ext,yy,ext],2)/d**2
            r=-lap-V*yy-S/yy**7
            if np.max(np.abs(r))<3.e-11:break
            T=np.array([2/d**2-V+7*S/yy**8,np.full(N,-1/d**2)])
            yy-=solveh_banded(T,r,lower=True)
        assert np.max(np.abs(r))<3.e-11
        flux=(yy[0]+yy[-1]-2*ext)/d/ext**4
        return yy,float(flux)
    y,E=calc(1.,6)
    out=[]
    for u in (1.1,1.3,1.5,1.8):
        w,F=calc(u,6);a,B=calc(u,5)
        e=float(np.max(abs(w/u-y)))
        assert e<1.e-9 and abs(F*u/E-1)<1e-7
        out.append([u,e,F*u/E,B*u/E])
    return out

def main():
    dst=Path('clock.json')
    if dst.exists(): raise FileExistsError("Use a fresh folder")
    print("BEGIN_CLOCK",os.getpid(),flush=True)
    samples=[(1,6,.2,60),(2,6,.2,60),(3,6,.2,60),(3,2,.2,60),(3,6,.2,300)]
    out={"env":[platform.system(),platform.python_version(),np.__version__,scipy.__version__,psutil.__version__],
         "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         "spectra":[check(*v) for v in samples],
         "slab_columns":["u","field_max_error","uF_over_E","wrong_uF_over_E"],
         "slab":slab()}
    out["resources"]=[time.perf_counter()-start,time.process_time()-cpu,getattr(psutil.Process().memory_info(),"peak_wset",None)]
    raw=(json.dumps(out,indent=1,allow_nan=False)+"\n").encode('ascii')
    tmp=dst.with_suffix(".tmp");tmp.write_bytes(raw);tmp.rename(dst)
    print("DONE_CLOCK",len(raw),hashlib.sha256(raw).hexdigest(),flush=True)
if __name__=="__main__":main()
