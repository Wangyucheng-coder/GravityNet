"""Path matching, mass, first-step conductance and time-symmetric geometry.
Execute only on the remote PC. Needs the verified checks.json (lattice Green functions).
"""
import os
for k in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import time,hashlib,platform,json,math,functools,itertools
from fractions import Fraction as F
from pathlib import Path
start=time.perf_counter(); cpu=time.process_time()
import numpy as np
import scipy,psutil,sympy as sy
from scipy.fft import dstn
from scipy.special import logsumexp
if not __debug__: raise RuntimeError("Use normal Python")
def sha(n): return hashlib.sha256(Path(n).read_bytes()).hexdigest()
def sub(n,i): return tuple(k-int(j==i) for j,k in enumerate(n))

def finite_counts():
    # Free slots have weight one. The last vertex is a single additional slot at x=9.
    X=[0,2,5,9]; S=4; N=(4,6,8,0); I=range(3)
    def K(i,j): return F(1,2*abs(X[i]-X[j])) if i!=j else F(0)
    @functools.lru_cache(None)
    def Z(n):
        if not any(n): return F(1)
        i=next(i for i,v in enumerate(n) if v)
        a=sub(n,i)
        return Z(a)+sum(a[j]*K(i,j)/S*Z(sub(a,j)) for j in range(4) if i!=j and a[j])
    def free(n):
        return [v*Z(sub(n,i))/Z(n) if v else F(0) for i,v in enumerate(n)]
    f=free(N)
    def mom(i,j):
        return N[i]*(N[j]-(i==j))*Z(sub(sub(N,i),j))/Z(N)+(f[i] if i==j else 0)
    for i in I:
        assert f[i]+sum(K(i,j)*mom(i,j)/S for j in I)==N[i]
    cov=[sum(mom(i,j)-f[i]*f[j] for j in I) for i in I]
    ps=1+sum(K(i,3)*f[i]/S for i in I)
    ph=1-sum(K(i,3)*(f[i]-cov[i])/S for i in I)
    NN=N[:3]+(1,)
    assert Z(NN)==ps*Z(N)
    direct=sum(free(NN))-sum(f)
    assert direct==ph/ps
    assert direct!=(2-ps)/ps
    return {"Z":str(Z(N)),"free":[str(v) for v in f[:3]],"probe":str(direct),
            "decimal":float(direct),"ignoring_covariance":float((2-ps)/ps),"residual":"0"}

def pair_statistics():
    rows=[]
    for R in (1,2,5,10,100):
        K=1/(2*R)
        z=4*K/(1+3*K+math.sqrt((1+3*K)**2-8*K*K))
        assert abs(z-K*(1-z)*(2-z))<1e-13
        samples=[]
        for S in (1,4,16,64,256,1024,4096):
            n=np.arange(S+1,dtype=float)
            k=n[:-1]
            logw=np.r_[0.,np.cumsum(np.log((S-k)*(2*S-k)*K/(S*(k+1))))]
            p=np.exp(logw-logsumexp(logw))
            av=p@n; var=p@((n-av)**2)
            assert var>0 and abs(av/S-K*(p@((1-n/S)*(2-n/S))))<1e-9
            samples.append([S,float(-2*av/S),float(2*var/S)])
        rows.append([R,-2*z,-2/R,samples])
    return rows

def triple():
    # Three populations, direct sum over all possible occupation counts.
    xyz=np.array([0.,2.,5.]); M=np.array([1.,1.5,2.]); pairs=[(0,1),(0,2),(1,2)]
    K=np.zeros((3,3)); pick=.5/abs(9.-xyz)
    for i,j in pairs: K[i,j]=K[j,i]=.5/abs(xyz[i]-xyz[j])
    u=M.copy()
    for _ in range(40):
        J=np.diag(1+K@u)+u[:,None]*K
        step=np.linalg.solve(J,M-u*(1+K@u))
        u+=step
        if max(abs(step))<1e-14: break
    assert min(u)>0 and max(abs(M-u*(1+K@u)))<1e-12
    b=np.linalg.solve(np.diag((1+K@u)/u)+K,np.ones(3))
    theory=float((1-pick@b)/(1+pick@u))
    data=[]
    for S in (2,4,8,16,32,64,128):
        n=(S*M).astype(int)
        logfact=np.r_[0,np.cumsum(np.log(np.arange(1,max(n)+1)))]
        # Chunk only for memory. One normalization after the sum over all matchings.
        wtotal=0.; moment=np.zeros(3); second=np.zeros((3,3)); offset=-np.inf
        Y,Z=np.indices((n[0]+1,n[1]+1))
        for x in range(n[0]+1):
            ok=(x+Y<=n[0])&(x+Z<=n[1])&(Y+Z<=n[2])
            y,z=Y[ok],Z[ok]
            free=np.array([n[0]-x-y,n[1]-x-z,n[2]-y-z])
            logs=logfact[n].sum()-logfact[free].sum(axis=0)
            for v,(i,j) in zip((x,y,z),pairs):
                logs+=v*math.log(K[i,j]/S)-logfact[v]
            new=max(offset,max(logs)); ratio=math.exp(offset-new)
            w=np.exp(logs-new); offset=new
            wtotal=wtotal*ratio+w.sum()
            moment=moment*ratio+free@w
            second=second*ratio+(free*w)@free.T
        f=moment/wtotal; cov=second/wtotal-np.outer(f,f)
        mu=f/S
        N=(1-pick@(f-cov.sum(axis=1))/S)/(1+pick@mu)
        assert np.max(abs(mu*(1+K@mu)+(K*cov).sum(axis=1)/S**2-M))<1e-9
        data.append([S,float(sum(mu)),float(max(abs(mu*(1+K@mu)-M))),float(N)])
    assert abs(data[1][-1]-finite_counts()["decimal"])<1e-12
    return {"mu":u.tolist(),"Minf":float(sum(u)),"beta":b.tolist(),"lapse":theory,
            "finite_columns":["capacity","mass","max_BL_defect","probe"],"finite":data}

def neighbors(a,bound):
    p=np.pad(a,1,constant_values=bound)
    return [np.roll(p,t,i)[1:-1,1:-1,1:-1] for i in range(3) for t in (-1,1)]
def box(L):
    # P is the nearest-neighbor walk killed on exiting the box.
    mu=[1.,.75]; b=[.8,.5]
    C=L//2; centers=[(C-2,C,C),(C+2,C,C)]
    eig=2-2*np.cos(np.arange(1,L+1)*math.pi/(L+1))
    diag=eig[:,None,None]+eig[None,:,None]+eig[None,None,:]
    psi=np.ones((L,)*3); phi=psi.copy()
    for x,m,t in zip(centers,mu,b):
        v=np.zeros_like(diag); v[x]=1.
        green=dstn(dstn(v,type=1,norm="ortho")/diag,type=1,norm="ortho")
        psi+=2*math.pi*m*green; phi-=2*math.pi*t*green
    N=phi/psi; mask=np.ones_like(diag,dtype=bool)
    for p in centers: mask[p]=False
    T=neighbors(psi,1.)
    with_paths=sum(T)/(6*psi)
    residual=sum(psi*y*(n-N) for y,n in zip(T,neighbors(N,1.)))
    pcheck=float(max(abs((with_paths-1)[mask])))
    ncheck=float(max(abs(residual[mask])))
    assert max(pcheck,ncheck)<1e-9
    result=dict(L=L,normalization=pcheck,harmonic=ncheck)
    if L==9:
        # Direct sum of transition matrices. Compare to the spectral Dirichlet solve.
        gen=np.zeros_like(diag)
        for x,m in zip(centers,mu): gen[x]=2*math.pi*m/6
        v=np.zeros_like(diag)
        for _ in range(700): v=gen+sum(neighbors(v,0.))/6
        result["walks_vs_DST"]=float(np.max(abs(1+v-psi)))
        assert result["walks_vs_DST"]<1e-10
    return result

def geometry():
    # Tensor Hessian and Ricci in the metric psi^4 delta, exact rationals.
    x,y,z=sy.symbols("x y z",real=True)
    coords=(x,y,z); A=sy.eye(3)
    def evaluate(psi,phi,where):
        N=phi/psi
        def val(f): return f.subs(dict(zip(coords,where))).applyfunc(sy.simplify)
        def grad(f): return val(sy.Matrix([sy.diff(f,x) for x in coords]))
        P=sy.simplify(psi.subs(dict(zip(coords,where))))
        lapse=sy.simplify(N.subs(dict(zip(coords,where))))
        dp,dn=grad(psi),grad(N)
        HP,HN=val(sy.hessian(psi,coords)),val(sy.hessian(N,coords))
        R=-2*(HP+A*sy.trace(HP))/P+(6*dp*dp.T-2*A*dp.dot(dp))/P**2
        D=HN-2*(dp*dn.T+dn*dp.T-A*dp.dot(dn))/P
        defect=(D-lapse*R).applyfunc(sy.simplify)
        assert sy.simplify(sy.trace(R))==sy.simplify(sy.trace(D))==0
        return lapse,defect
    V=1/(2*sy.sqrt(x*x+y*y+z*z))
    s1,w1=evaluate(1+V,1-V,(1,2,2))
    assert s1==sy.Rational(5,7) and w1==sy.zeros(3)
    H=V.subs(x,x-1)+V.subs(x,x+1)
    s2,w2=evaluate(1+H,1-2*H/3,(0,0,0))
    assert s2==sy.Rational(1,6) and 4*w2==sy.diag(-2,1,1)
    return {"single_lapse":str(s1),"single_static_residual":"0",
            "two_mid_lapse":str(s2),"two_residual_diag":[str(z) for z in w2.diagonal()]}

def approach():
    rows=[]
    for n,ny,nz,g0,g1,_ in json.loads(Path("checks.json").read_bytes())["static"]["values"]:
        if ny or nz or not n: continue
        # a=1/n fixes r=1 on every lattice.
        k=2*math.pi*n*g0
        N=(1-k)/(1+k)
        rows.append([n,k,N,(1+k)**4,abs(N-1/3)])
    return rows
def main():
    dst=Path("paths.json")
    if dst.exists(): raise FileExistsError("Use a fresh directory")
    print("START_PATHS",os.getpid(),flush=True)
    counts=finite_counts()
    out={"files":{n:sha(n) for n in ("paths.py","checks.json")},
         "env":[platform.system(),platform.machine(),platform.python_version(),np.__version__,
                scipy.__version__,sy.__version__,psutil.__version__],
         "exact":counts,"pair_columns":["r","limit_binding","newton","capacity_binding_logKresponse"],
         "pair":pair_statistics(),"triple":triple(),"box":[box(n) for n in (9,17,33)],
         "geometry":geometry(),"approach_columns":["r_over_a","K","N","spatial_factor","lapse_error"],
         "approach":approach()}
    out["resources"]=dict(wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,
                          peak_working_set=getattr(psutil.Process().memory_info(),"peak_wset",None))
    data=(json.dumps(out,indent=2,allow_nan=False)+"\n").encode("ascii")
    tmp=dst.with_suffix(".tmp"); tmp.write_bytes(data); tmp.rename(dst)
    print("END_PATHS",len(data),hashlib.sha256(data).hexdigest(),flush=True)
if __name__=="__main__":main()
