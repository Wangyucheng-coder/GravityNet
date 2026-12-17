"""Checks for two new tests. Requires centered.py and its remote centered.json."""
from centered import np, math, time, Path, dt, grids, step_matrix, shift, hashlib, psutil, os, json, scipy, platform, start, cpu
import sympy as sp
from scipy.linalg import block_diag
if not __debug__: raise RuntimeError("Assertions must be enabled")
def sha(name): return hashlib.sha256(Path(name).read_bytes()).hexdigest()

def dplus(x,i): return np.roll(x,-1,i)-x
def dminus(x,i): return x-np.roll(x,1,i)
def aplus(x,i): return (np.roll(x,-1,i)+x)*.5
def aminus(x,i): return (x+np.roll(x,1,i))*.5
def outer_average(x,i,j): return aminus(x,j) if i==j else aplus(x,j)

def ward(L,seed):
    rng=np.random.default_rng(seed)
    def rnd(): return rng.integers(-4,5,(L,L,L)).astype(float)
    phi,v,acc,alpha=rnd(),rnd(),rnd(),rnd()
    I=range(3); xi=[rnd() for i in I]
    U=[dplus(phi,i) for i in I]
    W=[dplus(v,i) for i in I]
    m2=3
    lap=sum(dminus(U[i],i) for i in I)
    E=acc-lap+m2*phi
    rho=(v*v+m2*phi*phi+sum(aminus(U[i]**2,i) for i in I))/2
    dr=v*acc+m2*phi*v+sum(aminus(U[i]*W[i],i) for i in I)
    j=[-aplus(v,i)*U[i] for i in I]
    dj=[-aplus(acc,i)*U[i]-aplus(v,i)*W[i] for i in I]
    stress={(i,l):outer_average(U[i],i,l)*outer_average(U[l],l,i)+
            ((v*v-rho) if i==l else 0) for i in I for l in I}
    def tensor_div(i):
        return sum(dplus(stress[i,l],l) if i==l else dminus(stress[i,l],l) for l in I)
    def grad(x,i,l): return dminus(x,i) if i==l else dplus(x,i)
    rc=dr+sum(dminus(j[i],i) for i in I)
    rm=[dj[i]+tensor_div(i) for i in I]
    assert np.array_equal(rc,E*v)
    for i in I:
        assert np.array_equal(rm[i],-aplus(E,i)*U[i])
    # Discrete integration by parts, with time derivatives already transferred.
    variation=alpha*dr-sum(xi[i]*dj[i]+dplus(alpha,i)*j[i] for i in I)
    variation+=sum(grad(xi[l],i,l)*stress[i,l] for i in I for l in I)
    delta=alpha*v+sum(aminus(xi[i]*U[i],i) for i in I)
    lhs=variation.sum(); rhs=(E*delta).sum()
    assert lhs==rhs
    vmax=max(float(np.max(abs(x))) for x in [dr,rc,E,variation,delta,*rm,*stress.values()])
    assert vmax<2**18 and (vmax**2)*L**3<2**52
    return dict(L=L,seed=seed,sites=L**3,max_local=vmax,off_shell_variation=int(8*lhs),
                local_dyadic_residual=0,ward_dyadic_residual=0)

def algebra():
    x=sp.Symbol('x')
    f=4*sp.sin(x/2)**2
    g=f*(1+sp.sin(x/2)**2/6)**2
    assert sp.simplify(sp.diff(f,x,2)/2-sp.cos(x))==0
    rem=sp.series(sp.diff(g,x,2)/2-1,x,0,6)
    assert rem.removeO()==-9*x**4/64
    # Infinite-grid identity away from the seam. Initial velocity is a Kronecker delta.
    label=np.arange(-5,6); v=(label==0).astype(int)
    def X(a): return (np.roll(a,-1)-np.roll(a,1))/2
    boost_comm=X(label*v)-label*X(v)
    assert np.array_equal(2*boost_comm,np.roll(v,1)+np.roll(v,-1))
    assert boost_comm[5]==0 and v[5]==1
    return dict(x0_bracket=int(boost_comm[5]),x0_time=int(v[5]),
                neighbor_bracket=float(boost_comm[6]),improved=str(rem))

def tweak(d,prep):
    s=2.
    h,x,p=grids(d)
    K=np.array([[.5,0,1],[0,1,1],[1,1,2]])
    V=np.array([[-2*s,0,s],[0,0,0],[s,0,.5]])
    S=step_matrix(K,V)
    red=step_matrix(np.array([[2.]]),np.array([[(1+s)/2]]))
    width=d**(-.25)
    R=np.array([[1.,0,-.5],[0,1.,-.5*prep],[0,0,1.]])
    A=R.T@np.diag([1/width**2,width**2,1])@R
    cov0=block_diag(np.linalg.inv(A),A)/2
    X,Y,Z=x[:,None,None],x[None,:,None],x[None,None,:]
    psi0=np.exp(-.5*(((X-Z/2)/width)**2+((Y-prep*Z/2)*width)**2+Z**2))
    psi0/=np.linalg.norm(psi0)
    rot=np.exp(-1j*dt/2*(-s*(X-Z/2)**2+(.5+s/2)*Z**2/2))
    r,l,b=p[:,None,None],p[None,:,None],p[None,None,:]
    free=np.exp(-1j*dt*(r*r/4+l*l/2+b*(r+l)+b*b))
    psi=psi0; obs=[]
    for n in range(1,7):
        psi=shift(psi,rot,free)
        if n not in (1,2,3,6): continue
        weight=np.sum(np.abs(psi)**2,axis=(0,1))
        assert abs(np.sum(weight)-1)<1e-9
        v=np.sum(weight*np.exp(1j*x))
        R6=np.linalg.matrix_power(S,n); R2=np.linalg.matrix_power(red,n)
        pred=math.exp(-(R6@cov0@R6.T)[2,2]/2)
        physical=math.exp(-float(R2[0]@R2[0])/4)
        if prep: assert abs(pred-physical)<1.e-12
        obs.append([n,float(v.real),pred,physical,float(abs(v-physical))])
    for _ in range(6):
        psi=shift(psi,rot.conj(),free.conj())
    er=float(np.linalg.norm(psi-psi0)); assert er<1e-9
    return dict(prep=prep,d=d,obs=obs,echo=er)

def main():
    dst=Path("interaction.json")
    if dst.exists(): raise FileExistsError("Use a fresh directory")
    print("START_INTERACTION",os.getpid(),flush=True)
    before=json.loads(Path("centered.json").read_bytes())
    assert before["source_sha256"]==sha("centered.py")
    report={"files":{n:sha(n) for n in ("interaction.py","centered.py","centered.json")},
            "env":[platform.system(),platform.machine(),platform.python_version(),np.__version__,
                   scipy.__version__,sp.__version__,psutil.__version__],
            "ward":[ward(L,4120+L) for L in (3,4,7,12)],
            "algebra":algebra(),"comparison":[],"detail":[]}
    for old in before["longitudinal"]:
        d=old["d"]; corr=tweak(d,False); prep=tweak(d,True)
        err0=old["observations"][-1][-1]; err1=corr["obs"][-1][-1]; err2=prep["obs"][-1][-1]
        report["comparison"].append([d,err0,err1,err2,err0/err2])
        report["detail"].extend([corr,prep])
    report["resources"]=dict(wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,
                              peak_working_set=getattr(psutil.Process().memory_info(),"peak_wset",None))
    data=(json.dumps(report,allow_nan=False,indent=2)+"\n").encode("ascii")
    tmp=dst.with_suffix(".tmp"); tmp.write_bytes(data); tmp.rename(dst)
    print("END_INTERACTION",len(data),hashlib.sha256(data).hexdigest(),flush=True)
if __name__=="__main__":main()
