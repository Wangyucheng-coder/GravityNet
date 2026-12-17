"""GravityNet follow-up. Exact finite matching, conformal rods, mobile composite.
All dimensionless examples use c=hbar=G=Omega=1 unless stated otherwise.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import json,hashlib,math,time,platform,functools,itertools
from pathlib import Path
from fractions import Fraction as F
start=time.perf_counter(); cpu=time.process_time()
import numpy as np
import sympy as sy
import scipy, psutil
from scipy.optimize import minimize_scalar
if not __debug__:raise RuntimeError('No optimization flag.')
def fall(n,j):return math.prod(range(n-j+1,n+1))
def matrix(n):
    return [[F(0) if i==j else F(1,2*abs(i-j)) for j in range(n)] for i in range(n)]
def sub(ns,i):
    a=list(ns);a[i]-=1
    return tuple(a)
def distribution(ns,W):
    # Exact distribution by deleting a labeled slot. Each tuple records free slots.
    @functools.lru_cache(None)
    def go(n):
        if not any(n): return {n:F(1)}
        i=next(i for i,v in enumerate(n) if v>0)
        b=sub(n,i)
        out={}
        for f,z in go(b).items():
            key=list(f);key[i]+=1
            out[tuple(key)]=z
        for j,c in enumerate(b):
            if c and W[i][j]:
                for f,z in go(sub(b,j)).items():
                    out[f]=out.get(f,F(0))+c*W[i][j]*z
        return out
    d=go(ns); Z=sum(d.values())
    return {x:y/Z for x,y in d.items()}
def moments(dist):
    Ef=sum(sum(t)*p for t,p in dist.items())
    var=sum((sum(t)-Ef)**2*p for t,p in dist.items())
    return Ef,var
def derivative(n,W,T):
    # Partition value, first derivative, free-slot numerator, its derivative.
    @functools.lru_cache(None)
    def go(a):
        if not any(a):return F(1),F(0),F(0),F(0)
        i=next(k for k,v in enumerate(a) if v)
        b=sub(a,i)
        z,t,e,j=go(b); e+=z; j+=t
        for k,c in enumerate(b):
            if c and (W[i][k] or T[i][k]):
                A,B,P,Q=go(sub(b,k))
                z+=c*W[i][k]*A; e+=c*W[i][k]*P
                t+=c*(T[i][k]*A+W[i][k]*B)
                j+=c*(T[i][k]*P+W[i][k]*Q)
        return z,t,e,j
    z,t,e,j=go(n)
    return (j*z-e*t)/z**2
def exact():
    rows=[]; checks=0
    for na,nb in [((1,1),(1,)),((2,1,2),(3,1)),((2,2),(2,2,1)),((3,2,1),(1,1,1))]:
        A=len(na); N=A+len(nb); w=matrix(N)
        if na==(1,1):w[0][1]=w[1][0]=F(1)
        for i,j in itertools.product(range(N),repeat=2):
            if (i<A)!=(j<A):w[i][j]=0
        a,v=moments(distribution(na,w));b,r=moments(distribution(nb,[t[A:] for t in w[A:]]))
        Co=[]
        for la,lb in [(F(0),F(0)),(F(1),F(1)),(F(2,3),F(5,7))]:
            jac=[[F(1) if (i<A)!=(j<A) else 2*w[i][j]*(la*b if i<A else lb*a)
                  for i in range(N)] for j in range(N)]
            slope=derivative(na+nb,w,jac)
            assert slope==-2*a*b+(1-la)*v*b+(1-lb)*r*a
            Co.append(float(-slope/(2*a*b))); checks+=1
        rows.append(dict(counts=[na,nb],isolated=[float(a),float(b)],fixed=Co[0],proper=Co[1],mixed=Co[2]))
    ns=(2,3,1); w=matrix(3); d=distribution(ns,w); M,_=moments(d)
    table=[]
    for t in [F(1,10),F(1,2),F(4,5)]:
        u=1+t; p=t/u; lapse=1-2*p
        C=sum(z*math.comb(sum(f),2) for f,z in d.items())
        cov=sum(z*(sum(f)-M)*math.comb(sum(f),2) for f,z in d.items())
        coeff=p*p*(4*(1-p)*C-lapse*cov)/M
        case=[]
        for n in (8,32,128,512,2048,8192):
            denom=num=F(0)
            for f,z in d.items():
                s=sum(f)
                for j in range(s+1):
                    weight=z*u**(sum(ns)-s)*math.comb(s,j)*fall(n,j)*(t/n)**j
                    denom+=weight;num+=weight*(s-2*j)
            ratio=num/(M*denom)
            if n==8192:assert abs(float(n*(ratio-lapse)-coeff))<.001
            case.append([n,float(ratio),float(ratio-lapse),float(ratio-lapse-coeff/n)])
        table.append(dict(t=float(t),target=float(lapse),coefficient=float(coeff),data=case))
    # Nonuniform reservoir. Enumerate all captures from the free slots.
    t=[F(1,11),F(2,5),F(3,5)]; u=[v+1 for v in t]
    rhs=Z=Y=F(0); normalization=[]
    for f,z in d.items():
        pre=z*math.prod(u[i]**(ns[i]-f[i]) for i in range(3))
        zf=F(0)
        for J in itertools.product(*(range(m+1) for m in f)):
            wgt=pre*math.prod(math.comb(fi,j)*v**j for fi,j,v in zip(f,J,t))
            Z+=wgt;Y+=wgt*(sum(f)-2*sum(J));zf+=wgt
        normalization.append(zf/z)
        rhs+=z*sum(n*(1-v)/(1+v) for n,v in zip(f,t))
    assert Y/Z==rhs and len(set(normalization))==1
    return dict(slope_identities=checks,comparisons=rows,finite_source=table,
                nonuniform=dict(patterns=len(d),energy=str(rhs),weight_ratio=str(normalization[0])))

def lengths():
    T=sy.symbols('T',positive=True); v=sy.symbols('v',positive=True)
    def dot(x,y):return (x.T*y)[0]
    x=sy.Matrix(sy.symbols("x y z")); b=sy.Matrix([sy.Rational(1,8),-sy.Rational(1,12),sy.Rational(2,15)])
    q=1-2*dot(b,x)+dot(b,b)*dot(x,x)
    num=x-b*dot(x,x); y=v**2*num/q
    dy=y.jacobian(x)
    # Rational point checks and conformal vector identities, no grid fitting.
    samples=[]
    for i in (1,2,3,4,5):
        pt={x[0]:sy.Rational(1,i+1),x[1]:sy.Rational(-2,i+2),x[2]:sy.Rational(i,3)}
        samples.append((y.subs(pt),x.subs(pt),v**2/q.subs(pt)))
        J=dy.subs(pt)
        assert (J.T*J-v**4*sy.eye(3)/q.subs(pt)**2).applyfunc(sy.factor)==sy.zeros(3)
    for (a,x1,p),(c,x2,u) in itertools.combinations(samples,2):
        assert sy.factor(dot(a-c,a-c)-p*u*dot(x1-x2,x1-x2))==0
    # Radial rod in Schwarzschild, central radius one, t=GM/(2rc^2).
    rr=[]
    for h in (.2,.1,.05,.025,.0125,.00625):
        t=.4;r1=1-h/2;r2=1+h/2
        length=h+2*t*math.log(r2/r1)+t*t*h/(r1*r2)
        chord=h*(1+t/r1)*(1+t/r2)
        err=(length-chord)/length
        rr.append([h,err,err/h**2])
    assert abs(rr[-1][2]+.4/(3*1.4**2))<2.e-6
    # A finite-size form factor that is not implied by the old kernel.
    opt=[]
    for u in (1.,1.1,1.5,1.9):
        def energy(r):
            L=u*u*r
            return ((2-u)/u)*2/(1+2/L*math.exp(-.5/L**2))
        m=minimize_scalar(energy,bounds=(.1,2.),method="bounded",options={"xatol":1.e-13})
        assert m.success and abs(m.x*u*u-1)<1.e-7
        opt.append([u,float(m.x),float(m.x*u*u),float(m.fun)])
    return dict(jacobians=5,chords=10,radial=rr,core=opt)

def mobile():
    # Seven anticommuting generators. One positive-energy branch per internal level.
    X=np.array([[0,1],[1,0]],complex); Y=1j*np.array([[0,-1],[1,0]],complex)
    Z=np.diag([1.,-1.]);I=np.eye(2); gam=[]
    def kron(a,b,c):return np.kron(np.kron(a,b),c)
    for A in [X,Y]:
        gam.extend([kron(A,I,I),kron(Z,A,I),kron(Z,Z,A)])
    gam.append(kron(Z,Z,Z))
    for i in range(7):
        for j in range(7):
            assert np.array_equal(gam[i]@gam[j]+gam[j]@gam[i],2*int(i==j)*np.eye(8))
    amp=[]
    for w in (.05,.4,1.,2.,8.):
        # Two-state projection onto open (B=2) and paired (B=0), auxiliary toy Hamiltonian.
        # The coefficient is a benchmark, not a fit. This reduced block is not the whole RK lattice.
        H=25*np.array([[w,-math.sqrt(w)],[-math.sqrt(w),1.]])/(1+w)+np.diag([2.,0.])
        mass=float(np.linalg.eigvalsh(H)[0])
        def val(p,speed=1.):
            k=np.array([1.,2.,-2.])/3*p
            B=sum(np.sin(k[j])*gam[j]+(1-np.cos(k[j]))*gam[j+3] for j in range(3))
            D=np.kron(gam[6],H)+speed*np.kron(B,I)
            e=np.linalg.eigvalsh(D)
            assert min(e[8:])>0 and max(e[:8])<0
            return e[8:12].mean()
        def inertia(c):
            h=.006*min(mass,1)
            def cur(x):return (val(x,c)+val(-x,c)-2*val(0,c))/x**2
            return float(3/(4*cur(h/2)-cur(h)))
        M=inertia(1.);wrong=inertia(.9)
        assert abs(M/mass-1)<1.e-7 and abs(wrong/mass-1/.81)<1.e-7
        amp.append([w,mass,M,wrong])
    return amp
def main():
    dst=Path("equivalence.json")
    if dst.exists():raise FileExistsError("Use a fresh directory")
    print("BEGIN_EQ",os.getpid(),flush=True)
    r={"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       "env":[platform.system(),platform.python_version(),np.__version__,scipy.__version__,sy.__version__,psutil.__version__],
       "finite":exact(),"rods":lengths(),"inertia_columns":["weight","mass","equal_speed","speed_0.9"],"inertia":mobile()}
    r['resources']=[time.perf_counter()-start,time.process_time()-cpu,getattr(psutil.Process().memory_info(),"peak_wset",None)]
    raw=(json.dumps(r,indent=1,allow_nan=False)+"\n").encode("ascii")
    tmp=dst.with_suffix(".tmp");tmp.write_bytes(raw);tmp.rename(dst)
    print("DONE_EQ",len(raw),hashlib.sha256(raw).hexdigest())
if __name__=="__main__":main()
