"""Independent finite checks for the seven-register staggered string net.
Run in a fresh directory on the designated remote computer, without -O.
The full real-space arrays are built from incidence matrices, without a TT input.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import time, sys, json, math, hashlib, itertools, platform
from pathlib import Path
from fractions import Fraction as F
start, cpu0 = time.perf_counter(), time.process_time()
import numpy as np
import scipy
from scipy.linalg import null_space
from scipy.special import ive
from scipy.integrate import quad
import sympy as sy
import psutil

if not __debug__:
    raise RuntimeError("Assertions must be enabled")
pairs = [(0,0), (1,1), (2,2), (0,1), (0,2), (1,2)]
idx = {t: a for a,pair in enumerate(pairs) for t in [pair,pair[::-1]]}
def eps(i,j,k):
    return (j-i)*(k-i)*(k-j)//2
def exact_checks():
    a,b,c,d,e,w,x,y,z = sy.symbols("a b c d e w x y z")
    r,p,t,h,f,k,u,g = sy.symbols("r p t h f k u g")
    # A generic symmetric configuration, row curl about the third direction.
    H = sy.Matrix([[a,b,c],[b,d,e],[c,e,f]])
    J = sy.Matrix([[0,-1,0],[1,0,0],[0,0,0]])
    B = H*J.T
    exchange = sy.expand(sy.trace(B*B))
    assert sy.expand(exchange-(a-d)**2/2-2*b*b+(a+d)**2/2)==0
    assert sy.expand(exchange.subs({a:a+h/2,d:d+h/2})-
                     (exchange-h*(a+d)-h*h/2))==0
    # K restricted to the closed plane; the flip changes r by 2t and p by -t.
    Q = x*r*r+y*r*p+z*p*p
    delta = sy.expand(Q.subs({r:r+2*t,p:p-t})-Q)
    kin = sy.solve(sy.Poly(delta,r,p,t).coeffs(),[y,z],dict=True)
    assert kin==[{y:4*x,z:4*x}]
    # Current exchange numerator, in the frame q || e3, v=omega/|q|.
    v,rho,tau,j2,tt2 = sy.symbols("v rho tau j2 tt2")
    num = (rho**2 - 2*(j2+v*v*rho**2)+tt2+2*v*v*j2+
           v**4*rho**2+(tau-v*v*rho)**2/2-(tau-rho)**2/2)
    assert sy.expand(num-tt2-(1-v*v)*(rho**2+2*rho*tau-4*j2-3*v*v*rho**2)/2)==0
    # Direct minimization in the equal-time point-source sector, M^2=4.
    s = sy.symbols("s", positive=True)
    # C(h) = 2 s t, t = rho/(4s)+h/2, h is chi.
    t0 = rho/(4*s)
    energy = (-2*s*(t0+h/2)**2+(k+u*s)*h*h)/2+g*h*rho
    hs = sy.solve(sy.diff(energy,h),h)[0]
    target = -rho**2/16*(1/s+(1-4*g)**2/(2*k+(2*u-1)*s))
    assert sy.factor(energy.subs(h,hs)-target)==0
    # Allow a single, unpaired flux with cost alpha s times the mismatch squared.
    alpha,U,Z = sy.symbols("alpha U Z", positive=True)
    alt = -s*Z**2 + U*h**2/2 + alpha*s*(2*Z-h)**2/2
    hm = sy.solve(sy.diff(alt,h),h)[0]
    w2 = sy.factor(sy.diff(alt.subs(h,hm),Z,2)/2)
    assert sy.simplify(w2-(2*alpha*s*U/(U+alpha*s)-s))==0
    return {"flip_coefficients":"y=4x,z=4x","exchange":str(exchange),
            "shift_residual":0,"stress_residual":0,"static_residual":0,
            "unpaired_gap2":str(sy.limit(w2,s,0)),
            "unpaired_speed2":str(sy.limit(w2/s,s,0))}

def rank_mod(H,d):
    A=H.copy()%d
    r=0
    for j in range(A.shape[1]):
        cand=np.flatnonzero(A[r:,j])
        if not len(cand): continue
        i=r+cand[0]
        A[[r,i]]=A[[i,r]]
        A[r,j:]=A[r,j:]*pow(int(A[r,j]),-1,d)%d
        A[r+1:,j:]=(A[r+1:,j:]-A[r+1:,j,None]*A[r,j:])%d
        r+=1
        if r==len(A): break
    return r

def real_lattice(L,prime=101):
    # Integer Hessians K2 and V2 are twice the corresponding Hessians.
    n=L**3; m=7*n; I=np.eye(n,dtype=np.int64)
    lab=np.arange(n).reshape((L,)*3)
    forward=[I[np.roll(lab,-1,axis=i).ravel()]-I for i in range(3)]
    def D(i,offset):
        return -forward[i].T if (offset>>i)&1 else forward[i]
    def blk(a): return slice(a*n,(a+1)*n)
    def divgrad(i,j): return D(i,1<<i)@D(j,(1<<i)^(1<<j))
    lap=sum(divgrad(i,i) for i in range(3))
    R=np.zeros((m,3*n+6),dtype=np.int64)
    C=np.zeros((n,m),dtype=np.int64)
    B=np.zeros((9*n,m),dtype=np.int64)
    Z=np.zeros((3*n+6,n),dtype=np.int64)
    for i in range(3):
        Z[blk(i)]=D(i,0)
        for j in range(3):
            u=idx[i,j]
            R[blk(u),blk(i)]+=D(j,1<<i)*(1+(i==j))
            C[:,blk(u)]+=divgrad(i,j)
            for a in range(3):
                for b in range(3):
                    if eps(j,a,b):
                        B[blk(3*i+j),blk(idx[i,b])]+=eps(j,a,b)*D(a,(1<<i)^(1<<b))
        C[:,blk(i)]-=lap
    for i in range(6): R[blk(i),3*n+i]=1
    C[:,blk(6)]=lap
    K2=np.diag(np.repeat([2,2,2,1,1,1,4],n))
    for i in range(3):
        K2[blk(i),blk(6)]=K2[blk(6),blk(i)]=2*I
    perm=np.arange(9*n).reshape(3,3,n).transpose(1,0,2).ravel()
    V2=2*(B.T@B[perm])
    V2[blk(6),blk(6)]=I-2*lap
    assert not (C@R).any() and not (V2@R).any()
    assert np.array_equal(K2@C.T,R@Z)
    assert np.array_equal(V2,V2.T) and np.array_equal(K2,K2.T)
    rc,rr=rank_mod(C,prime),rank_mod(R.T,prime)
    assert (rc,rr,m-rc-rr)==(n-1,3*(n-1)+6,3*n-2)
    # Modular kick / drift / kick, and exact symplectic & stabilizer checks.
    Vk=(-pow(8,-1,prime)*V2)%prime
    Kd=(pow(4,-1,prime)*K2)%prime
    Im=np.eye(m,dtype=np.int64)
    A=(Im+Kd@Vk)%prime
    Dm=A.T
    Cp=(Vk@(A+Im))%prime
    assert not ((A.T@Dm-Cp.T@Kd-Im)%prime).any()
    assert not ((A.T@Cp-Cp.T@A)%prime).any()
    assert not ((Kd.T@Dm-Dm.T@Kd)%prime).any()
    assert not ((C@A-C)%prime).any()
    assert not ((4*C@Kd-Z.T@R.T)%prime).any()
    assert not ((R.T@Dm-R.T)%prime).any() and not ((R.T@Cp)%prime).any()
    # Breaking the exchange by a sum of squares does not preserve the check.
    fail0=int(np.count_nonzero((B.T@B)@R))
    Kbad=K2.copy()
    Kbad[:3*n,6*n:]=0; Kbad[6*n:,:3*n]=0
    fail1=int(np.count_nonzero(C@Kbad@C.T))
    assert min(fail0,fail1)>0
    return dict(L=L,prime=prime,registers=m,closure_rank=rr,flip_rank=rc,logical=m-rc-rr,
                exact_symplectic=True,norm_defects=fail0,uncoupled_defects=fail1)

def symbols(q, kappa=.5, zeta=1.):
    s=q@q
    V=np.zeros((7,7)); K=np.diag([1.,1.,1.,.5,.5,.5,2.])
    K[:3,6]=K[6,:3]=1.
    C=np.zeros((1,7)); R=np.zeros((7,3),complex)
    curls=[]
    for a,(i,j) in enumerate(pairs):
        h=np.zeros((3,3)); h[i,j]=h[j,i]=1
        C[0,a]=s*np.trace(h)-q@h@q
        R[a,i]+=1j*q[j]; R[a,j]+=1j*q[i]
        curls.append(np.cross(q,h))
    for i,j in itertools.product(range(6),repeat=2):
        V[i,j]=np.trace(curls[i]@curls[j])
    C[0,6]=-s
    V[6,6]=kappa+zeta*s
    return C,R,K,V

def spectrum(L=12):
    worst=0.; minimum=1e10; n=0; worst_spectral_radius=0.
    for ix in itertools.product(range(L),repeat=3):
        if ix==(0,0,0): continue
        q=2*np.sin(math.pi*np.array(ix)/L)
        s=q@q
        C,R,K,V=symbols(q)
        W=null_space(np.vstack([C,R.imag.T]))
        assert W.shape==(7,3)
        Kr=W.T@K@W; Vr=W.T@V@W
        minimum=min(minimum,np.linalg.eigvalsh(Kr)[0],np.linalg.eigvalsh(Vr)[0])
        F1=np.linalg.cholesky(Kr)
        w=np.linalg.eigvalsh(F1.T@Vr@F1)
        worst=max(worst,float(np.max(abs(w-[s,s,s+1]))))
        I=np.eye(3); Z=np.zeros((3,3))
        kick=np.block([[I,Z],[-Vr/4,I]])
        drift=np.block([[I,Kr/2],[Z,I]])
        S=kick@drift@kick
        worst_spectral_radius=max(worst_spectral_radius,float(max(abs(abs(np.linalg.eigvals(S))-1))))
        n+=1
    assert minimum>0 and worst<1e-9 and worst_spectral_radius<1e-9
    t=.6
    bad=max(abs(np.linalg.eigvals([[1-t*t*13/2,t],[-13*t*(1-13*t*t/4),1-t*t*13/2]])))
    assert bad>1
    return {"grid":L,"nonzero_wavevectors":n,"max_squared_frequency_error":worst,
            "positive_minimum":float(minimum),"unit_circle_error":worst_spectral_radius,
            "corner_radius_dt_0.6":float(bad)}

def sources():
    # Solve the 14 phase-space equations, four constraints, four gauge choices.
    rng=np.random.default_rng(90617)
    worst=0.; err=0.; mind=1e9; n=0; largest_control=0.
    for _ in range(96):
        q=2*np.sin(rng.uniform(-math.pi,math.pi,3)/2)
        s=q@q
        w=math.sqrt(s)*rng.choice([.43,.85,1.12,1.71])
        if abs(s+1-w*w)<.025: w=.32*math.sqrt(s)
        C,R,K,V=symbols(q)
        jraw=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3))
        stress=(jraw+jraw.T)/2
        j=stress@q/w; rho=q@j/w; tr=np.trace(stress)
        inv=abs(rho)**2-2*np.vdot(j,j).real+np.vdot(stress,stress).real-.5*abs(tr-rho)**2
        for g in (0.,.5,.25):
            f=np.array([stress[i,jj]*(.5 if i==jj else 1.) for i,jj in pairs]+[-g*rho])
            mat=np.zeros((22,18),complex); rhs=np.zeros(22,complex)
            mat[:7,:7]=-1j*w*np.eye(7); mat[:7,7:14]=-K; mat[:7,14:17]=-R
            mat[7:14,:7]=V; mat[7:14,7:14]=-1j*w*np.eye(7); mat[7:14,17:]=-2*C.T
            rhs[7:14]=f
            mat[14:15,:7]=C; rhs[14]=rho/2
            mat[15:18,7:14]=R.conj().T; rhs[15:18]=j
            mat[18:21,:7]=R.conj().T; mat[21,13]=1.
            sol,_,rank,_=np.linalg.lstsq(mat,rhs,rcond=None)
            assert rank==18
            res=np.linalg.norm(mat@sol-rhs)/(1+np.linalg.norm(rhs))
            got=.5*(np.vdot(f,sol[:7])+np.vdot(j,sol[14:17])-rho.conjugate()*sol[17])
            ref=inv/(8*(s-w*w))+abs(tr+(1-4*g)*rho)**2/(16*(s+1-w*w))
            er=abs(got-ref)/(1+abs(ref))
            err=max(err,float(er)); worst=max(worst,float(res)); n+=1
            mind=min(mind,abs(s-w*w),abs(s+1-w*w))
            if g==.5: largest_control=max(largest_control,float(abs(got-inv/(8*(s-w*w)))))
    assert max(err,worst)<1e-9 and largest_control>1e-4
    return {"cases":n,"scaled_response_error":err,"scaled_eom_error":worst,
            "min_pole_distance":float(mind),"max_abs_difference_omitting_scalar":largest_control}

def finite_weyl():
    # A single logical tensor oscillator, s=2 on L=4, dt=1/2.
    # Work in a canonical basis with H=(p^2+2 x^2)/2.
    # W(a,b)=exp(-2 pi i ab/(2d)) Z^b X^a with the modular half.
    out=[]
    den=16
    def step(a,b):
        b=b-a/2
        a=a+b/2
        b=b-a/2
        return a,b
    a0,b0=step(*step(F(0),F(1)))
    assert (a0,b0)==(F(3,4),F(1,8))
    ref=math.exp(-float(a0*a0+b0*b0)/4)
    for r in (1,3,8,16):
        scale=r*den
        d=int(sy.nextprime(math.ceil(2*math.pi*scale*scale)))
        inv2=pow(2,-1,d)
        a,b=0,scale
        for i in range(2):
            b=(b-a*inv2)%d; a=(a+b*inv2)%d; b=(b-a*inv2)%d
        assert (a,b)==(a0*scale,b0*scale)
        y=np.arange(d,dtype=np.int64); x=np.where(y>d//2,y-d,y)
        psi=np.exp(-math.pi/d*x*x); psi/=np.linalg.norm(psi)
        def W(a,b,p):
            return np.roll(p,a)*np.exp((2j*math.pi/d)*((b*y-(a*b*inv2)%d)%d))
        got=np.vdot(psi,W(a,b,psi))
        def chirp(code):
            frac=(code*inv2)%d
            return np.exp((-2j*math.pi/d)*((frac*((y*y)%d))%d))
        # Each kick and drift coefficient equals 1/2 in this oscillator.
        phase=chirp(inv2)
        def evolve(p,back):
            z=phase.conjugate() if back else phase
            for _ in range(2):
                p=z*np.fft.ifft(z*np.fft.fft(z*p))
            return p
        direct=evolve(W(0,scale,evolve(psi,True)),False)
        ferr=float(np.linalg.norm(direct-W(a,b,psi)))
        # If the input is not divisible, the same small shift wraps away.
        bad_a,bad_b=0,scale+1
        for i in range(2):
            bad_b=(bad_b-bad_a*inv2)%d; bad_a=(bad_a+bad_b*inv2)%d; bad_b=(bad_b-bad_a*inv2)%d
        bad=float(abs(np.vdot(psi,W(bad_a,bad_b,psi))))
        assert ferr<1e-9 and bad<.01
        out.append({"d":d,"scale":scale,"overlap":float(got.real),"target":ref,
                    "err":float(abs(got-ref)),"circuit_error":ferr,"unmatched_abs":bad})
    assert out[-1]["err"]<2e-5
    return out

def tail(v,x):
    # DLMF 10.40.1 and 10.17.1. Fixed orders <=64. Checked at the switch.
    acc=1.
    for j in v:
        term=total=1.
        for b in range(1,9):
            term *= ((2*b-1)**2-4*j*j)/(8.*b*x)
            total += term
        acc *= total/math.sqrt(2*math.pi*x)
    return acc

def axis_green(n,m2):
    # Independently integrate out the two transverse directions on the Brillouin zone.
    from scipy.special import ellipkm1
    def f(x):
        a=m2+4*math.sin(x/2)**2
        return 2*math.cos(n*x)*ellipkm1(a*(8+a)/(4+a)**2)/(math.pi**2*(4+a))
    return quad(f,0.,math.pi,epsabs=1e-12,epsrel=1e-12,limit=200)[0]

def potential():
    rows=[]; worst=0.; vals={}; axiserr=0.; tailerr=0.
    # u=(1+t)^(-1/2) handles the massless t^(-3/2) tail.
    for v in [(j,0,0) for j in (0,1,2,3,4,5,6,8,10,12,16,24,32,48,64)]+[(3,4,0),(6,8,0)]:
        pair=[]
        tailerr=max(tailerr,abs(tail(v,1e6)/np.prod(ive(v,1e6))-1))
        assert tailerr<1e-11
        for mass2 in (0,1):
            def f(u):
                t=1/u**2-1
                if mass2*t>740: return 0.
                block=tail(v,2*t) if t>5e5 else float(np.prod(ive(v,2*t)))
                return (2*math.exp(-mass2*t)/u**3)*block
            a,err=quad(f,0.,1.,epsabs=5e-15,epsrel=5e-13,limit=160,
                       points=[.01,.05,.2,.6])
            assert math.isfinite(a) and a>=0 and err<1e-9
            if v[1:]==(0,0):
                axiserr=max(axiserr,abs(a-axis_green(v[0],mass2)))
                assert axiserr<1e-9
            pair.append(a)
            worst=max(worst,err)
            vals[(v,mass2)]=a
        r=math.sqrt(sum(j*j for j in v))
        rows.append([*v,*pair,4*math.pi*r*sum(pair)])
    res=max(abs((6+m)*vals[((0,0,0),m)]-6*vals[((1,0,0),m)]-1) for m in (0,1))
    assert res<1e-9
    return {"columns":["x","y","z","G0","G1","4pi_r_sum"],"values":rows,
            "max_axis_integral_disagreement":axiserr,"max_relative_tail_match":float(tailerr),
            "max_quad_error_estimate":worst,"max_origin_equation_error":res}

def digest(b): return hashlib.sha256(b).hexdigest()

def main():
    dst=Path("checks.json")
    if dst.exists(): raise FileExistsError("Use a fresh directory")
    print("START_GRAVITY",os.getpid(),flush=True)
    report={"source_sha256":digest(Path(__file__).read_bytes()),
            "env":[platform.system(),platform.machine(),platform.python_version(),
                   np.__version__,scipy.__version__,sy.__version__,psutil.__version__],
            "exact":exact_checks(),
            "mod":[real_lattice(L) for L in (2,3,4)],
            "spectrum":spectrum(), "source":sources(),
            "finite":finite_weyl(), "static":potential()}
    mem=psutil.Process().memory_info()
    report["resources"]={"wall_s":time.perf_counter()-start,"cpu_s":time.process_time()-cpu0,
                         "peak_working_set":getattr(mem,"peak_wset",None)}
    data=(json.dumps(report,ensure_ascii=True,indent=2,allow_nan=False)+"\n").encode("ascii")
    tmp=dst.with_suffix(".tmp")
    tmp.write_bytes(data); tmp.rename(dst)
    print("END_GRAVITY",len(data),digest(data),flush=True)
if __name__=="__main__":
    main()
