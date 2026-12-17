"""Nonlinear tests for the weighted paths. Unit G and c, one CPU thread."""
import os
for key in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import time, math, platform, hashlib, json
from pathlib import Path
start=time.perf_counter(); cpu=time.process_time()
import numpy as np, scipy, sympy as sp, psutil
from scipy.sparse import diags, kronsum
from scipy.sparse.linalg import cg, LinearOperator
from scipy.fft import dstn
from scipy.linalg import solve_banded, eigvalsh_tridiagonal
if not __debug__: raise RuntimeError("Use normal Python")

def peak(x): return float(np.max(np.abs(x)))
def conformal():
    # Dividing by the common sqrt(g), use independent symbols for the local
    # value, scalar curvature, their Laplacians and the mixed gradient.
    v,w,R,Lv,Lw,g,c=sp.symbols("v w R Lv Lw g c", positive=True)
    # -div(v^2 grad(w/v)) + c(v^2 R-8 v Lap v)(w/v).
    mismatch=sp.expand(-v*Lw+w*Lv+c*(v*v*R-8*v*Lv)*w/v-v*(-Lw+c*R*w))
    assert sp.solve(mismatch,c)==[sp.Rational(1,8)]
    # Independent curvature check for a variable diagonal metric on a slab.
    z=sp.symbols("z"); h=sp.Function("h")(z)
    a=sp.exp(h/2); b=sp.exp(-h/2)
    Rz=sp.simplify(-2*(a.diff(z,2)/a+b.diff(z,2)/b+a.diff(z)*b.diff(z)/(a*b)))
    assert sp.simplify(Rz+h.diff(z)**2/2)==0
    return {"normalization_difference":str(sp.factor(mismatch)),"slab_curvature":str(Rz)}

L=25; dx=.25; size=L**3
coord=(np.arange(L)-(L-1)/2)*dx
X,Y,Z=np.meshgrid(coord,coord,coord,indexing="ij")
rad=X**2+Y**2+Z**2
def D(f,i,bits):
    if bits&(1<<i): return (f-np.roll(f,1,i))/dx
    return (np.roll(f,-1,i)-f)/dx
def Q(f,i,j,mask):
    if i==j:
        return sum(D(D(f,k,mask),k,mask^(1<<k)) for k in range(3) if k!=i)
    return -D(D(f,j,mask),i,mask^(1<<j))
def TT():
    seed=np.maximum(0,1-rad/1.6**2)**8
    T=Q(seed,0,0,0)-Q(seed,1,1,0)
    A={}
    for i in range(3):
        for j in range(3):
            A[i,j]=(Q(Q(seed,j,0,0),i,0,(1<<j)^1)-
                    Q(Q(seed,j,1,0),i,1,(1<<j)^2)-Q(T,i,j,0)/2)
    norm=max(peak(a) for a in A.values())
    for key in A: A[key]/=norm
    trace=peak(sum(A[i,i] for i in range(3)))
    skew=max(peak(A[i,j]-A[j,i]) for i,j in A)
    div=max(peak(sum(D(A[i,j],j,(1<<i)^(1<<j)) for j in range(3))) for i in range(3))
    edge=max(peak(a[np.maximum.reduce([abs(X),abs(Y),abs(Z)])>2.8]) for a in A.values())
    assert max(trace,skew,div,edge)<1e-9
    den=np.zeros_like(seed)
    for (i,j),elem in A.items():
        u=elem**2
        if i!=j:
            for k in (i,j): u=(u+np.roll(u,1,k))/2
        den+=u
    den/=den.max()
    return den.ravel(),dict(trace=trace,symmetry=skew,divergence=div,edge=edge)

I=np.ones(size)
one=diags([-np.ones(L-1),2*np.ones(L),-np.ones(L-1)],[-1,0,1],format="csr")
mat=dx*kronsum(kronsum(one,one),one,format="csr")
b=mat@I
u=dx*(2-2*np.cos(np.arange(1,L+1)*math.pi/(L+1)))
lam=u[:,None,None]+u[None,:,None]+u[None,None,:]
def pre(x):
    y=dstn(x.reshape(rad.shape),type=1,norm="ortho")
    return dstn(y/lam,type=1,norm="ortho").ravel()
M=LinearOperator(mat.shape,matvec=pre,dtype=float)
def solve(J,f):
    y,info=cg(J,f,rtol=1.e-13,atol=2.e-15,maxiter=160,M=M)
    assert info==0
    return y

point=np.zeros_like(rad); point[L//2+1,L//2,L//2]=1
point=point.ravel()
def fields(S,scale,trial=0.,initial=None):
    A=diags(scale)@mat@diags(scale)
    B=b*scale
    F=S/scale**6
    trialsrc=(2*math.pi*trial)*point
    def residual(y):return A@y-B-F/y**7-trialsrc/y
    y=1/scale if initial is None else initial.copy()
    for count in range(30):
        e=residual(y)
        J=A+diags(7*F/y**8+trialsrc/y**2)
        if peak(e)<3e-14: break
        step=solve(J,e)
        t=1.
        while np.min(y-t*step)<=0 or peak(residual(y-t*step))>=peak(e):
            t/=2
            assert t>1.e-10
        y-=t*step
    assert peak(residual(y))<1e-11
    ph=solve(J,B)
    assert min(ph)>0 and min(y)>0
    # Scale is exactly 1 at and next to the outer boundary.
    energy=float(b@(y-I)/(2*math.pi))
    return y,ph,energy,peak(e),count

def checks():
    den,errors=TT()
    scale=(1+.4*np.maximum(1-rad/2.5**2,0)**4).ravel()
    res=[]
    for amp in (.1,.4,1.6,4.,8.):
        S=amp**2*den*dx**3/8
        y,ph,E,err,niter=fields(S,I)
        low=float(S.sum()/(2*math.pi))
        volume=float(np.sum(S/y**7)/(2*math.pi))
        N=ph/y
        # The following form is div of the reweighted walk current, including
        # the boundary term and the nonnegative killing contribution.
        lapse=peak(y*(mat@ph-b)-ph*(mat@y-b)+8*S*N/y**6)
        sy,sph,es,_,_=fields(S,scale)
        gauge=max(peak(sy*scale-y),peak(sph*scale-ph),abs(E-es))
        wrong=[peak(scale*(mat@y-b)-S/(scale**6*(y/scale)**p)) for p in (6,8)]
        assert min(wrong)>1.e-10
        assert max(lapse,gauge,err,abs(E-volume))<1.e-9 and 0<E<low
        mass_step=2.e-6
        response=(fields(S,I,mass_step,y)[2]-fields(S,I,-mass_step,y)[2])/(2*mass_step)
        target=float(point@N)
        da=amp*2.e-5
        dE=(fields(S*(1+da/amp)**2,I,0.,y)[2]-fields(S*(1-da/amp)**2,I,0.,y)[2])/(2*da)
        expect=float(ph@(2*S/(amp*y**7))/(2*math.pi))
        assert abs(response-target)<1.e-6 and abs(dE-expect)<1.e-6
        res.append(dict(amplitude=amp,newton_steps=niter,boundary_energy=E,weak_energy=low,
                        fraction=E/low,peak_psi=float(y.max()),probe=target,probe_FD=response,
                        amplitude_gradient=expect,amp_FD=dE,equation_error=err,
                        volume_error=abs(E-volume),lapse_error=lapse,scaling_error=gauge,
                        wrong_exponent_errors=wrong))
    return {"side":L,"dx":dx,"TT":errors,"profiles":res}

def slab():
    # Dirichlet at z=+-4, per unit transverse coordinate area, G=1.
    n=319; a=8/(n+1); z=np.arange(1,n+1)*a-4; off=-np.ones(n-1)/a
    b=np.zeros(n); b[0]=b[-1]=1/a; out=[]
    for amp in (.05,.2,.8,1.5):
        dz=np.where(abs(z)<1,-amp*math.pi*np.sin(math.pi*z)/2,0.)
        p=dz**2/16*a
        diag=2/a-p
        eigen=float(eigvalsh_tridiagonal(diag,off,select="i",select_range=(0,0))[0])
        assert eigen>0
        H=np.vstack([np.r_[0.,off],diag,np.r_[off,0.]])
        y=solve_banded((1,1),H,b)
        E=float(b@(y-1)/(2*math.pi)); low=float(a*(dz@dz)/(32*math.pi))
        res=abs(E-p@y/(2*math.pi))
        assert res<1e-9 and E>low>0
        out.append(dict(amplitude=amp,smallest_eigenvalue=eigen,boundary_energy=E,
                        weak_energy=low,fraction=E/low,volume_error=float(res)))
    return out

def main():
    dst=Path("geometry.json")
    if dst.exists(): raise FileExistsError("Use a fresh directory")
    print("START_GEOMETRY",os.getpid(),flush=True)
    out={"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         "env":[platform.system(),platform.machine(),platform.python_version(),np.__version__,
                scipy.__version__,sp.__version__,psutil.__version__],
         "symbolic":conformal(),"extrinsic":checks(),"intrinsic":slab()}
    out["resources"]=dict(wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,
                          peak_working_set=getattr(psutil.Process().memory_info(),"peak_wset",None))
    data=(json.dumps(out,indent=2,allow_nan=False)+"\n").encode("ascii")
    tmp=dst.with_suffix(".tmp"); tmp.write_bytes(data); tmp.rename(dst)
    print("END_GEOMETRY",len(data),hashlib.sha256(data).hexdigest(),flush=True)
if __name__=="__main__":main()
