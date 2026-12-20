"""Homogeneous anisotropic clock: open shape coordinates and a compact scalar.
Kinetic matrices are applied on the full logical configuration space.
"""
from stencil import *
def lap(n,periodic):
    E=np.eye(n,k=-1)
    if periodic:E[0,-1]=1.
    return 2*np.eye(n)-E-E.T
def stiffness(D,m,periodic):
    A=lap(2*D if periodic else D-1,periodic)
    B=np.eye(len(A))
    if m:
        p=table(2*D,m)[0]
        B=float(p[-1])*B
        for c in p[-2::-1]:B=(A@B)*.25+float(c)*np.eye(len(A))
    return (D/math.pi)**2*(A@B@B)
def native(D):
    J=D//2-1
    den=16*D;num=den+1
    L=2*(den*num)**(6*J)
    def index(m):
        t=4*num**(6*J+2*m)*den**(6*J-2*m)
        return t-3*L//2
    vals=[index(i) for i in range(-3*J,3*J+1)]
    assert min(vals)>=0 and max(vals)<=L
    assert len({(index(a+b),index(a-2*b)) for a in range(-J,J+1)
                for b in range(-J,J+1)})==(D-1)**2
    return [len(str(L)),min(vals)/L,max(vals)/L,math.log1p(1/den)]
def apply(X,H,j):
    z=np.moveaxis(X,j,0)
    return np.moveaxis((H@z.reshape(len(H),-1)).reshape(z.shape),0,j)
def solve(D,b,case):
    nd=native(D);delta=nd[-1]
    beta=(np.arange(1,D)-D/2)*delta
    v=np.exp(3*beta)
    U=lambda j:np.sqrt(2/D)*np.sin(j*math.pi*np.arange(1,D)/D)
    x=math.pi*np.arange(1,D)/D
    t=math.pi*np.arange(2*D)/D
    M=stiffness(D,b,False);T=stiffness(D,b,True)
    a,j,k=(2*D//3,D//3,D//2) if case=='upper' else (5,3,4)
    vroot=np.sqrt(v)[:,None,None]
    def result(s):
        F=U(j)[:,None]*np.exp(1j*s*k*t)+U(k)[:,None]*np.exp(.37j+1j*s*j*t)
        X=vroot*U(a)[:,None,None]*F[None,:,:]
        X/=np.linalg.norm(X.ravel())
        Y=X/vroot
        A=apply(Y,M,0);B=apply(Y,M,1);R=apply(Y,T,2)
        err=float(np.linalg.norm(((B+R-A)/vroot).ravel()))
        bad=float(np.linalg.norm(((B+1.02*R-A)/vroot).ravel()))
        Q=(abs(X)**2).sum(0)
        Z=Q.sum(0)
        O=np.cos((k-j)*x)@Q/Z
        goal=.5*np.cos((k-j)*s*t-.37)
        cur=float(np.imag(np.vdot(X,np.roll(X,-1,axis=2))))
        assert peak(O-goal)<1.e-11 and peak(2*D*Z-1)<1.e-11
        assert abs(cur-.5*s*(np.sin(j*math.pi/D)+np.sin(k*math.pi/D)))<1e-11
        return [err,bad,peak(O-goal),cur,float(np.ptp(beta@Q/Z)),O]
    f=result(1);z=result(-1)
    if case=='upper' or b==5:assert f[0]<1.e-8 and f[1]>.01
    if case=='low' and not b:assert f[0]>1.e-5
    print('STATION',D,b,case,'%.4g %.4g'%(f[0],f[1]),flush=True)
    return dict(D=D,band=b,case=case,mode=[a,j,k],counts=nd,dimension=(D-1)**2*(2*D),
            positive=f[:-1],negative=z[:-1],samples=np.stack([f[-1],z[-1]]).tolist()
            if D==24 and b==5 else None)
if __name__=='__main__':
    if Path('timelike.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('TIMELIKE',os.getpid(),flush=True)
    rows=[]
    for D in (12,24,48,72):
        for b,case in ((0,'upper'),(0,'low'),(5,'low')):
            if time.perf_counter()-t0>215:raise TimeoutError()
            rows.append(solve(D,b,case))
    save('timelike',dict(rows=rows,columns=['constraint','detuned','conditional_error',
          'orientation','beta_range'],count_columns=['digits_L','smallest_fraction',
          'largest_fraction','log_step'],phase=.37),('stencil.py',))
