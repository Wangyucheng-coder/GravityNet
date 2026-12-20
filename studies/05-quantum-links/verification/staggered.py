"""Staggered quadratic action from oriented cross products.
No claim that a nonlinear Wilson loop is exactly staggered in this way.
Coordinates are in lattice units, a=kappa=1 on periodic boxes.
"""
from link_core import *
def b(i):return 1<<i
def dx(f,p,i):
    return f-nxt(f,i,-1) if p&b(i) else nxt(f,i)-f
def tr(f):return f.diagonal(dim1=-2,dim2=-1).sum(-1)
def mat(f):
    return t.stack([t.stack([f(i,j) for j in range(3)],-1) for i in range(3)],-2)
def div(h,j):
    return sum(dx(h[...,i,j],b(i)^b(j),i) for i in range(3))
def coord(X):
    def grad(i,j):return dx(X[...,j],b(j),i)
    h=mat(grad)
    return h+T(h)
def action(h,p):
    # Axis components of the connection induced by the linear coframe.
    def gamma(i,k):
        m,n=(k+1)%3,(k+2)%3
        return .5*(dx(h[...,i,n],b(i)^b(n),m)-dx(h[...,i,m],b(i)^b(m),n))
    G=mat(gamma)
    K=2*p-tr(p)[...,None,None]*I
    C=0.;H=0.
    for k in range(3):
        i,j=(k+1)%3,(k+2)%3
        for m in range(3):
            f=dx(G[...,j,m],7^b(j)^b(m),i)-dx(G[...,i,m],7^b(i)^b(m),j)
            if m==k:C=C+f
            H=H+.5*(h[...,k,m]*f).sum()
        for A,sign in ((G,1.),(K,-1.)):
            # Every component pair being multiplied sits on the same lattice.
            H=H+sign*(A[...,i,i]*A[...,j,j]-A[...,i,j]*A[...,j,i]).sum()
    return C,H
def check(h,p):
    H=(2*(p*p).sum((-2,-1))-tr(p)**2).sum()
    C=0.
    for k in range(3):
        gradtr=dx(tr(h),0,k)
        dg=div(h,k)
        C=C+.5*dx(gradtr-dg,b(k),k)
        v=sum(dx(h[...,i,j],b(i)^b(j),k)**2 for i in range(3) for j in range(3))
        H=H+(v-2*dg**2+2*dg*gradtr-gradtr**2).sum()/8
    return C,H
def peak0(z):return float(z.detach().abs().max())
def random_box(n):
    t.manual_seed(811+n);S=(n,n,n)
    a,p=[t.randn(*S,3,3,requires_grad=True) for _ in range(2)]
    h=(a+T(a))/2;q=(p+T(p))/2
    C,H=action(h,q)
    c,r=check(h,q)
    dh,dp=t.autograd.grad(H,(p,a));dp=-dp
    X=coord(t.randn(*S,3));pure=action(X,0*q)[0]
    Ct=action(dh,q)[0]
    cgoal=-2*sum(dx(div(q,i),b(i),i) for i in range(3))
    errors=[peak0(C-c),peak0(H-r),peak0(Ct-cgoal),max(peak0(div(dp,i)) for i in range(3)),peak0(pure)]
    assert max(errors)<1.e-9
    s=2*np.pi*np.fft.fftfreq(n);th=np.stack(np.meshgrid(s,s,s,indexing='ij'))
    D=(4*np.sin(th/2)**2).sum(axis=0)
    old=(np.cos(th/2)**2).prod(axis=0)**4*(np.sin(th)**2).sum(axis=0)
    # Direct numerical count plus an independent combinatorial prediction.
    extra=[int((f<1.e-20).sum())-1 for f in (old,D)]
    assert extra==[0 if n%2 else n**3-(n-1)**3,0]
    return dict(n=n,errors=errors,extra=extra,max_frequency2=float(D.max()))
def nyquist():
    n=8
    v=(-1.)**t.arange(n)[:,None,None]+t.zeros(n,n,n)
    results=[]
    for basis in [t.diag(t.tensor([0.,1.,-1.])),t.tensor([[0.,0.,0.],[0.,0.,1.],[0.,1.,0.]])]:
        h=(v[...,None,None]*basis).requires_grad_()
        C,H=action((h+T(h))/2,0*h)
        pdot=-t.autograd.grad(H,h)[0]
        acc=4*pdot-2*tr(pdot)[...,None,None]*I
        assert peak0(C)<1.e-12 and peak0(acc+4*h)<1.e-12
        results.append(float((-(h*acc).sum()/(h*h).sum()).detach()))
    return results
if __name__=='__main__':
    if Path('staggered.json').exists():raise FileExistsError('Use a fresh folder')
    if psutil.virtual_memory().available<2*2**30:raise MemoryError()
    print('STAGGERED',os.getpid(),flush=True)
    rows=[random_box(n) for n in (7,8,12)]
    print(rows[-1],flush=True)
    save('staggered',dict(rows=rows,nyquist_omega2=nyquist(),torch=str(t.__version__),
        columns=['scalar_constraint','energy','scalar_rate','momentum_rate','pure_coordinate']),
        ('link_core.py',))
