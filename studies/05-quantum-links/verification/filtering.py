"""Finite-grid linearized anomaly, checked directly from four-link products.
Work in the symmetric coframe chart e=I+h/2 near the identity. kappa=a=1.
"""
from link_core import *
import itertools
def D(x,i):return d(x,i,1.)
def L(x,i):return .25*(nxt(x,i)+2*x+nxt(x,i,-1))
def smooth(x,skip=-1):
    for i in range(3):
        if i!=skip:x=L(x,i)
    return x
def tensortrace(x):return x.diagonal(dim1=-2,dim2=-1).sum(-1)
def flux(e):return T(cofactor(e))
def original_density(h,p,matched):
    # h and p are real symmetric matrices at each node, with no transversality restriction.
    e=I+.5*h
    K=2*p-tensortrace(p)[...,None,None]*I
    if not matched:
        return loop(geom(flux(e),1.),K,1.)
    # Apply local averaging to the inputs, never to any target derivative.
    base=[];B=[]
    for i in range(3):
        ei=smooth(e,i)
        base.append(geom(flux(ei),1.)[0][i])
        B.append(smooth(K[...,i,:],i))
    return loop((base,T(smooth(e))),t.stack(B,-2),1.)
def infinitesimal_shift(X):
    V=t.stack([D(X,i) for i in range(3)],-2)
    return V+T(V)
def scalar_linear(h,matched):
    u=0
    for i,j in itertools.product(range(3),repeat=2):
        f=D(D(h[...,j,j],i)-D(h[...,i,j],j),i)
        u=u+(smooth(f) if matched else L(f,j))
    return .5*u
def reference(h,p):
    # Quadratic expansion after integration by parts in the continuum,
    # then replace each first derivative by its centered difference.
    v=0.
    for i in range(3):
        dx=D(h,i)
        div=sum(D(h[...,i,j],j) for j in range(3))
        tr=tensortrace(dx)
        v=v+(dx*dx).sum((-2,-1))-2*div*div+2*div*tr-tr*tr
    return (v/8+2*(p*p).sum((-2,-1))-tensortrace(p)**2).sum()
def run(matched):
    r=7
    N=(r,r,r)
    vec=t.randn(*N,3)
    pure=infinitesimal_shift(vec)
    def symf():
        x=t.randn(*N,3,3)
        return (x+T(x))/2
    h,p=symf(),symf()
    h0=t.zeros_like(h,requires_grad=True)
    p0=t.zeros_like(p,requires_grad=True)
    f=original_density(h0,p0,matched)
    def energy(h,p):
        return reference(smooth(h),smooth(p)) if matched else reference(h,p)
    g=t.autograd.grad(f.sum(),(h0,p0),create_graph=True)
    bil=(g[0]*h).sum()+(g[1]*p).sum()
    j=t.autograd.grad(bil,(h0,p0),retain_graph=True)
    z=(h.detach().requires_grad_(),p.detach().requires_grad_())
    q=energy(*z)
    b=t.autograd.grad(q,z)
    def peak_sym(x):return float(((x+T(x))*.5).abs().max())
    # Compare derivatives on the symmetric tangent space, component by component.
    hh=peak_sym(j[0]-b[0]); pp=peak_sym(j[1]-b[1])
    mix=float(abs((j[0]*pure).sum()))
    direct=float(.5*((j[0]*h).sum()+(j[1]*p).sum()))
    discrepancy=abs(direct-float(q))
    def linear(a):
        # Reverse over reverse to obtain the complete Jacobian-vector product.
        weight=t.zeros_like(f,requires_grad=True)
        jac=t.autograd.grad((f*weight).sum(),h0,create_graph=True)[0]
        return t.autograd.grad((jac*a).sum(),weight,retain_graph=True)[0]
    dh=linear(h)
    gauge=linear(pure)
    err=float((dh-scalar_linear(h,matched)).abs().max())
    anomaly=float(gauge.abs().max())
    alg=float((gauge-scalar_linear(pure,matched)).abs().max())
    return dict(n=r,H2=direct,reference=float(q),energy_error=discrepancy,
                dh_error=hh,dp_error=pp,shift_pairing=mix,linear_error=err,
                pure_shift_anomaly=anomaly,pure_formula_error=alg)
def main():
    rows=[]
    for mode in (False,True):
        t.manual_seed(173094)
        a=run(mode)
        print('CHECK',mode,*['%.6g'%v for v in a.values()],flush=True)
        rows.append(a)
    assert max(a['linear_error'] for a in rows)<1.e-9
    assert max(a['pure_formula_error'] for a in rows)<1.e-9
    assert rows[0]['pure_shift_anomaly']>.01 and rows[0]['shift_pairing']>.01
    assert max(list(rows[1].values())[3:])<1.e-9
    save('filtering',dict(seed=173094,raw=rows[0],matched=rows[1],
            torch=str(t.__version__)),('link_core.py',))
if __name__=='__main__':
    if Path('filtering.json').exists():raise FileExistsError('Use a fresh directory')
    main()
