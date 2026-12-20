"""Four periodic nonlinear fields. No canonical scalar kinetic term is used.
Classical coefficients of short-time visibility, not a full quantum state.
"""
from fd import *
import torch as t
import gc
t.set_num_threads(1);t.set_num_interop_threads(1);t.set_default_dtype(t.float64)
I=t.eye(3)
def T(x):return x.transpose(-1,-2)
def tr(x):return x.diagonal(dim1=-2,dim2=-1).sum(-1)
def mx(x):return float(x.detach().abs().max())
def run(n):
    if psutil.virtual_memory().available<5*2**30:raise MemoryError()
    a=2*math.pi/n
    def D(f,i):
        return (f.roll(2,i)-8*f.roll(1,i)+8*f.roll(-1,i)-f.roll(-2,i))/(12*a)
    def grad(f):return t.stack([D(f,i) for i in range(3)],-1)
    def geometry(g):
        gi=t.linalg.inv(g)
        d=t.stack([D(g,i) for i in range(3)],-3)
        low=.5*(d.swapaxes(-3,-2)+t.movedim(d,-3,-1)-d)
        G=t.einsum('...ab,...bij->...aij',gi,low)
        b=t.einsum('...aai->...i',G)
        r=sum(D(G[...,i,:,:],i) for i in range(3))-grad(b)
        r=r+t.einsum('...a,...aij->...ij',b,G)-t.einsum('...aib,...bja->...ij',G,G)
        R=gi@(.5*(r+T(r)))
        return G,tr(R)[...,None,None]*I-2*R
    def F(P,S,style):
        if style==2:
            q=I-2*S
            assert float(t.linalg.det(q).detach().min())>.8
            return t.linalg.det(q).sqrt()*tr(t.linalg.solve(q,P))
        b=P+(.31*S if style else 0.)
        return tr(b@b)-.5*tr(b)**2-tr(S)-3.
    x,y,z=t.meshgrid(*(a*t.arange(n) for _ in range(3)),indexing='ij')
    s=t.sin;c=t.cos
    def m(i,j):return t.outer(I[i],I[j])+t.outer(I[j],I[i])
    X=m(1,2);Y=m(2,0);Z=m(0,1)
    g=I+.02*(c(x)[...,None,None]*X+.4*s(y+z)[...,None,None]*Y+.32*c(y-z)[...,None,None]*Z)
    v=t.linalg.det(g).sqrt()
    pi=v[...,None,None]*(-t.linalg.inv(g)+.7*X+.13*Y)
    P=pi@g/v[...,None,None]
    G,S=geometry(g)
    flux=2*(sum(D(P[...,i,:],i) for i in range(3))+
         t.einsum('...iik,...kj->...j',G,P)-t.einsum('...kij,...ik->...j',G,P))
    def fields(a,b,c,d):return t.stack((a,b,c,d),-1)
    phi=.18*fields((2+c(z))*s(x)/3,(2+s(z))*s(y)/2,(2+s(z))*c(y)-2,(2+c(z))*c(x)-3)
    L=grad(phi);B=T(L)@L
    # Null vector of the transposed discrete Jacobian, by signed maximal minors.
    normal=t.stack([(-1)**i*t.linalg.det(L[...,[k for k in range(4) if k!=i],:]) for i in range(4)],-1)
    normal=normal/t.linalg.vector_norm(normal,dim=-1,keepdim=True)
    tang=(L@t.linalg.solve(B,flux[...,None])).squeeze(-1)
    assert mx(T(L)@normal[...,None])<1.e-11
    mineig=float(t.linalg.eigvalsh(B).min())
    assert mineig>.002
    def energy(u,h,g0,bad):
        s2=(t.linalg.solve(g0,T(h))*T(h)).sum(-2)
        if bad:return (.5*(u*u+s2)+.25*u**4).sum(-1)
        return (((1+u*u)*(1+s2)).sqrt()-1).sum(-1)
    def probe(style,bad):
        f=F(P,S,style)
        def err(b):return f+energy(tang+b[...,None]*normal,L,g,bad)
        lo=f*0.;hi=lo+12.
        assert err(lo).max()<0 and err(hi).min()>0
        for _ in range(57):
            mid=.5*(lo+hi);cond=err(mid)>0
            lo=t.where(cond,lo,mid);hi=t.where(cond,mid,hi)
        u=tang+mid[...,None]*normal
        init=mx((T(L)@u[...,None]).squeeze(-1)-flux)
        args=[q.detach().requires_grad_() for q in (g,phi,pi,u*v[...,None])]
        g0,f0,p0,y0=args
        m=.5*(g0+T(g0));p=.5*(p0+T(p0))
        vol=t.linalg.det(m).sqrt()
        C=vol*(F(p@m/vol[...,None,None],geometry(m)[1],style)+energy(y0/vol[...,None],grad(f0),m,bad))
        init=max(init,mx(C));assert init<1.e-10
        def derivative(n):
            return t.autograd.grad((n*C).sum(),args,retain_graph=True)
        c0=derivative(1.)
        def at(m):
            c1=derivative(m)
            return float(sum((c1[i]*c0[i+2]-c0[i]*c1[i+2]).sum() for i in (0,1))/n**3)
        return [init,at(c(x)),at(s(x)),at(c(z)),at(s(z)),at(c(2*z)),at(s(2*z))]
    a0,b0,c0=[probe(*args) for args in ((0,False),(2,False),(0,True))]
    print('NORM',n,*['%.6g'%max(map(abs,w[1:])) for w in (a0,b0,c0)],flush=True)
    return [n,mineig,a0,b0,c0]
if __name__=='__main__':
    if Path('unknown.json').exists():raise FileExistsError('Use new folder')
    print('UNKNOWN',os.getpid(),flush=True)
    rows=[]
    for n in (8,12,16,24,32):
        rows.append(run(n));gc.collect()
    save('unknown',dict(rows=rows,columns=['n','Gram_min','ADM_DBI','affine_DBI','ADM_u4'],
        probe=['initial','cosX','sinX','cosZ','sinZ','cos2Z','sin2Z'],torch=str(t.__version__)))
