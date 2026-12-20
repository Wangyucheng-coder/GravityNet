"""Direct derivative and symmetry checks of the corner sampler.
Kinematic targets are evaluated independently from the local generators.
"""
from corner import *
import gc
def tr(x):return x.diagonal(dim1=-2,dim2=-1).sum(-1)
def mx(q):return float(q.detach().abs().max())
def div(q,j,a):
    return sum(dx(q[...,i,j],pos(i,j),i,a) for i in range(3))
def shift(N,M,a):
    X=[(N*nxt(M,i)-M*nxt(N,i))/a for i in range(3)]
    B=tensor9(lambda i,j:dx(X[j],b(j),i,a))
    return X,B+T(B)
def linear(a,h):
    return .5*sum(dx(dx(tr(h),0,i,a)-div(h,i,a),b(i),i,a) for i in range(3))
def rhs2(h,p,q,u,a):
    v=(2*(p*p).sum((-2,-1))-tr(p)**2+.5*u*u).sum()
    for i in range(3):
        v=v+.5*dx(q,0,i,a).square().sum()
        g=sum(dx(h[...,j,k],pos(j,k),i,a)**2 for j,k in itertools.product(range(3),repeat=2))
        l=dx(tr(h),0,i,a);r=div(h,i,a)
        v=v+(g-l*l+2*r*l-2*r*r).sum()/8
    return v
def rot_test():
    t.manual_seed(91);U,V=t.randn(2,19,3)
    a=.46
    ans=0
    for e,d0 in itertools.product((-1,1),repeat=2):
        A=cayley(a*e*U);B=cayley(a*d0*V)
        ans=ans+(e*d0)*axial(A@B@T(A)@T(B))/(4*a*a)
    err=mx(ans-star(U,V,a))
    assert err<1.e-12
    return err
def gradients(Y,N,M,a):
    Z=[x.detach().requires_grad_() for x in Y]
    g,p,f,u=Z
    H=density((g+T(g))/2,(p+T(p))/2,f,u,a)
    G=t.autograd.grad((N*H).sum(),Z,retain_graph=True)
    B=t.autograd.grad((M*H).sum(),Z)
    return float(((G[0]*B[1]-B[0]*G[1]).sum((-2,-1))+G[2]*B[3]-G[3]*B[2]).mean())
def linear_test():
    t.manual_seed(221)
    n=5;a=.81
    sh=(n,n,n)
    N,M=t.randn(2,*sh)
    h,p=t.randn(2,*sh,3,3)
    h=(h+T(h))/2;p=(p+T(p))/2
    f,u=t.randn(2,*sh)
    z=[t.zeros_like(v,requires_grad=True) for v in (h,p,f,u)]
    H=density(I+(z[0]+T(z[0]))/2,(z[1]+T(z[1]))/2,z[2],z[3],a)
    def grad(w):
        return t.autograd.grad(w,z,create_graph=True,retain_graph=True)
    A=grad((N*H).sum());B=grad((M*H).sum())
    lin=abs((A[0]*h).sum()-(N*linear(a,h)).sum())
    Y=grad(H.sum());Z=[h,p,f,u]
    hv=t.autograd.grad(sum((w*j).sum() for w,j in zip(Y,Z)),z,retain_graph=True)
    ref=[w.detach().requires_grad_() for w in Z]
    g,b0,q,y=ref
    exact=t.autograd.grad(rhs2((g+T(g))/2,(b0+T(b0))/2,q,y,a),ref)
    err=max(mx(m-e) for m,e in zip(hv,exact))
    X,Lie=shift(N,M,a)
    target=(p*Lie).sum()
    d0=t.autograd.grad((A[0]*B[1]-A[1]*B[0]).sum(),z[1])[0]
    off=mx(d0-Lie)
    mattergoal=sum((X[i]*dx(f,0,i,a)*sample(u,0,b(i))).mean() for i in range(3))
    g0=I+0*h
    materr=abs(float(mattergoal)-gradients([g0,0*p,f,u],N,M,a))
    print('LINEAR',float(lin.detach()),err,off,materr,flush=True)
    assert max(mx(lin),err,off,materr)<1.e-9
    steps=[]
    for r in [.08,.04,.02,.01]:
        val=gradients([g0,r*p,0*f,0*u],N,M,a)
        steps.append([r,val,float(r*target/n**3),abs(val-float(r*target/n**3))])
    return dict(seed=221,n=n,a=a,linear=mx(lin),hessian=err,first_bracket=off,
         scalar_bracket=materr,cubic=steps)

def fixture(n,own):
    a=2*math.pi/n
    c=t.arange(n)*a
    y=t.stack(t.meshgrid(c,c,c,indexing='ij'),-1)
    x,u,z=y.unbind(-1);s=t.sin;co=t.cos
    N=.62+.1*co(x)+.06*co(u-z);M=.54+.2*s(x)+.1*s(u-z)+.05*co(z+x)
    phi=s(x)+.22*s(u+z)+.11*co(z);p=.3+.08*s(u)
    def comp(i,j,ki):
        f=y+(.5*a*t.tensor([(pos(i,j)>>m)&1 for m in range(3)]) if own else 0.)
        x,m,z=f.unbind(-1)
        if i==j:
            if ki:return [.1*co(z),.18*s(x)+.06*co(z),.16*s(x)-.06*s(m-z)][i]
            return 1+.11*s(f[...,i]+.5*i)*co(f[...,(i+1)%3])+.07*co(z+x)
        k=3-i-j
        return (.032*co(f[...,i]+f[...,j])+.024*s(f[...,k])) if not ki else .052*co(f[...,i]-f[...,j])
    g=tensor9(lambda i,j:comp(i,j,False))
    w=tensor9(lambda i,j:comp(i,j,True))
    return [g,w,phi,p],N,M,a
def goal(n):
    def deriv(F,i):
        k=t.fft.fftfreq(n,1/n);k[n//2]=0.
        shape=[1]*F.ndim;shape[i]=n
        return t.fft.ifft(t.fft.fft(F,dim=i)*(1j*k.reshape(shape)),dim=i).real
    (g,p,q,r),N,M,_=fixture(n,False)
    w=v3(*(N*deriv(M,i)-M*deriv(N,i) for i in range(3)))
    X=(t.linalg.inv(g)@w[...,None]).squeeze(-1)
    J=t.stack([deriv(X,i) for i in range(3)],-1)
    A=sum(X[...,i,None,None]*deriv(g,i) for i in range(3))
    B=A+g@J+T(J)@g
    material=r*sum(X[...,i]*deriv(q,i) for i in range(3))
    return float(((p*B).sum((-1,-2))+material).mean())
def main():
    if psutil.virtual_memory().available<5*2**30:raise MemoryError()
    print('REGULAR',os.getpid(),flush=True)
    rot=rot_test()
    check=linear_test()
    target=goal(40);verify=abs(target-goal(32))
    assert verify<1e-9
    vals=[]
    for n in (6,8,12,16,20):
        g=gradients(*fixture(n,True))
        vals.append([n,g,abs(g-target)])
        print('BR',n,g,target,flush=True)
        gc.collect()
    save('regular2',dict(torch=str(t.__version__),turn=rot,check=check,truth=target,reference_error=verify,
              results=vals),('corner.py','link_core.py'))
if __name__=='__main__':
    if Path('regular2.json').exists():raise FileExistsError("fresh directory")
    main()
