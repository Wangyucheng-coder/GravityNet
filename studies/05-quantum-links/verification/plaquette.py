"""Autodifferentiate the oriented loop products, then compare with independent
kinematic responses. No target transformations are used to build link_core.
The coordinate cell volume cancels the local bracket normalization, kappa=1.
"""
import gc
from link_core import *
grad=t.autograd.grad
def sup(x):return float(x.detach().abs().max())
def mem():return int(getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss)//2**20)
def ensure():
    if psutil.virtual_memory().available<5*2**30 or mem()>3072:raise MemoryError("stop before larger grid")
    if time.perf_counter()-t0>290:raise TimeoutError("end trial")
def grid(n,h,r=0):
    v=h*(t.arange(n)-r)
    return t.meshgrid(v,v,v,indexing='ij')
def refd(x,i):
    # Independent Fourier derivative on a 2*pi-periodic box.
    n=x.size(i)
    f=t.fft.fftfreq(n,1/n)
    if n%2==0:f[n//2]=0.
    shape=[1]*x.ndim;shape[i]=n
    return t.fft.ifft(t.fft.fft(x,dim=i)*(1j*f.view(*shape)),dim=i).real
def reference(E,K,q,p,N,M):
    # Spatial Lie transport as an independent observable.
    v=t.linalg.det(E).sqrt()
    w=v3(*(N*refd(M,i)-M*refd(N,i) for i in range(3)))
    ginv=(E@T(E))/(v*v)[...,None,None]
    X=(ginv@w[...,None]).squeeze(-1)
    J=t.stack([refd(X,i) for i in range(3)],-1)
    adv=sum(X[...,i,None,None]*refd(E,i) for i in range(3))
    Lie=adv-J@E+J.diagonal(dim1=-2,dim2=-1).sum(-1)[...,None,None]*E
    return [float(-(K*Lie).sum((-1,-2)).mean()),
            float((p*sum(X[...,i]*refd(q,i) for i in range(3))).mean())]
def torus(n):
    ensure();h=2*math.pi/n
    x,y,z=grid(n,h);s=t.sin;c=t.cos
    E=I+.08*t.stack([v3(s(x-z),c(x+y),s(y)),v3(c(z),c(y),s(z+y)),v3(c(x),s(y-z),s(x))],-2)
    H=t.stack([v3(.1*c(z),.05*s(x+y),.03*c(z-x)),
               v3(.05*s(x+y),.18*s(x)+.06*c(z),.07*s(z+y)),
               v3(.03*c(z-x),.07*s(z+y),.16*s(x)-.06*s(y-z))],-2)
    K=H@E/volume(E)[...,None,None]
    phi=s(x)+.22*s(y+z)+.11*c(z);p=.3+.08*s(y)
    N=.6+.1*c(x)+.06*c(y-z);M=.55+.2*s(x)+.1*s(y-z)+.05*c(z+x)
    G,S=reference(E,K,phi,p,N,M)
    def bracket(sector):
        var=[q.detach().requires_grad_() for q in (K,E,phi,p)]
        k,e,q,w=var
        X=loop(geom(e,h),k,h,sector)+scalar(e,q,w,h)
        a=grad((N*X).sum(),var,retain_graph=True)
        b=grad((M*X).sum(),var)
        flow=(a[0]*b[1]-a[1]*b[0]).sum((-2,-1))+(a[2]*b[3]-a[3]*b[2])
        return float(flow.mean())
    opposite=bracket(-1);equal=bracket(1)
    # Change the internal basis independently at each vertex.
    R=cayley(v3(c(x),s(z+y),s(x-y)))
    F=E@T(R);L=K@T(R)
    old=geom(E,h);new=geom(F,h)
    err=max(sup(new[0][i]-R@old[0][i]@T(nxt(R,i))) for i in range(3))
    dev=sup(loop(old,K,h)-loop(new,L,h))
    ortho=max(sup(a@T(a)-I) for a in old[0])
    assert max(err,dev,ortho)<1.e-9
    out=[n,G,S,opposite,equal,abs(opposite-G-S),abs(equal-G-S),abs(equal+G-S),err,dev,ortho,mem()]
    print('TORUS',n,*['%.6g'%a for a in out[1:8]],mem(),flush=True)
    return out
def at(C,point):return C[point,point,point]
def tangent(E,u):
    # Differentiate C=E E^T/v at one point only.
    v=t.linalg.det(E).sqrt()
    return (u@E.T+E@u.T-.5*t.trace(t.linalg.solve(E,u))*(E@E.T))/v
def witness():
    e0=t.tensor([[1.05,.13,.02],[.04,.91,-.06],[-.01,.08,1.08]])
    slope=t.tensor([[[.1,.02,0.],[.04,.01,.06],[0.,.02,-.03]],
                    [[.025,.03,-.04],[0.,-.06,0.],[.06,.08,.11]],
                    [[.09,0.,.13],[-.03,.1,.07],[.015,-.04,.1]]])
    a=t.tensor([.071,-.026,.093]);b=t.tensor([.19,.081,-.047])
    H=t.tensor([[.32,.125,.06],[.125,-.18,.04],[.06,.04,.13]])
    q=t.tensor([.26,.35,-.21])
    return e0,slope,a,b,H,q
def target():
    # Analytic derivatives of the first-order spatial transformation.
    e,s,a,b,H,q=witness()
    g=e.T@e;u=t.linalg.inv(g);v=t.linalg.det(e)
    w=.6*b-.54*a; X=u@w
    dg=T(s)@e+e.T@s
    du=-u@dg@u
    dw=t.outer(a,b)-t.outer(b,a)+.6*H
    J=(du@w+dw@u).T
    Lie=sum(X[i]*dg[i] for i in range(3))+J.T@g+g@J
    return v*(.5*t.trace(u@Lie)*u-u@Lie@u),float(X@q)
def initial(h,kind,r):
    xyz=v3(*grid(2*r+1,h,r));x,y,z=xyz.unbind(-1)
    if kind=='two':
        f=sum(.5/((x-dx)**2+y*y+z*z).sqrt() for dx in (-1,1))
        E=(1+f)[...,None,None]**4*I
        N=(1-2*f/3)/(1+f)
        return E,0*x,N,N
    e,s,a,b,H,q=witness()
    e=e+t.einsum('...i,ijk->...jk',xyz,s)
    E=t.linalg.det(e)[...,None,None]*t.linalg.inv(e)
    return E,xyz@q,.6+xyz@a,.54+xyz@b+.5*((xyz@H)*xyz).sum(-1)
def pulse(h,kind,r=6):
    ensure();E,phi,N,M=initial(h,kind,r)
    assert min(float(N.min()),float(M.min()))>0.
    E.requires_grad_();phi.requires_grad_()
    g=geom(E,h)
    # Both orientation sectors agree at zero K. Do the coordinate variation once.
    F=density(g[0],g[0],g[1],h)+scalar(E,phi,0*phi,h)
    deM,dfM=grad((M*F).sum(),(E,phi),retain_graph=(kind!='two'))
    if kind!='two':deN,dfN=grad((N*F).sum(),(E,phi))
    E=E.detach();base=geom(E,h)
    def vary(sec):
        k=t.zeros_like(E,requires_grad=True)
        # The Hessian at zero of f(K) equals that of the average of f(K), f(-K).
        L=loop(base,k,h,sec,even=False)
        a=grad((N*L).sum(),k,create_graph=True)[0]
        hess=-(a*deM).sum()
        if kind!='two':
            b=grad((M*L).sum(),k,create_graph=True)[0]
            hess=hess+(b*deN).sum()
        dE=at(grad(hess,k)[0],r)
        return tangent(at(E,r),dE)
    x=vary(-1);y=vary(1)
    if kind=='two':
        exact=t.diag(t.tensor([1./24,-1./48,-1./48]))
        scalar_val=0.;scalar_ref=0.
    else:
        exact,scalar_ref=target()
        scalar_val=float(at((-N*dfM+M*dfN)/volume(E),r))
    row=[h,sup(x-exact),sup(y-exact),sup(y+exact),abs(scalar_val-scalar_ref)]
    print(kind,h,*['%.5g'%a for a in row[1:]],flush=True)
    return row,dict(C=x.tolist(),same=y.tolist(),reference=exact.tolist(),
                    phi=scalar_val,phi_ref=scalar_ref,fixed_error=sup(exact))
def main():
    print('PLAQUETTE',os.getpid(),t.__version__,t.get_num_threads(),flush=True)
    tables=[]
    for n in [6,8,12,16,24]:
        row=torus(n)
        tables.append(row)
        gc.collect()
    patches={}
    for kind in ['two','curved']:
        series=[]
        for h in [.08,.04,.02,.01,.005]:
            r,ex=pulse(h,kind);series.append(r)
        _,other=pulse(.02,kind,7)
        # Compare the two radii pointwise at the same spacing.
        _,v=pulse(.02,kind,6)
        cut=max(abs(other['phi']-v['phi']),float(np.max(abs(np.array(v['C'])-np.array(other['C'])))))
        assert cut<1.e-10
        patches[kind]=dict(rows=series,finest=ex,radius_error=cut)
    last=tables[-1]
    assert last[5]<min(tables[-2][5],.25*abs(last[1]),last[6])
    assert last[7]<min(tables[-2][7],.25*abs(last[1]))
    for s in patches.values():
        r=s['rows'];threshold=.02*s['finest']['fixed_error']
        assert max(r[-1][1],r[-1][3])<threshold
        assert r[-1][1]<r[-2][1] and r[-1][1]<r[-1][2]
    assert patches['curved']['rows'][-1][4]<1.e-5
    save('plaquette',dict(torch=str(t.__version__),threads=t.get_num_threads(),integrated=tables,
      columns=['n','D_geometry','D_matter','opposite','equal','opposite_error','equal_vs_sum',
               'equal_vs_difference','frame','loop_gauge','orthogonal','peak_MiB'],
      patch_columns=['a','opposite_error','equal_vs_target','equal_vs_negative','scalar_error'],
      **patches),('link_core.py',))
if __name__=='__main__':
    if Path('plaquette.json').exists():raise FileExistsError('Use a fresh directory')
    main()
