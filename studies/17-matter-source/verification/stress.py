"""Source by metric differentiation of the actual staggered corner energy.
No use of field equations in the metric derivative. Periodic space, continuous time.
"""
from corner import *
def mx(x):return float(x.detach().abs().max())
def Av(f,i,back=False):return .5*(f+nxt(f,i,-1 if back else 1))
def sample_case(n,a,m,g4,kind,seed):
    t.manual_seed(seed)
    y=t.arange(n)-n//2
    x=t.stack(t.meshgrid(y,y,y,indexing="ij"),-1)
    q,u=t.randn(2,n,n,n)*.4
    if kind=="packet":
        env=(x.abs().amax(-1)<=2).to(q.dtype)
        q*=env;u*=env
    if kind=="smooth":
        X,Y,Z=(x*(2*math.pi/n)).unbind(-1)
        q=t.cos(X+2*Y)+.35*t.sin(Z-Y)
        u=.2*t.sin(2*Z+X)+.7*t.cos(Y-Z)
    D=lambda f,i:dx(f,0,i,a)
    B=lambda f,i:dx(f,b(i),i,a)
    lap=lambda f:sum(B(D(f,i),i) for i in range(3))
    V=.5*m*m*q**2+g4*q**4/4
    V1=m*m*q+g4*q**3
    V2=m*m+3*g4*q**2
    du=lap(q)-V1
    ddu=lap(u)-V2*u
    grad=[D(q,i) for i in range(3)]
    sq=[Av(r*r,i,True) for i,r in enumerate(grad)]
    L=.5*u*u-V-.5*sum(sq)
    rho=u*u-L
    T0=[-Av(u,i)*grad[i] for i in range(3)]
    dr=u*du+V1*u+sum(Av(grad[i]*D(u,i),i,True) for i in range(3))
    local_balance=mx(dr+sum(B(T0[i],i) for i in range(3)))
    ds=[-Av(du,i)*grad[i]-Av(u,i)*D(u,i) for i in range(3)]
    analytic=tensor9(lambda i,j:sq[i]+L if i==j else Av(grad[i],j)*Av(grad[j],i))
    defect=t.stack([a*a*.25*B(grad[i],i)**2 for i in range(3)],-1)
    pred=[Av(V1,i)*grad[i]-D(V,i) for i in range(3)]
    # Full corner rule, including the metric-dependent frame and volume.
    g=(0*q[...,None,None]+I).requires_grad_(True)
    G=.5*(g+T(g));p=t.zeros_like(g);z=q*0
    grav=density(G,p,z,z,a)
    h=density(G,p,q,u,a)-grav+det(corners(G,0)).sqrt().mean(0)*V
    extra=a*a/8*sum((G[...,i,i]-1)*B(grad[i],i)**2 for i in range(3))
    old=-2*t.autograd.grad(h.sum(),g,retain_graph=True)[0]
    new=-2*t.autograd.grad((h+extra).sum(),g)[0]
    def residual(S):
        return t.stack([ds[j]+sum(dx(S[...,i,j],pos(i,j),i,a) for i in range(3)) for j in range(3)],-1)
    r0=residual(old);r1=residual(new)
    diff=max(mx(h-rho),mx(old-analytic),mx(new-analytic+t.diag_embed(defect)))
    rdiff=max(mx(r1-t.stack(pred,-1)),mx(r0-r1-t.stack([D(defect[...,i],i) for i in range(3)],-1)))
    quad=None
    if kind=='packet' and g4==0:
        ddr=du*du+u*ddu+V2*u*u+V1*du+sum(
            Av(D(u,i)**2+grad[i]*D(du,i),i,True) for i in range(3))
        second=t.einsum('...i,...j,...->ij',x*a,x*a,ddr)
        quad=[mx((second-2*S.sum((0,1,2)))*a**3) for S in (old,new)]
        assert quad[1]<1e-8
    net=mx(r1.sum((0,1,2)))*a**3
    assert max(diff,rdiff,local_balance)<1e-8
    if not g4:assert mx(r1)<1e-8
    return [n,a,m,g4,kind,local_balance,diff,mx(r0),mx(r1),rdiff,net,quad]
if __name__=='__main__':
    if Path('stress.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<4*2**30:raise MemoryError()
    print('STRESS',os.getpid(),flush=True)
    rows=[]
    for i,(n,a,m,g,k) in enumerate([(9,.83,0.,0.,'rough'),(10,.37,1.7,0.,'rough'),
       (13,.57,.8,0.,'packet'),(11,.64,.4,.7,'rough'),(13,.51,.3,.9,'packet')]+
       [(s,2*math.pi/s,.77,0.,'smooth') for s in (8,12,16,24)]):
        if time.perf_counter()-t0>155:raise TimeoutError()
        r=sample_case(n,a,m,g,k,9937+i)
        print('S',n,k,'%.5g %.5g %.5g'%(r[7],r[8],r[10]),flush=True);rows.append(r)
    save('stress',dict(rows=rows,columns=['n','spacing','mass','quartic','kind','energy',
         'action_derivative','old','corrected','remainder_check','net_defect','quadrupole'],
          torch=str(t.__version__)),('corner.py','link_core.py'))
