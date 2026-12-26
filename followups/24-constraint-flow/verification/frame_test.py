"""Adverse-background controls for the symplectic staggered Hamiltonian."""
from adm_flow import record, Flow, largest, rk4, metric, torch, np, initial
from staggered import Native, pack
from symplectic_mesh import Symplectic
from branch_sweep import trajectory
from branch_probe import propagation


def upper(t):
    return torch.tensor([[1.,t,t],[0.,1.,t],[0.,0.,1.]])


class Derivatives(Flow):
    def __init__(self,n,r,frame):
        super().__init__(n,r,False)
        self.co = torch.linalg.inv(frame).T
    def dd(self,a,k):
        return sum(float(self.co[k,j])*super(Derivatives,self).dd(a,j)
                   for j in range(3) if abs(float(self.co[k,j]))>1.e-14)


class Adapted(Symplectic):
    def __init__(self,n,r):
        super().__init__(n,r)
        self.collocated=Derivatives(n,r,upper(1.))
        v,d=self.modes['native'][0],self.modes['vertex'][0]
        co=self.collocated.co
        centered=d @ co.T
        native=v*torch.diagonal(co)+self.av*(d @ (co-torch.diag(torch.diagonal(co))).T)
        for key,w in [('native',native),('vertex',centered)]:
            self.modes[key]=(w,(w*w).sum(-1),w[..., :,None]*w[...,None,:])


def exact(n,t):
    # A fixed coframe, no future time data enter the numerical RHS.
    q,p=[],[]
    freq=torch.arange(n)*(2*np.pi/n)
    grid=torch.stack(torch.meshgrid(freq,freq,freq,indexing='ij'),-1)
    e=upper(1.)
    m=torch.tensor([-.13,-.11,-.08])
    s=m.sum()
    d=1+2*s*t
    a2=d**((2*m-s)/(2*s))
    p0=torch.sqrt(s**2-2*(m @ m))
    for i,j in [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]:
        dx=torch.zeros(3)
        if i!=j:
            dx[i]=dx[j]=np.pi/n
        z=1+torch.tensor([.15,.11,.13])*torch.cos(grid+dx+torch.tensor([.11,.39,-.25]))
        l=e @ torch.diag_embed(z) @ torch.linalg.inv(e)
        inv=e @ torch.diag_embed(1/z) @ torch.linalg.inv(e)
        g=l.transpose(-1,-2) @ torch.diag(a2) @ l
        pi=inv @ torch.diag(m/a2) @ inv.transpose(-1,-2)
        q.append(g[...,i,j])
        p.append((1 if i==j else 2)*z.prod(-1)*pi[...,i,j])
    vol=(1+torch.tensor([.15,.11,.13])*torch.cos(grid+torch.tensor([.11,.39,-.25]))).prod(-1)
    zero=torch.zeros_like(vol)
    return (torch.stack(q+[zero+p0*torch.log(d)/(2*s),zero],-1),
            torch.stack(p+[p0*vol,zero],-1)),vol**(-5),torch.zeros((n,n,n,3))


def adapted(n,r,steps):
    f=Adapted(n,r)
    y,lapse,shift=exact(n,0.)
    record0=dict(n=n,r=r,steps=steps,initial=largest(f.fields(*y)))
    for i in range(steps):
        y=rk4(f,y,lapse,shift,.1/steps,1)
        if not all(torch.isfinite(x).all() for x in y) or max(largest(x) for x in y)>100.:
            return dict(**record0,status="stopped",step=i+1)
        if torch.linalg.eigvalsh(metric(f.at_vertex(y[0])[...,:6])).min()<=0:
            return dict(**record0,status="indefinite",step=i+1)
    u=f.fields(*y)
    a=exact(n,.1)[0]
    g0=metric((f.at_vertex(y[0])-f.at_vertex(a[0]))[...,:6])
    e=upper(1.)
    return dict(**record0,status='finished', C=largest(u[...,0]),D=largest(u[...,1:]),
                g_error=largest(y[0][...,:6]-a[0][...,:6]), pi_error=largest(y[1][...,:6]-a[1][...,:6]),
                vertex_metric_difference_in_original_basis=largest(e.T @ g0 @ e))


def frozen(cls,n,r,t):
    # Independently extract a real six-component principal matrix at a corner.
    f=cls(n,r)
    g=upper(t).T @ upper(t)
    q=torch.zeros((n,n,n,8))
    q[...,:6]=pack(g)
    p=torch.zeros_like(q)
    co=(1-2*(torch.arange(n)%2)).reshape(n,1,1)
    def bare(x,y):
        return f.fields(x,y)[...,0].sum()
    def hv(a,b):
        return torch.autograd.functional.hvp(bare,(q,p),(a,b))[1]
    k,v=[],[]
    for j in range(6):
        u=torch.zeros_like(q)
        u[...,j]=co
        a=hv(u,p)[0]
        b=hv(p,u)[1]
        k.append((a[...,:6]*co[...,None]).mean((0,1,2)).numpy())
        v.append((b[...,:6]*co[...,None]).mean((0,1,2)).numpy())
    acc=-np.asarray(v).T @ np.asarray(k).T
    w2=f.delta[n//2]**2
    eig=np.linalg.eigvals(acc/w2)
    return dict(transport=cls.__name__,n=n,r=r,t=t,
                rate_over_delta=float(np.sqrt(eig.astype(complex)).real.max()),
                acceleration_over_delta2=[[float(x.real),float(x.imag)] for x in eig])


def one_probe(n,r):
    f=Symplectic(n,r)
    (q,p),lapse,shift=initial(n)
    z=torch.arange(n)*2*np.pi/n
    a,b,c=torch.meshgrid(z,z,z,indexing="ij")
    q[...,0]+=.002*torch.sin(a+b)
    q[...,4]+=.001*torch.cos(a+c)
    q[...,6]+=.008*torch.sin(b+c)
    q[...,7]+=.015*torch.cos(a-b+c)
    p[...,0]+=.001*torch.cos(a+b)
    p[...,6]+=.025*torch.sin(a+b+c)
    q,p=f.sample(q),f.sample(p)
    x=f.sample(shift,True)
    nominal=propagation(f,q,p,lapse,x)
    read=f.read(q,p,lapse)
    f.collocated.wrong_gradient=1.25
    changed=propagation(f,q,p,lapse,x)
    return dict(n=n,r=r,C_error=nominal['C_res'],D_error=nominal['D_res'],
                wrong_C_error=changed['C_res'],clock_bracket=read['clock_bracket'])


def test():
    corners=[frozen(cls,8,2,t) for cls in (Native,Symplectic) for t in (0.,1.)]
    print('corner done',flush=True)
    probes=[one_probe(n,r) for n,r in [(9,1),(13,3),(17,5),(17,7),(21,9)]]
    trials=[trajectory(Symplectic,n,r,s,1.) for n,r,s in
            [(9,1,16),(13,3,16),(17,7,16),(21,9,16),(21,9,32)]]
    framed=[adapted(n,r,s) for n,r,s in
            [(9,1,16),(13,3,16),(17,5,16),(17,7,16),(21,9,16),(21,9,32)]]
    return dict(corners=corners, off_shell=probes, native=trials, fixed_frame=framed)


if __name__=='__main__':
    record("frame_test",test,("staggered.py","symplectic_mesh.py","branch_sweep.py",
                              "branch_probe.py","triaxial.py"))
