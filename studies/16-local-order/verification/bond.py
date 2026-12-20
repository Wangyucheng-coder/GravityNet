"""A local first moment from the physical stencil, with a displaced-center check.
Use centered storage and a fixed halo. There is no torus-sized calculation here.
"""
from curvedbox import *
def reference(c):
    g,p=bg(c)
    d,e=t.func.jacfwd(bg)(c)
    J=t.zeros(3)
    for i in range(3):
        J+=2*(e[...,i]@g+p@d[...,i])[i]
        J[i]-=(p*d[...,i]).sum()
    return 2*t.linalg.solve(g,J)

def fields(c,m,h,s):
    a=2*math.pi/m
    y=t.arange(-h,h+1)*a
    grid=t.stack(t.meshgrid(y,y,y,indexing='ij'),-1)
    x=c+grid
    def component(i,j,s):
        off=t.tensor([1. if pos(i,j)&b(k) else 0. for k in range(3)])
        return bg(x+.5*a*off)[s][...,i,j]
    g=tensor9(lambda i,j:component(i,j,0));p=tensor9(lambda i,j:component(i,j,1))
    g0,p0=bg(x)
    def delta(f,i):return (f.roll(2,i)-8*f.roll(1,i)+8*f.roll(-1,i)-f.roll(-2,i))/(12*a)
    J=t.stack([2*sum(delta((p0@g0)[...,i,j],i) for i in range(3))-
               (p0*delta(g0,j)).sum((-1,-2)) for j in range(3)],-1)
    state=t.zeros((*x.shape[:-1],4));v=state.clone();v[...,:3]=J/rho
    E=local(g,p,state,v,a,s)
    invvol=(1/det(corners(g,0)).sqrt()).mean(0)
    gap=-2*E/invvol
    inside=(grid.abs().amax(-1)<3.1*a)
    assert float(gap[inside].min())>0
    v[...,3]=gap.clamp(min=0).sqrt()
    return a,grid,[q.detach().requires_grad_(True) for q in (g,state,p,v)]

def measure(c,m,h,s):
    if psutil.virtual_memory().available<6*2**30:raise MemoryError()
    if time.perf_counter()-t0>165:raise TimeoutError()
    a,x,y=fields(c,m,h,s)
    G,f,P,v=y
    F=local(.5*(G+T(G)),.5*(P+T(P)),f,v,a,s)
    center=F[h,h,h]
    inner=x.abs().amax(-1)<3.1*a
    defect=mx(F[inner])
    assert defect<1e-9
    eye=t.zeros_like(F,requires_grad=True)
    # Raw edge e(y) is mu * {h_0,h_y}. Use the Jacobian and its adjoint.
    def pull(z,create=False):
        return t.autograd.grad(z,y,create_graph=create,retain_graph=True)
    q,d,p,r=pull(center)
    columns=pull((F*eye).sum(),True)
    edges=t.autograd.grad(columns,eye,grad_outputs=(-p,-r,q,d))[0]
    assert mx(edges[~inner])<1e-11
    direct=[]
    for i in range(3):
        q1,d1,p1,r1=pull(.5*(F*x[...,i]).sum())
        direct.append(((q*p1-p*q1).sum()+(d*r1-r*d1).sum()).item())
    J=.5*(x*edges[...,None]).sum((0,1,2))
    Js=.5*(t.sin(x)*edges[...,None]).sum((0,1,2))
    target=reference(c) if s==1 else t.zeros(3)
    check=mx(J-t.tensor(direct))
    assert check<1.e-8
    raw=.5*(x*edges[...,None]).abs().sum((0,1,2))
    length=t.linalg.vector_norm(x,dim=-1)
    near=(length<1.1*a)
    J1=.5*(x*edges[...,None]*near[...,None]).sum((0,1,2))
    return [m,h,J.tolist(),mx(J-target),mx(Js-target),mx(raw),mx(J1-target),
            check,defect,mx(edges)*a]
if __name__=='__main__':
    if Path('bond.json').exists():raise FileExistsError('Use a fresh directory')
    print('BOND',os.getpid(),flush=True)
    data=[]
    for c in [t.zeros(3),t.tensor([.43,-.37,.28])]:
        both=[]
        for s in (-1,1):
            rows=[]
            for m in ((24,32,48,64,96,128,192,256,384,512) if mx(c)==0 else (32,64,128,256,512)):
                a=measure(c,m,7,s)
                print('B',s,m,'%.6g %.5g %.5g'%(a[3],a[5],a[6]),flush=True)
                rows.append(a);gc.collect()
            extra=measure(c,64,9,s)
            change=mx(t.tensor(extra[2])-t.tensor(next(z[2] for z in rows if z[0]==64)))
            assert change<1e-8
            both.append(dict(sign=s,rows=rows,halo_difference=change))
        data.append(dict(point=c.tolist(),target=reference(c).tolist(),sectors=both))
    save('bond',dict(data=data,columns=['period_divisions','halo','moment','error',
           'sine_error','absolute_moment','axial_nearest_only_error','adjoint_error',
           'center_region_initial_error','a_times_largest_edge'],torch=str(t.__version__)),
           ('curvedbox.py','boxes.py','corner.py','link_core.py'))
