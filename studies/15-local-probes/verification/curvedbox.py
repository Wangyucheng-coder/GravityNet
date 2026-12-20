"""Four pulsed directions in a curved, noncommuting local analytic chart.
The outer halo only supplies stencils; all tests have compact inner support.
"""
from boxes import *
def bg(x):
    def sym(i,j):return t.outer(I[i],I[j])+t.outer(I[j],I[i])
    a,b,c=sym(1,2),sym(2,0),sym(0,1)
    u,v,w=x.unbind(-1)
    extend=lambda q:q[...,None,None]
    g=I+.021*extend(t.sin(u+w))*a+.018*extend(t.sin(v))*b+.028*extend(t.cos(w+u))*c+.015*extend(t.cos(v))*a
    p=extend(-.35+(t.sin(x)*directions).sum(-1))*I+.05*b+.021*extend(t.sin(v-w))*c
    return g,p
def truth():
    y=t.zeros(3)
    g,p=bg(y)
    d,e=t.func.jacfwd(bg)(y)
    J=t.zeros(3)
    for i in range(3):
        J+=2*(e[...,i]@g+p@d[...,i])[i]
        J[i]-=(p*d[...,i]).sum()
    def conn(x):
        g=bg(x)[0]
        dp=t.func.jacfwd(bg)(x)[0].movedim(-1,0)
        D=(dp.transpose(0,1)+dp.permute(1,2,0)-dp)/2
        return t.einsum('ij,jkl->ikl',t.linalg.inv(g),D)
    G=conn(y)
    dg=t.func.jacfwd(conn)(y).movedim(-1,0)
    R=t.einsum('aaij->ij',dg)-t.einsum('jaia->ij',dg)+t.einsum('aab,bij->ij',G,G)-t.einsum('ajb,bia->ij',G,G)
    C=t.linalg.solve(g,R);P=p@g
    return 2*t.linalg.solve(g,J),mx(P@C-C@P)
def shot(n,h,sector):
    if psutil.virtual_memory().available<6*2**30:raise MemoryError()
    length=2*math.pi/n;a=length/n
    u=(t.arange(n+2*h)-h-n//2)/n
    grid=t.stack(t.meshgrid(u,u,u,indexing='ij'),-1)
    x=length*grid
    z=t.where(grid.abs()<.4,t.cos(math.pi*grid/.8)**6,0.).prod(-1)
    f=z/(length*(.8*math.comb(12,6)/4096)**1.5)
    tests=t.cat([f[None],(grid*f[...,None]).movedim(-1,0)])
    def component(i,j,s):
        off=t.tensor([1. if pos(i,j)&b(m) else 0. for m in range(3)])
        return bg(x+.5*a*off)[s][...,i,j]
    g=tensor9(lambda i,j:component(i,j,0));p=tensor9(lambda i,j:component(i,j,1))
    g0,p0=bg(x)
    def delta(f,i):return (f.roll(2,i)-8*f.roll(1,i)+8*f.roll(-1,i)-f.roll(-2,i))/(12*a)
    J=t.stack([2*sum(delta((p0@g0)[...,i,j],i) for i in range(3))-
               (p0*delta(g0,j)).sum((-1,-2)) for j in range(3)],-1)
    state=t.zeros((*x.shape[:-1],4));v=state.clone();v[...,:3]=J/rho
    active=f!=0.
    defect=local(g,p,state,v,a,sector)
    invvol=(1/det(corners(g,0)).sqrt()).mean(0)
    gap=-2*defect/invvol
    assert float(gap[active].min())>0
    v[...,3]=t.where(active,gap,0.).clamp(min=0).sqrt()
    var=[w.detach().requires_grad_() for w in (g,state,p,v)]
    G,d0,P,r=var
    H=local((G+T(G))/2,(P+T(P))/2,d0,r,a,sector)
    init=mx(H[active])
    assert init<1.e-10
    rows=[]
    for i,N in enumerate(tests):
        grad=t.autograd.grad((N*H).sum(),var,retain_graph=(i!=3))
        rows.append(t.cat([a0.flatten() for a0 in grad])*a**1.5)
    M=t.stack(rows);q=M.shape[-1]//2
    K=M[:,:q]@T(M[:,q:])-M[:,q:]@T(M[:,:q])
    result=[n,h,K[0,1:].tolist(),mx(K[1:,1:]),float(t.linalg.svdvals(K).sum()/2),init]
    print('CURVED',n,h,sector,*['%.5g'%a for a in result[2]],flush=True)
    return result
if __name__=='__main__':
    if Path('curvedbox.json').exists():raise FileExistsError('Fresh directory')
    print('CURVEDBOX',os.getpid(),flush=True)
    z,off=truth()
    print('TARGET',z,off,flush=True)
    assert off>1.e-6
    rows=[]
    for s in (-1,1):
        out=[]
        for n,h in ((8,6),(12,6),(16,6),(20,6),(12,7)):
            r=shot(n,h,s);out.append(r);gc.collect()
        assert mx(t.tensor(out[1][2])-t.tensor(out[-1][2]))<1.e-9
        rows.append(out)
    save('curvedbox',dict(target=z.tolist(),commutator=off,opposite=rows[0],same=rows[1],
      columns=['points','halo','current','off_axis','trace_half','initial'],torch=str(t.__version__)),
         ('boxes.py','corner.py','link_core.py'))
