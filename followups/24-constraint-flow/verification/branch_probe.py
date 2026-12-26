"""Point-by-point off-shell identity and independent triaxial data for native grids."""
from adm_flow import record, torch, metric, np, rk4, initial, largest
from polynomial_adm import adjdet
from staggered import Native, real_space, fourier
from triaxial import reference


def propagation(f,q,p,lapse,x):
    velocity = f.rhs(q,p,lapse,x)
    fields,actual = torch.autograd.functional.jvp(f.fields,(q,p),velocity)
    c,d=fields[...,0],f.value(fields[...,1:],True)
    v=f.value(x,True)
    g=metric(f.value(q)[...,:6])
    adj,det=adjdet(g)
    m=f.collocated
    w=det[...,None]**4*torch.einsum("...ij,...j->...i",adj,d)
    def div(vector):
        return sum(m.dd(vector[...,i],i) for i in range(3))
    ct=((w*m.grad(lapse)).sum(-1)+div(lapse[...,None]*w)+div(c[...,None]*v)+5*c*div(v))
    dt=(c[...,None]*m.grad(lapse)+5*m.grad(c*lapse)
        +torch.einsum("...j,...ij->...i",d,m.grad(v))
        +sum(m.dd(v[...,j,None]*d,j) for j in range(3)))
    native=real_space(f.shift*f.av*fourier(dt))
    return dict(C=largest(c),D=largest(fields[...,1:]), C_rate=largest(actual[...,0]),
                D_rate=largest(actual[...,1:]),C_res=largest(actual[...,0]-ct),
                D_res=largest(actual[...,1:]-native))


def unsolved(n,r):
    # Fixed off-shell fields. No field equations or constraint projections
    # are solved to prepare these. The spectator field is spatially varying.
    (q,p),lapse,shift=initial(n)
    z=torch.arange(n)*2*np.pi/n
    a,b,c=torch.meshgrid(z,z,z,indexing="ij")
    q[...,0] += .002*torch.sin(a+b)
    q[...,4] += .001*torch.cos(a+c)
    q[...,6] += .008*torch.sin(b+c)
    q[...,7] += .015*torch.cos(a-b+c)
    p[...,0] += .001*torch.cos(a+b)
    p[...,6] += .025*torch.sin(a+b+c)
    f=Native(n,r)
    q,p=f.sample(q),f.sample(p)
    shift=f.sample(shift,True)
    c=f.read(q,p,lapse)
    good=propagation(f,q,p,lapse,shift)
    f.collocated.wrong_gradient=1.25
    bad=propagation(f,q,p,lapse,shift)
    assert max(good["C"],good["D"])>.001
    return dict(n=n,r=r,nominal=good,changed_species=bad,
                h_bracket=c['clock_bracket'], clock_off_shell=c['clock_error'])


def compare(n,r,steps):
    f=Native(n,r)
    (q,p),lapse,shift=reference(n,0)
    # Native sampling at half offsets is performed directly in real space,
    # not by shifting a finite Fourier expansion of the reference solution.
    def analytic(t):
        x=torch.arange(n)*2*np.pi/n
        angle=torch.stack(torch.meshgrid(x,x,x,indexing='ij'),-1)
        m=torch.tensor([-.13,-.11,-.08])
        total=m.sum()
        amplitude=torch.tensor([.15,.11,.13])
        phase=torch.tensor([.11,.39,-.25])
        chart=torch.tensor([[1.,1.,1.],[0.,1.,1.],[0.,0.,1.]])
        inverse=torch.linalg.inv(chart)
        z=1+2*total*t
        a2=z**((2*m-total)/(2*total))
        mat=chart.T @ torch.diag(a2) @ chart
        dual=inverse @ torch.diag(m/a2) @ inverse.T
        qcoord,pcoord=[],[]
        for i,j in [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]:
            disp=torch.zeros(3)
            if i!=j:
                disp[i]=np.pi/n
                disp[j]=np.pi/n
            b=1+amplitude*torch.cos(angle+phase+disp)
            bj=b[...,i]*b[...,j]
            qcoord.append(mat[i,j]*bj)
            pcoord.append((1 if i==j else 2)*dual[i,j]*b.prod(-1)/bj)
        zero=torch.zeros_like(qcoord[0])
        charge=torch.sqrt(total**2-2*m @ m)
        vol=(1+amplitude*torch.cos(angle+phase)).prod(-1)
        return (torch.stack(qcoord+[zero+charge*torch.log(z)/(2*total),zero],-1),
                torch.stack(pcoord+[charge*vol,zero],-1))
    start=analytic(0.)
    assert largest(q[...,:3]-start[0][...,:3]) < 1e-12
    assert largest(p[...,:3]-start[1][...,:3]) < 1e-12
    first=largest(f.fields(*start))
    y=rk4(f,start,lapse,shift,.1,steps)
    ref=analytic(.1)
    u=f.fields(*y)
    return dict(n=n,r=r,steps=steps,initial=first,C=largest(u[...,0]),D=largest(u[...,1:]),
                g_error=largest(y[0][...,:6]-ref[0][...,:6]),
                pi_error=largest(y[1][...,:6]-ref[1][...,:6]),
                field_error=largest(y[0][...,6]-ref[0][...,6]),
                scalar_momentum_error=largest(y[1][...,6]-ref[1][...,6])),y


def test():
    probe=[unsolved(n,r) for n,r in [(9,1),(13,1),(17,1),(13,3),(17,3),(17,5),(17,7),(21,9)]]
    rows=[]
    for n,r in [(9,1),(13,3),(17,3),(17,5),(17,7),(21,9)]:
        a,y=compare(n,r,16)
        rows.append(a)
        print('native approximation',a,flush=True)
    b,z=compare(21,9,32)
    return dict(off_shell=probe, exact_comparison=rows,doubled_steps=b,
                time_step_change=max(largest(v-u) for u,v in zip(y,z)))


if __name__=='__main__':
    record('branch_probe',test,('staggered.py','triaxial.py'))
