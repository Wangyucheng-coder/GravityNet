"""Direct three-dimensional test of shrinking probes on the staggered sampler.
Only the active cube is stored. Outside values of the test functions vanish.
Scalar fields 1..3 have an affine gradient plus a periodic fluctuation, and
field 4 has no affine part. All gradients include dynamical variations.
"""
from corner import *
import gc
def tr(x):return x.diagonal(dim1=-2,dim2=-1).sum(-1)
def mx(x):return float(x.detach().abs().max())
directions=t.tensor([.06,.08,-.09])
rho=.32
def setup(n,m):
    length=2*math.pi/m
    a=length/n
    x=(t.arange(n)-n//2)/n
    y=t.stack(t.meshgrid(x,x,x,indexing='ij'),-1)
    z=y*length
    w=.4
    # C^5 compact profile. Its squared norm on the unit reference cube is one.
    f=t.where(y.abs()<w,t.cos(math.pi*y/(2*w))**6,0.).prod(-1)
    f=f/(2*w*math.comb(12,6)/4096)**1.5
    N=f/length
    M=t.cat([N[None],(N[...,None]*y).movedim(-1,0)],0)
    r=-.30+(t.sin(z)*directions).sum(-1)
    flux=2*t.cos(z)*directions
    return length,a,M,r,flux
def local(g,p,f,u,a,sector):
    Z=f[...,0]*0.
    G=density(g,p,Z,Z,a,sector)
    C=corners(g,0)
    v=det(C).sqrt()
    D=t.stack([dx(f,0,i,a) for i in range(3)],-1)
    J=t.cat((rho*I,t.zeros((1,3))),dim=0)
    S=t.stack([t.stack([corner(D[...,i],b(i),s) for i in range(3)],-1) for s in range(8)])+J
    matter=.5*tr(t.linalg.inv(C)@(T(S)@S))
    return G+((matter-2)*v+.5*(u*u).sum(-1)/v).mean(0)
def edge_formula(a,lapses,r,flux,sector):
    # Here K=-r I, and the Cayley commutator gives 3*sector*f(r).
    # f = r^2/d^2 - a^4*r^6/(8*d^4), d=1+a^2*r^2/4.
    h=1+.25*a*a*r*r
    dp=.5*a*a*r
    z=2*r/h**2-2*r*r*dp/h**3-a**4*(6*r**5/h**4-4*r**6*dp/h**5)/8
    S=t.zeros(4,4)
    for i in range(3):
        current=sector*(nxt(z,i)-z)/a+.5*(flux[...,i]+nxt(flux[...,i],i))
        # A single coefficient for all antisymmetric pairs of test functions.
        W=t.einsum('ixyz,jxyz,xyz->ij',lapses,lapses.roll(-1,1+i),current)*a*a
        S+=W-W.T
    return S
def run(n,m,sector):
    if psutil.virtual_memory().available<6*2**30:raise MemoryError()
    ell,a,L,r,flux=setup(n,m)
    g=I+0*r[...,None,None]
    p=r[...,None,None]*I
    f=t.zeros((n,n,n,4));u=f.clone()
    u[...,:3]=flux/rho
    mass=-2*local(g,p,f,u,a,sector)
    assert mass.min()>0
    u[...,3]=mass.sqrt()
    y=[v.detach().requires_grad_(True) for v in (g,f,p,u)]
    G,d0,H,w=y
    F=local((G+T(G))/2,(H+T(H))/2,d0,w,a,sector)
    initial=mx(F)
    assert initial<1.e-10
    legs=[]
    for i,b0 in enumerate(L):
        v=t.autograd.grad((F*b0).sum(),y,retain_graph=(i!=3))
        legs.append(t.cat([q.flatten() for q in v])*a**1.5)
    P=t.stack(legs);s=P.shape[1]//2
    B=P[:,:s]@P[:,s:].T-P[:,s:]@P[:,:s].T
    ref=edge_formula(a,L,r,flux,sector)
    err=mx(B-ref)
    print('BOX',n,m,sector,'%.7g %.7g %.3g'%(B[0,1],B[0,3],err),flush=True)
    assert err<1.e-7
    return [n,m,float(a),float(ell),B[0,1:].tolist(),mx(B[1:,1:]),
            float(t.linalg.svdvals(B).sum()/2),err,initial,float(mass.min())]
def main():
    print('BOXES',os.getpid(),flush=True)
    out=[]
    for s in (-1,1):
        rows=[]
        for n in (8,12,16,20,24,32):
            rows.append(run(n,n,s));gc.collect()
        out.append(rows)
    # Fixed pixel count countercheck using the independent closed edge formula.
    fixed=[]
    for n in (6,8,12,16,24,32):
        ell,a,L,r,j=setup(n,1024)
        B=edge_formula(a,L,r,j,1)
        fixed.append([n,float(B[0,1]),float(B[0,1]/(4*directions[0]))])
    save('boxes',dict(cols=['sites','subdivision','spacing','width','current','skew_extra',
        'trace_half','edge_error','initial','reserve'],opposite=out[0],same=out[1],fixed=fixed,
        torch=str(t.__version__)),('corner.py','link_core.py'))
if __name__=='__main__':
    if Path('boxes.json').exists():raise FileExistsError('Fresh folder')
    main()
