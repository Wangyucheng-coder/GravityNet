"""Local, constrained bracket by direct complex variations of the density.
Geometry depends on x. Three cyclic scalars carry affine spatial gradients.
No reduced bracket or analytic drift enters either directional derivative.
"""
from fd import *
I=np.eye(3)
X=I*0;X[1,2]=X[2,1]=1.
def run(n,t,affine):
    L=math.pi/2;a=L/n;x=a*np.arange(n)
    def D(q):return diff(q,a,1,4,0)
    def dot(u,v):return (u*v.swapaxes(-1,-2)).sum((-2,-1))
    def sym(z):return (z+z.swapaxes(-1,-2))/2.
    g=I+((1-np.cos(4*x))**2/1536)[:,None,None]*X
    vol=np.sqrt(np.linalg.det(g))
    P=np.broadcast_to(-I+t*X,g.shape)
    pi=vol[:,None,None]*(P@np.linalg.inv(g))
    def connection(m):
        h=np.zeros((n,3,3,3),dtype=m.dtype)
        h[:,0,:,:]=D(m)
        low=(h.swapaxes(1,2)+h.transpose(0,2,3,1)-h)/2
        return np.einsum('nab,nbij->naij',np.linalg.inv(m),low)
    def action(m):
        V=np.sqrt(np.linalg.det(m))
        G=connection(m)
        rr=D(G[:,0,:,:])
        rr[:,:,0]-=D(np.einsum('naia->ni',G))
        rr+=np.einsum('naak,nkij->nij',G,G)-np.einsum('nakj,nkia->nij',G,G)
        ric=np.linalg.inv(m)@sym(rr)
        R=ric.trace(axis1=1,axis2=2)
        S=R[:,None,None]*I-2*ric
        p=pi@m/V[:,None,None]
        if affine:
            T=I-2*S
            A=np.sqrt(np.linalg.det(T))[:,None,None]*np.linalg.inv(T)
            f=dot(A,p)
        else:
            Z=p+.31*S
            z=Z.trace(axis1=1,axis2=2)
            f=dot(Z,Z)-.5*z*z-R-3.
            A=2*Z-z[:,None,None]*I
        return f,sym(m@A)
    G=connection(g)
    j=2*(D(P[:,0,:])+np.einsum('niik,nkj->nj',G,P)-np.einsum('nkij,nik->nj',G,P))
    # The transverse scalar gradients are constant on the patch. Their momenta vanish.
    assert peak(j[:,1:])<1.e-11
    grad=np.zeros((n,4,3));grad[:,:3,:]=.2*I
    def potential(m,H):return .5*np.einsum('nij,nki,nkj->n',np.linalg.inv(m),H,H)
    f,B=action(g)
    u=np.zeros((n,4));u[:,:3]=j/.2
    sq=-2*(f+potential(g,grad))-(u*u).sum(-1)
    assert np.min(sq)>0
    u[:,3]=np.sqrt(sq)
    p=vol[:,None]*u
    def density(m,H):
        v=np.sqrt(np.linalg.det(m))
        F,_=action(m)
        return v*(F+potential(m,H))+.5*(p*p).sum(-1)/v
    rr=peak(density(g,grad))
    rd=peak(j-np.einsum('nki,nk->ni',grad,u))
    assert max(rr,rd)<1.e-10
    M=np.zeros(n);M[0]=1.
    def der(fixed,driver):
        eps=1.e-24
        m=g+1j*eps*B*driver[:,None,None]
        H=grad.astype(complex)
        H[:,:,0]+=1j*eps*D(u*driver[:,None])
        return float(fixed@density(m,H).imag/eps)
    a0=np.ones(n);a1=1+.23*np.sin(4*x)+.05*(1-np.cos(4*x))
    rates=[der(M,z)-der(z,M) for z in (a0,a1)]
    return [n,t,int(affine),rr,rd,*rates]
if __name__=='__main__':
    if Path("slab.json").exists():raise FileExistsError('Use a fresh folder')
    if psutil.virtual_memory().available<2**31:raise MemoryError()
    print("SLAB",os.getpid(),flush=True)
    rows=[]
    for tag in (True,False):
        for t in (-.5,1.):
            for n in (32,64,128,256):
                rows.append(run(n,t,tag))
            print('RATE',tag,t,*rows[-1][-2:],flush=True)
            target=(16*t if tag else 0.)
            assert max(abs(z-target) for z in rows[-1][-2:])<.002
    save('slab',dict(columns=['n','t','affine','H','D','constant_lapse','varying_lapse'],rows=rows))
