"""Independent periodic probe set: local bracket and minimal linearized noise.
Nothing here supplies a time derivative of the scalar constraint as input.
"""
from fd import *
import torch as t
from scipy.linalg import norm,svdvals,eigh
t.set_num_threads(1);t.set_num_interop_threads(1);t.set_default_dtype(t.float64)
I=t.eye(3)
X=I*0;X[1,2]=X[2,1]=1
B=t.stack([t.diag(e) for e in I]+[(t.outer(I[i],I[j])+t.outer(I[j],I[i]))/math.sqrt(2.)
       for i,j in ((1,2),(0,2),(0,1))])
def dot(a,b):return (a*b.transpose(-1,-2)).sum((-1,-2))
def tr(a):return a.diagonal(dim1=-2,dim2=-1).sum(-1)
def vec(q):return t.einsum('nij,kij->nk',q,B)
def mat(q):return t.einsum('nk,kij->nij',q,B)
def symp(L):
    n=L.shape[1]//2
    return L[:,:n]@L[:,n:].T-L[:,n:]@L[:,:n].T
def trial(n,tau,epsilon,tag):
    x=t.arange(n)*2*math.pi/n;h=2*math.pi/n
    def d(f):return (f.roll(2,0)-8*f.roll(1,0)+8*f.roll(-1,0)-f.roll(-2,0))/(12*h)
    g=I+epsilon*t.cos(x)[:,None,None]*X
    P=(-I+tau*X).expand(n,-1,-1)
    v=t.linalg.det(g).sqrt()
    pi=v[:,None,None]*(P@t.linalg.inv(g))
    def geom(m):
        z=t.zeros_like(m)
        dm=t.stack((d(m),z,z),1)
        low=.5*(dm.transpose(1,2)+dm.permute(0,2,3,1)-dm)
        gi=t.linalg.inv(m)
        G=t.einsum('nab,nbij->naij',gi,low)
        b=t.einsum('naai->ni',G)
        r=d(G[:,0])-t.stack([d(b),0*b,0*b],2)
        r=r+t.einsum('na,nakl->nkl',b,G)-t.einsum('nakb,nbla->nkl',G,G)
        R=gi@((r+r.transpose(-1,-2))/2)
        return G,tr(R)[:,None,None]*I-2*R
    def F(m,p):
        G,S=geom(m)
        if tag=='linear':
            D=I-2*S
            assert float(t.linalg.det(D).min().detach())>0
            return dot(t.linalg.inv(D),p)*t.linalg.det(D).sqrt()
        y=p+(.31*S if tag=='shift' else 0)
        return dot(y,y)-.5*tr(y)**2-tr(S)-3.
    G,S=geom(g)
    j=2*(d(P[:,0,:])+t.einsum('niik,nkj->nj',G,P)-t.einsum('nkij,nik->nj',G,P))
    assert float(j[:,1:].abs().max())<1.e-10
    # Smooth periodic rods. The transverse directions are homogeneous.
    phi=.4*t.stack((t.sin(x),t.cos(x)),1)
    s=d(phi);ll=(s*s).sum(1)
    r=-2*F(g,P)-ll-j[:,0]**2/ll
    assert r.min()>0
    u=j[:,0,None]*s/ll[:,None]+r.sqrt()[:,None]*t.stack((-s[:,1],s[:,0]),1)/ll.sqrt()[:,None]
    args=[a.detach().requires_grad_(True) for a in (vec(g),phi,vec(pi),u*v[:,None])]
    q,f,p,w=args;G0=mat(q);iv=t.linalg.inv(G0);u0=t.linalg.det(G0).sqrt()
    Ham=u0*(F(G0,mat(p)@G0/u0[:,None,None])+.5*iv[:,0,0]*(d(f)**2).sum(1))+.5*(w*w).sum(1)/u0
    err=max(float(Ham.abs().max().detach()),float(((u*s).sum(1)-j[:,0]).abs().max()))
    assert err<1.e-10
    basis=[t.ones_like(x)];k=[0]
    for u in range(1,n//2):
        basis.extend([math.sqrt(2)*t.cos(u*x),math.sqrt(2)*t.sin(u*x)])
        k.extend([u,u])
    basis.append(t.cos((n//2)*x));k.append(n//2)
    angles=t.stack(basis)
    assert float((angles@angles.T/n-t.eye(n)).abs().max())<1.e-10
    rows=[]
    for w in basis:
        b=t.autograd.grad((w*Ham).sum(),args,retain_graph=True)
        rows.append(t.cat([u.flatten() for u in b]).numpy()/math.sqrt(n))
    raw=np.array(rows)
    P=(1.+np.array(k)**2)**-4;P/=P.sum()
    L=np.sqrt(P[:,None])*raw
    B=symp(L)
    val=.5*svdvals(B).sum()
    flat=.5*svdvals(symp(raw)).sum()/n
    # Keep an orthogonal J-invariant space even for nearly dependent rows.
    l=L.shape[1]//2
    U,_=np.linalg.qr((L[:,:l]+1j*L[:,l:]).T)
    Z=L@np.block([[U.real,-U.imag],[U.imag,U.real]])
    assert norm(symp(Z)-B)<1.e-10
    J=np.kron(np.array([[0,1],[-1,0]]),np.eye(n))
    delta=float(n)**-6
    E,V=eigh(Z.T@Z)
    root=(V*np.sqrt(np.maximum(E,0.)+delta))@V.T
    bound=.5*svdvals(root@J@root).sum()
    assert bound>=val-1.e-9
    return [n,float(val),float(bound),float(np.sum(L**2)),float(flat),float(abs(B[0,1])),err]
if __name__=='__main__':
    if Path('modesum.json').exists():raise FileExistsError('Use a fresh folder')
    if psutil.virtual_memory().available<4*2**30:raise MemoryError()
    print('MODESUM',os.getpid(),flush=True)
    records={}
    for tag in ('einstein','shift','linear'):
        r=[]
        for n in (16,32,64,128,256):
            a=trial(n,1.,.02,tag)
            r.append(a)
        print(tag,r[-1][1:6],flush=True)
        records[tag]=r
    save('modesum',dict(rows=records,torch=str(t.__version__),columns=['n','weighted','regularized_upper',
                 'weighted_HS2','uniform_weights','two_row_lower','initial']))
