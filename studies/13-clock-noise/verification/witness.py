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
def scores(L,delta):
    n=L.shape[1]//2
    # Orthogonal J-stable subspace containing the rows, represented via C^n.
    U,S,V=np.linalg.svd((L[:,:n]+1j*L[:,n:]).T,full_matrices=False)
    U=U[:,S>S[0]*1.e-13]
    O=np.block([[U.real,-U.imag],[U.imag,U.real]])
    Y=L@O
    assert norm(Y@O.T-L)<1.e-9 and norm(symp(L)-symp(Y))<1.e-9
    m=Y.shape[1]//2
    J=np.kron(np.array([[0,1],[-1,0]]),np.eye(m))
    A=Y.T@Y+delta*np.eye(2*m)
    eig,Z=eigh(A)
    root=(Z*np.sqrt(eig))@Z.T
    inv=(Z/np.sqrt(eig))@Z.T
    K=root@J@root
    U,s,V=np.linalg.svd(K)
    mag=(U*s)@U.T
    G=inv@mag@inv/2
    cost=float(np.trace(Y@G@Y.T))
    exact=float(.5*sum(svdvals(symp(L))))
    purity=norm(G@J@G-J*.25)
    opt=abs(np.trace(A@G)-.5*s.sum())
    assert np.linalg.eigvalsh(G)[0]>0 and cost>exact-1.e-8
    assert opt<1.e-7 and purity<1.e-5
    return [delta,cost,float(purity),float(opt)]
def trial(n,tau,epsilon,tag,full=True):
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
    slopes=[]
    for test in (t.cos(x),t.ones_like(x),t.sin(x),t.cos(2*x)):
        grad=t.autograd.grad((test*Ham).sum(),args,retain_graph=True)
        slopes.append(t.cat([a.flatten() for a in grad]).detach().numpy()/math.sqrt(n))
    L=np.array(slopes)
    C=symp(L)
    result=[n,float(C[0,1]),float(.5*svdvals(C).sum()),float(.5*(L*L).sum()),err]
    return result,[scores(L,r) for r in (1e-2,1e-4,1e-6,1e-8)] if full else None
def main():
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    out={}
    for kind in ('linear','einstein','shift'):
        rows=[]
        for n in (16,32,64,128,256):
            row,V=trial(n,1.,.02,kind,n==256);rows.append(row)
        print('PROBE',kind,*['%.6g'%v for v in row[1:4]],flush=True)
        out[kind]=dict(rows=rows,cov=V)
    series=[]
    for e in (.04,.02,.01,.005,.0025):
        row,_=trial(128,1.,e,'linear',False);series.append([e,row[1]/e])
    print('SLOPE',series[-1],flush=True)
    assert abs(series[-1][1]-8)<.01
    assert min(out['linear']['rows'][-1][1:3])>.1
    assert max(out[k]['rows'][-1][2] for k in ('einstein','shift'))<1.e-5
    save('witness',dict(torch=str(t.__version__),columns=['n','two','four','vacuum','initial'],
         cov_columns=['delta','trial','purity_error','penalized_error'],slope=series,**out))
if __name__=='__main__':
    if Path('witness.json').exists():raise FileExistsError("Use a fresh folder")
    print('WITNESS',os.getpid(),flush=True)
    main()
