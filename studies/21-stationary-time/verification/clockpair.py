"""Two tests: physically encoded end contact and two independent material readings."""
from stringcell import diamond,rate,kron,dag,block_diag,expm
from timelike import stiffness
from equalchain import *
from scipy import sparse as sp
def encoded():
    H,X,J=diamond()
    no=J@J.T
    I=np.eye(16)
    N1=kron(no,I);N2=kron(I,no)
    n=N1+N2
    illegal=kron(H,I)+kron(I,H)+(np.eye(256)-N1)@N2
    idx=np.flatnonzero(np.diag(illegal)==0);idx=idx[np.argsort(np.diag(n)[idx])]
    U=np.eye(256)[:,idx]
    x,w,c,A=grid(2)
    # Increase arm 1 only if arm 2 is empty, or arm 2 if arm 1 is occupied.
    D=A[0,0]*np.eye(256)+(A[1,1]-A[0,0])*N1+(A[2,2]-A[1,1])*N2
    F=A[0,1]*kron(J,I-no)+A[1,2]*kron(no,J)
    K=D+F+F.T
    assert peak(K@U-U@A)<1e-13 and len(idx)==3
    Z=sp.eye(256);B=sp.csr_matrix(K);end=sp.csr_matrix(N2)
    V=sp.diags((.75+np.diag(n)/4)**(-.75))
    C0=sp.kron(V@V,B)-sp.kron(V@B@V,Z)
    R0=sp.kron(end,Z)-sp.kron(Z,end)
    R=sp.kron(sp.csr_matrix(U),sp.csr_matrix(U),format='csr')
    v,C,Q,_=assemble(2,-1)
    err=max(peak((C0@R).toarray()-R@C),peak((R0@R).toarray()-R@np.diag(Q)))
    assert err<1e-12
    # Fast swap and four physical assignments of a second check pair.
    sym=(np.eye(4)+np.eye(4)[:,[0,2,1,3]])/2
    first=expm(-.7j*kron(rate(1.),C))
    second=expm(-.7j*kron(rate(1./3),C))
    control=block_diag(first,first,second,second)
    P=kron(sym,np.eye(36))
    H=4*kron(np.eye(4),sym,np.eye(9))+P+dag(control)@P@control+kron(np.eye(16),np.diag(Q**2))
    e,U=eigh(H)
    anti=np.array([0.,1.,-1.,0.])/math.sqrt(2)
    target=np.kron(anti,np.kron(anti,np.diag(np.sqrt(v/v.sum())).ravel()))
    z=U[:,0]
    d=float(np.linalg.norm(z-np.vdot(target,z)*target))
    assert abs(e[0])<1e-12 and e[1]>1.e-7 and d<1.e-10
    return dict(full=256**2*16,edge=list(C0.shape),nonzeros=int(C0.nnz),active=len(H),
        embedding=err,first=e[:4].tolist(),state_error=d)
def clocks(D):
    # Two independent compact scalars with the same lapse coefficient.
    A=stiffness(D,5,False);K=stiffness(D,5,True)
    x=np.arange(1,D)*math.pi/D
    t=np.arange(2*D)*math.pi/D
    j=np.sqrt(2/D)*np.sin(5*x)
    S,U=t[:,None],t[None,:]
    left=np.exp(1j*(3*S+4*U))/(2*D)
    right=np.exp(1j*(4*S+3*U))/(2*D)
    def test(z):
        M=(left+np.exp(1j*z)*right)/math.sqrt(2)
        R=np.einsum('i,jk->ijk',j,K@M+M@K.T)-np.einsum('i,jk->ijk',A@j,M)
        bad=R+.02*np.einsum('i,jk->ijk',j,M@K.T)
        P=abs(M)**2
        g=(1+np.cos(S-U+z))/(2*D)**2
        assert peak(P-g)<1.e-12
        return [float(np.linalg.norm(R)),float(np.linalg.norm(bad)),peak(P-g),
            peak(P.sum(0)-1/(2*D)),float(abs(np.sum(P*np.exp(1j*(S-U)))))]
    trial=[test(v) for v in (0.,.47,1.31,math.pi)]
    assert all(v[0]<1e-8 and v[1]>.1 for v in trial)
    return [D,trial]
if __name__=='__main__':
    if Path('clockpair.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('CLOCKPAIR',os.getpid(),flush=True)
    h=encoded();print(h,flush=True)
    data=[clocks(D) for D in (12,24,48)]
    save('clockpair',dict(micro=h,pairs=data,
         columns=['residual','one_detuned','distribution','uniform_marginal','relative_visibility']),
        ('ringbits.py','stringcell.py','stencil.py','timelike.py','equalchain.py'))
