"""Compare the canonical one-form with the two equal-energy trace branches.
Three interacting kinetic channels are calibrated from independent gradients.
"""
from shape20 import rows
from fd import *
def randrot(rng):
    A=np.linalg.qr(rng.normal(size=(3,3)))[0]
    A[:,2]*=np.linalg.det(A)
    return A
def flux(e):
    return np.cross(e.T[[1,2,0]],e.T[[2,0,1]])
def axis(e,P,b):
    g=e.T@e
    return (2*g@P+b*np.trace(g@P)*np.eye(3))@e.T/np.linalg.det(e)
def cost(e,K):
    return -float(np.sum(e.T*np.cross(K[[1,2,0]],K[[2,0,1]])))
def calibration():
    rng=np.random.default_rng(17921)
    M=np.array([[1.2,.18,-.16],[.18,1.5,.26],[-.16,.26,.93]])
    basis=[]
    for i in range(3):
        for j in range(i,3):
            E=np.zeros((3,3));E[i,j]=E[j,i]=1.;basis.append(E)
    a=[];z=[];checks=[]
    for _ in range(256):
        U=rows(4,rng.integers(0,5,6))
        g=U.T@U
        e=randrot(rng)@np.linalg.cholesky(g).T
        v=np.linalg.det(e)
        E=flux(e)
        T=rng.normal(size=(3,3))
        P=.5*(T+T.T)
        d=rng.normal(size=(3,3))
        dg=d.T@e+e.T@d
        # Cofactor is exactly quadratic. Centered difference has no truncation error.
        dE=(flux(e+d)-flux(e-d))*.5
        A=axis(e,P,-1.)
        B=axis(e,P,-1./3)
        one=float((dg*P).sum())
        H=(2*np.trace((g@P)@(g@P))-np.trace(g@P)**2)/v
        checks.append([peak(E@e-v*np.eye(3)),abs(one+(A*dE).sum()),abs(one+(B*dE).sum()),
            abs(cost(e,A)-H),abs(cost(e,B)-H),peak(np.cross(A,E).sum(0))])
        G=rng.normal(size=(3,3));p=rng.normal(size=3)
        C=E@E.T/v
        a.append(np.stack([C@G.T@M@F@p/v for F in basis],axis=1))
        z.append(np.linalg.solve(g,G.T@p))
    ans=np.array(checks).max(0)
    A=np.concatenate(a);y=np.concatenate(z)
    u,res,rank,s=np.linalg.lstsq(A[:12],y[:12],rcond=None)
    kin=sum(t*w for t,w in zip(u,basis))
    assert rank==6 and ans[2]>1 and peak(ans[[0,1,3,4,5]])<1.e-10
    hold=peak(A[12:]@u-y[12:]);principal=peak(kin@M-np.eye(3))
    bad=u.copy();bad[0]*=1.2
    assert max(hold,principal)<1e-10 and peak(A[12:]@bad-y[12:])>.01
    return dict(samples=256,errors=ans.tolist(),names=['dual','one_form','other_one_form',
         'energy','other_energy','internal_rotation'],M=M.tolist(),kinetic=kin.tolist(),
         rank=int(rank),conditioning=float(s[0]/s[-1]),other_gradients=hold,
         principal=principal,bad=peak(A[12:]@bad-y[12:]))
if __name__=='__main__':
    if Path('tangent.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('TANGENT',os.getpid(),flush=True)
    z=calibration();print('SCORE',z['errors'],z['other_gradients'],flush=True)
    save('tangent',z,('shape20.py','ringbits.py'))
