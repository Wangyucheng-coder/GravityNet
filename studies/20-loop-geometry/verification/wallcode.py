"""Alternative normalized occupation shifts using a local chain of closed loops."""
from fd import *
from scipy import sparse as sp
from itertools import product
def sequence(L):
    def count_bad(v):return sum(a==0 and b==1 for a,b in zip(v,v[1:]))
    words=list(product((0,1),repeat=L));idx={v:i for i,v in enumerate(words)}
    allowed={(1,)*i+(0,)*(L-i):i for i in range(L+1)}
    assert all((v in allowed)==(not count_bad(v)) for v in words)
    move=[];rawbad=0
    for v in words:
        w=(1,)+v+(0,)
        for j in range(L):
            if v[j]:continue
            dst=v[:j]+(1,)+v[j+1:]
            if v in allowed and dst not in allowed:rawbad+=1
            if w[j:j+3]!=(1,0,0):continue
            assert count_bad(v)==count_bad(dst)
            assert (v in allowed)==(dst in allowed)
            assert sum(dst)-sum(v)==1
            move.append((idx[dst],idx[v]))
    I,J=zip(*move)
    S=sp.csr_matrix((np.ones(len(I)),(I,J)),shape=(2**L,2**L))
    mask=[idx[v] for v in allowed]
    A=S[mask,:][:,mask].toarray()
    assert np.array_equal(A,np.eye(L+1,k=-1))
    assert rawbad==L*(L-1)//2
    return [L,len(words),len(allowed),len(move),rawbad]
def momentum(A,k):
    D=(A.T-A)/(2j)
    Y=D.copy()
    out=D.copy()
    for j in range(1,k+1):
        Y=Y@D@D
        out+=math.comb(2*j,j)/(4**j*(2*j+1))*Y
    return out
def chart(L,r):
    d=L+1
    openA=np.eye(d,k=-1);U=np.roll(np.eye(d),1,axis=0)
    x=np.arange(d)/L
    # Smooth profile, supported well inside the seam.
    h=np.clip((np.minimum(x,1-x)-.125)/.125,1e-7,1-1e-7)
    a=np.exp(-1/h);b=np.exp(-1/(1-h));f=a/(a+b)
    P=momentum(openA,r);Q=momentum(U,r)
    err=peak(f[:,None]*(P-Q)*f[None,:])
    assert err<1.e-14
    return [L,r,peak(P-Q),err,peak(P-P.conj().T)]
if __name__=='__main__':
    if Path('wallcode.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('WALLCODE',os.getpid(),flush=True)
    rows=[sequence(L) for L in (2,4,6,8,10,12,14)]
    a=[chart(L,r) for L,r in [(32,1),(64,2),(96,4),(160,8)]]
    print(rows[-1],a[-1],flush=True)
    save('wallcode',dict(words=rows,columns=['L','words','allowed','edges','raw_leaks'],
           angle=a,angle_columns=['L','order','unguarded_difference','guarded_difference','hermiticity']))
