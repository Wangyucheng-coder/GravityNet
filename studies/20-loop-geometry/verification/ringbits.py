"""Construct the cyclic geometry register from closed two-path loops and physical swaps."""
from fd import *
from itertools import product,combinations
def diamond():
    digits=list(product((0,1),repeat=4));m=len(digits)
    penalty=[(a-b)**2+(c-d)**2+(a+c-1)**2+(b+d-1)**2 for a,b,c,d in digits]
    good=np.flatnonzero(np.array(penalty)==0).tolist()
    assert good==[3,12]
    # Each path includes a fixed return. Interchanging its two arms preserves closure.
    X=np.eye(m)[:,[digits.index((c,d,a,b)) for a,b,c,d in digits]]
    J=np.zeros((m,m));J[12,3]=1
    return np.diag(penalty),X,J
def polar(J,F):
    l,s,r=np.linalg.svd(J)
    live=s>1.e-10
    partial=l[:,live]@r[live,:]
    return partial+F@(np.eye(len(J))-r[live,:].T@r[live,:])
def build(L,full=False):
    H,X,J=diamond()
    if not full:
        idx=np.ix_([3,12],[3,12])
        H,X,J=(a[idx] for a in (H,X,J))
    m=len(H);dim=m**L
    def total(h):
        return sum(np.kron(np.kron(np.eye(m**i),h),np.eye(m**(L-i-1))) for i in range(L))
    A=total(J);F=np.ones((1,1))
    for i in range(L):F=np.kron(X,F)
    S=np.zeros((dim,dim));inds=np.arange(dim);digits=np.array(np.unravel_index(inds,(m,)*L))
    for i,j in combinations(range(L),2):
        Y=digits.copy()
        Y[[i,j]]=Y[[j,i]]
        swap=np.ravel_multi_index(Y,(m,)*L)
        S[inds,inds]+=.5
        S[inds,swap]-=.5
    P=total(H)+S
    n=total(J@J.T)
    good=np.ones(dim,dtype=bool)
    if full:good=np.diag(total(H))==0
    B=np.stack([good&(np.diag(n)==i) for i in range(L+1)],-1).astype(float)
    B=B/np.sqrt((B*B).sum(0))
    U=polar(A,F)
    return P,n,B,U,A
def test(L,full):
    P,n,B,U,A=build(L,full)
    d=L+1;w=np.exp(2j*math.pi/d)
    z=w**np.diag(n)
    e=np.linalg.eigvalsh(P)
    route=np.roll(np.eye(d),1,axis=0)
    ladder=np.diag([math.sqrt((L-i)*(i+1)) for i in range(L)],-1)
    ZU=z[:,None]*U
    error=max(peak(P@B),peak(B.T@B-np.eye(d)),peak(U.T@U-np.eye(len(P))),
              peak(P@U-U@P),peak(U@B-B@route),peak(A@B-B@ladder),
              peak((ZU-w*U*z[None,:])@B))
    assert np.count_nonzero(abs(e)<1.e-10)==d and error<1.e-10
    if not full:assert abs(e[d]-L/2)<1.e-10
    wrong=peak((2*A/(L+1)-U)@B)
    return [L,full,len(P),d,float(e[d]),error,wrong,peak(ZU-w*U*z[None,:])]
if __name__=='__main__':
    if Path('ringbits.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('RINGBITS',os.getpid(),flush=True)
    rows=[]
    for size,full in ((2,True),(2,False),(4,False),(6,False),(8,False)):
        if time.perf_counter()-t0>145:raise TimeoutError()
        row=test(size,full);rows.append(row);print('R',row,flush=True)
    save('ringbits',dict(columns=['channels','uncensored','dimension','zero_space','gap','error',
             'raw_route_error','whole_space_weyl_error'],rows=rows))
