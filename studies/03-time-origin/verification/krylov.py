"""Deterministic finite-field witness for grouped control strengths.
The blocks are probed on 3 vectors. Full rank of the restriction is sufficient.
"""
from paths_core import *
from scipy.sparse import csr_matrix
from pencil import aa,bb
p=1000033
assert all(p%j for j in range(2,math.isqrt(p)+1))
def coef(tag,i):
    digest=hashlib.sha256(('gravity-time-v1/'+str(tag)+'/'+str(i)).encode('ascii')).digest()
    return 1+int.from_bytes(digest[:4],'little')%5003
def build(m,R,allow,seed,symmetric=False,reference=False):
    V,E,adj,B=legal(m,R,allow)
    dim=len(V);weights={}
    def strength(channel):
        if channel not in weights:
            if reference: weights[channel]=(aa if seed==0 else bb)[channel]
            else: weights[channel]=coef(channel,seed)
        return weights[channel]
    M=np.zeros((dim,dim),np.int64)
    for i,j,w,k in E:
        if k==-1:
            label=('c',tuple(index for index in range(m) if V[i][index]!=V[j][index]))
            if reference: label=12
        else:
            step,port=V[j][k]
            label=('s',k,step,port if not symmetric else min(port,1))
            if reference: label=k*6+port
        a,b=w.numerator,w.denominator
        r=strength(label)*pow(a+b,-1,p)%p
        M[i,i]+=a*r;M[i,j]-=a*r;M[j,j]+=b*r;M[j,i]-=b*r
    M+=np.diag(B)*strength(13 if reference else 'port')
    return csr_matrix(M%p),len(weights)
def rk(M):
    # Row selection by a pivot per tested column. Fingerprint pivot minor rows.
    A=M.copy()%p; n,m=A.shape;rowids=list(range(n));r=0
    rowlog=[];d=1
    for j in range(m):
        q=np.flatnonzero(A[r:,j])
        if len(q)==0:continue
        k=r+int(q[0])
        if k!=r:
            A[[r,k],j:]=A[[k,r],j:]
            rowids[r],rowids[k]=rowids[k],rowids[r]
        z=int(A[r,j]);d=d*z%p
        rowlog.append((rowids[r],j))
        A[r,j:]=A[r,j:]*pow(z,-1,p)%p
        if r+1<n:
            A[r+1:,j:]=(A[r+1:,j:]-A[r+1:,j,None]*A[r,j:])%p
        r+=1
    return [r,d,hashlib.sha256(repr(rowlog).encode('ascii')).hexdigest()[:16]]
def columns(A,B,W):
    n=A.shape[0]; X=W.copy();Y=(B@X)%p
    mats=[]; cycle=[]
    for j in range(n):
        mats.append(((B@X-Y)%p).ravel())
        cycle.append(X[:,0])
        X=(A@X)%p;Y=(A@Y)%p
    return np.array(mats).T,rk(np.array(cycle).T)
def test(m,R,allow,sym=False,ref=False):
    A,k=build(m,R,allow,0,sym,ref);B,_=build(m,R,allow,1,sym,ref)
    n=A.shape[0]
    assert n*p*p<2**62
    W=np.array([[coef(('v',j),i) for j in range(3)] for i in range(n)],np.int64)
    L,u=columns(A,B,W);T,v=columns(B,A,W)
    assert not ((L[:,1]+T[:,1])%p).any()
    rank=rk(np.hstack([L,T]))
    assert rank[0]<=2*n-3
    print("CASE",n,u[0],v[0],rank[0],flush=True)
    return dict(slots=m,maxsteps=R,contacts=allow,controls=k,root_symmetry=sym,ref=ref,n=n,
                cycleA=u,cycleB=v,minor=rank,proved=u[0]==v[0]==n and rank[0]==2*n-3)
def main():
    if Path("krylov.json").exists():raise FileExistsError("Use a fresh directory")
    results=[test(2,1,contacts(2),ref=True),test(2,1,[],ref=True),test(2,1,contacts(2),sym=True),
             test(2,2,contacts(2)),test(2,3,contacts(2)),test(3,1,contacts(3))]
    save('krylov',dict(p=p,labels=['rank','minor','pivot_order_id'],cases=results),files=('pencil.py',))
if __name__=="__main__":main()
