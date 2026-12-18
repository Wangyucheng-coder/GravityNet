"""Two independent control settings for a linear commuting response.
Certificate over F_p: cyclic vectors and an independent row/column minor.
The similarity is diagonal and fixed for the whole family, including its sums.
"""
from paths_core import *
from scipy.linalg import eigh,svdvals
P=1000003
assert all(P%q for q in range(2,math.isqrt(P)+1))
aa=[13,19,31,17,11,37, 3,47,23,5,41,29, 7,2]
bb=[7,37,2,29,11,17, 23,3,19,31,5,13, 43,41]
def build(weights,connected=True):
    s,edges,adj,F=legal(2,1,contacts(2) if connected else [])
    n=len(s);m=np.zeros((n,n),np.int64);h=np.zeros((n,n))
    for a,b,r,t in edges:
        chan=12 if t<0 else 6*t+s[b][t][1]
        g=weights[chan];p,q=r.numerator,r.denominator
        z=(g*pow(p+q,-1,P))%P
        m[a,a]+=p*z;m[a,b]-=p*z;m[b,b]+=q*z;m[b,a]-=q*z
        h[a,a]+=p*g/(p+q);h[b,b]+=q*g/(p+q)
        h[a,b]=h[b,a]=-g*math.sqrt(p*q)/(p+q)
    B=np.diag(F)*weights[-1]
    return (m+B)%P,h+B
def pivots(A):
    a=A.copy()%P
    n,m=a.shape; perm=list(range(n)); rows=[];cols=[];prod=1;r=0
    for j in range(m):
        nz=np.flatnonzero(a[r:,j])
        if len(nz)==0:continue
        i=r+int(nz[0])
        if i!=r:
            a[[i,r]]=a[[r,i]]
            perm[i],perm[r]=perm[r],perm[i]
        rows.append(perm[r]);cols.append(j)
        z=int(a[r,j]);prod=prod*z%P
        a[r,j:]=a[r,j:]*pow(z,-1,P)%P
        a[r+1:,j:]=(a[r+1:,j:]-a[r+1:,j,None]*a[r,j:])%P
        r+=1
    return r,rows,cols,prod
def powers(A):
    n=len(A);arr=[np.eye(n,dtype=np.int64)]
    for _ in range(n-1):arr.append(arr[-1]@A%P)
    return np.array(arr)
def cyclic(V):
    n=len(V)
    vector=np.arange(1,n+1,dtype=np.int64)**2+3
    a=(V@vector).T%P
    return pivots(a)[0]
def numerical(A,B):
    def ran(X,Y):
        w,v=eigh(X)
        pts=np.array([comm(Y,np.outer(q,q)).ravel() for q in v.T])
        return float(np.min(np.diff(w))),pts
    xa,u=ran(A,B);xb,v=ran(B,A)
    vals=np.sort(svdvals(np.vstack([u,v])))
    return dict(min_gaps=[xa,xb],null_at_1e_9=int(sum(vals<1.e-9)),bottom=vals[:7].tolist())
def analyse(connected,x,y,full=False):
    A,a=build(x,connected);B,b=build(y,connected);n=len(A)
    X=powers(A);Y=powers(B);ra=cyclic(X);rb=cyclic(Y)
    out=dict(n=n,cyclic=[ra,rb])
    if ra==rb==n:
        # Kernel consists of polynomials U(A), V(B) obeying [B,U]+[A,V]=0.
        M=np.concatenate([B@X-X@B,A@Y-Y@A]).reshape(2*n,n*n).T%P
        rank,I,J,prod=pivots(M)
        sub=M[np.ix_(I,J)]
        rr,_,_,dd=pivots(sub);assert rr==rank and dd!=0 and prod==dd
        out.update(rank=rank,kernel_upper=2*n-rank,minor=dd,numeric=numerical(a,b))
        if full:out.update(rows=I,cols=J)
        assert not M[:,0].any() and not M[:,n].any() and not ((M[:,1]+M[:,n+1])%P).any()
    return out
def main():
    if Path("pencil.json").exists():raise FileExistsError("Already saved")
    test=analyse(True,aa,bb,True)
    print("MAIN",test.get("cyclic"),test.get("rank"),flush=True)
    disconnected=analyse(False,aa,bb)
    same=analyse(True,[1]*14,[2]*12+[3,7])
    other=analyse(True,[5,17,19,3,2,13,23,37,7,11,29,31,43,41],
                  [37,5,13,3,31,11,17,7,2,29,19,23,41,43])
    save("pencil",dict(prime=P,A=aa,B=bb,connected=test,separated=disconnected,
        symmetric_control=same,second=other))
if __name__=="__main__":main()
