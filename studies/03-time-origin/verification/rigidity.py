"""A rank certificate for the allowed single-move Hermitian commutant.
All wedge equations use rational ratios Q_uv/H_uv, so a full-rank minor
modulo a prime certifies the same lower bound in characteristic zero.
"""
from paths_core import *
from scipy import sparse
from scipy.linalg import svdvals
p=1000003
assert all(p%i for i in range(2,math.isqrt(p)+1))
class FieldRank:
    def __init__(self): self.r={}
    def put(self,items):
        y={}
        for i,v in items:y[i]=(y.get(i,0)+v)%p
        y={i:v for i,v in y.items() if v}
        while y:
            pivot=max(y)
            z=y[pivot]
            if pivot not in self.r:
                inv=pow(z,-1,p);self.r[pivot]={j:a*inv%p for j,a in y.items()}
                return
            for j,a in self.r[pivot].items():
                v=(y.get(j,0)-z*a)%p
                if v:y[j]=v
                else:y.pop(j,None)
def certify(m,R,pairs,components):
    st,E,A,d=legal(m,R,pairs);n=len(st);b=len(E)
    # Similarity by sqrt of stationary weights. h_ij/h_ji is r.
    adj=[[] for _ in st]
    for e,(i,j,w,_) in enumerate(E):
        g=pow(int(w.denominator+w.numerator),-1,p)
        adj[i].append((j,e,w.numerator*g%p,1))
        adj[j].append((i,e,w.denominator*g%p,-1))
    real=FieldRank();imag=FieldRank();pairs2=[]
    counts=[0,0]
    def add(row):
        real.put([(e,u) for e,u,s in row])
        imag.put([(e,u*s) for e,u,s in row])
    for i,neighbors in enumerate(adj):
        r={}
        for j,e,h,s in neighbors:
            for k,f,t,l in adj[j]:
                if k<=i:continue
                z=h*t%p
                r.setdefault(k,[]).extend(((e,z,s),(f,-z,l)))
        for row in r.values():
            if len(row)==2:counts[0]+=1;add(row)
            else:
                assert len(row)==4
                counts[1]+=1;pairs2.append(row)
    for row in pairs2:add(row)
    nr=b-len(real.r);ni=b-len(imag.r)
    print('CERT',m,R,n,b,nr,ni,flush=True)
    assert nr==components and ni==0
    # R_K: the H for each disconnected group is an independent commuting solution.
    # A remaining diagonal commuting with graph-connected H is constant.
    return dict(slots=m,R=R,links=pairs,vertices=n,edges=b,wedge_counts=counts,
                allowed_dimension=n+2*b,real_wedge_rank=b-nr,imag_wedge_rank=b-ni,
                exact_commutant_dimension=1+nr)
def dense(H,order=1):
    """Independent unweighted Frobenius method, retaining all diagonals."""
    n=len(H);M=bandmask(H,order)
    rows=[]
    for i,j in zip(*np.nonzero(np.triu(M))):
        X=np.zeros_like(H)
        X[i,j]=X[j,i]=1/math.sqrt(1+(i!=j))
        rows.append(comm(H,X).ravel())
    R=svdvals(np.array(rows))
    rows=[]
    for i,j in zip(*np.nonzero(np.triu(M,1))):
        X=np.zeros_like(H)
        X[i,j]=1/math.sqrt(2);X[j,i]=-X[i,j]
        rows.append(comm(H,X).ravel())
    A=svdvals(np.array(rows))
    J=np.sort(np.r_[R,A])
    k=int(np.count_nonzero(J<1e-10))
    return [len(J),k,float(J[k-1]),float(J[k])]
def main():
    if Path("rigidity.json").exists():raise FileExistsError("Choose a fresh folder")
    case=[(2,1,[],2),(2,1,contacts(2),1),(2,2,contacts(2),1),(2,3,contacts(2),1),
          (3,1,[(0,1)],2),(3,1,contacts(3),1),
          (4,1,[(0,1),(2,3)],2),(4,1,contacts(4),1)]
    certs=[certify(*k) for k in case]
    check=[]
    for links in ([],contacts(2)):
        H,psi,B=matrices(legal(2,1,links))
        s=dense(H)
        assert s[1]==(2 if links else 3)
        check.append(s)
    s2=dense(H,2)
    Q=H+.13*H@H
    assert s2[1]>=3 and projective_fit(H,Q)[2]>.01 and np.linalg.norm(comm(H,Q))<1e-10
    out=dict(prime=p,ranks=certs,dense=check,twohop=s2,
             beyond_support=dict(comm_norm=float(np.linalg.norm(comm(H,Q))),relative_nonaffinity=projective_fit(H,Q)[2]),
             bare_B_comm_norm=float(np.linalg.norm(comm(H,B))))
    save("rigidity",out)
if __name__=="__main__":main()
