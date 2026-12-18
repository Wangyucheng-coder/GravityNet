"""Autonomous history constraint with one signed endpoint counter and a chain
of single-bit differences. Matrix elements use local gates, not a redshifted H.
"""
from paths_core import *
from scipy.linalg import expm,eigh
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
X=np.array([[0.,1.],[1.,0.]])
Y=np.array([[0.,-1j],[1j,0.]])
Z=np.diag([1.,-1.]);I=np.eye(2)
def network():
    st,E,adj,count=data=legal(2,1)
    H,psi,B=matrices(data)
    h=np.zeros((3,len(st),len(st)))
    for i,j,r,t in E:
        r=float(r); k={0:0,-1:1,1:2}[t]
        h[k,i,i]+=r/(1+r);h[k,j,j]+=1/(1+r)
        h[k,i,j]=h[k,j,i]=-math.sqrt(r)/(1+r)
    for j,s in enumerate(st):
        h[0,j,j]+=s[0][1]>0; h[2,j,j]+=s[1][1]>0
    assert np.max(abs(H-sum(h)))<1.e-12
    assert np.linalg.norm(comm(h[0],h[2]))<1.e-12 and np.linalg.norm(comm(h[1],h[2]))>0
    return h
def toy():
    return np.array([.71*np.kron(X,I),.83*np.kron(Z,Z),1.09*np.kron(I,Y)])
def law(j,r,M,p,K):
    if K is None:
        return math.comb(j,r)*p**r*(1-p)**(j-r)
    if r>K or j-r>M-K:return 0.
    return math.comb(K,r)*math.comb(M-K,j-r)/math.comb(M,j)
def graph(M,b,p,K=None):
    # n_1=2r-j. d_i=n_i-n_(i+1). Each edge is included in only one direction.
    nodes=[];probs=[]
    for j in range(M+1):
        for r in range(j+1):
            mu=law(j,r,M,p,K)
            if mu<=0:continue
            for d in itertools.product((0,1),repeat=b):
                nodes.append((j,r,d));probs.append(mu/(M+1)/2**b)
    idx={x:i for i,x in enumerate(nodes)}; edges=[]
    for i,(j,r,d) in enumerate(nodes):
        if j<M:
            inc=1-d[0];sig=2*inc-1
            f=p if K is None else (K-r)/(M-j)
            a=f if inc else 1-f
            if a>0:
                z=(j+1,r+inc,(inc,)+d[1:]); back=(r+1 if inc else j-r+1)/(j+1)
                edges.append((i,idx[z],0,sig,a,back))
        for k in range(1,b):
            if d[k-1]==1 and d[k]==0:
                z=(j,r,d[:k-1]+(0,1)+d[k+1:])
                edges.append((i,idx[z],k,1,1.,1.))
        if d[-1]==1:
            z=(j,r,d[:-1]+(0,))
            edges.append((i,idx[z],b,1,1.,1.))
    probs=np.array(probs)
    assert abs(sum(probs)-1)<2.e-11
    return nodes,edges,probs
def laplacian(n,edges):
    a=[];b=[];x=[]
    for i,j,k,s,u,v in edges:
        a.extend((i,j,i,j));b.extend((i,j,j,i))
        x.extend((u,v,-math.sqrt(u*v),-math.sqrt(u*v)))
    return coo_matrix((x,(a,b)),shape=(n,n)).tocsr()
def gates(h,d):
    gs=[expm(-1j*d*x) for x in h]
    u=np.eye(len(gs[0]),dtype=complex)
    for g in gs:u=g@u
    return gs,u
def pathunit(node,G,U):
    j,r,d=node
    h=2*r-j-np.cumsum((0,)+d)
    W=np.linalg.matrix_power(U,int(h[-1]))
    for level in range(int(h[-1])+1,int(h[0])+1):
        for k,v in enumerate(h):
            if v>=level:W=G[k]@W
    return W
def check_matrix(h,M,p,K=None,dense=False):
    nodes,edges,pi=graph(M,len(h)-1,p,K)
    g,U=gates(h,.17); dim=len(h[0]);n=len(nodes)
    W=[pathunit(node,g,U) for node in nodes]
    L=laplacian(n,edges)
    assert np.linalg.norm(L@np.sqrt(pi))<1.e-10
    gap=float(eigh(L.toarray(),eigvals_only=True)[1])
    worst=bad=0.
    if dense: H=np.zeros((n*dim,n*dim),complex)
    for i,j,k,s,u,v in edges:
        G=g[k] if s>0 else g[k].conj().T
        assert abs(u*pi[i]-v*pi[j])<1e-13
        worst=max(worst,np.linalg.norm(W[j]-G@W[i]))
        if s<0: bad=max(bad,np.linalg.norm(W[j]-g[k]@W[i]))
        if dense:
            a=slice(i*dim,(i+1)*dim);b=slice(j*dim,(j+1)*dim)
            H[a,a]+=u*np.eye(dim);H[b,b]+=v*np.eye(dim)
            H[b,a]-=math.sqrt(u*v)*G; H[a,b]-=math.sqrt(u*v)*G.conj().T
    assert worst<1.e-10 and bad>.02
    inv=dict(matter=dim,max_count=M,quota=K,vertices=n,edges=len(edges),gap=gap,
             largest_cycle_error=float(worst),wrong_reverse=float(bad))
    if dense:
        full=eigh(H,eigvals_only=True)
        err=max(abs(full-np.repeat(eigh(L.toarray(),eigvals_only=True),dim)))
        assert err<1.e-9 and int(sum(abs(full)<1.e-10))==dim
        inv.update(dense_spectral_error=float(err),zero_modes=dim)
    return inv
def spectral(b,M,p,K=None):
    nodes,edges,pi=graph(M,b,p,K)
    L=laplacian(len(nodes),edges)
    vals,V=eigsh(L,k=3,which='SA',tol=1e-11,v0=np.random.default_rng(421).normal(size=len(nodes)))
    residual=np.linalg.norm(L@V-V*vals)
    lo=1/((1+6*M*(M+1))*b*b); hi=6/((M+1)*(M+2))
    assert residual<1.e-9 and abs(vals[0])<1.e-10 and lo<=vals[1]<=hi+1e-9
    return [b,M,K,len(nodes),lo,float(vals[1]),hi,float(residual)]

def ensemble(h,M,p,K=None):
    dt=1./M; G,U=gates(h,dt);H=sum(h);n=len(H)
    # Conditional matter state at j=M. Only a 2-bit readout is used externally.
    phi=np.arange(1,n+1,dtype=float)+1j*np.cos(np.arange(n))
    phi/=np.linalg.norm(phi)
    exact=expm(-1j*(2*p-1)*H)@phi; ref=np.outer(exact,exact.conj())
    av=np.zeros((n,n),complex); raw=av.copy()
    offsets=[pathunit((0,0,d),G,U) for d in itertools.product((0,1),repeat=2)]
    a,b,c=0.,0.,0j
    phase=1.713/M
    for r in range(M+1):
        mu=law(M,r,M,p,K)
        if not mu:continue
        k=2*r-M; a+=mu*k; b+=mu*k*k
        c+=mu*np.exp(-1j*k*phase)
        vec=np.linalg.matrix_power(U,k)@phi
        mat=np.outer(vec,vec.conj());av+=mu*mat
        for w in offsets:raw+=mu*w@mat@w.conj().T/len(offsets)
    assert abs(a-M*(2*p-1))<1.e-9
    pred=(math.cos(phase)-1j*(2*p-1)*math.sin(phase))**M if K is None else np.exp(-1j*(2*K-M)*phase)
    assert abs(c-pred)<1.e-10
    td=lambda A:float(sum(abs(np.linalg.eigvalsh(A-ref)))/2)
    return [M,K,float(a/M),max(0.,float(b-a*a))/M**2,float(abs(c)),td(av),td(raw)]
def decohere():
    n=.4;d=.04;tau=50.
    out=[]
    for w in (.2,1.,3.,7.):
        point=(math.cos(w*d)-1j*n*math.sin(w*d))
        out.append([w,float(-np.angle(point)/(w*d)),float(abs(point)**round(tau/d))])
    return out
def main():
    if Path('history.json').exists():raise FileExistsError('Already complete')
    net=network(); test=toy()
    print("HISTORY",os.getpid(),flush=True)
    matrices0=[check_matrix(test,4,.75,None,True),check_matrix(test,4,.75,3,True),
               check_matrix(net,6,.75),check_matrix(net,8,.75,6)]
    gaps=[spectral(b,M,.7,k) for b in (2,4) for M in (5,10,20,40)
          for k in (None,int(.7*M))]
    rows=[ensemble(net,M,.75,k) for M in (4,8,16,32,64,128,256)
          for k in [None,3*M//4]]
    assert rows[-1][-1]<rows[1][-1] and rows[-2][-2]<rows[0][-2]
    save('history',dict(transport=matrices0,
        gap_columns=['bits','M','fixed_plus','vertices','lower','gap','upper','residual'],gaps=gaps,
        columns=['M','fixed_plus','mean','variance','visibility','aligned_trace_distance','cut_unread_trace_distance'],
        fixed_time=rows,phase_example=decohere()))
if __name__=="__main__":main()
