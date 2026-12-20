"""All cuts of a finite clock path, exact reachability and local transport tests."""
from fd import *
from scipy import sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.sparse.csgraph import connected_components
def words(N,H):
    def visit(z):
        if len(z)==N+1:
            yield z;return
        for u in (z[-1]-1,z[-1]+1):
            if 0<=u<=min(H,N-len(z)):yield from visit(z+(u,))
    return sorted(visit((0,)),key=sum)
def enumeration(N,H):
    W=words(N,H);ix={z:i for i,z in enumerate(W)}
    dim=len(W)
    assert W[0]==tuple(i%2 for i in range(N+1))
    start=H;end=N-H;m=1+end-start
    assert H%2==0 and N%2==0 and m>=3
    T0=1.;step=.12
    M=np.zeros((dim,m,m));L=np.zeros((dim,m,m,m));seen=np.zeros(dim,bool)
    M[0]=np.eye(m);seen[0]=True
    outer=lambda f:np.outer(f,f)
    for j in range(1,m):
        L[0,j]=L[0,j-1]+(-1)**(j+1)*(T0+.5*step)/step*outer(M[0,j]-M[0,j-1])
    errs=np.zeros(4);bad=0.;a=[];b=[]
    for u,z in enumerate(W):
        assert seen[u]
        for x in range(1,N):
            if z[x]+2>H or not z[x-1]==z[x+1]==z[x]+1:continue
            v=ix[z[:x]+(z[x]+2,)+z[x+1:]]
            a.append(u);b.append(v)
            F=M[u].copy();G=L[u].copy()
            if start<=x<=end:
                j=x-start
                l=abs(j-1);k=j+1 if j+1<m else j-1
                e=T0+(z[x]+.5)*step;f=e+step;r=e/f
                A=F[j].copy();B=F[l].copy();C=F[k].copy()
                F[j]=(1+r)/2*(B+C)-r*A
                D=F[j]
                def inc(y,b):return (e*outer(y-A)+f*outer(b-y))/step
                errs[0]=max(errs[0],peak(inc(B,D)-inc(C,D)))
                bad=max(bad,peak(inc(B,B+C-A)-inc(C,B+C-A)))
                G[j]+=inc(B,D)
            if not seen[v]:
                M[v]=F;L[v]=G;seen[v]=True
            else:
                errs[1]=max(errs[1],peak(M[v]-F))
                errs[2]=max(errs[2],peak(L[v]-G))
    # Every possible cut at fixed local time reads the same operator.
    heights=np.array(W)
    for j in range(m):
        for k in range(j%2,H+1,2):
            ok=heights[:,start+j]==k
            assert ok.any()
            errs[3]=max(errs[3],float(np.ptp(M[ok,j],axis=0).max()),float(np.ptp(L[ok,j],axis=0).max()))
    assert max(errs)<1.e-8 and bad>.01
    n=len(a)
    D=sp.csr_matrix((np.r_[np.ones(n),-np.ones(n)],
                 (np.tile(np.arange(n),2),np.r_[a,b])),shape=(n,dim))
    Lap=(D.T@D)*.5
    assert connected_components(Lap,directed=False)[0]==1
    e,r=eigsh(Lap,k=2,which='SA',v0=np.random.default_rng(211).normal(size=dim),tol=1.e-11)
    lower=1-math.cos(math.pi/N)
    residual=float(np.linalg.norm(Lap@r-r*e))
    assert abs(e[0])<1.e-9 and e[1]>lower-1e-10 and residual<1.e-8
    return [N,H,m,dim,n,float(e[1]),lower,residual,*errs.tolist(),bad]
def transfer(H):
    # Real matrix powers rescaled by the maximal eigenvalue. No enumeration of paths.
    pad=2*math.ceil((H+2)**2*math.log(H+2)/2)
    n=2*pad+H
    A=np.eye(H+1,k=1)+np.eye(H+1,k=-1)
    A/=2*math.cos(math.pi/(H+2))
    def v(k):return np.linalg.matrix_power(A,k)[0]
    root=v(n)[0];worst=1.;dif=0.
    y=np.arange(1,H+2)
    asym=4*np.sin(math.pi*y/(H+2))**2/(H+2)
    for i in range(pad,pad+H+1):
        valid=(y-1)%2==i%2
        prob=v(i)*v(n-i)/root
        assert abs(prob.sum()-1)<1.e-8
        worst=min(worst,float(prob[valid].min()))
        dif=max(dif,peak(prob[valid]/asym[valid]-1))
    assert worst>1/(H+2)**3
    return [H,pad,n,worst,worst*(H+2)**3,dif]
if __name__=='__main__':
    if Path('cutgraph.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('CUTGRAPH',os.getpid(),flush=True)
    out=[]
    for n,h in ((10,4),(12,4),(14,4),(16,6),(18,6),(20,8)):
        if time.perf_counter()-t0>205:raise TimeoutError()
        x=enumeration(n,h);out.append(x)
        print('CUT',n,h,x[3],x[4],x[5],x[-2],flush=True)
    save('cutgraph',dict(cases=out,columns=['edges_in_path','height','physical_sites','states',
          'flips','gap','bound','eig_residual','one_diamond','all_paths','all_longitudinal',
          'conditional_observables','incorrect_freezing'],
          probabilities=[transfer(h) for h in (4,8,16,32,64)],
          probability_columns=['H','padding','edges_in_path','min_prob','scaled','relative_from_limit']))
