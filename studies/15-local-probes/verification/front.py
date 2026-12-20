"""Two folded three-state tracks. Verify the local moves and free graph spectrum."""
from transport import *

def legal(w):
    return w[0]!='R' and w[-1]!='L' and all(
        a+b in {'LL','LF','FR','RR'} for a,b in zip(w,w[1:]))

def folded(m,L):
    cap,S,I,E=clock(m,L)
    W=[''.join(w) for w in product("LFR",repeat=2*m) if legal(w)]
    W.sort(key=lambda w:w.index('F'))
    assert len(W)==2*m and all(w=='L'*j+'F'+'R'*(2*m-j-1) for j,w in enumerate(W))
    tracks=list(range(m))+list(reversed(range(m)))
    assert all(abs(a-b)<=1 for a,b in zip(tracks,tracks[1:]))
    nodes=[(z,w) for z in S for w in W if z[0]==0 or w[0]=='F']
    ix={v:i for i,v in enumerate(nodes)}
    def dec(z,w):
        return (z[0]-w.index('F'),)+z[1:]
    Q=[dec(z,w) for z,w in nodes]
    N=L+2*m
    assert len(set(Q))==len(nodes)==N*3**(m-1)
    cnt=[sum(w[i]=='L' for w in W) for i in range(m)]
    assert cnt==list(range(2*m-1,m-1,-1))
    assert sum(all(x=='L' for x in w[:m]) for w in W)==m
    edges=set()
    bad=0
    for a,b,i in E:
        z,q=S[a],S[b]
        for w in W:
            if (z,w) not in ix:continue
            if i==0 and w[0]!='F':
                assert (q,w) not in ix
                bad+=1
                continue
            edges.add((ix[z,w],ix[q,w],i))
    for (z,w),u in ix.items():
        for k in range(2*m-1):
            if w[k:k+2]!='FR':continue
            q=w[:k]+'LF'+w[k+2:]
            if k==0 and z[0]:
                assert (z,q) not in ix
                bad+=1
                continue
            edges.add((u,ix[z,q],-1))
    assert bad>0
    # Independent graph on abstract rows u = -(2m-1), ..., L.
    ID={v:i for i,v in enumerate(Q)}
    oracle=set()
    for a,y in enumerate(Q):
        r=y[0]
        if 1-2*m<r<=0:oracle.add((a,ID[(r-1,)+y[1:]],-1))
        for i in range(m):
            if i==0 and r<0:continue
            if y[i]==cap[i] or (i+1<m and not y[i+1]):continue
            v=list(y);v[i]+=1
            if i+1<m:v[i+1]-=1
            oracle.add((a,ID[tuple(v)],i))
    assert edges==oracle
    a,b,k=np.array(sorted(edges)).T
    j=np.arange(len(a))
    D=sp.csr_matrix((np.r_[np.ones(len(a)),-np.ones(len(a))],
                   (np.r_[j,j],np.r_[a,b])),shape=(len(j),len(Q)))
    H=(D.T@D)*.5
    assert connected_components(H,directed=False)[0]==1
    e,v=eigsh(H,k=2,which='SA',tol=1e-11,v0=np.random.default_rng(915).normal(size=len(Q)))
    res=float(np.linalg.norm(H@v-v*e))
    scale=m*(m+(L+1)**2)
    assert abs(e[0])<1.e-9 and e[1]>=1/(1024*scale) and res<1.e-8
    return [m,L,len(nodes),len(edges),bad,cnt[-1],float(e[1]),float(e[1]*scale),res]

if __name__=='__main__':
    if Path('front.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<2**31:raise MemoryError()
    print('FRONT',os.getpid(),flush=True)
    rows=[]
    for m in range(2,7):
        v=folded(m,4*m)
        print('ROW',v,flush=True)
        rows.append(v)
    save('front',dict(rows=rows,columns=['M','L','dim','edges','bad_if_unlocked',
                      'all_on','gap','scaled_gap','residual']),('transport.py',))
