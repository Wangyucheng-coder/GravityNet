"""Exact finite paths for a root counter and three-state edges.
Only the scalar gaps are numerical. The coding and counting checks are integer.
"""
from fd import *
from itertools import product
from collections import Counter
from scipy import sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.sparse.csgraph import connected_components

def clock(m,L):
    cap=(L,)+(2,)*(m-1)
    nodes=list(product(*(range(c+1) for c in cap)))
    index={q:j for j,q in enumerate(nodes)}
    moves=[]
    for j,z in enumerate(nodes):
        for i in range(m):
            if z[i]==cap[i] or (i+1<m and z[i+1]==0):continue
            q=list(z);q[i]+=1
            if i+1<m:q[i+1]-=1
            moves.append((j,index[tuple(q)],i))
    return cap,nodes,index,moves
def heights(z):
    return tuple(np.cumsum([z[0]]+[q-1 for q in z[1:]]).tolist())

def test(m,L):
    cap,nodes,idx,moves=clock(m,L)
    vertices=len(nodes)
    edge={(i,k):j for i,j,k in moves}
    for a,b,k in moves:
        q=list(heights(nodes[a]));q[k]+=1
        assert tuple(q)==heights(nodes[b])
    load=Counter();root=Counter();count=0;maximum=0
    for initial in nodes:
        for i in range(m):
            if initial[i]==cap[i]:continue
            count+=1
            j=i;now=initial;steps=0
            while j<m:
                k=j+1
                while k<m and now[k]==0:k+=1
                for r in range(k,j,-1):
                    # Current directed transition and the triple (i,j,k) decode
                    # its initial configuration, with position m the reservoir.
                    recover=list(now)
                    for loc,value in ((i,-1),(j,1),(r,-1),(k,1)):
                        if loc<m:recover[loc]+=value
                    assert tuple(recover)==initial
                    key=(idx[now],r-1)
                    load[key]+=1
                    if i==0:root[key]+=1
                    now=nodes[edge[key]];steps+=1
                j=k
            final=list(initial);final[i]+=1
            assert now==tuple(final) and steps==m-i
            maximum=max(maximum,steps)
    assert max(load.values())<=m**3 and max(root.values())<=m*m
    # Free propagation with identity pulses, unweighted half-Laplacian.
    ix=np.arange(len(moves));a,b,k=np.array(moves).T
    B=sp.csr_matrix((np.r_[np.ones(len(ix)),-np.ones(len(ix))],
                   (np.r_[ix,ix],np.r_[a,b])),shape=(len(ix),vertices))
    H=(B.T@B)*.5
    assert connected_components(H,directed=False)[0]==1
    lower=(1-math.cos(math.pi/(L+1)))/m**4
    e,v=eigsh(H,k=2,which='SA',tol=1.e-11,v0=np.random.default_rng(7214).normal(size=vertices))
    res=float(np.linalg.norm(H@v-v*e))
    assert abs(e[0])<1.e-9 and e[1]>=lower-1.e-10 and res<1.e-8
    return [m,L,vertices,len(moves),count,maximum,max(load.values()),max(root.values()),
            float(e[1]),float(lower),res]
if __name__=='__main__':
    if Path('transport.json').exists():raise FileExistsError('Fresh folder required')
    if psutil.virtual_memory().available<2*2**30:raise MemoryError()
    print("TRANSPORT",os.getpid(),flush=True)
    out=[]
    for m,L in [(3,2),(4,4),(5,4),(6,4),(7,4),(8,4),(4,8),(4,16),(5,10)]:
        r=test(m,L);out.append(r)
        print(m,L,r[2],r[6],r[8],flush=True)
    save('transport',dict(columns=['M','L','configurations','moves','virtual_paths','longest',
             'load','root_load','gap','lower','eig_residual'],rows=out))
