"""Infer the shape, area conductance and triple volume from finite signed path probes."""
from ringbits import *
from scipy.linalg import hadamard
pairs=((0,1),(0,2),(1,2))
def rows(L,c):
    I=np.eye(3);G=[]
    for j in range(3):
        G.extend([I[j]]*(L//2+c[j]))
        G.extend([I[j]*0]*(L-c[j]))
    for n,(i,j) in enumerate(pairs):
        G.extend([(I[i]+I[j])/math.sqrt(2)]*c[3+n])
        G.extend([(I[i]-I[j])/math.sqrt(2)]*(L-c[3+n]))
    return np.array(G)/math.sqrt(2*L)
def observed(U,t):
    def response(x):return -np.expm1(2*np.log(np.cos(t*(U@x))).sum())/(t*t)
    I=np.eye(3)
    g=np.diag([response(x) for x in I])
    for i,j in pairs:
        g[i,j]=g[j,i]=.5*(response(I[i]+I[j])-g[i,i]-g[j,j])
    return g
def run():
    L=2
    v=rows(L,[0]*6)
    J=np.array(list(combinations(range(len(v)),2)))
    K=np.array(list(combinations(range(len(v)),3)))
    H=hadamard(1<<(len(v)-1).bit_length())[:,:len(v)]
    rng=np.random.default_rng(693)
    error=np.zeros(7);minimum=10;maximum=0;volume=[10.,0.]
    counts=0;unique=set()
    for c in product(range(L+1),repeat=6):
        U=rows(L,c)
        G=U.T@U;X=H@U
        g=np.diag(.75+np.array(c[:3])/(2.*L))
        for i,(u,v) in enumerate(pairs):g[u,v]=g[v,u]=(c[i+3]-L/2)/(2*L)
        unique.add(tuple(np.round(g,8).flatten()))
        area=np.cross(U[J[:,0]],U[J[:,1]])
        triple=np.linalg.det(U[K])
        vol=np.sqrt(triple@triple)
        eig=np.linalg.eigvalsh(G)
        minimum=min(minimum,eig[0]);maximum=max(maximum,eig[-1])
        volume=[min(volume[0],vol),max(volume[1],vol)]
        b=rng.normal(size=3)
        flux=np.linalg.lstsq(U.T,b,rcond=None)[0]
        collapsed=np.outer(U.sum(0),U.sum(0))
        assert np.linalg.matrix_rank(collapsed)<=1
        # Compare the multi-path Gram matrix, explicit pairs/triples and least work.
        err=[peak(G-g),peak(X.T@X/len(X)-G),abs(vol**2-np.linalg.det(g)),
          peak(area.T@area/vol-vol*np.linalg.inv(g)),
          abs(vol*(flux@flux)-b@(area.T@area)@b/vol),
          peak(U.T@flux-b),peak((4*observed(U,.005)-observed(U,.01))/3-G)]
        error=np.maximum(error,err);counts+=1
    assert counts==len(unique)==729 and max(error[:6])<1.e-11 and error[-1]<1.e-8
    assert minimum>.24999 and maximum<1.75001
    return dict(configurations=counts,states=len(unique),error=error.tolist(),
       names=['gram','orthogonal_signs','triple_square','area_inverse','least_work','constraint',
          'phase_extrapolation'],eigen=[float(minimum),float(maximum)],volume=list(map(float,volume)))
def sample():
    z=[]
    for L in (2,4,8,16,32):
        c=[3*L//4,L//2,L//4,3*L//4,L//4,L//2]
        U=rows(L,c);g=U.T@U
        z.append([L,[peak(observed(U,t)-g) for t in (.2,.1,.05,.025,.0125)],g.tolist()])
    return z
if __name__=='__main__':
    if Path('shape20.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('RODS',os.getpid(),flush=True)
    a=run();print(a['eigen'],a['error'],flush=True)
    save('shape20',dict(all_two=a,tests=sample(),pulses=[.2,.1,.05,.025,.0125]),('ringbits.py',))
