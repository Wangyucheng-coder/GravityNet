"""Two exchange cells. No projected state, fitted lapse or reduced matrix in the couplings."""
from exchange import *
from functools import lru_cache

def rays(b,t,raw=False):
    # Separate local transition vectors, squared amplitude ratios b and (b,t).
    a=np.array([1.,math.sqrt(b)])
    m=np.array([1.,math.sqrt(b),math.sqrt(t)])
    if not raw:a=a/norm(a);m=m/norm(m)
    return a,m

def emit(d,r,step):
    e=np.zeros((d,d))
    e[r,(r+step)%d]=1.
    return e

@lru_cache(None)
def blocks(d,step):
    assert step%d
    E=[emit(d,r,step) for r in range(d)]
    return np.array([[sum(embed(d,{i:x,j:y.T}).toarray()
                       for i,j in itertools.permutations(range(d),2)) for y in E] for x in E])

@lru_cache(None)
def bonds(step):
    L=blocks(2,1);M=blocks(3,step)
    return np.einsum('abij,mnkl->ambnikjl',L,M).reshape(6,6,108,108)

def tags(b,t,tag=0,replace=False,raw=False):
    x,y=rays(b,t,raw)
    a,m=np.indices((2,3)).reshape(2,6)
    o=a if replace else np.where(m==2,a,m==1)
    n=(m!=0).astype(int)
    phases=(-1.)**(((tag+1)*a+tag*(m==2))%2)
    return (1-2*o)*x[a]*y[m]*phases,(1-2*n)*x[a]*y[m]*phases

def channel(u,w,tag=0):
    C=np.einsum('a,b,abij->ij',u,w,bonds(1+tag%2),optimize=True)
    return (C+C.T)/2

def fast():
    return k(exchange(2).toarray(),np.eye(27))+k(np.eye(4),exchange(3).toarray())

def model(configs,J,g,eps):
    H=J*k(fast(),np.eye(16))+k(np.eye(108),k(eps*X,np.eye(8)))
    for tag,(w,A,B) in enumerate(matter(g)):
        for s,c in enumerate(configs):
            K=channel(*tags(*c,tag),tag)
            H+=k(K,k(np.diag([1-s,s]),w*A@B))
    return H

def geometry(configs,split):
    # The two hopping amplitudes straddle X (split) or act on its same side.
    T,V=np.array([tags(*c) for c in configs]).transpose(1,0,2)
    raw=np.zeros((216,216))
    for a in range(6):
        for b in range(6):
            A=np.diag(T[:,a]);B=np.diag(V[:,b])
            raw+=k(bonds(1)[a,b],(A@X@B if split else A@B@X))
    return (raw+raw.T)/2

def readout(d,a):
    # Local instrument with every cyclic port kept, including the zero shift.
    K=np.array([sum(a[j]*emit(d,j,s) for j in range(d)) for s in range(d)])
    assert norm(sum(z.T@z for z in K)-np.eye(d))<1.e-12
    state=anti(d).reshape(d,-1)
    r=state@state.T
    out=sum(z@r@z.T for z in K)
    assert norm(out-np.diag(a*a))<1.e-12
    return out.diagonal()

def check():
    # Assemble the Hamiltonian without any test vector or analytic rate.
    c0=(0.,0.);c1=(.5,1.5)
    g=.22;eps=.37;J=100.
    H=model([c0,c1],J,g,eps)
    assert np.all(H==H.T) and H.shape==(1728,1728)
    eig=eigh(H,eigvals_only=True)
    omega=k(anti(2).ravel(),anti(3).ravel())
    assert norm(fast()@omega)<1.e-12
    M=bare(matter(g))
    ref=k(np.diag([1.,1/3]),M)+k(eps*X,np.eye(8))
    U=k(omega[:,None],np.eye(16))
    residual=norm(H@U-U@ref,2)
    err=max(abs(eig[:16]-eigh(ref,eigvals_only=True)))
    lower=J-2*(12*sum(abs(w) for w,_,_ in matter(g))+eps)
    assert err<1.e-9 and residual<1.e-10 and eig[16]-eig[15]>=lower>0
    rows=[]
    for b,t in [c0,c1,(1.,1.),(1/3,1/4),(.21,.64),(.88,1.92),(0.,1.),(0.,3.)]:
        x,y=rays(b,t)
        p=k(readout(2,x),readout(3,y))
        pred=1-2*t/((1+b)*(1+b+t))
        defects=[];G=np.zeros((8,8))
        for tag,(w,A,B) in enumerate(matter(g)):
            u,v=tags(b,t,tag)
            D=channel(u,v,tag)
            defects.append(norm(D@omega-pred*omega))
            G+=float(omega@D@omega)*w*(A@B)
        gap=np.diff(eigh(G,eigvals_only=True))[3]
        assert max(defects)<1.e-10 and norm(p-np.kron([1,b],[1,b,t])/((1+b)*(1+b+t)))<1.e-10
        assert abs(gap-abs(pred)*(math.sqrt(1+8*g*g)-1))<1.e-10
        rows.append([b,t,pred,float(max(defects)),float(gap)])
    def rate(**kwargs):
        return float(omega@channel(*tags(*c1,**kwargs))@omega)
    wrong=rate(replace=True);raw=rate(raw=True)
    assert abs(wrong+1/9)<1.e-10 and abs(raw-1.5)<1.e-10
    no=eigh(rate()*bare(matter(g,True)),eigvals_only=True)
    assert abs(no[4]-no[3])<1.e-10
    P=k(omega[:,None],np.eye(2))
    cfg=[(0.,.5),c1]
    vals=[]
    for split,target in [(True,2/(3*math.sqrt(3))-1/3),(False,1/3)]:
        h=geometry(cfg,split)
        e=norm(h@P-P@(target*X))
        assert e<1.e-10
        vals.append([float((P.T@h@P)[0,1]),float(e)])
    return dict(full=[len(H),float(residual),float(err),float(eig[16]-eig[15]),lower],
        columns=['b','t','N','max_invariance_error','gap'],runs=rows,
        independent_old=wrong,unnormalized=raw,cancellation_gap=float(no[4]-no[3]),
        same_rate_ordering=vals)

if __name__=='__main__':
    if Path('ports.json').exists():raise FileExistsError('Use a fresh directory')
    print('PORTS',os.getpid(),flush=True)
    save('ports',check(),('exchange.py',))
