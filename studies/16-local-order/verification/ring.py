"""A four-site ring sharing one finite Weyl pair, not a gravity simulation.
Each site has its own singlet check, shared by all comparisons there.
"""
from fd import *
from scipy.linalg import expm,eigh
def dag(A):return A.conj().T
def low(A):
    assert peak(A-dag(A))<1e-9
    e,v=eigh(A,subset_by_index=(0,0),driver="evr")
    r=float(np.linalg.norm(A@v-v*e))
    assert r<1.e-8
    return float(e[0]),r
def shift(whole,site):
    if whole:
        a=np.zeros((16,16))
        for j in range(16):
            for b in (site,site+2):
                if not j&(1<<b):a[j+(1<<b),j]+=1.
        return a
    d=np.diag([math.sqrt(2)]*2,-1)
    return np.kron(d,np.eye(3)) if site==0 else np.kron(np.eye(3),d)
def operator(d,case):
    if psutil.virtual_memory().available<2**31:raise MemoryError()
    h=2*math.pi/d; beta=.7
    x=np.arange(d)*h
    F=np.exp(-1j*np.outer(x,np.arange(d)))/math.sqrt(d)
    A=np.diag(np.sin(x))
    B=dag(F)@np.diag(1-np.cos(x) if case=='turn' else np.sin(x))@F
    I=np.eye(d)
    total=2*(A+B)
    E=expm(-1j*beta*total)
    pieces=[];physical=0;unit=0;R=6
    for j,H in enumerate((A,B)):
        # The two opposite neighbors coincide. The spatial moment vanishes.
        U=expm(-1j*beta*H)
        W=U@E@dag(U)@dag(E)
        routes=[]
        for s in (1.,math.sqrt(2)):
            count=round(s/(beta*beta*h))
            routes.extend([expm(-1j*s*H),I,
                           np.linalg.matrix_power(W,count) if case!='omit' else I])
        for V in routes:
            unit=max(unit,peak(dag(V)@V-I))
            physical=physical+.5*dag(V-I)@(V-I)
        pieces.append((R*I+sum(routes))*.5)
    def build(whole=False):
        size=(16 if whole else 9)*d
        L=sum(np.kron(shift(whole,j),C) for j,C in enumerate(pieces))
        return 4*R*np.eye(size)+L+dag(L)
    p,r1=low(physical)
    H=build()
    g,r2=low(H)
    assert g<2*R and p/3-1e-8<=g<=p+1e-8 and unit<1e-9
    full=difference=None
    if d==24:
        other=build(True)
        full,r3=low(other)
        difference,r4=low(other-np.kron(np.eye(16),physical)/3)
        assert abs(full-g)<1e-8 and difference>=-1.e-9
        r1=max(r1,r3,r4)
    return [d,p,g,unit,max(r1,r2),full,difference]
if __name__=='__main__':
    if Path('ring.json').exists():raise FileExistsError('Use a fresh directory')
    print('RING',os.getpid(),flush=True)
    out={}
    for case in ('omit','keep','turn'):
        rows=[]
        for d in (24,48,96,144):
            if time.perf_counter()-t0>145:raise TimeoutError()
            v=operator(d,case);rows.append(v)
            print(case,d,'%.7g %.7g'%(v[1],v[2]),flush=True)
        out[case]=rows
    save('ring',dict(beta=.7,tests_per_site=6,series=out,columns=[
        'dimension','physical_min','joint_min','unitarity','residual','full_min','operator_margin']))
