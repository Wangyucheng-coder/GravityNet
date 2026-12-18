"""Integer nearest-neighbour pulses prepare many clocks simultaneously.
The field solver is used only after the local run or for numerical witnesses.
"""
from paths_core import *
from history import toy
from scipy.fft import dstn
from scipy.linalg import expm
from scipy.sparse import csr_matrix
from rotor import grid

def greens(L,v):
    w=1-np.cos(np.arange(1,L+1)*math.pi/(L+1))
    def tr(a):return dstn(a,type=1,norm="ortho")
    return tr(tr(v.reshape((L,L,L)))*3/(w[:,None,None]+w[None,:,None]+w[None,None,:])).ravel()
def adjmat(L):
    pairs=[(i,j) for i,ne in enumerate(grid(L)) for j in ne if j>=0]
    rows,cols=zip(*pairs)
    return csr_matrix((np.ones(len(rows),dtype=np.int64),(rows,cols)),shape=(L**3,L**3))
def update(A,a,M,select):
    # Synchronous local rounds. a is six times the nonnegative rational source.
    # z, residue, step, S and plus are the only persistent registers per site.
    assert a.dtype==np.int64 and max(a)<=6 and min(a)>=0
    assert M<=100000 and 4*M**3<2**63
    z=np.zeros_like(a);re=z.copy();S=z.copy();plus=z.copy()
    check=[]; signs=[];maximum=0
    for n in range(1,M+1):
        value=A@z+a+re
        z=value//6; re=value%6
        S+=z
        inc=plus*(n+S)<(n*n)
        plus+=inc
        signs.append(2*inc[select].astype(int)-1)
        if n in (1,16,64,256,1024,4096,16384):
            check.append((n,z.copy(),re.copy(),S.copy(),plus.copy()))
        maximum=max(maximum,int(z.max()))
    return check,np.array(signs),maximum

def run(L,M=16384):
    A=adjmat(L)
    k=L**3//2
    a=np.zeros(L**3,dtype=np.int64);a[k]=3
    select=[k,k+1,k+L//2]
    check,signs,zpeak=update(A,a,M,select)
    # Solve the target and bound independently.
    t=greens(L,a/6)
    R=greens(L,np.ones(L**3))
    Z=t+R
    C=greens(L,A@Z/6+1)
    p=1/(1+t); N=2*p-1
    residual=float(max(abs(t-A@t/6-a/6)))
    assert residual<1.e-10 and min(N)>0
    rows=[]
    for n,z,r,S,f in check:
        assert np.all(6*S-A@S==n*a-A@z-r)
        assert np.min(f-n*p)>-1.e-8 and np.max(f-n*p-C-1)<1.e-8
        assert np.all(signs[:n].sum(axis=0)==(2*f-n)[select])
        rows.append([n,float(max(abs(2*f/n-1-N))),float(max(abs(z))),float(max(n*t-S))])
    # Full prefix check redone using the local recurrence, not a second scale search.
    # Every inequality is also proved in the manuscript.
    z=np.zeros_like(a);r=z.copy();S=z.copy();f=z.copy()
    excess=-1.;minimum=1.;peak=0.
    for n in range(1,M+1):
        x=A@z+a+r
        z,r=divmod(x,6);S+=z
        f+=np.less(f*(n+S),n*n)
        delta=f-n*p
        excess=max(excess,float(np.max(delta-C-1)))
        minimum=min(minimum,float(np.min(delta)))
        peak=max(peak,float(np.max(delta)))
    assert minimum>-1e-8 and excess<1e-8
    return (dict(L=L,residual=residual,zpeak=zpeak,max_delay=float(R.max()),
                 rigorous_constant=float(max(C+1)*2),observed=peak*2,
                 min_excess=minimum,profile=N[select].tolist(),last_rates=(signs.mean(axis=0)).tolist(),scale=rows),signs,N[select])
def ordered(signs,N):
    h=toy()
    norm=lambda a:float(np.linalg.norm(a,2))
    T=sum(v*x for v,x in zip(N,h))
    goal=expm(-1j*T)
    out=[]
    for m in [16,64,256,1024,4096,16384]:
        local=[{s:expm(-1j*s*a/m) for s in (1,-1)} for a in h]
        U=np.eye(len(T),dtype=complex)
        # Compare at common boundary report after m rounds.
        for tag in signs[:m]:
            for i,s in enumerate(tag):U=local[i][s]@U
        e=np.max(abs(np.cumsum(signs[:m],axis=0)-np.arange(1,m+1)[:,None]*N),axis=0)
        B=sum(norm(a)*r for a,r in zip(h,e))*(1+sum(norm(a) for a in h)+norm(T))
        B+=sum(norm(comm(h[i],h[j]))/2 for i,j in itertools.combinations(range(len(h)),2))
        assert norm(U-goal)<B/m+1e-10
        out.append([m,norm(U-goal),B/m])
    return out
def main():
    if Path("field.json").exists():raise FileExistsError("Use a fresh folder")
    print("FIELD",os.getpid(),flush=True)
    result=[]
    for L in (5,9,13):
        r,sig,N=run(L)
        print("FIELD_OK",L,r['observed'],flush=True)
        if L==9: channel=ordered(sig,N)
        result.append(r)
    save("field",dict(boxes=result,scale_names=["round","max_relative_to_c_unit_error","peak_integer","max_source_deficit"],
                      time_ordered=channel),files=("history.py","rotor.py"))
if __name__=="__main__":main()
