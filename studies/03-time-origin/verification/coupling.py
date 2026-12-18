"""Exact switching of full matching configurations and an independent
optimal-transport check on the induced counts. All slots are labeled.
"""
from paths_core import *
from marked_fixed import graphs,parity
from history import toy,gates
from scipy.optimize import linprog, OptimizeWarning
from scipy.linalg import expm
import warnings
from collections import defaultdict
def check(n):
    w={(i,j):F(i%3+1,j-i+2) for i,j in itertools.combinations(range(n),2)}
    A,B=graphs(n,w);a=dict(A);b=dict(B)
    u=defaultdict(F);v=defaultdict(F);map_ab=defaultdict(F)
    den=sum(a.values())*sum(b.values())
    first=direct2=sw2=F(0)
    for (g,x),(h,y) in itertools.product(A,B):
        C=set();j=0
        while j!=-1:
            assert j not in C;C.add(j)
            j=(h if len(C)%2 else g)[j]
        old=tuple(g[i] if i in C else h[i] for i in range(n))
        complement=tuple(h[i] if i in C else g[i] for i in range(n))
        assert a[old]*b[complement]==x*y
        assert old[0]==-1
        prob=x*y/den; u[old]+=prob;v[h]+=prob
        z=h.count(-1)-old[1:].count(-1)
        assert z==(-1)**parity(g,h) and abs(z)==1
        first+=z*prob;sw2+=z*z*prob
        direct2+=(h.count(-1)-g[1:].count(-1))**2*prob
        map_ab[old[1:].count(-1),h.count(-1)]+=prob
    assert u=={k:v/sum(a.values()) for k,v in A} and v=={k:y/sum(b.values()) for k,y in B}
    Eold=sum(x*g[1:].count(-1) for g,x in A)/sum(a.values())
    Enew=sum(x*g.count(-1) for g,x in B)/sum(b.values())
    assert first==Enew-Eold and sw2==1
    oldvals=sorted(set(i for i,j in map_ab));newvals=sorted(set(j for i,j in map_ab))
    nodes=list(itertools.product(oldvals,newvals));constraints=[];rhs=[]
    for c,values in enumerate([oldvals,newvals]):
        for k in values:
            constraints.append([int(site[c]==k) for site in nodes])
            rhs.append(float(sum(weight for pair,weight in map_ab.items() if pair[c]==k)))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*',category=OptimizeWarning)
        result=linprog([(i-j)**2 for i,j in nodes],A_eq=constraints,b_eq=rhs,
                       method='highs-ds',options={'threads':1})
    assert result.success and abs(result.fun-1)<1e-10
    return dict(n=n,outcomes=len(A)*len(B),rate=str(first),independent=float(direct2-first**2),
                coupled=float(sw2-first**2),lower=float(1-first**2),lp_second=float(result.fun))
def recovery():
    # Normalized Choi overlap with the identity probes exact reversibility.
    h=toy();G,U=gates(h,.11)
    def report(r):
        u=[np.exp(.3j)*U,np.exp(-.72j)*U,expm(1j*r*h[0])@U]
        v=[U.conj().T,np.exp(.4j)*U.conj().T,np.exp(1.j)*U.conj().T]
        words=[(0,0),(1,0),(1,1),(2,1),(2,2)]
        weights=np.array([.15,.1,.3,.25,.2])
        f=sum(w*abs(np.trace(v[j]@u[i])/4)**2 for w,(i,j) in zip(weights,words))
        return [r,1-f,float(1-abs(np.trace(u[0].conj().T@u[2])/4)**2)]
    out=[report(r) for r in (0.,.01,.03,.1,.3)]
    assert abs(out[0][1])<1.e-12 and out[1][1]>0
    # Identical motion in both orientations is coherent but carries no redshift.
    same=1-abs(np.trace(U@U)/4)**2
    return out,float(same)
def main():
    if Path("coupling.json").exists():raise FileExistsError("Use a fresh directory")
    save('coupling',dict(marginal_exact=[check(n) for n in range(3,8)],zero_net=recovery()),
         files=('marked_fixed.py','history.py'))
if __name__=="__main__":main()
