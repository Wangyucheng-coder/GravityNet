"""All legal path states on two adjacent interior sites, five exits per site.
There is one labeled source slot at each site. The smaller label initiates a pair.
The terminal indicator 0 means unfinished. Indicators 1--5 are absorbing exits.
"""
import os
for var in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
import time, sys, platform, json, math, hashlib
from pathlib import Path
start=time.perf_counter(); cpu=time.process_time()
import numpy as np
import psutil
if not __debug__: raise RuntimeError("No optimization flag")
B=6.
def check(R,eta):
    single=[(l,0) for l in range(R+1)]+[(l,f) for l in range(1,R+1) for f in range(1,6)]
    free=[(s,t) for s in single for t in single]
    bound=[l for l in range(1,R+1,2)]
    states=free+bound; n=len(states); index={a:i for i,a in enumerate(states)}
    assert n==(6*R+1)**2+len(bound)
    arcs=[]
    # Local extensions each generated exactly once.
    for i,pair in enumerate(free):
        for j in (0,1):
            l,end=pair[j]
            if end or l==R: continue
            for f in range(6):
                p=list(pair);p[j]=(l+1,f)
                arcs.append((i,index[tuple(p)],(1./6 if f==0 else 1./(6*eta))))
    for l in bound:
        arcs.append((index[((l,0),(0,0))], index[l], B/eta**2))
    H=np.zeros((n,n))
    links=[[] for i in range(n)]
    for i,j,r in arcs:
        H[i,i]+=r/(1+r);H[j,j]+=1/(1+r)
        H[i,j]=H[j,i]=-math.sqrt(r)/(1+r)
        links[i].append(j);links[j].append(i)
    seen=set([0]); q=[0]
    while q:
        for v in links[q.pop()]:
            if v not in seen: seen.add(v);q.append(v)
    assert len(seen)==n
    def weight(z):
        l,f=z
        return (eta if f==0 else 1.)*6.**(-l)
    w=np.array([weight(a)*weight(b) for a,b in free]+[B*6.**(-l) for l in bound])
    F=np.array([int(a[1]!=0)+int(b[1]!=0) for a,b in free]+[0]*len(bound),dtype=float)
    k=np.array([0.]*len(free)+[1.]*len(bound))
    A=1.-6.**(-R)
    U=eta*(1.-6.**(-R-1))*6/5
    P=B*sum(6.**(-l) for l in bound)
    Z=(A+U)**2+P
    assert abs(sum(w)-Z)<1.e-11
    psi=np.sqrt(w/Z)
    mf=2*A*(A+U)/Z
    mk=P/Z
    assert abs(psi@(F*psi)-mf)<1.e-12
    assert abs(psi@(k*psi)-mk)<1.e-12
    residual=float(np.linalg.norm(H@psi))
    ev=np.linalg.eigvalsh(H)
    gap=float(ev[1]-ev[0])
    assert residual<1e-9 and abs(ev[0])<1e-9 and gap>1e-12
    def rq(x,m,ratio):
        v=psi*(x-m)
        bound=ratio*m/(v@v)
        assert abs(v@(H@v)/(v@v)-bound)<1e-9 and gap<=bound+1e-9
        return float(bound)
    fbound=rq(F,mf,6*eta/(1+6*eta))
    kbound=rq(k,mk,eta**2/(B+eta**2))
    # Positive fixed field. Separate this quotient from the derivative at zero.
    def ground(t):return float(np.linalg.eigvalsh(H+np.diag(t*F))[0])
    quotient=(ground(.001)-ev[0])/.001
    datum=dict(eta=eta,gap=gap,k_bound=kbound,F_bound=fbound,mean_F=mf,
               fixed_field_quotient=float(quotient),residual=residual)
    if eta==.2:
        h=1.e-6
        deriv=(ground(h)-ground(-h))/(2*h)
        assert abs(deriv-mf)<1.e-6
        datum.update(slope_FD=deriv,slope_error=abs(deriv-mf))
    return n,len(arcs),2*A*A/(A*A+P),datum
def main():
    dst=Path("gap.json")
    if dst.exists(): raise FileExistsError("Use a fresh directory")
    print("START_GAP",os.getpid(),flush=True)
    out={"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         "env":[platform.system(),platform.machine(),platform.python_version(),np.__version__,psutil.__version__],
         "pair_prefactor":B,"samples":[]}
    for R in (1,2,3):
        rows=[]
        for eta in (.2,.05,.01,.002,.0004,.00008):
            n,edges,limit,d=check(R,eta); rows.append(d)
        out["samples"].append(dict(cutoff=R,states=n,edges=edges,F_limit=limit,rows=rows))
    out["resources"]=dict(wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,
                          peak_working_set=getattr(psutil.Process().memory_info(),"peak_wset",None))
    data=(json.dumps(out,allow_nan=False,indent=2)+"\n").encode("ascii")
    tmp=dst.with_suffix(".tmp"); tmp.write_bytes(data); tmp.rename(dst)
    print("END_GAP",len(data),hashlib.sha256(data).hexdigest(),flush=True)
if __name__=="__main__":main()
