"""A different RK parent. True boundary hits are inverse-probability weighted."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import time,math,platform,hashlib,json
from pathlib import Path
from fractions import Fraction as F
start=time.perf_counter(); cpu=time.process_time()
import numpy as np,psutil
if not __debug__:raise RuntimeError("Assertions required")
alpha=6
def Q(l): return (1+F(1,l+1))/2
def p(l,R): return Q(l)-Q(l+1) if l<R else Q(R)
def chain(L,R):
    for root in range(L):
        prob=[F(i==root) for i in range(L)]
        hit=halt=escape=weighted=F(0)
        for n in range(R+1):
            halt+=sum(prob)*p(n,R)
            if n==R:break
            cont=[F(0)]*L; term=F(0)
            for i,v in enumerate(prob):
                neighbors=[j for j in (i-1,i+1) if 0<=j<L]
                for j in neighbors:cont[j]+=v/6
                term+=v*(6-len(neighbors))/6
            hit+=term*Q(n+1)
            weighted+=term*Q(n+1)/Q(n+1)
            escape+=term
            prob=cont
        assert hit+halt==1 and escape==weighted==1-sum(prob)
    return dict(length=L,R=R,all_roots_exact=True)
def spectrum(R):
    one=[(l,0) for l in range(R+1)]+[(l,f) for l in range(1,R+1) for f in range(1,6)]
    free=[(a,b) for a in one for b in one]
    pair=list(range(1,R+1,2)); states=free+pair
    n=len(states); ids={k:i for i,k in enumerate(states)}
    def w(s):return float((Q(s[0]) if s[1] else p(s[0],R))/6**s[0])
    def meter(s):return float(1/Q(s[0])) if s[1] else 0.
    assert abs(sum(w(s) for s in one)-1)<1.e-13
    H=np.zeros((n,n)); W=[]; count=[]; raw=[]
    def add(i,j,r):
        H[i,i]+=r/(1+r); H[j,j]+=1/(1+r)
        H[i,j]=H[j,i]=-math.sqrt(r)/(1+r)
    for i,ends in enumerate(free):
        W.append(w(ends[0])*w(ends[1]))
        count.append(sum(meter(a) for a in ends))
        raw.append(sum(int(a[1]!=0) for a in ends))
        for k in (0,1):
            l,b=ends[k]
            if b or l>=R:continue
            for step in range(6):
                new=list(ends);new[k]=(l+1,step)
                ratio=(Q(l+1) if step else p(l+1,R))/(6*p(l,R))
                add(i,ids[tuple(new)],float(ratio))
    for l in pair:
        add(ids[((l,0),(0,0))],ids[l],float(alpha/(p(0,R)*p(l,R))))
        W.append(alpha/6**l); count.append(0.); raw.append(0.)
    prob=np.array(W)/sum(W); psi=np.sqrt(prob); Fop=np.array(count)
    ground_res=float(np.linalg.norm(H@psi))
    P=sum(alpha/6**l for l in pair)
    target=2/(1+P)
    direct=float(prob@Fop)
    expected=target*(1-6**(-R))
    assert max(ground_res,abs(direct-expected),abs(sum(W)-1-P))<1e-9
    ev=np.linalg.eigvalsh(H); gap=float(ev[1]-ev[0])
    assert abs(ev[0])<1.e-9 and gap>1.e-10
    obs=np.r_[np.zeros(len(free)),np.ones(len(pair))]
    v=psi*(obs-prob@obs)
    rq=float(v@(H@v)/(v@v))
    conditional=sum((alpha/6**l)/P*float(p(0,R)*p(l,R)/(alpha+p(0,R)*p(l,R))) for l in pair)
    assert abs(rq-(1+P)*conditional)<1e-9 and gap<rq+1e-9
    var=float(prob@((Fop-direct)**2))
    table=[]
    for t in (10.,100.,1000.):
        Lm=t/gap
        # The unperturbed zero eigenvalue can have an absolute numerical residual.
        E=float((np.linalg.eigvalsh(H+np.diag(Fop/Lm))[0]-ev[0])*Lm)
        lower=direct-var/(t-direct)
        assert lower-1e-8<E<direct+1e-8
        table.append([t,lower,E,direct])
    return dict(R=R,states=n,gap=gap,bound=rq,raw=float(prob@np.array(raw)),
                corrected=direct,uncensored=target,ground_res=ground_res,fields=table)
def main():
    dst=Path("stopped.json")
    if dst.exists():raise FileExistsError("Use a fresh directory")
    print("START_REG",os.getpid(),flush=True)
    d={"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       "env":[platform.system(),platform.machine(),platform.python_version(),np.__version__,psutil.__version__],
       "chain":[chain(n,24) for n in (2,5,9)],
       "table_columns":["Lambda_times_gap","lower","ground_energy","upper_expectation"],
       "tests":[spectrum(R) for R in (1,2,3)]}
    d["resources"]=dict(wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,
                         peak_working_set=getattr(psutil.Process().memory_info(),"peak_wset",None))
    data=(json.dumps(d,allow_nan=False,indent=2)+"\n").encode("ascii")
    tmp=dst.with_suffix(".tmp");tmp.write_bytes(data);tmp.rename(dst)
    print("END_REG",len(data),hashlib.sha256(data).hexdigest(),flush=True)
if __name__=="__main__":main()
