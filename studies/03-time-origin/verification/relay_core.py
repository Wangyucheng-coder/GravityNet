"""Finite triangles coupled to an autonomous three-site relay.
Real matrices. All dimensions, branch weights and controls are explicit.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import time,sys,math,platform,json,hashlib,itertools
from fractions import Fraction as F
start=time.perf_counter();cpu=time.process_time()
import numpy as np, scipy, psutil
from scipy.linalg import eigh, expm, norm
if not __debug__:raise RuntimeError('Enable Python assertions')
def sha(file): return hashlib.sha256(Path(file).read_bytes()).hexdigest()
def save(tag,d,files=()):
    dst=Path(tag+'.json')
    if dst.exists():raise FileExistsError('Use a fresh folder')
    d['files']={p:sha(p) for p in (tag+'.py','relay_core.py')+tuple(files)}
    d['env']=[platform.system(),platform.machine(),platform.python_version(),
              np.__version__,scipy.__version__,psutil.__version__]
    d['resources']=[time.perf_counter()-start,time.process_time()-cpu,getattr(psutil.Process().memory_info(),'peak_wset',None)]
    raw=(json.dumps(d,separators=(',',':'),allow_nan=False)+'\n').encode('ascii')
    tmp=dst.with_suffix('.tmp');tmp.write_bytes(raw);tmp.rename(dst)
    print("RESULT",tag,len(raw),sha(dst),flush=True)
X=np.array([[0.,1.],[1.,0.]])
Z=np.diag([1.,-1.]);I=np.eye(2);k=np.kron
def q(a,b,c):return k(k(a,b),c)
def matter(g=.22,cancel=False):
    return [(-.5,q(Z,I,I),np.eye(8)),(-.5,q(I,Z,I),np.eye(8)),
            (-1.,q(I,I,Z),np.eye(8)),(g,q(X,I,I),q(I,I,X)),
            (g,q(I,X,I),q(I,I,I if cancel else Z))]
def net(b,t):
    # Two labeled matching registers with weights (1,b), (1,b,t).
    # a indexes the old AB edge. m indexes new empty, AB or PA.
    # Read old' = a if m=PA else 1[m=AB]. Read new directly.
    vals=list(itertools.product(range(2),range(3)))
    K=np.zeros((6,6)); probs=[]; old=[]; new=[]
    for j,(a,m) in enumerate(vals):
        for dest,w in ([((1,m),b)] if a==0 else [])+([((a,1),b),((a,2),t)] if m==0 else []):
            i=vals.index(dest)
            v=np.zeros(6);v[j]=math.sqrt(w);v[i]=-1
            K+=np.outer(v,v)/(1+w)
        probs.append([1,b][a]*[1,b,t][m])
        old.append(a if m==2 else int(m==1));new.append(int(m!=0))
    u=np.sqrt(np.array(probs,dtype=float));u/=norm(u)
    O=np.diag(1.-2*np.array(old));Y=np.diag(1.-2*np.array(new))
    assert norm(K@u)<1e-13
    return K,u,O,Y
def star(terms,b,t,wrong=-1):
    # order: 0 (vacuum), followed by the excited triples for each arm
    K,u,O,Y=net(b,t)
    r=len(terms);d=len(terms[0][1]);m=d*6;h=m*(1+3*r)
    F0=np.zeros((h,h));F1=np.zeros((h,h))
    F0[:m,:m]=k(K,np.eye(d))
    for j,(J,A,B) in enumerate(terms):
        i=m*(1+3*j)
        a=slice(i,i+m); c=slice(i+m,i+2*m); f=slice(i+2*m,i+3*m)
        F0[i:i+3*m,i:i+3*m]=2*np.eye(3*m)
        F0[a,c]=F0[c,a]=-k(O if wrong!=j else np.eye(6),np.eye(d))
        F0[c,f]=F0[f,c]=-k(Y if wrong!=j else np.eye(6),np.eye(d))
        B=-np.sign(J)*B
        F1[a,:m]=F1[:m,a]=math.sqrt(2*abs(J))*k(np.eye(6),A)
        F1[f,:m]=F1[:m,f]=math.sqrt(2*abs(J))*k(np.eye(6),B)
    P=np.zeros((h,d));P[:m]=k(u[:,None],np.eye(d))
    return F0,F1,P
def bare(terms):
    return sum(J*A@B for J,A,B in terms)
def distance(G,H):
    d=len(H);I=np.eye(d);a=H-I*np.trace(H)/d
    b=G-I*np.trace(G)/d
    rate=np.vdot(a,b).real/np.vdot(a,a).real
    return float(rate),float(norm(b-rate*a,2)/norm(a,2))
