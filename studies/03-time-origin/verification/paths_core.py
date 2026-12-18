"""Legal move graph on a two-site cubic box with five exits on each site.
Even positions are the original A labels and odd positions are B; labels do
not exchange identities. A pair freezes its initiating path and its receiver.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import time,sys,math,platform,json,hashlib,itertools
from fractions import Fraction as F
start=time.perf_counter();cpu=time.process_time()
import numpy as np
import scipy, psutil
if not __debug__:raise RuntimeError('Keep assertions enabled')
def sha(file): return hashlib.sha256(Path(file).read_bytes()).hexdigest()
def save(tag,d,files=()):
    dst=Path(tag+'.json')
    if dst.exists():raise FileExistsError('Use a fresh folder')
    d['files']={p:sha(p) for p in (tag+'.py','paths_core.py')+tuple(files)}
    d['env']=[platform.system(),platform.machine(),platform.python_version(),
              np.__version__,scipy.__version__,psutil.__version__]
    d['resources']=[time.perf_counter()-start,time.process_time()-cpu,getattr(psutil.Process().memory_info(),'peak_wset',None)]
    raw=(json.dumps(d,separators=(',',':'),allow_nan=False)+'\n').encode('ascii')
    tmp=dst.with_suffix('.tmp');tmp.write_bytes(raw);tmp.rename(dst)
    print("RESULT",tag,len(raw),sha(dst),flush=True)
def contacts(m):
    return [(i,j) for i in range(m) for j in range(m) if i%2==0 and j%2==1]
def legal(m,R,allow=None):
    if allow is None: allow=contacts(m)
    # (n,exit) for free paths, (n,-1-receiver) for paired initiators,
    # (-1,-1-initiator) for the frozen zero-length receiver.
    root=((0,0),)*m
    states=[root]; index={root:0}
    edges=[]; seen=set();adj=[{}]
    def emit(state,w,kind):
        t=tuple(state)
        if t not in index:
            index[t]=len(states);states.append(t);adj.append({})
        b=index[t]
        assert b!=a and (a,b) not in seen and (b,a) not in seen
        seen.add((a,b));idx=len(edges)
        edges.append((a,b,w,kind))
        adj[a][b]=idx;adj[b][a]=idx
    for a,s in enumerate(states):
        for i,(l,f) in enumerate(s):
            if f!=0 or l==R:continue
            for k in range(6):
                new=list(s);new[i]=(l+1,k)
                emit(new,F(1,6) if k==0 else F(5,6),i)
        for i,j in allow:
            if s[i][0]%2==1 and s[i][1]==0 and s[j]==(0,0):
                new=list(s);new[i]=(s[i][0],-1-j);new[j]=(-1,-1-i)
                emit(new,F(150),-1)
    for i,j,_,_ in edges:
        assert adj[i].keys().isdisjoint(adj[j].keys())
    count=[sum(int(f>0) for l,f in s) for s in states]
    return states,edges,adj,count
def matrices(data,L=1.,contact=1.,strength=1.,endpoint=1.):
    states,edges,adj,count=data
    n=len(states);H=np.zeros((n,n));psi=np.zeros(n);psi[0]=1.
    for j,(a,b,r,k) in enumerate(edges):
        r=float(r)
        if not psi[b]:psi[b]=psi[a]*math.sqrt(r)
        assert abs(psi[b]-psi[a]*math.sqrt(r))<2.e-11
        g=(contact if k<0 else strength)*L
        H[a,a]+=g*r/(1+r);H[b,b]+=g/(1+r)
        H[a,b]=H[b,a]=-g*math.sqrt(r)/(1+r)
    psi/=np.linalg.norm(psi)
    assert np.linalg.norm(H@psi)<1.e-10
    B=np.diag(count)*endpoint
    return H+B,psi,B
def bandmask(H,order):
    k=np.abs(H)>0
    np.fill_diagonal(k,True)
    a=k.copy()
    for _ in range(order-1):a=a@k
    return a
def comm(A,B):return A@B-B@A
def projective_fit(H,Q):
    n=len(H);I=np.eye(n)
    h=H-np.trace(H)/n*I; q=Q-np.trace(Q)/n*I
    u=np.vdot(h,q).real/np.vdot(h,h).real
    b=(np.trace(Q)-u*np.trace(H)).real/n
    return float(u),float(b),float(np.linalg.norm(q-u*h)/np.linalg.norm(q))
