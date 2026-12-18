"""A local-to-global calibration experiment. The walker never calls the
Poisson reference solver. Only the analysis of the resulting record uses it.
"""
from paths_core import *
from scipy.linalg import expm
from scipy.fft import dstn
from history import toy

def grid(L):
    D=list(itertools.product(range(L),repeat=3))
    table={x:i for i,x in enumerate(D)}
    return [[table.get(tuple(t+(sign if j==k else 0) for j,t in enumerate(x)),-1)
             for k in range(3) for sign in (-1,1)] for x in D]
def reference(L,neighbors,source):
    u=np.zeros(L**3)
    for j,(a,b) in source.items(): u[j]=a/b
    def sine(f):return dstn(f,type=1,norm='ortho')
    w=1-np.cos(np.arange(1,L+1)*math.pi/(L+1))
    t=sine(sine(u.reshape((L,)*3))*3/(w[:,None,None]+w[None,:,None]+w[None,None,:])).ravel()
    a=np.r_[t,0.][np.array(neighbors)]
    avg=a.mean(axis=1)
    assert max(abs(t-u-avg))<1.e-10
    C=.5*np.sum(abs(a-avg[:,None]))
    return t,float(C)

def local(neighbors,x,source,num,seed):
    # The only inputs are the ports, local rational visit weights and a starting slot.
    rng=np.random.default_rng(seed)
    rot=rng.integers(0,6,len(neighbors)).tolist()
    nume=[0]*len(neighbors);den=[1]*len(neighbors);rem=[0]*len(neighbors)
    for u,(a,b) in source.items():nume[u]=a;den[u]=b
    output=[];visits=0;cost=[];sizes=[]
    for j in range(num):
        v=x; start=visits;old=len(output)
        while v!=-1:
            visits+=1
            if nume[v]:
                rem[v]+=nume[v]
                while rem[v]>=den[v]:
                    output.append(-1);rem[v]-=den[v]
            next0=neighbors[v][rot[v]]
            rot[v]=(rot[v]+1)%6; v=next0
        output.append(1)
        cost.append(visits-start);sizes.append(len(output)-old-1)
    return np.array(output),np.array(sizes),np.array(cost)
def verify_one(L,source,x,num,seed,save_signal=False):
    ports=grid(L);out,k,cost=local(ports,x,source,num,seed)
    t,C=reference(L,ports,source);N=float((1-t[x])/(1+t[x]))
    bound=float(2*(C+len(source)+t[x])/(1+t[x]))
    end=max(abs(np.cumsum(k)-np.arange(1,len(k)+1)*t[x]))
    allerr=float(max(abs(np.cumsum(out)-np.arange(1,len(out)+1)*N)))
    assert end<=C+len(source)+1.e-8 and allerr<=bound+1.e-8
    result=[L,x,seed,num,len(out),float(t[x]),N,float(out.mean()),allerr,bound,
            float(cost.mean()),int(max(cost))]
    if save_signal: return result,out
    return result

def tests():
    ans=[]
    for L in (3,5,9,13):
        center=L**3//2
        for seed in (31,655,810):
            ans.append(verify_one(L,{center:(3,2)},center+1,8192,seed))
    ans.append(verify_one(9,{364:(2,3),444:(5,8),283:(2,5)},365,8192,331))
    return ans
def coherence():
    theta=.02;count=16384
    walks=[];traces=[]
    for seed in range(24):
        row,a=verify_one(5,{62:(3,2)},63,count,109+seed,True)
        traces.append(np.cumsum(a[:count]))
    N=row[6];bound=row[9]
    table=[]
    for m in (1,16,64,256,1024,4096,count):
        z=np.array(traces)[:,m-1]-m*N
        coh=float(abs(np.exp(-1j*theta*z).mean()))
        lower=math.cos(theta*bound) if theta*bound<math.pi/2 else 0.
        iid=float(abs(complex(math.cos(theta),-N*math.sin(theta)))**m)
        assert coh+1.e-12>=lower
        table.append([m,float(max(abs(z))),coh,lower,iid])
    return dict(theta=theta,N=N,seeds=24,count_bound=bound,
                cols=["records","max_sample_error","visibility","lower","iid"],points=table)

def variable():
    L=7;center=L**3//2;M=8192
    s=[verify_one(L,{center:(3,2)},x,M,211+i,True) for i,x in enumerate((center+1,center+2,center+10))]
    h=toy();A=sum(r[0][6]*k for r,k in zip(s,h))
    norm=lambda a:float(np.linalg.norm(a,ord=2))
    coeff=sum(r[0][9]*norm(k) for r,k in zip(s,h))*(1+norm(A)+sum(norm(k) for k in h))
    coeff+=sum(norm(comm(h[i],h[j]))/2 for i,j in itertools.combinations(range(3),2))
    target=expm(-1j*A);rows=[]
    for m in (16,64,256,1024,4096,M):
        U=np.eye(4,dtype=complex)
        g=[{i:expm(-1j*i*v/m) for i in (-1,1)} for v in h]
        for q in range(m):
            for j in range(3): U=g[j][s[j][1][q]]@U
        err=norm(target-U)
        assert err<=coeff/m+1.e-10 and norm(U@U.conj().T-np.eye(4))<1.e-9
        rows.append([m,err,coeff/m])
    return dict(fields=[r[0][6] for r in s],points=rows)

def main():
    if Path("rotor.json").exists():raise FileExistsError("Use a new directory")
    print('BEGIN_ROTOR',os.getpid(),flush=True)
    seq,k,cost=local(grid(1),0,{0:(1,2)},2000,3)
    split=[float((1-z.sum()/len(z))/(1+z.sum()/len(z))) for z in (k[::2],k[1::2])]
    assert split==[1.,0.] and seq.mean()==1./3.
    save('rotor',dict(columns=['L','start','seed','walks','tokens','t','N','rate','max_error','bound','mean_cost','max_cost'],
        boxes=tests(),interleaving_counterexample=[*split,float(seq.mean())],coherence=coherence(),
        variable=variable()),files=('history.py',))
if __name__=="__main__":main()
