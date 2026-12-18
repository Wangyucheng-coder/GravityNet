"""Two colored copies of a finite monomer-dimer matching. No clock rate input.
An independent recurrence checks the orientation of an insertion path.
"""
import functools
from paths_core import *
from scipy.linalg import expm
def graphs(n,weights):
    # vertex zero is the probe. Unpaired is recorded as -1.
    def build(S,m,f):
        if not S:
            yield tuple(m),f
            return
        i,*rest=S
        yield from build(rest,m,f)
        for j in rest:
            w=weights[i,j]
            if not w:continue
            u=m.copy(); u[i]=j;u[j]=i
            yield from build([k for k in rest if k!=j],u,f*w)
    m=[-1]*n
    return list(build(list(range(1,n)),m,F(1))),list(build(list(range(n)),m,F(1)))
def parity(a,b):
    p=0;length=0
    for i in range(len(b)+1):
        j=(a if i%2 else b)[p]
        if j==-1:return length
        length+=1;p=j
    raise ValueError('cycle containing the probe')
def coupled(n,weights,keep=False):
    A,B=graphs(n,weights)
    za=sum(x[1] for x in A);zb=sum(x[1] for x in B)
    baseline=sum((s[1:].count(-1))*w for s,w in A)/za
    marked=sum(s.count(-1)*w for s,w in B)/zb
    sign=F(0);direct=F(0);out=[];hist={}
    for (a,wa),(b,wb) in itertools.product(A,B):
        r=parity(a,b)
        hist[r]=hist.get(r,F(0))+wa*wb
        sign+=(-1)**r*wa*wb
        direct+=(1 if b[0]==-1 else -1)*wa*wb
        if keep:out.append(((-1)**r,wa*wb))
    assert sign/(za*zb)==marked-baseline
    assert -1<=marked-baseline<=1
    return dict(size=[len(A),len(B)],new_minus_old=str(marked-baseline),
                sign=float(sign/(za*zb)),first_edge=float(direct/(za*zb)),
                prob_lengths=[float(hist.get(i,0)/(za*zb)) for i in range(max(hist)+1)]),out

def grouped():
    pos=(0,2,5,9);old=(4,6,8,0);new=(4,6,8,1)
    def w(i,j):return F(1,8*abs(pos[i]-pos[j])) if i!=j else F(0)
    def drop(a,i):return tuple(n-(j==i) for j,n in enumerate(a))
    @functools.lru_cache(None)
    def ZE(a):
        if not any(a):return F(1),F(0)
        i=next(k for k,n in enumerate(a) if n)
        b=drop(a,i);z,Y=ZE(b);Y+=z
        for k,n in enumerate(b):
            if not n or k==i:continue
            p,r=ZE(drop(b,k))
            z+=n*w(i,k)*p;Y+=n*w(i,k)*r
        return z,Y
    @functools.lru_cache(None)
    def alt(a,i):
        # a includes the distinguished slot.
        b=drop(a,i);z=ZE(b)[0];num=z
        for k,n in enumerate(b):
            if n and k!=i:
                num-=n*w(i,k)*ZE(drop(b,k))[0]*alt(b,k)
        return num/ZE(a)[0]
    sig=alt(new,3)
    E=ZE(new)[1]/ZE(new)[0]-ZE(old)[1]/ZE(old)[0]
    ref=F(1353308645517424543853131,2211069063053934041246904)
    assert sig==E==ref
    return dict(exact=str(sig),rate=float(sig),first=float(2*ZE(old)[0]/ZE(new)[0]-1))
def raw_records(tags):
    # Use the full list of tagged configurations and opposite orientation gates.
    from history import toy,gates
    h=toy();G,V=gates(h,.112)
    w=np.array([1.,2.,-1.,1j]);w/=np.linalg.norm(w)
    norm=sum(v for s,v in tags)
    p=sum(x for r,x in tags if r==1)/norm
    rows=[]
    for m in (1,2,3):
        rho=np.zeros((4,4),complex); coarse=rho.copy(); mass=F(0);advance=F(0)
        for word in itertools.product(tags,repeat=m):
            prob=math.prod(t for s,t in word)/norm**m
            a=w
            for d,t in word: a=(V if d==1 else V.conj().T)@a
            rho+=float(prob)*np.outer(a,a.conj())
            mass+=prob; advance+=sum(s for s,t in word)*prob
        for j in range(m+1):
            b=np.linalg.matrix_power(V,2*j-m)@w
            coarse+=float(math.comb(m,j)*p**j*(1-p)**(m-j))*np.outer(b,b.conj())
        err=float(np.linalg.norm(coarse-rho))
        assert err<1e-10 and mass==1 and advance/m==2*p-1
        rows.append([m,len(tags)**m,float(advance/m),err])
    return rows

def spatial(region):
    # The time signs for three distinct positions come from their own probes.
    # Here one front counts *unsigned* steps. Each forward crossing carries
    # a newly queried orientation. No assumed continuous target in the circuit.
    from history import toy
    h=toy()
    rates=[sum(float(w)*s for s,w in data)/sum(float(w) for s,w in data) for data in region]
    target=sum(x*y for x,y in zip(rates,h))
    length=1.
    init=np.array([1.,1j,-.35,-.4j]);init=init/np.linalg.norm(init)
    rho=np.outer(init,init.conj())
    op=lambda U:np.kron(U.conj(),U)
    exact=expm(-1j*length*target)
    ref=exact@rho@exact.conj().T
    norm=lambda z:float(np.linalg.norm(z,2))
    coeff=sum(2*(1-r*r)*norm(g)**2 for r,g in zip(rates,h))
    coeff+=sum(norm(comm(h[i],h[j])) for i,j in itertools.combinations(range(len(h)),2))
    out=[]
    for m in (1,4,16,64,256,1024):
        dt=length/m
        C=np.eye(16,dtype=complex)
        for data,g in zip(region,h):
            den=sum(t for _,t in data)
            U=expm(-1j*dt*g)
            step=sum(float(t/den)*op(U if s>0 else U.conj().T) for s,t in data)
            C=step@C
        r=(np.linalg.matrix_power(C,m)@rho.reshape(-1,order='F')).reshape(4,4,order='F')
        e=float(np.sum(abs(np.linalg.eigvalsh(r-ref)))/2)
        assert abs(np.trace(r)-1)<1.e-10 and e<=dt*length*coeff/2+1.e-10
        out.append([m,e,float((r@r).trace().real),dt*coeff/2])
    return dict(rates=rates,samples=out)

def main():
    if Path("marked_fixed.json").exists():raise FileExistsError("Already complete")
    print("MARK",os.getpid(),flush=True)
    tests=[];region=[]
    for W in ((F(1,3),F(2,5),F(3,2)), (F(2,3),F(3,5),F(1,2)), (F(1,8),F(1,6),F(3,4))):
        g={(i,j):w for (i,j),w in zip([(0,1),(0,2),(1,2)],W)}
        d,tags=coupled(3,g,True)
        tests.append(d);region.append(tags)
    for n in [4,5,6,7]:
        g={(i,j):F(1+i%3,2+j-i) for i,j in itertools.combinations(range(n),2)}
        d,_=coupled(n,g);tests.append(d)
    save("marked_fixed",dict(test=tests,earlier=grouped(),full_records=raw_records(region[0]),inhomogeneous=spatial(region)),files=("history.py",))
if __name__=="__main__":main()
