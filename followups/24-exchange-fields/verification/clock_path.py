"""All occupation sectors of a local history path, and a holonomy control."""
from triple_cell import record, norm, np, itertools
from spin_fields import oscillator
from scipy.linalg import expm, eigh

L=6
M=3
KAPPA=.95
MU=.5*KAPPA*np.sin(np.pi/L)**2


def field():
    q,p=oscillator(M,M+1,1)
    e=np.eye(M+1)
    qa,qb=np.kron(q,e),np.kron(e,q)
    pa,pb=np.kron(p,e),np.kron(e,p)
    a=.5*pa @ pa+.5*.36*qa @ qa
    b=.5*pb @ pb+.5*.36*qb @ qb
    v=.5*(qa-qb) @ (qa-qb)
    dt=.34
    terms=[.5*a,.5*b,v,.5*b,.5*a]
    return [expm(-1j*dt*t) for t in terms],dt,a+b+v


def blocks(length, gates, s, cyclic=False):
    dim=len(gates[0])
    def one(k):
        labels=list(itertools.combinations(range(length),k))
        def sl(z):
            off=labels.index(z)*dim
            return slice(off,off+dim)
        diag=np.zeros(len(labels))
        h=np.zeros((len(labels)*dim,)*2,complex)
        for idx,z in enumerate(labels):
            for i,gate in enumerate(gates):
                j=(i+1)%length
                diag[idx]+=s*s*(i in z)+(j in z)
                if i in z and j not in z:
                    w=tuple(sorted((set(z)-{i})|{j}))
                    h[sl(w),sl(z)]-=s*gate
                    h[sl(z),sl(w)]-=s*gate.conj().T
        h+=np.diag(np.repeat(diag,dim))
        return h
    assert len(gates)==length-1+int(cyclic)
    return [one(k) for k in range(length+1)]


def path():
    gates,dt,exact=field()
    d=len(exact)
    eye=np.eye(d)
    hist=[eye]
    for u in gates:
        hist.append(u @ hist[-1])
    checks=[]
    for s in (0.,.4,np.cos(np.pi/L),1.):
        W=np.vstack([s**j*u for j,u in enumerate(hist)])
        W/=np.sqrt(sum(s**(2*j) for j in range(L)))
        hs=blocks(L,gates,s)
        single=hs[1]
        allvals=[]
        floors=[]
        for k,h in enumerate(hs):
            eig=eigh(h,eigvals_only=True)
            allvals.extend(KAPPA*eig-MU*k)
            floors.append(float(KAPPA*eig[0]-MU*k))
        allvals=np.sort(allvals)
        mult=int(sum(abs(allvals+MU)<1e-9))
        gap=float(allvals[d]-allvals[0])
        err=norm(single @ W)
        assert mult==d and abs(allvals[0]+MU)<1e-10 and gap>=MU-1e-10
        assert max(err,norm(W.conj().T @ W-eye))<1e-11
        checks.append(dict(s=float(s),sector_minima=floors,ground_count=mult,
                           gap=gap,history_intertwining=err))
    h=KAPPA*single-MU*np.eye(d*L)
    seed=np.eye(d*L,d,dtype=complex)
    unit=expm(-1j*1.91*h) @ seed
    weights=[]
    error=0.
    for j,w in enumerate(hist):
        actual=unit[j*d:(j+1)*d]
        amp=np.trace(w.conj().T @ actual)/d
        weights.append(float(abs(amp)**2))
        error=max(error,norm(actual-amp*w))
    assert error<1e-11 and abs(sum(weights)-1)<1e-11 and min(weights)>1e-10
    wrong=norm(gates[2] @ gates[0]-gates[0] @ gates[2])
    assert wrong>.02
    # Verify the infinite-time readout identity in the scalar clock.
    scalar=blocks(L,[np.eye(1)]*(L-1),1.)[1]
    _,u=eigh(scalar)
    avg=abs(u)**2 @ (abs(u[0,:])**2)
    target=np.full(L,(L-1)/L**2)
    target[[0,-1]]+=1/(2*L)
    assert max(abs(avg-target))<1e-12
    free=[eigh(a,eigvals_only=True)[0] for a in blocks(L,[np.eye(1)]*(L-1),1.)]
    alternatives=[int(np.argmin(KAPPA*np.array(free)-mu*np.arange(L+1)))
                  for mu in (-.1,MU,.4)]
    assert alternatives[0]==0 and alternatives[1]==1 and alternatives[2]>1
    errors=[]
    for k in (1,2,4,8,16):
        # Generate fractional steps from the generators, not branch cuts.
        q,p=oscillator(M,M+1,1)
        local=.5*p @ p+.5*.36*q @ q
        half=expm(-.5j*dt*np.kron(local,np.eye(M+1))/k)
        other=expm(-.5j*dt*np.kron(np.eye(M+1),local)/k)
        mid=expm(-1j*dt*(exact-np.kron(local,np.eye(M+1))-np.kron(np.eye(M+1),local))/k)
        approximation=np.linalg.matrix_power(half @ other @ mid @ other @ half,k)
        errors.append(dict(steps=k,op_error=norm(approximation-expm(-1j*dt*exact))))
    assert errors[-1]["op_error"]<errors[0]["op_error"]/200
    return dict(marker_sites=L,field_dimension=d,all_sectors=sum(len(a) for a in hs),
                kappa=KAPPA,mu=float(MU),control=checks,initial_input_evolution_time=1.91,
                readout_probabilities=weights,conditional_path_error=error,
                time_average=avg.tolist(),wrong_order=wrong,
                scalar_optimal_counts=alternatives,field_split_error=errors)


def loop():
    x=np.array([[0.,1.],[1.,0.]])
    z=np.diag([1.,-1.])
    a=.47*x+.13*z
    b=.73*z-.15*x
    g=(a @ b-b @ a)/1j
    scale=(1-np.cos(np.pi/L))
    rows=[]
    for t in (.4,.2,.1,.05):
        A=expm(-1j*t*a)
        B=expm(-1j*t*b)
        def calc(y):
            # Forward B A and inverse of exp(+it^2 y) A B.
            ops=[A,B,expm(-1j*t*t*y),A.conj().T,B.conj().T,np.eye(2)]
            u=np.eye(2)
            for gate in ops:
                u=gate @ u
            phases=np.angle(np.linalg.eigvals(u))
            analytic=np.sort([2-2*np.cos((angle+2*np.pi*k)/L)
                              for angle in phases for k in range(L)])
            direct=blocks(L,ops,1.,True)
            measured=np.linalg.eigvalsh(direct[1])
            assert max(abs(analytic-measured))<2e-12
            for k,h in enumerate(direct):
                if k<2:
                    continue
                lower=2*(k-np.sin(k*np.pi/L)/np.sin(np.pi/L))
                assert np.linalg.eigvalsh(h)[0]>lower-1.e-11
            return dict(positive_min=float(measured[0]),loop_residual=norm(u-np.eye(2)),
                        spectral_error=float(max(abs(analytic-measured))),
                        one_marker_selected=bool(measured[0]<scale))
        raw=calc(0*g)
        compensated=calc(g)
        reversed_sign=calc(-g)
        rows.append(dict(strength=t,raw=raw,matched=compensated,opposite=reversed_sign))
    assert rows[-1]["matched"]["positive_min"]<rows[-1]["raw"]["positive_min"]*.01
    assert rows[-1]["opposite"]["positive_min"]>rows[-1]["raw"]["positive_min"]*3.
    return rows


if __name__=='__main__':
    record(lambda:dict(path=path(),cycle=loop()),("spin_fields.py",))
