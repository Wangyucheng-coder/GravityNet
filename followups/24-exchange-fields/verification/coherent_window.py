"""Finite coherent sequence checking the smeared mixed scalar defect.
Whole finite collective-spin multiplets are retained in this diagnostic."""
from triple_cell import np, norm, record
from spin_fields import oscillator
from scipy.linalg import expm


def trial(m,samples,series=False):
    n=3
    a=2*np.pi/n
    h=np.sin(a)
    q,p=oscillator(m,m+1,2)
    def local(z,i):
        f=[np.eye(m+1)]*n
        f[i]=z
        return np.kron(f[0],np.kron(f[1],f[2]))
    Q=[local(q,i).astype(complex) for i in range(n)]
    P=[local(p,i).astype(complex) for i in range(n)]
    G=[(Q[(i+1)%n]-Q[i])/h for i in range(n)]
    def sq(z):
        return z @ z
    def sym(x,y):
        return .5*(x @ y+y @ x)
    def difference(v,i):
        return (v[(i+1)%n]-v[i-1])/(2*h)
    x=np.sin(a*np.arange(n))
    N=np.cos(a*np.arange(n))
    D,C,B,H=0.,0.,0.,0.
    eye=np.eye(len(P[0]),dtype=complex)
    def improve(i):
        def jump(v):
            return (sq(v[(i+1)%n]-v[i])+sq(v[i]-v[i-1]))/4
        return jump(Q)+.5*(jump(G)+jump([G[j-1] for j in range(n)]))+sq(G[i]-G[i-1])/4
    for i in range(n):
        f=x[i]*difference(N,i)-N[i]*difference(x,i)
        g=x[i]*difference(N,i)+N[i]*difference(x,i)
        kinetic=sq(P[i])+.5*(sq(G[i])+sq(G[i-1]))
        z=.5*(kinetic+sq(Q[i]))
        H=H+z
        D=D+x[i]*sym(P[i],difference(Q,i))
        C=C+N[i]*z
        B=B+.5*(kinetic*f+sq(Q[i])*g)+N[i]*difference(x,i)*improve(i)
    F=(D @ C-C @ D)/1j-B
    e,u=np.linalg.eigh(H)
    psi=u[:,0]
    mat=u.conj().T @ F @ u
    tau=.35
    omega=e[:,None]-e[None,:]
    exact=u @ (mat*np.exp(-.5*(tau*omega)**2)) @ u.conj().T
    span=6*tau
    grid=np.linspace(-span,span,samples)
    weights=np.exp(-.5*(grid/tau)**2)
    weights/=sum(weights)
    smooth=np.zeros_like(H)
    mixed=0.
    evol=[]
    for t,w in zip(grid,weights):
        r=(u*np.exp(-1j*t*e)) @ u.conj().T
        ft=r.conj().T @ F @ r
        smooth+=w*ft
        mixed+=w*norm(ft @ psi)**2
        evol.append(r)
    observation=dict(m=m,dimension=len(e),samples=samples,
        raw_ground_norm=norm(F @ psi),vacuum_mean=float(np.vdot(psi,F @ psi).real),
        incoherent_rms=float(np.sqrt(mixed)),coherent_norm=norm(smooth @ psi),
        analytic_gaussian_norm=norm(exact @ psi),quadrature_operator_error=norm(smooth-exact))
    assert abs(observation["incoherent_rms"]-observation["raw_ground_norm"])<1e-9
    if series:
        def pulse(t):
            da=expm(-1j*t*D)
            db=expm(-1j*t*C)
            return db.conj().T @ da.conj().T @ expm(-1j*t*t*B) @ db @ da
        vals=[]
        for eps in (.08,.04,.02,.01,.005):
            s=eye
            for w,r in zip(weights,evol):
                s=r.conj().T @ pulse(eps*np.sqrt(w)) @ r @ s
            approx=(s-eye)/(1j*eps**2)
            vals.append(dict(strength=eps,operator_error=norm(approx-smooth),
                             state_error=norm((approx-smooth) @ psi),unitarity=norm(s.conj().T @ s-eye)))
        observation["pulse_tests"]=vals
        assert vals[-1]["operator_error"]<vals[0]["operator_error"]/6
    return observation


def run():
    tests=[trial(3,7),trial(3,61,True),trial(5,81)]
    assert tests[1]["quadrature_operator_error"] < tests[0]["quadrature_operator_error"]
    return dict(scope="one spatial ring; finite collective field, only the three-site mixed test",
                measurements=tests)


if __name__=='__main__':
    record(run,("spin_fields.py",))
