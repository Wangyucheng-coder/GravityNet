"""A counterexample with identical proper sizes, a mobile-pair repair,
and a local relative-coordinate multiplet. Lattice spacing and hbar are one.
"""
from fd import *
from fractions import Fraction as Q
from scipy.linalg import eigh_tridiagonal, eigh, norm

def rel(m,P,U,beta,R):
    J=.5/m;d=2*R+1
    diag=np.full(d,2*(m+2*J))
    diag[R]+=-U+4*beta*math.sin(P*.5)**2
    hops=np.full(d-1,-2*J*math.cos(.5*P))
    ev,Y=eigh_tridiagonal(diag,hops,select='i',select_range=(0,1))
    return float(ev[0]),Y[:,0],float(ev[1]-ev[0])
def exact(m):
    m=Q(m);J=1/(2*m);U=3*J;S=5*J
    M=2*(m+2*J)-S
    inertial=S/(4*J**2)
    beta=(S/M-4*J**2)/(2*U)
    assert beta==U*(1+4*J**2)/(2*M*(S+4*J))
    assert S*S==U*U+16*J*J and beta>0 and U-4*beta>0
    assert M*(4*J**2+2*U*beta)==S
    return J,U,M,inertial,beta
def trial(m,R):
    J,U,M,I,beta=map(float,exact(m))
    e,z,gap=rel(m,0,U,0.,R)
    rms=math.sqrt(float((np.arange(-R,R+1)**2)@(z*z)))
    prob=float(z[R]**2)
    out=[]
    for b in (0.,beta):
        def E(p):return rel(m,p,U,b,R)[0]
        d=.003
        k2=(16*E(d)-E(2*d)-15*E(0))/(6*d*d)
        en,v,_=rel(m,0,U,b,R)
        assert norm(v-z)<1.e-10 or norm(v+z)<1.e-10
        out.append([b,k2,en*k2])
    # Passive response when the binding interaction bypasses the lapse.
    def bypass(n):return n*rel(m,0,U/n,0,R)[0]
    q=(bypass(1.00001)-bypass(.99999))/.00002
    assert abs(q-e-U*prob)<1.e-7
    # Full matrix on all relative positions, without using a bound-state projector.
    sub=np.full(2*R,-2*J)
    A=np.diag(sub,1)+np.diag(sub,-1)+2*(m+2*J)*np.eye(2*R+1)
    A[R,R]-=U
    G=A@A
    d=.005
    def branch(p):return np.sqrt(eigh(G+4*math.sin(p/2)**2*np.eye(len(G)),eigvals_only=True))
    e0=branch(0);f0=eigh(A,eigvals_only=True)
    assert min(e0)>0 and max(abs(e0-f0))<1.e-10
    k2=(16*branch(d)-branch(2*d)-15*e0)/(6*d*d)
    multiplet=float(max(abs(k2*e0-1)))
    if R>=32:
        assert abs(e-M)<1.e-10 and abs(prob-.6)<1.e-10 and abs(rms**2-8/9)<1.e-9
        assert abs(out[0][-1]-M/I)<1.e-7 and abs(out[1][-1]-1)<1.e-7
        assert multiplet<1.e-6
    return dict(m=m,R=R,rest=e,gap=gap,rms=rms,contact=prob,passive_bypass=q,
                curvature=out,multiplet_error=multiplet)
if __name__=='__main__':
    if Path('dimer.json').exists():raise FileExistsError('Use a fresh folder')
    if psutil.virtual_memory().available<2**30:raise MemoryError()
    print('DIMER',os.getpid(),flush=True)
    u,v=exact(1),exact(2)
    a=u[2]/u[3];b=v[2]/v[3]
    rows=[trial(m,R) for m in (1,2) for R in (8,16,32,64)]
    save('dimer',dict(exact=[[str(x) for x in t] for t in (u,v)],units=['J','U','M','I','pair_hop'],
                    eta=str(2*(a-b)/(a+b)),rows=rows,columns=['hop','curvature','ratio']))
