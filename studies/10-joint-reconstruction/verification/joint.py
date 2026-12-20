"""Algebraic witnesses. These checks are not a global uniqueness proof."""
from fd import *
import sympy as s
def zero(x):
    y=s.simplify(s.factor(x))
    if y!=0:raise AssertionError(str(y))
def geometry():
    p=s.symbols('p0:3',real=True)
    r=s.Symbol('R',real=True)
    b,c,d=s.symbols('b c delta',positive=True)
    l,k=s.symbols('l k',real=True)
    tr=sum(p)
    Q=(sum(x*x for x in p)-tr**2/2)/b-b*r+l*tr+k
    def B(h):
        a=[h.diff(v) for v in p]
        return [f-sum(a) for f in a]
    F=-2*s.log(1-d*c*Q/2)/d
    f=F.diff(r)
    zero(f+b*c/(1-d*c*Q/2))
    fv=c**2/(1-d*c*Q/2)**2
    for i,v in enumerate(B(Q)):
        zero(v-2*p[i]/b+2*l)
        h=c*v/(1-d*c*Q/2)
        for j,t in enumerate((*p,r)):
            D=f*h.diff(t)-h*f.diff(t)
            zero(D+2*fv*int(i==j))
        zero(B(F)[i]-h)
    g,g1,m,m1,n,n1=s.symbols('g g1 m m1 n n1')
    zero((g*m)*(g1*n+g*n1)-(g*n)*(g1*m+g*m1)-g*g*(m*n1-n*m1))
    return dict(raw=str(F),jet_count=12)
def scalar():
    a,b,u,z,d,r=s.symbols('A B u z delta rho',positive=True)
    c=s.sqrt(a*b)
    U=1+d*a*u**2/2;V=1+d*b*z
    K=s.log(U)/d;G=s.log(V)/d
    zero(K.diff(u)*G.diff(z)-c*c*u/(U*V))
    zero(K.diff(u,2)-a*(1-d*a*u*u/2)/U**2)
    Y=2*(s.exp(d*r/2)-1)/(d*c)
    zero(Y.diff(r)**2*c*c*s.exp(-d*r)-1)
    e=2*(s.sqrt(U*V)-1)/(d*c)
    zero(Y.subs(r,K+G)-e)
    w=e.diff(u)
    zero(w*e.diff(z)-u)
    zero(1+d*b*(z-w*w/2)-V/U)
    zero(w*u-e-2*(1-s.sqrt(V/U))/(d*c))
    speed=s.factor((e.diff(u,2)*e.diff(z)).subs(z,0))
    zero(speed-1/U)
    z0={a:1,b:1,d:2,u:1,z:0}
    s2=speed.subs(z0)
    zero(s2-s.Rational(1,2))
    lx=c*c/(U*V)
    drift=s.factor((lx*(1-s.exp(-d*s.log(2)/2))).subs(z0))
    zero(drift-s.Rational(1,4))
    return dict(sound_squared=str(speed),sound_probe=str(s2),two_channel_defect=str(drift),
                gradient_clock=str(s.factor(w)))
def coupled():
    B=s.Matrix([[2,1],[1,3]])
    A=B.inv()
    U=s.Matrix([s.Rational(3,5),s.Rational(2,7)])
    v=s.Matrix([3,1])
    zero(((A*U).T*B*v)[0]-(U.T*v)[0])
    W=A+s.Rational(1,5)*s.diag(0,1)
    bad=((W*U).T*B*v)[0]-(U.T*v)[0]
    zero(bad-s.Rational(12,35))
    M=s.Matrix([[3,1],[1,2]])
    p,x=s.symbols('p x')
    exact=(x*s.eye(2)-A*(M+p*p*B)).det()
    zero(exact-((x-p*p)**2-(A*M).trace()*(x-p*p)+(A*M).det()))
    return dict(equation=str(s.factor(exact)),wrong_current=str(bad))
if __name__=='__main__':
    if Path('joint.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<2**30:raise MemoryError()
    print('JOINT',os.getpid(),s.__version__,flush=True)
    save('joint',dict(geometry=geometry(),scalar=scalar(),coupled=coupled(),sympy=s.__version__))
