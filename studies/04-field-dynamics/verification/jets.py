"""Symbolic witnesses for constraint propagation using ONE scalar, in a curved patch."""
from fd import *
import sympy as s
def zero(x):
    v=s.factor(s.simplify(x))
    if v!=0: raise AssertionError(str(v))
def run():
    x,y,z=s.symbols('x y z',real=True); coords=(x,y,z)
    h=s.Function('h')(x)
    g=s.diag(1,s.exp(2*h),s.exp(2*h));inv=g.inv()
    i3=range(3)
    def conn(k,i,j):
        return s.simplify(sum(inv[k,a]*(g[a,i].diff(coords[j])+g[a,j].diff(coords[i])-
                                        g[i,j].diff(coords[a]))/2 for a in i3))
    G=[[[conn(k,i,j) for j in i3]for i in i3]for k in i3]
    def ric(i,j):
        return sum(G[k][i][j].diff(coords[k])-G[k][i][k].diff(coords[j])+
          sum(G[k][k][a]*G[a][i][j]-G[k][j][a]*G[a][k][i] for a in i3) for k in i3)
    R=s.simplify(sum(inv[i,j]*ric(i,j) for i in i3 for j in i3))
    zero(R+4*h.diff(x,2)+6*h.diff(x)**2)
    p=[s.Function('p'+str(i))(x) for i in i3]
    div=[sum(s.diff(p[i] if i==j else 0,coords[i])+G[i][i][j]*p[j]-G[i][i][j]*p[i] for i in i3) for j in i3]
    zero(div[0]-p[0].diff(x)-h.diff(x)*(2*p[0]-p[1]-p[2]))
    zero(div[1]);zero(div[2])
    r0,r2=s.symbols('r0 r2')
    hp=-r0*x**2/8-(r2+3*r0**2/4)*x**4/96
    Rp=s.expand(R.subs(h,hp).doit())
    for j,t in enumerate([r0,0,r2]): zero(Rp.diff(x,j).subs(x,0)-t)
    # Scalar energy and flux, arbitrary real speed c>0.
    rho,j,c=s.symbols('rho j c', positive=True)
    U=rho+s.sqrt(rho**2-c**2*j**2)
    zero((U+c**2*j**2/U)/2-rho)
    v=s.sqrt(U);zero(v*(j/v)-j)
    P=s.symbols('p0:3');r=s.symbols('R')
    A,B,b,c0,c1,c2=s.symbols('A B b c0 c1 c2')
    T=sum(P);T2=sum(a*a for a in P);K=T2-T*T/2
    def condition(L,speed2=1):
        f=L.diff(r);q=[L.diff(i) for i in P]
        W=[w-sum(q) for w in q]
        return [[s.factor(f*w.diff(t)-w*f.diff(t)+2*speed2*int(t==P[i]))
                 for t in (*P,r)] for i,w in enumerate(W)]
    h0=A*T2+B*T*T-b*r+c0+c1*T
    cond=condition(h0,c*c)
    ans=s.solve([v for row in cond for v in row],[A,B],dict=True)
    assert len(ans)==1
    zero(ans[0][A]-c*c/b);zero(ans[0][B]+c*c/(2*b))
    # At p0=0, p2=0, the p0-derivative equation is a two-variable polynomial.
    C,D,J=s.symbols('C D J')
    mixed=condition(K-r+C*r*r+D*K*K+J*r*K)
    poly=s.Poly(mixed[0][0].subs({P[0]:0,P[2]:0}),P[1],r)
    eq=poly.coeffs()
    sols=s.solve(eq,[C,D,J],dict=True)
    assert sols==[{C:0,D:0,J:0}]
    # Explicit smooth violating patch, h=-x^2/8, p0=x^2/2, N=1+L*x.
    delta=s.Rational(1,10)
    incorrect=condition(K-r+delta*T*T)
    zero(incorrect[0][0]-4*delta)
    a=s.symbols('a')
    W0=4*delta*x
    derivative=((1+a*x)*(W0.diff(x)-x*W0/2)+2*a*W0).subs(x,0)
    zero(derivative-s.Rational(2,5))
    # On the maximal branch T identically zero, this test alone cannot see delta.
    assert all(q==4*delta for row in incorrect for q in row[:3])
    return dict(curvature=str(R),divergence=str(s.simplify(div[0])),
      h=str(hp),jets=[str(Rp.diff(x,i).subs(x,0)) for i in range(3)],matter_constraints='exact',
      kinetic={str(k):str(v) for k,v in ans[0].items()},mixed_coefficients=list(map(str,eq)),
      mixed_solution=str(sols),bad_drift=str(derivative),maximal_drift='0')
if __name__=='__main__':
    if Path('jets.json').exists():raise FileExistsError('Use a fresh directory')
    print("JETS",os.getpid(),s.__version__,flush=True)
    save('jets',run())
