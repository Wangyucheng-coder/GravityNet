"""Exact frequency and TT response witness. No numerical root classification."""
from fd import *
import sympy as s
R=s.Rational
x=s.symbols('x')
sqrt=s.sqrt
def matrices(d,l):
    z=s.symbols('z0:6')
    a,b,c,f,g,h=z
    Q=s.Matrix([[a,h,g],[h,b,f],[g,f,c]])
    K=2*Q-Q.trace()*s.eye(3)
    axes=[d.cross(Q.row(i).T)/2 for i in range(3)]
    t=0;v=0;C=0
    for r in range(3):
        i,j=(r+1)%3,(r+2)%3
        F=-d[i]*l[j]*axes[j]+d[j]*l[i]*axes[i]
        t-=l[i]*l[j]*K.row(i).T.cross(K.row(j).T)[r]
        v+=Q.row(r).dot(F)/2+l[i]*l[j]*axes[i].cross(axes[j])[r]
        C+=F[r]
    D=s.diag(1,1,1,2,2,2)
    T=(D.inv()*s.hessian(t,z)).applyfunc(s.simplify)
    V=(D.inv()*s.hessian(v,z)).applyfunc(s.simplify)
    return T,V,D,s.Matrix([s.diff(C,q) for q in z]).T
def poly(M):
    # Faddeev-LeVerrier. Expand EVERY entry after each small matrix product.
    B=s.eye(6);out=x**6
    for i in range(1,7):
        A=(M*B).applyfunc(s.expand)
        c=s.expand(-A.trace()/i)
        out+=c*x**(6-i)
        B=(A+c*s.eye(6)).applyfunc(s.expand)
    assert B==s.zeros(6)
    return s.factor(out)
def run():
    w=sqrt(2)/2
    a=(1+w)/2;b=(1-w)/2
    d=s.Matrix([w,1,w])
    T,V,D,C=matrices(d,[a,R(1,2),b])
    M=(T*V).applyfunc(s.expand)
    p=poly(M)
    q=s.Poly(s.cancel(p/x**2),x,domain=s.QQ)
    assert q.degree()==4 and q.gcd(q.diff()).degree()==0
    lo=-R(15,10000);hi=-R(14,10000)
    assert q.eval(lo)*q.eval(hi)<0
    nminus=q.count_roots(-s.oo,0);nplus=q.count_roots(0,s.oo)
    assert nminus==1 and nplus==1
    print("POLY",p,flush=True)
    u=s.Matrix([w,0,-w]);v=s.Matrix([R(1,2),-w,R(1,2)])
    assert u.dot(v)==0 and u.dot(d)==0 and v.dot(d)==0
    probe=[]
    for A in (u*u.T-v*v.T,u*v.T+v*u.T):
        assert A.trace()==0 and A*d==s.zeros(3,1)
        r=s.Matrix([A[0,0],A[1,1],A[2,2],A[1,2],A[0,2],A[0,1]])
        # Matrix determinant lemma in exact arithmetic. Dividing by two
        # normalizes the observable because tr(A A) = 2.
        p1=poly((M+T*r*r.T*D/2).applyfunc(s.expand))
        W=s.cancel(1-p1/p)
        num,den=map(s.factor,s.fraction(W))
        den=s.Poly(den,x,domain=s.QQ)
        divisor=den.gcd(q)
        c=s.simplify((C*T*r)[0])
        print('TT',W,'DEG',divisor.degree(),'Ct',c,flush=True)
        probe.append(dict(numer=str(num),denom=str(den.as_expr()),overlap=divisor.degree(),Cdot=str(c)))
    assert max(z['overlap'] for z in probe)==4
    # Exact high-symmetry dispersions at arbitrary nonexceptional lattice angle.
    t,L=s.symbols('t L',real=True)
    for direction,ls,beta in [([t,0,0],[L,1,1],t*t),
                   ([t,t,t],[L]*3,3*t*t*L**3*(2-L))]:
        P,B,_,_=matrices(s.Matrix(direction),ls)
        assert s.factor(poly((P*B).applyfunc(s.expand))-x**4*(x-beta)**2)==0
    return dict(charpoly=str(p),quartic=str(q.as_expr()),endpoint_values=[str(q.eval(lo)),str(q.eval(hi))],
                roots=[int(nminus),int(nplus)],TT=probe,axis_and_body=True,sympy=s.__version__)
if __name__=='__main__':
    if Path("pole2.json").exists():raise FileExistsError("Use a fresh folder")
    if psutil.virtual_memory().available<2*2**30:raise MemoryError()
    print("POLE2",os.getpid(),flush=True)
    save("pole2",run())
