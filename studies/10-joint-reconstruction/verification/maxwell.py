"""Electromagnetic calibration, source-free patch and nonlinear cone test."""
from fd import *
import sympy as s
def exact(x):
    if s.simplify(s.factor(x))!=0:raise AssertionError(str(x))
def eqm(M):
    for x in M:exact(x)
def test():
    a,c,r,j,delta=s.symbols('a c rho j Delta',positive=True)
    b=s.symbols('b',real=True)
    d=s.Matrix(s.symbols('D:3',real=True));m=s.Matrix(s.symbols('B:3',real=True))
    v=list(d)+list(m)
    h=(a*d.dot(d)+2*b*d.dot(m)+c*m.dot(m))/2
    def fields(f):
        return s.Matrix([f.diff(x) for x in d]),s.Matrix([f.diff(x) for x in m])
    E,H=fields(h)
    eqm(E.cross(H)-(a*c-b*b)*d.cross(m))
    # A real local patch with |j| < rho/sqrt(Delta).
    U2=r+s.sqrt(r*r-delta*j*j)
    exact((U2+delta*j*j/U2)/2-r)
    U=s.symbols('U',positive=True)
    mag=s.Matrix([0,0,s.sqrt(a)*j/U])
    el=s.Matrix([0,U/s.sqrt(a),0])-b/a*mag
    eqm(el.cross(mag)-s.Matrix([j,0,0]))
    exact(a*el.dot(el)+2*b*el.dot(mag)+(delta+b*b)/a*mag.dot(mag)-U**2-delta*j**2/U**2)
    # For the slab the densitized contravariant fluxes are transverse.
    x,y,z=s.symbols('x y z')
    warp=s.Function('h')(x);w=s.exp(warp)
    for f in (el,mag):
        vec=f.subs({j:s.Function('j')(x),U:s.Function('U')(x)})
        exact(sum(s.diff(g,q) for q,g in zip([x,y,z],[w*w*vec[0],w*vec[1],w*vec[2]])))
    # Time symbol in ordering (D_x,D_y,B_x,B_y), up to a global sign.
    J=s.Matrix([[0,-1],[1,0]])
    L=s.zeros(4);L[:2,2:]=J;L[2:,:2]=-J
    idx=[0,1,3,4]
    def speed(f,sub):
        S=s.hessian(f,v).extract(idx,idx).subs(sub)
        return (L*S)**2
    eqm(speed(h,{})-(a*c-b**2)*s.eye(4))
    K=s.sqrt(1+d.dot(d)+m.dot(m)+d.cross(m).dot(d.cross(m)))-1
    E,H=fields(K)
    eqm(E.cross(H)-d.cross(m))
    sub={q:0 for q in v}
    t=s.symbols('t',real=True)
    eqm(speed(K,{**sub,d[0]:t})-s.eye(4)/(1+t**2))
    eqm(speed(K,{**sub,d[2]:t})-s.eye(4))
    return dict(gauss='transverse, zero',current='a*c-b**2',linear_speed2='a*c-b**2',
            nonlinear_current='1',nonlinear_parallel='1',nonlinear_perp='1/(1+t**2)',
            unit_perp='1/2',sympy=s.__version__)
if __name__=='__main__':
    if Path('maxwell.json').exists():raise FileExistsError('Use fresh directory')
    if psutil.virtual_memory().available<2**30:raise MemoryError()
    print('MAXWELL',os.getpid(),flush=True)
    save('maxwell',test())
