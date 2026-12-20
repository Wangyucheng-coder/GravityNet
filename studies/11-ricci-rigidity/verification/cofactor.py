"""Exact checks for unrestricted symmetric P and spatial Ricci, in 3 dimensions.
J(X,Y) denotes the polarized cofactor. Gradients use the trace inner product.
"""
from fd import *
import sympy as s
I=s.eye(3)
ij=[(0,0),(1,1),(2,2),(1,2),(2,0),(0,1)]
basis=[]
for i,j in ij:
    A=s.zeros(3)
    A[i,j]=A[j,i]=1
    basis.append(A)
def sym(v):return sum((x*e for x,e in zip(v,basis)),s.zeros(3))
def col(A):return s.Matrix([A[i,j] for i,j in ij])
def J(X,Y):
    return X*Y+Y*X-X.trace()*Y-Y.trace()*X+(X.trace()*Y.trace()-(X*Y).trace())*I
def linear(JX):
    return s.Matrix.hstack(*[col(J(JX,A)) for A in basis])
def zero(x):assert s.expand(x)==0,str(x)
def eq(A,B):
    for y in A-B:zero(y)
def principal():
    A=sym(s.symbols('a0:6'));Y=sym(s.symbols('y0:6'))
    B=Y.trace()*I-2*Y
    C=(A*B+B*A-(A*B).trace()*I-A.trace()*B)/2
    eq(C,-J(A,Y))
    n=s.Matrix(s.symbols('n0:3'))
    L=(n*n.T*A+A*n*n.T-(n.dot(n))*A-A.trace()*n*n.T)/2
    zero((B*L).trace()+(n.T*J(A,Y)*n)[0])
    z=s.symbols('z')
    eq((Y+z*A).cofactor_matrix().diff(z).subs(z,0),J(Y,A))
    # Fourth-order metric change in direction e1, with transverse shear.
    n=s.Matrix([1,0,0]);X=basis[3]
    H=(n*n.T*X+X*n*n.T-X-X.trace()*n*n.T)/2
    eq(H.trace()*I-2*H,X)
    return dict(trace_symbol=True,independent_metric_jet=True)
def pencils():
    # 15 alternating pairs and six output coordinates.
    C=s.Matrix(6,6,s.symbols('c:36'))
    mats=[linear(U) for U in basis]
    system=[]
    for i in range(6):
        for j in range(i):
            system.extend(list(mats[j]*C[:,i]-mats[i]*C[:,j]))
    rows=s.linear_eq_to_matrix(system,list(C))[0]
    kernel=rows.nullspace()
    assert len(kernel)==1 and kernel[0].reshape(6,6)==s.eye(6)
    ranks=[linear(s.diag(*v)).rank() for v in [(1,0,0),(1,2,0),(1,2,-3)]]
    assert ranks==[3,4,6]
    return dict(matrix=list(rows.shape),rank=rows.rank(),solution='scalar identity',cofactor_ranks=ranks)
def shifted():
    b,eta,shift,cs=s.symbols('b eta shift cs',nonzero=True)
    p=sym(s.symbols('p:6'));S=sym(s.symbols('r:6'));m=p+eta*S+shift*I
    A=2*cs/b*(m-m.trace()*I/2)
    Y=eta*A-b*I
    for D in basis:
        u=2*cs/b*(D-D.trace()*I/2)
        eq(J(Y,u)-J(A,eta*u),2*cs*D)
        # Vary S on the very same solution. Only the canonical shift changes.
        eq(J(Y,eta*u)-J(A,eta*eta*u),2*cs*eta*D)
    return dict(checked=12,spatial_remainder='proportional to divergence of S')
def degenerate():
    # Compute with S=z X directly, not with the predicted spatial variation.
    z,t=s.symbols('z t')
    X=basis[3];n=s.Matrix([1,0,0])
    P=-I+t*X
    R=I-2*z*X;d=s.sqrt(R.det());i=R.inv()
    A=d*i
    Y=d*(2*i*P*i-(i*P).trace()*i)
    def at(f):return f.subs(z,0)
    eq(at(A),I)
    for v in basis:
        dY=2*v-v.trace()*I
        eq(-J(at(A),dY),2*v)
    flux=-J(at(Y),at(A.diff(z)))+J(at(A),at(Y.diff(z)))
    drift=s.simplify((n.T*flux*n)[0])
    zero(drift-16*t)
    return dict(F0=str((at(A)*P).trace()),drift=str(drift),momentum_conditions=6)
if __name__=='__main__':
    if Path('cofactor.json').exists():raise FileExistsError('Fresh folder required')
    if psutil.virtual_memory().available<2**30:raise MemoryError()
    print('COFACTOR',os.getpid(),flush=True)
    save('cofactor',dict(principal=principal(),pencil=pencils(),canonical=shifted(),
                         degenerate=degenerate(),sympy=s.__version__))
