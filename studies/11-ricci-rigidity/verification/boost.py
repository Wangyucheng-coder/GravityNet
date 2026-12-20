"""Exact local checks for the matter extension. The graph equations only equate
pairs of signed coefficients. A contradictory sign forces that component to zero.
"""
from fd import *
from itertools import combinations_with_replacement,product
import sympy as s
def rank(n):
    keys=list(combinations_with_replacement(range(4*n),3))
    adj={q:set() for q in keys}
    eq=[]
    def tag(a,i,b,j,c):return tuple(sorted([4*a+i,4*b+j,c]))
    for a,b,c in product(range(n),range(n),range(4*n)):
        for i in range(4):
            for j in range(i+1,4):
                eq.append((tag(a,i,b,j,c),tag(a,j,b,i,c)))
        for i in (1,2,3):
            eq.append((tag(a,i,b,i,c),tag(a,0,b,0,c)))
    for x,y in eq:
        adj[x].add(y);adj[y].add(x)
    seen=set();free=[]
    for k in keys:
        if k in seen:continue
        queue=[k];color={k:1};odd=False
        while queue:
            x=queue.pop()
            for y in adj[x]:
                if y in color:
                    if color[y]==color[x]:odd=True
                else:
                    color[y]=-color[x]
                    queue.append(y)
        seen.update(color)
        if not odd:free.append(color)
    assert len(free)==4*math.comb(n,3)
    for basis in free:
        assert len(basis)==6
        assert all(len(set(q%4 for q in key))==len(set(q//4 for q in key))==3 for key in basis)
        assert all(basis.get(x,0)+basis.get(y,0)==0 for x,y in eq)
    return [n,len(keys),len(eq),len(keys)-len(free),len(free)]
def invariants():
    z=s.Matrix(4,2,s.symbols('z:8'))
    a=s.symbols('a',positive=True)
    w=z[0,:];M=z[1:,:]
    X=z.T*s.diag(-1,1,1,1)*z;Y=M.T*M
    L=-(X.trace()+a*X.det())/2
    H=(Y.trace()+w.dot(w)+a*Y.det())/2
    def boost(i):
        return sum(z[i,j]*L.diff(z[0,j])+z[0,j]*L.diff(z[i,j]) for j in range(2))
    def defect(i):
        return sum(H.diff(z[0,j])*H.diff(z[i,j])-z[0,j]*z[i,j] for j in range(2))
    for i in range(1,4):
        assert s.expand(boost(i))==0
        t=s.symbols('t')
        assert s.expand(defect(i).subs({z[j,1]:t*z[j,0] for j in range(1,4)}))==0
    u=s.symbols('u')
    data=dict(zip(list(z),[u,0,1,0,0,1,0,0]))
    drift=s.diff(defect(1).subs(data),u)
    assert s.expand(drift-a)==0
    k=s.Matrix([1,1,0,0])
    T=s.hessian(L,list(z))
    symbol=s.Matrix(2,2,lambda b,c:s.expand(sum(k[i]*k[j]*T[2*i+b,2*j+c] for i in range(4) for j in range(4))).subs(data).subs(u,0))
    assert symbol!=s.zeros(2)
    return dict(three_boosts='exact',collinear_defect='0',independent_drift=str(drift),null_symbol=str(symbol))
if __name__=='__main__':
    if Path('boost.json').exists():raise FileExistsError('fresh directory')
    if psutil.virtual_memory().available<2**30:raise MemoryError()
    print('BOOST',os.getpid(),flush=True)
    save('boost',dict(labels=['fields','coefficients','equations','rank','free'],
                   ranks=[rank(i) for i in (2,3,4,6)],example=invariants(),sympy=s.__version__))
