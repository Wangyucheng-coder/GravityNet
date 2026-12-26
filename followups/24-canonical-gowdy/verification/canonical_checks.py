"""Exact algebra controls for the ordering, clock, and length arguments."""
from functools import lru_cache
from itertools import product
import hashlib
import json
from math import comb
import os
from pathlib import Path
import platform
import sys
import time
import psutil
import sympy as s

x = s.symbols('q0 q1', real=True)
p = s.symbols('p0 p1', real=True)
hbar = s.symbols('hbar', positive=True)
zero = (0,0)

def multi(beta):
    return product(*(range(k+1) for k in beta))

def sub(a,b):
    return tuple(u-v for u,v in zip(a,b))

def add(a,b):
    return tuple(u+v for u,v in zip(a,b))

def choose(a,b):
    return comb(a[0],b[0])*comb(a[1],b[1])

@lru_cache(maxsize=None)
def dx(a,beta):
    return s.diff(a,x[0],beta[0],x[1],beta[1])

def reduce(a):
    return {k:r for k,v in a.items() if (r:=s.expand(v)) != 0}

def weyl(f):
    result={}
    for b,a in s.Poly(f,*p).terms():
        for c in multi(b):
            r = sub(b,c)
            coeff = choose(b,c)*dx(a,c)*(-s.I*hbar)**sum(b)/2**sum(c)
            result[r]=result.get(r,0)+coeff
    return reduce(result)

def compose(a,b):
    result={}
    for i,ai in a.items():
        for j,bj in b.items():
            for k in multi(i):
                d = add(sub(i,k),j)
                result[d] = result.get(d,0)+choose(i,k)*ai*dx(bj,k)
    return reduce(result)

def difference(a,b,div=1):
    return reduce({m:(a.get(m,0)-b.get(m,0))/div for m in set(a)|set(b)})

def poisson(a,b):
    return s.expand(sum(s.diff(a,q)*s.diff(b,pp)-s.diff(a,pp)*s.diff(b,q)
                        for q,pp in zip(x,p)))

def discrepancy(a,b):
    aw,bw = map(weyl,(a,b))
    comm = difference(compose(aw,bw),compose(bw,aw),s.I*hbar)
    return difference(comm,weyl(poisson(a,b)))

def verify_ordering():
    q0,q1=x
    p0,p1=p
    t0,t1=(1+q0**4)*p0**2,(2+q1**2)*p1**2
    v0=(q1-q0)**4+q0**2*q1
    v1=q0**2*q1**2+(q1+q0)**3
    a,b=(2*t0-3*t1+2*v0-3*v1,5*t0+7*t1+5*v0+7*v1)
    d0,d1=p0*(q1-q0)+2*p1*q0,3*p1*(q0-q1)+p0*q1
    residual={k:len(discrepancy(f,g)) for k,f,g in
              (("CC",a,b),("DC",d0,a),("DD",d0,d1))}
    assert not any(residual.values())
    bad=discrepancy(q1**2*p0**2,q0**2*p1**2)
    rhs=2*hbar**2*(q0*p0-q1*p1)
    assert difference(bad,weyl(rhs)) == {}
    return {"differential_operator_nonzero_coefficients":residual,
            "cross_site_momentum_control_exact_Moyal_term":str(rhs),
            "negative_control_terms":len(bad)}

def verify_clock():
    # Use the independent positive square-root variables r=-c+v, v=sqrt(c*c-d).
    r,v = s.symbols('r v',positive=True)
    c = v-r
    d = c*c-v*v
    f=s.sqrt(r)
    f_c = -f/(2*v)
    f_d = -1/(4*f*v)
    residual=s.simplify(f_c**2+2*f*f_d-4*d*f_d**2)
    assert residual == 0
    for sigma in (-1,1):
        p2 = 5 + sigma*4
        assert p2**2-10*p2+9 == 0
    return {"density_bracket_coefficient":str(residual),
            "clock_example_normalized_C":-5,
            "clock_example_normalized_momentum_squared":9,
            "positive_norm_branch":{"p_phi":3,"clock_spacetime_gradient_squared":-8},
            "spacelike_branch":{"p_phi":1,"clock_spacetime_gradient_squared":8}}

def verify_threshold():
    eye=s.eye(2)
    a=s.diag(2,s.Rational(1,8))
    proj=s.Matrix([[4,2],[2,1]])/5
    b=3*eye/4+17*proj/4
    ab=b-a
    assert ab[0,0]>0 and ab.det()>0
    difference_eigenvalues = sorted((proj-s.diag(1,0)).eigenvals(), key=float)
    assert difference_eigenvalues == [-s.sqrt(5)/5,s.sqrt(5)/5]
    return {"determinant_of_positive_arc_increment":str(ab.det()),
            "naive_threshold_difference_eigenvalues":[str(k) for k in difference_eigenvalues]}

def main():
    if platform.node().split('.')[0].casefold()!='accel' or os.name!='nt':
        raise SystemExit("This run is bound to the designated Windows PC ACCEL.")
    if psutil.virtual_memory().available < 3*1024**3:
        raise RuntimeError("Available memory is below 3 GiB")
    out=Path(sys.argv[1]) if len(sys.argv)==2 else Path("canonical_checks.json")
    if len(sys.argv)>2 or out.exists():
        raise SystemExit("Pass at most one new output path.")
    wall,cpu=time.perf_counter(),time.process_time()
    result={"evidence":"exact-check","host":platform.node(),
            "python":platform.python_version(),"sympy":s.__version__,
            "operator_ordering":verify_ordering(),"local_scalar_clock":verify_clock(),
            "proper_length_threshold_control":verify_threshold(),
            "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "resources":{"wall_seconds":time.perf_counter()-wall,
                         "cpu_seconds":time.process_time()-cpu,
                         "peak_working_set_bytes":getattr(psutil.Process().memory_info(),"peak_wset",None)}}
    with out.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    print("GN24_DONE exact",result["resources"])

if __name__=="__main__":
    main()

