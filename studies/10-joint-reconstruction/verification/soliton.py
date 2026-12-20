"""Binding and inertia of two real fields with a rotating internal phase.
Units c=m=1. The pressure integral is tested, not imposed at the boundary.
"""
from fd import *
from scipy.integrate import solve_bvp,simpson
import sympy as s
def exact1():
    w=s.symbols('w',positive=True)
    # f=sqrt(h). Check the first integral after eliminating b^2=1-w^2.
    t=s.symbols('t',real=True)
    q=2*(1-w*w)/(1+w*t)
    test=w*w*(1-w*w)*(t*t-1)/(1+w*t)**2-(1-w*w-q+q*q/4)
    assert s.factor(test)==0
    def domain(w):
        a=math.sqrt(1-w*w)
        r=np.linspace(-50.,50.,30001)
        h=2*a*a/(1+w*np.cosh(2*a*r))
        d2=h*(w*a*np.sinh(2*a*r)/(1+w*np.cosh(2*a*r)))**2
        rho=.5*(w*w*h+d2+h*(1-h/2)**2)
        m=a+w*w*math.acosh(1/w)
        Q=2*w*math.acosh(1/w)
        err=max(abs(simpson(rho,x=r)-m),abs(simpson(w*h,x=r)-Q))
        assert err<1.e-10 and m<Q
        return [w,m,Q,float(err)]
    return [domain(w) for w in (.6,.8)]
def force(w,f):
    return f*((1-w*w)-2*f*f+.75*f**4)
def trial(w,R,n,tol):
    k=math.sqrt(1-w*w)
    high=math.sqrt((4+2*math.sqrt(1+3*w*w))/3.)
    def ode(r,y):return np.vstack((y[1],force(w,y[0])))
    def boundary(a,b):return np.array([a[1],b[1]+(k+1/R)*b[0]])
    pts=np.linspace(0,R,n)
    attempts=[]
    for factor in (1.,1.24,.82,1.55,.65,1.9):
        r0=factor/(w*w)
        seed=high/np.sqrt(1+np.exp(2*k*(pts-r0)))
        deriv=-k*seed*(1-(seed/high)**2);deriv[0]=0
        z=solve_bvp(ode,boundary,pts,np.array([seed,deriv]),S=np.diag([0.,-2.]),
                    tol=tol,max_nodes=10000)
        attempts.append([factor,int(z.status),float(z.y[0,0])])
        if z.success and z.y[0,0]>.3 and min(z.y[0])>-1.e-8 and max(z.y[1])<1.e-7:
            break
    else:raise RuntimeError(str((w,R,attempts)))
    r=np.linspace(0,R,20001)
    f,p=z.sol(r)
    h=f**2
    V=.5*h*(1-.5*h)**2
    rho=.5*(w*w*h+p*p)+V
    stress=.5*w*w*h-p*p/6-V
    def integral(q):return float(simpson(4*math.pi*r*r*q,x=r))
    E=integral(rho);Q=integral(w*h)
    inertial=integral(w*w*h+p*p/3)
    pressure=integral(stress)
    uncoupled=E-integral(V-.5*h)
    # Independent, fourth-order 5-point second derivative on a uniform grid.
    dr=r[1]
    df=(f[:-4]-8*f[1:-3]+8*f[3:-1]-f[4:])/(12*dr)
    d2=(-f[:-4]+16*f[1:-3]-30*f[2:-2]+16*f[3:-1]-f[4:])/(12*dr*dr)
    residual=d2+2*df/r[2:-2]-force(w,f[2:-2])
    err=float(max(abs(residual)))
    assert abs(pressure/E)<1.e-6 and abs(inertial/E-1)<1.e-6
    assert abs(inertial-E-pressure)<1.e-10*E and abs(f[-1])<1.e-5
    return dict(R=R,n=n,tol=tol,nodes=len(z.x),E=E,Q=Q,MI=inertial,S=pressure,
           ratio=E/inertial,bypass=uncoupled/inertial,binding=Q-E,
           radius=math.sqrt(integral(r*r*rho)/E),tail=float(f[-1]),fd_error=err,
           amplitude=float(f[0]),attempts=attempts,
           profile=[[float(a) for a in row] for row in np.stack([r,f,rho,stress],axis=1)[::500]] if R==36 else [])
def main():
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print("SOLITON",os.getpid(),flush=True)
    one=exact1()
    curves=[]
    for w in (.45,.6,.72):
        a=trial(w,28,281,2.e-7)
        b=trial(w,36,641,2.e-9)
        print('LUMP',w,b['E'],b['Q'],b['S'],b['fd_error'],flush=True)
        assert abs(a['E']/b['E']-1)<1.e-5
        curves.append(dict(w=w,coarse=a,fine=b))
    assert sum(q['fine']['binding']>0 for q in curves)>=2
    save('soliton',dict(line=one,radial=curves,columns=['r','f','rho','mean_stress'],sympy=s.__version__))
if __name__=='__main__':
    if Path('soliton.json').exists():raise FileExistsError('Use a fresh folder')
    main()
