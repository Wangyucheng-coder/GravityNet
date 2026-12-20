"""Initial finite-size forces and freely evolved charge in a curved external metric.
The two-component real scalar is written as a complex scalar. c=m=1.
"""
from fall import profile
from fd import *
from scipy.integrate import simpson,solve_ivp
A=.2;B=.1
def lapse(k,x):return 1+A*np.sin(k*x)+B*(1-np.cos(k*x))
def derivative(k,x):return k*(A*np.cos(k*x)+B*np.sin(k*x))
def src(x,w):
    f=profile(x,w)
    q=math.sqrt(1-w*w)
    d2=(w*q*np.sinh(2*q*x)*f/(1+w*np.cosh(2*q*x)))**2
    return .5*(w*w*f*f+d2+f*f*(1-f*f/2)**2),w*f*f
def static(k,w):
    x=np.linspace(-48,48,48001)
    rho,q=src(x,w)
    def avg(u,f):return float(simpson(u*f,x=x)/simpson(u,x=x))
    force=avg(rho,derivative(k,x))/(A*k)
    charge=avg(q,lapse(k,x)*derivative(k,x))/(A*k)
    R=avg(rho,x*x);S=avg(q,x*x)
    r0=1-.5*k*k*R;s0=1-.5*(1-3*B)*k*k*S
    r4=avg(rho,x**4)*k**4/24
    s4=(1+17*B)*avg(q,x**4)*k**4/24
    assert abs(force-r0)<=r4+1e-12 and abs(charge-s0)<=s4+1e-12
    return [k,force,charge,R,S,force-r0,charge-s0]
def lattice(k,w,h,R=36,advance=False):
    x=np.linspace(-R,R,round(2*R/h)+1)
    f=profile(x,w).astype(complex);f[[0,-1]]=0.
    z=np.stack((f,1j*w*f))
    N=lapse(k,x);G=k*A
    L=(N[:-1]+N[1:])/2
    def rhs(Y):
        u,p=Y
        r=abs(u)**2
        a=-N*(1-2*r+.75*r*r)*u
        a[1:-1]+=np.diff(L*np.diff(u))/(h*h)
        return np.stack((N*p,a))
    def P(u,p):return -.5*np.vdot(p[1:-1],u[2:]-u[:-2]).real
    u,p=z;v,a=rhs(z)
    q=(u.conj()*p).imag
    M=.5*(h*np.sum(abs(p)**2+abs(u)**2*(1-abs(u)**2/2)**2)+np.sum(abs(np.diff(u))**2)/h)
    grav=-(P(v,p)+P(u,a))/(G*M)
    acc=np.sum(L*(v[:-1].conj()*u[1:]+u[:-1].conj()*v[1:]).imag)/(G*h*q.sum())
    if not advance:return [float(grav),float(acc)]
    steps=round(60/h);dt=10/steps
    for j in range(steps):
        k1=rhs(z);k2=rhs(z+k1*dt/2)
        k3=rhs(z+k2*dt/2);k4=rhs(z+k3*dt)
        z+=dt*(k1+2*k2+2*k3+k4)/6
    q1=(z[0].conj()*z[1]).imag
    assert abs(q1.sum()/q.sum()-1)<1.e-7
    return float(np.dot(q1,x)/q1.sum())
def point(k):
    def dot(t,y):
        x,p=y
        return [lapse(k,x)*p/math.sqrt(1+p*p),-derivative(k,x)*math.sqrt(1+p*p)]
    s=solve_ivp(dot,[0,10],[0.,0.],method='DOP853',rtol=1.e-13,atol=1.e-14)
    assert s.success
    return float(s.y[0,-1])
def main():
    print('TIDAL',os.getpid(),flush=True)
    if psutil.virtual_memory().available<2**30:raise MemoryError()
    out=[]
    for w in (.6,.8):
        K=(.2,.1,.05,.025)
        refs=[static(k,w) for k in K]
        obs=[]
        for h in (.1,.05,.025,.0125):
            err=max(np.max(abs(np.array(lattice(k,w,h))-r[1:3])) for k,r in zip(K,refs))
            outpoint=lattice(.1,w,h,36,True)
            obs.append([h,float(err),outpoint])
        size=abs(obs[-1][2]-lattice(.1,w,.0125,44,True))
        print('CHECK',w,obs[-1],size,flush=True)
        assert obs[-1][1]<obs[-2][1]/3 and size<1.e-6
        out.append(dict(w=w,continuous=refs,finite=obs,domain_change=size))
    save('tidal',dict(point=point(.1),groups=out,
       columns=['k','force_ratio','centroid_ratio','R_energy2','R_charge2','force_after_k2','charge_after_k2'],
       finite_columns=['proper_step','max_initial_error','charge_position_at_10']),('fall.py',))
if __name__=='__main__':
    if Path('tidal.json').exists():raise FileExistsError("Use a new folder")
    main()
