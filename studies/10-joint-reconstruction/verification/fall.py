"""Whole-field Rindler test. Natural units, fixed spatial proper step.
Only the starting profile is supplied to the discrete Hamiltonian integrator.
"""
from fd import *
G=.02
end=10.
def profile(x,w):
    b=math.sqrt(1.-w*w)
    return np.sqrt(2*b*b/(1+w*np.cosh(2*b*x)))
def truth(t,x,w):
    ch=math.cosh(G*t);sh=math.sinh(G*t)
    X=(1/G+x)*ch-1/G;T=(1/G+x)*sh
    b=math.sqrt(1-w*w)
    q=profile(X,w)*np.exp(1j*w*T)
    grad=-w*b*np.sinh(2*b*X)/(1+w*np.cosh(2*b*X))
    return (1/ch-1)/G,q,(sh*grad+1j*w*ch)*q
def evolve(a,w,bypass=False,limit=32,sub=6):
    n=round(2*limit/a)
    x=np.linspace(-limit,limit,n+1)
    N=1+G*x;L=.5*(N[1:]+N[:-1]);W=np.ones_like(N) if bypass else N
    assert N.min()>0 and abs(a-(x[1]-x[0]))<1.e-12
    q=profile(x,w).astype(complex);q[[0,-1]]=0.
    state=np.stack([q,1j*w*q])
    def fun(z):
        f,p=z
        h=f.real**2+f.imag**2
        F=L*(f[1:]-f[:-1])/a**2
        force=-(N+W*(-2*h+.75*h*h))*f
        force[1:-1]+=F[1:]-F[:-1]
        return np.stack([N*p,force])
    def obs(z):
        f,p=z
        h=abs(f)**2
        E=.5*np.sum(L*abs(np.diff(f)/a)**2)+np.sum(.5*N*(abs(p)**2+h)+W*(-.5*h*h+.125*h**3))
        Q=(f.conj()*p).imag
        return np.array([a*E,a*Q.sum(),float(x@Q/Q.sum())])
    def dp(f,p):
        return -np.vdot(p[1:-1],.5*(f[2:]-f[:-2])).real
    # Separate initial momentum response from the acceleration of the charge centroid.
    E0,Q0,c0=obs(state)
    df,dpi=fun(state)
    impulse=-(dp(df,state[1])+dp(state[0],dpi))/(G*E0)
    dJ=(df[:-1].conj()*q[1:]+q[:-1].conj()*df[1:]).imag*L
    acc0=dJ.sum()/(G*Q0)
    steps=round(end*sub/a);dt=end/steps
    samples=[]
    for j in range(steps):
        b=fun(state);c=fun(state+.5*dt*b)
        d=fun(state+.5*dt*c);e=fun(state+dt*d)
        state+=dt*(b+2*c+2*d+e)/6
        if (j+1)*5%steps==0:
            t=(j+1)*dt
            st=obs(state)
            samples.append([t,float(st[2]),truth(t,x,w)[0]])
    E,Q,center=obs(state);target,f,p=truth(end,x,w)
    row=[a,float(center),abs(float(center)-target),peak(f-state[0]),peak(p-state[1]),
         abs(float(E/E0)-1),abs(float(Q/Q0)-1),float(impulse),float(acc0)]
    assert np.isfinite(row).all() and max(row[5:7])<1.e-6
    return row,samples,state
def main():
    if psutil.virtual_memory().available<2**30:raise MemoryError()
    print('FALL',os.getpid(),flush=True)
    groups=[]
    for w in (.6,.8):
        rows=[];wr=[]
        for a in (.2,.1,.05,.025):
            v,s,y=evolve(a,w);rows.append(v)
            bad,b,_=evolve(a,w,True);wr.append(bad)
        comparison=evolve(.025,w,sub=12)[2]
        timeerr=peak(comparison-y)
        larger=evolve(.025,w,limit=40)[2][:,320:-320]
        sizeerr=peak(larger-y)
        assert rows[-1][2]<rows[-2][2] and rows[-1][3]<rows[-2][3]
        print('TRAVEL',w,'%.7g %.7g %.7g %.7g'%(rows[-1][2],wr[-1][2],timeerr,sizeerr),flush=True)
        groups.append(dict(w=w,universal=rows,bypass=wr,travel=s,wrong=b,time_error=timeerr,box_error=sizeerr))
    save("fall",dict(G=G,end=end,columns=['a','center','center_error','field_error','p_error',
        'relative_energy','relative_charge','force_ratio','centroid_ratio'],groups=groups))
if __name__=='__main__':
    if Path('fall.json').exists():raise FileExistsError('Use fresh folder')
    main()
