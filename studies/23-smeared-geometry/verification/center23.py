"""Directional derivative of a proper-width readout and the sharp-anchor obstruction."""
from rodwindow import *
from scipy.integrate import cumulative_trapezoid
from scipy.special import roots_legendre,digamma
def sm(x,r):return np.maximum(0.,1.-(x/r)**2)**8
def primitive(f,dx):return cumulative_trapezoid(f,dx=dx,initial=0.)
def V(m,t):
    a=digamma(m)+np.euler_gamma
    b=digamma(m+1)+np.euler_gamma
    return (m*m-1)/(48*m)+1/(16*m)+(2+2*a+2*b)/(128*m*t*t)
def independent(m,t,R=25000):
    k=np.arange(-R,m+R+1,dtype=float);l=m-k
    a=np.maximum(1,abs(k));b=np.maximum(1,abs(l))
    pair=(1j*(l*a+k*b)/m-.5/t)/(8*np.sqrt(a*b))
    tail=2*np.sum(1/(R+np.arange(1,m+1)))/(128*t*t*m)
    return 2*float(np.vdot(pair,pair).real)+float(tail)
def make(n,t,r):
    h=2*math.pi/n
    z=np.arange(n)*h-math.pi
    U=.68*j0(2*t);D=.68*2*j1(2*t)
    q,lam=reference(t,z);mu=density(t,lam)
    prime=2*t*U*D*np.sin(4*z)
    arc=primitive(mu,h);length=arc[-1]+.5*h*(mu[0]+mu[-1])
    center=9*n//16
    def read(index):
        K=sm(arc-arc[index],r)
        Z=(mu*K).sum()*h
        part=primitive(K*prime,h)
        jump=-mu[index]*part[-1]/(4*Z)
        step=(np.sign(np.arange(n)-index)+1)*.5
        b=mu/Z*(K+.25*(part-step*part[-1]))
        return b,jump
    fixed,jump=read(center)
    sym,sjump=read(n//2)
    # A known smooth distribution of possible center labels, fixed in reference arclength.
    w=.18;ds=length/n;s=np.arange(n)*ds
    rho=sm(s-arc[center],w);rho/=rho.sum()*ds
    deriv=np.interp(s,arc,prime/mu)
    W=sm(np.minimum(s,length-s),r)
    def conv(q):return np.fft.irfft(np.fft.rfft(W)*np.fft.rfft(q),n)*ds
    A=conv(rho);B=conv(deriv)
    kernel=(A+.25*primitive(A*deriv-rho*B,ds))/(W.sum()*ds)
    spread=mu*np.interp(arc,s,kernel)
    small=None
    if n<=65536:
        # Recompute the nonlinear observable on perturbed geometries, including the window.
        xi,wt=roots_legendre(44)
        probs=sm(w*xi,w)*wt;probs/=probs.sum()
        centers=np.interp(arc[center]+w*xi,arc,z)
        def check(delta):
            l=lam+delta
            q=density(t,l);s=primitive(q,h)
            def val(a):
                u=sm(s-a,r)*q
                return float((l*u).sum()/u.sum())
            return np.array([val(s[center]),val(s[n//2]),
                      sum(v*val(x) for v,x in zip(probs,np.interp(centers,z,s)))])
        direct=[]
        for direction in (np.ones(n),.3+.21*np.sin(7*z)-.27*np.cos(4*z),np.sin(2*z)):
            exact=h*np.stack([fixed,sym,spread])@direction
            eps=3.e-5
            estimate=(check(eps*direction)-check(-eps*direction))/(2*eps)
            direct.append(peak(exact-estimate))
        small=direct
    v=np.arange(1,8193,dtype=float)
    coeff=h*np.fft.fft(np.stack([fixed,sym,spread]),axis=1)[:,1:len(v)+1]
    cumulative=(8/math.pi**2)*np.cumsum(abs(coeff)**2*V(v,t)[None,:],axis=1)
    rate=jump**2/(6*math.pi**2)
    out=[]
    for M in [32,64,128,256,512,1024,2048,4096]:
        inc=cumulative[:,2*M-1]-cumulative[:,M-1]
        out.append([M,cumulative[:,M-1].tolist(),inc.tolist(),float(inc[0]/(rate*math.log(2)))])
    return [n,float(jump),float(sjump),float(rate),small,out]
if __name__=='__main__':
    if Path('center23.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('CENTER23',os.getpid(),flush=True)
    t=1.11;r=.47
    m=[1,2,3,5,13,64]
    compare=[float(abs(V(k,t)-independent(k,t))) for k in m]
    assert max(compare)<1e-10
    small=make(65536,t,r);large=make(524288,t,r)
    print('WINDOW',small[:5],large[-1][-1],flush=True)
    assert max(small[4])<2.e-5 and abs(large[-1][-1][3]-1)<.02
    save('center23',dict(time=t,width=r,center=math.pi/8,blur=.18,modes=m,comparison=compare,
       samples=[small,large],columns=['num','jump','symmetric_jump','rate','directional_error',
          'cutoffs'],cut_columns=['M','variance','octave_increment','ratio_to_prediction'],
       alternatives=['moving_sharp','symmetric','moving_spread']),('rodwindow.py',))
