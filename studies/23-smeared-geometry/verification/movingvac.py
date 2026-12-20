"""Periodic polarized field, plus Fourier convention, hbar=1.
Each vector is the creation coefficient of the mode opposite the Fourier index.
"""
from fd import *
def scale(n):
    h=2*math.pi/n;t=1+h*np.arange(n//4+3)
    b=np.empty_like(t)
    b[0]=math.sqrt(t[0])*(1+h*h/(16*t[0]**2))
    for i,w in enumerate(t[:-1]+.5*h):b[i+1]=w/b[i]
    return t,b,t/b**2
def modes(n):
    h=2*math.pi/n
    a=2*math.pi*np.fft.fftfreq(n)
    theta=abs(a);s=np.sin(theta);special=[0,n//2]
    s[special]=1.
    v=(1/np.sqrt(2*s)).astype(complex)
    u=v*np.exp(-1j*theta)
    u[special]=1/math.sqrt(2*h)
    v[special]=(np.array([1.,-1.])+1j*h)/math.sqrt(2*h)
    return a,u,v
def trajectory(n):
    t,b,c=scale(n);a,u,v=modes(n)
    yield 0,u,v
    for j in range(1,n//4):
        u,v=v,2*c[j]*np.cos(a)*v-u
        yield j,u,v
def norm2(x):return float(2*np.vdot(x,x).real)
def pair(m,x):
    return x*x[(m-np.arange(len(x)))%len(x)]
def observe(n,m,j,u,v,filtering=True):
    h=2*math.pi/n;t,b,c=scale(n)
    s=b[j+1]/b[j]
    ang=2*math.pi*np.fft.fftfreq(n)
    f=np.cos(ang/2)**2 if filtering else np.ones(n)
    if filtering:f[n//2]=0.
    A=f*u;D=f*v*np.exp(-1j*ang)
    old=pair(m,D/math.sqrt(s)-math.sqrt(s)*A)/(4*h)
    grad=pair(m,D-A)/(4*h)
    new=grad+(c[j+1]-1)/(2*h)*pair(m,D)
    source=(s-1)/4*pair(m,A)
    end=(b[j+2]/b[j+1]-1)/4*pair(m,D)
    return old,new,grad,source,end
def check(n):
    h=2*math.pi/n;t,b,c=scale(n)
    theta=h*np.arange(1,n//2)
    s=np.sin(theta)
    d=np.minimum(np.arange(1,n//2),n//2-np.arange(1,n//2))
    al=np.ones(len(s),complex);be=al*0
    err=wronskian=bound=0.
    for j,u,v in trajectory(n):
        if j:
            a=(c[j]-1)*np.cos(theta)/s
            A=np.exp(-1j*theta)*(1+1j*a)
            B=np.exp(-1j*theta)*1j*a
            al,be=A*al+B*be.conj(),A*be+B*al.conj()
        direct=(u[1:n//2]-np.exp(-1j*theta)*v[1:n//2])/(1j*np.sqrt(2*s))
        err=max(err,peak(direct-be))
        wronskian=max(wronskian,peak(abs(al)**2-abs(be)**2-1))
        bound=max(bound,peak(abs(be)*d*d))
    old,new,g,q,p=observe(n,0,j,u,v)
    low=2*float(np.sum(abs(be[d==np.arange(1,n//2)])**2))
    twin=2*float(np.sum(abs(be[d<np.arange(1,n//2)])**2))
    e=peak(old+(p-q)/h-new)
    assert err<1e-7 and wronskian<1e-8 and e<1e-7
    return [n,peak(b/np.sqrt(t)-1-h*h/(16*t*t)),bound,err,wronskian,e,
          norm2(old),norm2(g),norm2(new),low,twin]
if __name__=='__main__':
    if Path('movingvac.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('MOVINGVAC',os.getpid(),flush=True)
    rows=[]
    for n in (32,64,128,256,512,1024,2048,4096):
        if time.perf_counter()-t0>205:raise TimeoutError()
        z=check(n);rows.append(z)
        print('M',n,*['%.5g'%z[i] for i in (2,6,8,9,10)],flush=True)
    save('movingvac',dict(rows=rows,columns=['N','rescale_error','beta_weighted',
       'independent_beta','symplectic_error','boundary_identity','old_variance','gradient_variance',
       'dressed_variance','created_lower','created_upper']))
