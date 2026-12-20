"""Direct four-creator norm of the relative-length quadratic insertion.
The zero spatial *primitive* is excluded; the zero field oscillator is included.
"""
from fd import *
from scipy.special import hankel1,roots_legendre
def tuples(cut):
    # Lexicographically ordered nondecreasing quadruples with zero total momentum.
    out=[]
    for i in range(-cut,1):
        y=np.arange(i,cut+1)
        j,k=np.meshgrid(y,y,indexing='ij')
        m=-i-j-k
        mask=(j<=k)&(k<=m)&(m<=cut)
        out.append(np.stack([np.full(mask.sum(),i,dtype=int),j[mask],k[mask],m[mask]],-1))
    a,b,c,d=np.concatenate(out).T
    same=(1+(a==b).astype(int))*(1+(b==c).astype(int)+(a==c))*(1+(c==d).astype(int)+(b==d)+(a==d))
    return np.stack([a,b,c,d]),np.sqrt(same)
def waves(k,t):
    z=np.maximum(1,abs(k))
    a=math.sqrt(math.pi*t)/2*np.exp(1j*math.pi/4)
    f=a*hankel1(0,z*t)
    d=.5*f/t-a*z*hankel1(1,z*t)
    f[k==0]=math.sqrt(t/2)*(1+1j*math.log(t))
    d[k==0]=.5*f[k==0]/t+1j/math.sqrt(2*t)
    assert peak(2*(f.conj()*d).imag-1)<2.e-11
    return f,d
def matrix(k,t):
    f,d=waves(k,t);a=k*f
    y=k[:,None]+k[None,:];keep=(y!=0)
    return keep*((np.outer(a,d)+np.outer(d,a))/(4*np.where(keep,y,1))-
            np.outer(f,f)/(8*t))
def norm(B,mask):return float(np.vdot(B[mask],B[mask]).real)
def run(M,T,R):
    k=np.arange(-M,M+1)
    X,f=tuples(M)
    a,b,c,d=X+M
    def kernel(t):
        C=matrix(k,t)
        return (32/math.pi**2)*(C[a,b]*C[c,d]+C[a,c]*C[b,d]+C[a,d]*C[b,c])/f
    def integral(steps):
        x,w=roots_legendre(steps)
        w=w*(1-x*x)**8;w=w/w.sum()
        B=np.zeros(len(a),complex)
        for v,y in zip(w,x):
            if time.perf_counter()-t0>215:raise TimeoutError()
            B+=v*kernel(T+R*y)
        return B
    raw=kernel(T)
    truncated=raw*np.prod(np.sinc(X*.35/(2*math.pi))**2,axis=0)
    B=integral(64);C=integral(112)
    err=float(np.linalg.norm(B-C))
    assert err<1.e-7
    # A pure two-pair test with four distinct oscillators and no opposite labels.
    n=X[2]+X[3]
    u=X[2];v=-X[1]
    subset=(u*5>=n)&(4*u<=n)&(v*3>=n)&(5*v<=2*n)&(n>=60)
    maxk=np.max(abs(X),axis=0)
    rows=[]
    for l in (4,8,12,16,24,32,48,64,80,96):
        mask=maxk<=l
        rows.append([l,int(mask.sum()),norm(raw,mask),norm(C,mask),norm(truncated,mask),
                   int((mask&subset).sum()),norm(raw,mask&subset),norm(C,mask&subset)])
    return dict(rows=rows,columns=['max_mode','tuples','fixed','time_window','filtered_field',
                'subset_size','subset_fixed','subset_time'],quadrature=err,
                target_time=T,time_radius=R,field_width=.35)
if __name__=='__main__':
    if Path('volume23.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('VOLUME23',os.getpid(),flush=True)
    data=run(96,1.11,.23)
    print('QUAD',data['quadrature'],data['rows'][-1],flush=True)
    save('volume23',data)
