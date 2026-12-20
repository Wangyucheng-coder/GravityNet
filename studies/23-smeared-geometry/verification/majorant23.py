"""A positive one-oscillator majorant and a frequency-sum tail estimate."""
from positive23 import *
def limit(k,d):
    if d>2*k:
        t=math.sqrt(d*d-4*k*k)
        return math.atanh(t/d)/t
    if d==2*k:return 1/d
    t=math.sqrt(4*k*k-d*d)
    return math.atan2(t,d)/t
def value(k,d,x):
    z=d*d-4*k*k
    if z>0:
        t=math.sqrt(z)
        u=math.cosh(t*x)-d*math.sinh(t*x)/t
    elif z==0:u=1.-d*x
    else:
        t=math.sqrt(-z)
        u=math.cos(t*x)-d*math.sin(t*x)/t
    assert u>0
    return math.exp(-d*x*.5)/math.sqrt(u)
def check(M,width,t=1.11,s=.25):
    K,D,_,_=make(M,t,width)
    k=float(np.linalg.norm(K));d=peak(eigvalsh(D))
    x=np.arange(-M,M+1);q=np.maximum(1,abs(x))*np.sinc(x*width/(2*math.pi))**4
    e=16/(width**4*M*M)
    S=float(q.sum()+e)
    z=(2+1/t)/(4*math.pi)*math.sqrt(2*e*(4*S/M**2+4*e))
    a=k+z;b=d+2*z
    T=limit(a,b)
    mean=err=aux=bound=None
    if T>2*s:
        mean=gaussian(K,D,s)[0]
        bound=value(a,b,s)
        err=bound-value(k,d,s)
        if M<=32:aux=ode(K,D,s)
        assert 1-1e-10<=mean<=bound+1e-10 and err>0.
    return [M,width,k,d,z,T,mean,err,aux,bound]
if __name__=='__main__':
    if Path('majorant23.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('MAJORANT23',os.getpid(),flush=True)
    rows=[]
    for w in (math.pi,math.pi/2,.8,.35):
        last=None
        for M in (16,32,64,128,256):
            if time.perf_counter()-t0>215:raise TimeoutError()
            r=check(M,w);rows.append(r)
            if r[6] is not None:
                if last:assert abs(r[6]-last[6])<r[7]+last[7]+1.e-10
                last=r
        print('C',w,r[5:8],flush=True)
    save('majorant23',dict(rows=rows,columns=['M','sigma','pair_hs','number_norm',
         'tail_pair','radius','vacuum_mean','tail_bound','ode_error','majorant']),
              ('positive23.py',))
