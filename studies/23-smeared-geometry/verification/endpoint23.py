"""Two endpoint windows at equal proper radius on a prescribed smooth background.
All two-creator coefficients, including the zero Fourier component; hbar=1.
"""
from movingvac import *
from rodwindow import reference,lengths
def weights(n,step,center,radius):
    h=2*math.pi/n;t=1+step*h
    phi,lam=reference(t,h*np.arange(n))
    q,z,total=lengths(t,lam,h)
    r=np.abs(z-z[center])
    a=np.maximum(0.,1-(np.minimum(r,total-r)/radius)**2)**8*q
    for i in (0,1):a[i::2]/=(2*a[i::2].sum())
    assert peak(a.sum()-1)<1e-12
    return np.fft.fft(a)
def test(n,width):
    t,b,c=scale(n);h=2*math.pi/n
    ang=2*math.pi*np.fft.fftfreq(n)
    end=n//4;k=end//2
    plus=np.exp(-1j*ang)
    a=weights(n,0,0,width);g=weights(n,end,k,width)
    bdiff=g-a*plus**k
    assert peak(bdiff[[0,n//2]])<1e-10
    tdiff=-2j*np.sin(ang)
    tdiff[[0,n//2]]=1.
    z=bdiff/tdiff;z[[0,n//2]]=0
    w=np.cos(.5*ang)**2;w[n//2]=0.
    idx=(np.arange(n)[:,None]+np.arange(n)[None,:])%n
    def square(x):return x[:,None]*x[None,:]
    old=[0.,0.];new=0.
    endpoint=0.;loc=[0,0]
    for j,u,v in trajectory(n):
        f=w*u;d=w*v;rate=b[j+1]/b[j]
        if j==0:initial=(rate-1)/h*a[idx]*square(f)
        if j==end-1:final=(b[j+2]/b[j+1]-1)/h*g[idx]*square(d)
        R=plus*d;L=plus.conj()*d
        o=[square(X/math.sqrt(rate)-math.sqrt(rate)*f) for X in (R,L)]
        for path in (0,1):
            i=(j>=3*end//4) if path==0 else (j<end//4)
            mask=(a*plus**loc[path])[idx]
            old[path]=old[path]+mask*o[int(i)]
            if path==0:
                new=new+mask*(square(R-f)+2*(c[j+1]-1)*square(R) if not i else
                           square(L-f)+2*(c[j+1]-1)*square(L))
            loc[path]+=-1 if i else 1
    assert loc==[k,k]
    endpoint=z[idx]*(o[0]-o[1])
    corrected=z[idx]*(square(R-f)-square(L-f)+2*(c[end]-1)*(square(R)-square(L)))
    A=(old[0]+endpoint)/(4*n*h);B=(old[1]+endpoint)/(4*n*h)
    C=(new+corrected+h*(initial-final))/(4*n*h)
    diff=peak(A-B);delta=peak(A-C)
    zero=norm2(A[0])+norm2(A[1:,0])
    assert max(delta,diff)<1.e-8
    return [n,width,norm2(A),norm2(old[0]/(4*n*h)),norm2(endpoint/(4*n*h)),diff,delta,zero]
if __name__=='__main__':
    if Path('endpoint23.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('ENDPOINT23',os.getpid(),flush=True)
    data=[]
    for n in (64,96,128,192,256,384,512):
        if time.perf_counter()-t0>200:raise TimeoutError()
        z=test(n,.74);data.append(z)
        print('WINDOW',n,'%.8g %.3g %.3g'%(z[2],z[5],z[6]),flush=True)
    save('endpoint23',dict(rows=data,columns=['N','radius','variance','without_transport',
      'correction_variance','path_error','rewrite_error','zero_pairs']),
       ('movingvac.py','rodwindow.py'))
