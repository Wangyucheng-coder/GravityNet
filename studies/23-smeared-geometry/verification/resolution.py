"""Smearing a field before taking a positive square is different from normal ordering."""
from movingvac import *
from scipy.special import j0,j1
def pulse(n):
    h=2*math.pi/n
    a=2*math.pi*np.fft.fftfreq(n)
    t,b,c=scale(n)
    for j,u,v in trajectory(n):pass
    z=b[j+1]/b[j]
    G=np.exp(-1j*a)*v/math.sqrt(z)-math.sqrt(z)*u
    def result(f):
        # Local variance of a centered Gaussian edge divided by h.
        y=float(np.sum(abs(G*f)**2)/(n*h**2))
        return [y,2*y*y]
    def hat(r):
        return (np.sinc(a*r/(2*math.pi))/np.sinc(a/(2*math.pi)))**2
    x=np.arange(n)
    width=n//16
    # Independent check via a finite two-pass real-space convolution.
    rng=np.random.default_rng(553+n)
    data=rng.normal(size=n)
    ck=np.mean([np.roll(data,i) for i in range(width)],axis=0)
    out=np.mean([np.roll(ck,-i) for i in range(width)],axis=0)
    dif=peak(np.fft.ifft(np.fft.fft(data)*hat(width))-out)
    assert dif<1.e-10
    return [n,*[result(hat(r)) for r in (1,3,width,width//2)],dif]
def curved(n):
    h=2*math.pi/n
    z=h*np.arange(n)
    t=1.+np.arange(n//4+1)*h
    amp=.68
    U=np.empty_like(t);U[:2]=amp*j0(2*t[:2])
    for j in range(1,len(t)-1):
        U[j+1]=(2*t[j]*math.cos(2*h)*U[j]-(t[j]-.5*h)*U[j-1])/(t[j]+.5*h)
    # Exact continuum longitudinal background used only to define the local width.
    def read(j,radius,adaptive):
        a=t[j];c=np.cos(2*z)
        V=amp*2*j1(2*a);Z=amp*j0(2*a)
        lam=.5*a*a*(4*Z**2+V**2)-a*Z*V*c*c
        F=np.exp(.5*lam)/math.sqrt(a)
        length=radius/np.sqrt(F) if adaptive else radius
        return U[j]*c*np.sinc(length/math.pi)**2
    def sample(rad,adapt):
        gap=err=0.
        for j in range(1,len(t)-1):
            A=read(j-1,rad,adapt);D=read(j+1,rad,adapt)
            B=np.roll(read(j,rad,adapt),-1);C=np.roll(B,2)
            wm=t[j]-h/2;wp=t[j]+h/2
            defect=(wp*D+wm*A-t[j]*(B+C))/(h*h*t[j])
            change=(wm*((B-A)**2-(C-A)**2)+wp*((D-B)**2-(D-C)**2))/(2*h**3)
            gap=max(gap,peak(defect))
            err=max(err,peak(change))
        return [gap,err]
    return [n,sample(.24,False),sample(.24,True),sample(.12,True),sample(.06,True)]
if __name__=='__main__':
    if Path('resolution.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('RESOLUTION',os.getpid(),flush=True)
    obs=[pulse(n) for n in (64,128,256,512,1024,2048,4096)]
    fail=[curved(n) for n in (32,64,128,256,512,1024)]
    assert fail[-1][1][0]<1.e-8 and fail[-1][2][0]>1.e-5
    print('ENDS',obs[-1],fail[-1],flush=True)
    save('resolution',dict(rows=obs,columns=['N','one','three','pi_over_8','pi_over_16',
        'real_space_check'],entries=['mean','variance'],background=fail,
        background_columns=['N','fixed_coordinate','adaptive_024','adaptive_012','adaptive_006'],
        background_entries=['wave_residual','curl_per_area']),('movingvac.py',))
