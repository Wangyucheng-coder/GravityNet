"""True finite Weyl pair. Q is diagonal and P is Fourier dual.
No continuum commutator is inserted into the pulse operations.
"""
from fd import *
def transform(q):return np.fft.fft(q,norm='ortho')
def inverse(p):return np.fft.ifft(p,norm='ortho')
def check(n,nu):
    eta=2*math.pi/n
    q=eta*(np.arange(n)-n//2);p=2*math.pi*np.fft.fftfreq(n)
    width=math.sqrt(eta*nu) if nu else eta**(2/3)
    x=np.exp(-.5*(q/width)**2);x/=np.linalg.norm(x)
    y=transform(x)
    Q=np.sin(q);P=nu*np.sin(p)+1-np.cos(p)
    A=Q*x;B=inverse(P*y)
    def var(s):
        return float(np.vdot(s,s).real-abs(np.vdot(x,s))**2)
    noise=(var(A)+var(B))/eta
    comm=float(abs(2*np.vdot(A,B).imag)/eta)
    def pulse(tau):
        # Variance from an actual overlap after two possible branch durations.
        # Evaluate the lost visibility by the orthogonal norm to avoid subtracting 1.
        total=0.
        for H,psi in ((Q,x),(P,y)):
            branch=np.exp(-1j*tau*H)*psi
            c=np.vdot(psi,branch)
            loss=float(np.vdot(branch-c*psi,branch-c*psi).real)
            assert abs(1-abs(c)**2-loss)<2.e-12
            total+=loss
        return total/(tau*tau*eta)
    v=pulse(.25);w=pulse(.125)
    err=abs((4*w-v)/3-noise)
    assert noise>=comm-1.e-10 and err<1.e-6
    return [n,float(eta),noise,comm,v,w,err]
if __name__=='__main__':
    if Path('visibility.json').exists():raise FileExistsError('Use fresh directory')
    if psutil.virtual_memory().available<2**30:raise MemoryError()
    print('VISIBILITY',os.getpid(),flush=True)
    cases=[]
    for nu in (0.,.16,1.):
        rs=[check(2**j,nu) for j in (8,10,12,14,16,18)]
        print(nu,rs[-1][:4],flush=True)
        if nu==0.:assert rs[-1][2]<rs[0][2]/6
        else:assert abs(rs[-1][2]-nu)<1.e-3
        cases.append(dict(nu=nu,rows=rs))
    save("visibility",dict(columns=['dimension','eta','sum_over_eta','comm_lower','pulse_quarter','pulse_eighth','extrapolation_error'],cases=cases))
