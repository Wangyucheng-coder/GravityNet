"""A two-hop test separating the zero and reflected momentum-angle branches."""
from fd import *
def test(n):
    L=4*n*n;a=2*math.pi/n
    x=np.arange(L+1);sigma=math.sqrt(L/a);p=.63
    t=np.clip((np.minimum(x,L-x)/L-.125)*8,1e-6,1-1e-6)
    A=np.exp(-1/t);B=np.exp(-1/(1-t));W=A/(A+B)
    def hop(z,s,opened):
        u=np.roll(z,-s)
        if opened:u[-1 if s==1 else 0]=0.
        return u
    def measure(angle,f):
        v=np.exp(-.25*((x-f*L)/sigma)**2+1j*angle*x)
        v/=np.linalg.norm(v)
        y=W*v
        def act(opened):
            u=hop(y,1,opened);d=hop(y,-1,opened)
            return W*(y-.5*(u+d)),W*(u-d)/(2j*a)
        b,g=act(True);u,w=act(False)
        err=max(peak(b-u),peak(g-w))
        cost=float(np.linalg.norm(b)**2+np.linalg.norm((1-W)*v)**2)
        return [float(np.vdot(v,g).real),cost,err]
    wanted=measure(a*p,.5)
    reflected=measure(math.pi-a*p,.5)
    seam=measure(a*p,.035)
    assert max(wanted[2],reflected[2],seam[2])<1e-14
    assert abs(wanted[0]-reflected[0])<1e-9 and reflected[1]>3 and seam[1]>.8
    if n>=32:assert abs(wanted[1]/a**4-p**4/4)<.01
    return [n,L,wanted,reflected,seam,n**3*wanted[1],wanted[1]/a**4]
if __name__=='__main__':
    if Path('guard20.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('GUARD',os.getpid(),flush=True)
    rows=[test(n) for n in (16,32,64,128,256)]
    print('LAST',rows[-1],flush=True)
    save('guard20',dict(rows=rows,columns=['n','L','low','high','boundary',
               'cost_per_n3_copies','low_div_a4'],entry=['momentum','penalty','open_diff']))
