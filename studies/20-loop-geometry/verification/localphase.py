"""A physical segment is kept fixed. The box and the number of local loops grow.
Polynomial sizes test only local preparation, not the full history estimates.
"""
from fd import *
def phase(n,ratio):
    L=4*n*n;d=L+1
    a=2*math.pi/n;delta=.5/L;R=math.sqrt(2*L)/a
    tiny=1/R**2
    comm=delta/a
    assert abs(comm-tiny/a**3)<1e-14
    p=.63;angle=a*p;number=np.arange(d)
    sigma=math.sqrt(1/(2*a*delta))
    q=delta*(number-L/2)
    center=delta*(ratio*L-L/2)
    v=np.exp(-.25*((number-ratio*L)/sigma)**2+1j*angle*number)
    v/=np.linalg.norm(v)
    def shift(u,s):return np.roll(u,-s)
    def sin(u):return (shift(u,1)-shift(u,-1))/(2j)
    def meas(u,b):
        z=sin(u);f=z.copy()
        for j in range(1,b+1):
            z=sin(sin(z))
            f+=math.comb(2*j,j)/(4**j*(2*j+1))*z
        return f/a
    def expect(u):return float(np.vdot(v,u).real)
    # Actual normalized raw collective flip, before polar decomposition.
    ladder=np.sqrt((number+1)*(L-number))
    raw=(ladder*shift(v,1)-shift(ladder*v,-1))/(1j*a*(L+1))
    def diagnostics(b):
        M=meas(v,b);m=expect(M)
        ratio0=expect((q*M-meas(q*v,b))/(1j*comm))
        dq=np.linalg.norm((q-center)*v)
        dp=np.linalg.norm(M-m*v)
        return [b,m,abs(m-p),float(dq),float(dp),float(2*dq*dp/comm),ratio0]
    return [n,L,R,tiny,float(sigma),expect(raw),[diagnostics(b) for b in (0,2,4)],
         float(np.linalg.norm(v[(number<=9)|(number>=L-9)]))]
if __name__=='__main__':
    if Path('localphase.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('LOCALPHASE',os.getpid(),flush=True)
    output=[]
    for ratio in (.25,.5):
        z=[]
        for n in (16,32,64,128,256):
            if time.perf_counter()-t0>145:raise TimeoutError()
            z.append(phase(n,ratio))
        print('CENTER',ratio,z[-1][5],z[-1][6][-1],flush=True)
        assert abs(z[-1][6][-1][-1]-1)<1.e-7
        assert z[-1][6][-1][2]<1.e-7 and z[-1][6][-1][3]<z[0][6][-1][3]
        output.append(z)
    save('localphase',dict(center_fractions=[.25,.5],momentum=.63,cases=output,
       columns=['n','L','outer_radius','effective_action','width','raw_momentum',
          'phase_orders','edge_norm'],term_columns=['order','mean','error','dq','dp',
            'normalized_product','weak_commutator']))
