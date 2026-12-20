"""Soft and finite-frequency checks using two different positive masses."""
from radiate import *
from decimal import Decimal as D,getcontext
getcontext().prec=68
def event(h,m1=1.,m2=1.3):
    k=np.array([2.,0.,2.])
    e1=math.sqrt(m1*m1+k@k);e2=math.sqrt(m2*m2+k@k)
    tot=e1+e2
    wave=np.array([h,0.,0.,h])
    M=math.sqrt(tot**2-2*tot*h)
    assert M>m1+m2
    a=(M*M+m1*m1-m2*m2)/(2*M);b=M-a
    y=math.sqrt(a*a-m1*m1)
    def outgoing(E,l):
        return np.r_[E*(tot-h)/M,.6*l,.8*l,-h*E/M]
    momenta=np.array([np.r_[-e1,-k],np.r_[-e2,k],outgoing(a,y),outgoing(b,-y)])
    masses=np.array([m1,m2,m1,m2])
    err=max(peak(momenta.sum(0)+wave),peak(np.array([dot(R,R)+m*m for R,m in zip(momenta,masses)])))
    assert err<1e-13
    return momenta,wave,masses,err
def pieces(h,m1=1.,m2=1.3):
    A,B,m,e=event(h,m1,m2)
    def amplitude(R,u):
        S=R+B
        return -(cross(R,S)-g*(dot(R,S)+u*u))/(2*dot(R,B))
    M=[amplitude(x,z) for x,z in zip(A,m)]
    M=np.array([M[0]+M[2],M[1]+M[3],-g])
    W=np.array([B@g@z for z in M]).T
    J=np.stack([A[0]+A[2],A[1]+A[3],B],-1)
    assert peak(W+J)<1e-12
    return M,W,e
def assess(h):
    M,W,e=pieces(h)
    F=M.sum(0)
    P,B,m,z=event(0.)
    direction=np.array([1.,0.,0.,1.])
    hard=-sum(np.outer(R,R)/dot(R,direction) for R in P)
    soft=peak(h*TT(F)-TT(hard))
    no=peak(W[:,:2].sum(1));same=peak(W.sum(1));bad=peak(W@[1.,1.2,1.])
    # Keep the cancellation magnitude; a bounded comparison uses h times the soft pole.
    unscaled=peak(TT(F)-TT(M[:2].sum(0)))
    bounded=peak(TT(h*F)-TT(h*M[:2].sum(0)))
    def high(t):
        return sum(D.from_float(float(B[1,1]))-D.from_float(float(B[2,2])) for B in t)
    assert high(M)==high(M[:2]) and peak(TT(M[2]))==0.
    assert bounded<1.e-12 and abs(no-h)<1.e-12
    values=np.linalg.svd(W,compute_uv=False)
    return [h,e,same,no,bad,soft,values.tolist(),unscaled,bounded]
def rank(pairs):
    # Three matter coefficients, one separate contact coefficient per pair.
    masses=(1.,1.3,1.7)
    levels=[]
    for j,(a,b) in enumerate(pairs):
        W=pieces(.5,masses[a],masses[b])[1]
        group=np.zeros((4,3+len(pairs)));group[:,[a,b,3+j]]=W
        levels.append(group)
    A=np.concatenate(levels,axis=0)
    sv=np.linalg.svd(A,compute_uv=False)
    assert peak(A@np.ones(A.shape[1]))<1.e-12
    return [A.shape[1],int(A.shape[1]-np.sum(sv>1.e-10)),sv.tolist()]
if __name__=='__main__':
    if Path('softlimits.json').exists():raise FileExistsError('Use a fresh directory')
    if psutil.virtual_memory().available<2**31:raise MemoryError()
    print('SOFTCHECK',os.getpid(),flush=True)
    rows=[assess(x) for x in (2.,1.,.3,.1,.01,.001,1e-4,1e-5,1e-6)]
    print('SOFT',rows[-1],flush=True)
    a,b=rank([(0,1)]),rank([(0,1),(1,2)])
    assert a[1]==2 and b[1]==1
    save('softlimits',dict(rows=rows,columns=['energy','kinematic_error','universal_ward',
          'contact_missing','weight_1p2','soft_tt_error','ward_singular_values','tt_absolute_subtraction','tt_scaled_subtraction'],
          disconnected=a,connected=b,rank_columns=['unknowns','nullity','singular_values']),('radiate.py',))
