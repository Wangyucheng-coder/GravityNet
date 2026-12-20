"""Full 768-dimensional star, no preselected clock state in its definition."""
from relay_core import *
from scipy.linalg import polar
def check_weights(b,t):
    # Exact finite reference based on a joint outcome, in rational arithmetic.
    z=(1+b)*(1+b+t); h={};mold=mnew=ev=F(0)
    for a,m in itertools.product(range(2),range(3)):
        w=[1,b][a]*[1,b,t][m]/z
        o=a if m==2 else int(m==1);n=int(m>0)
        assert 1-2*(n-o)==(-1)**(o+n)
        h[o,m]=h.get((o,m),0)+w
        mold+=o*w;mnew+=n*w;ev+=(-1)**(o+n)*w
    assert mold==b/(1+b) and mnew==(b+t)/(1+b+t)
    assert sum(h.values())==1
    assert ev==1-2*t/z==1-2*(mnew-mold)
    return ev,float(1-2*t/(1+b+t))
def row(b,t,Ls,wrong=-1,cancel=False):
    target,first=check_weights(b,t)
    b=float(b);t=float(t);N=float(target)
    terms=matter(cancel=cancel);H=bare(terms);C=3*sum(abs(j) for j,_,_ in terms)
    D,V,U=star(terms,b,t,wrong)
    dim=len(H); sub=dim*6;J=V@U
    assert norm(D@U)+norm(U.T@J)<1e-11
    gamma=min(eigh(net(b,t)[0],eigvals_only=True)[1],2-math.sqrt(2))
    v=2*math.sqrt(sum(abs(j) for j,_,_ in terms))
    R=J[sub:]
    eff=-R.T@np.linalg.solve(D[sub:,sub:],R)
    expected=N*H-C*np.eye(dim)
    if wrong>=0:
        j,A,B=terms[wrong];expected+=(1-N)*j*(A@B)
    assert norm(eff-expected)<1e-11
    ref=eigh(expected,eigvals_only=True)
    gap=math.sqrt(1+8*.22**2)-1 if not cancel else 0.
    if wrong==-1:assert abs(ref[4]-ref[3]-N*gap)<1e-11
    results=[]
    for L in Ls:
        h=L*D+math.sqrt(L)*V
        E,Y=eigh(h,subset_by_index=(0,dim))
        band=Y[:,:dim]; F0=U.T@band
        T,_=polar(F0)
        G=(T*E[:dim])@T.T
        res=norm(h@band-band*E[:dim],2)
        assert res<1e-7
        leak=norm(band-U@F0,2)**2
        err=max(abs(E[:dim]-ref));ph=norm(expm(-1j*(G+C*np.eye(dim)))-expm(-1j*H*N),2)
        rate,af=distance(G,H)
        rem=E[dim]-E[dim-1];assert rem>0
        if v/math.sqrt(L)<gamma:
            bound=2*v**4/(L*gamma**2*(gamma-v/math.sqrt(L)))
            assert err<=bound+1.e-8
        results.append([int(L),float(err),rate,af,float(E[4]-E[3]),float(leak),float(rem),float(ph),float(res)])
    print('DONE',b,t,wrong,cancel,results[-1][:5],flush=True)
    return dict(b=b,t=t,rate=str(target),first_only=first,wrong=wrong,cancel=cancel,
                dim=len(D),fast_gap=float(gamma),v=v,leading_norm_error=float(norm(eff-expected,2)),
                predicted_gap=float(ref[4]-ref[3]),limit_rate_affine=distance(eff,H),rows=results)
def main():
    if Path('unified.json').exists():raise FileExistsError('Already complete')
    print("START",os.getpid(),flush=True)
    b,t=F(1,2),F(3,2)
    cases=[row(b,t,[32,128,512,2048,8192,32768]),
           row(b,t,[128,2048,32768],wrong=3),
           row(b,t,[128,2048,32768],cancel=True),
           row(F(1),F(1),[512,8192]),
           row(F(1,3),F(1,4),[512,8192])]
    save('unified',dict(g=.22,columns=['Lambda','band_error','rate_fit','nonaffinity',
        'central_gap','leak_probability','outer_gap','unit_time_dressed_error','residual'],cases=cases))
if __name__=='__main__':main()
