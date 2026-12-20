"""Local bounded progress differences. No global pulse order in the operator.
The orientations are labels only, and gate order is used solely in trial states.
"""
from quantum_core import *
from collections import deque
from itertools import product
def ring(m):
    return [(j,(j+1)%m) for j in range(m)]
def inspect(m,edge,L,root):
    vec=[np.array([(i==u)*1-(i==v)*1 for u,v in edge]) for i in range(m)]
    def reconstruct(g):
        y=[None]*m;y[root]=0
        for _ in range(m):
            for (i,j),v in zip(edge,g):
                if y[i]!=None:y[j]=y[i]-v
                elif y[j]!=None:y[i]=y[j]+v
        assert not any(x==None for x in y)
        if all(y[i]-y[j]==s for (i,j),s in zip(edge,g)):return tuple(y)
    good={};badjam=0
    for g in product((-1,0,1),repeat=len(edge)):
        q=reconstruct(g)
        if q!=None:good[g]=q
        elif all(np.max(abs(g+sign*b))>1 for b in vec for sign in (-1,1)):badjam+=1
    assert len(good)<=3**(m-1) and len(set(good.values()))==len(good)
    vertices=[(s,g) for s in range(L+1) for g in good]
    heights=[tuple(s+u for u in good[g]) for s,g in vertices]
    index={q:i for i,q in enumerate(vertices)}
    net=[];nb=[[] for q in vertices]
    for j,(s,g) in enumerate(vertices):
        for i,b in enumerate(vec):
            # Only incident edges and a local record, if present, are inspected.
            r=tuple(g+b);u=s+int(i==root)
            if max(map(abs,r))<=1 and u<=L:
                assert r in good
                w=index[u,r]
                x=list(heights[j]);x[i]+=1
                assert tuple(x)==heights[w]
                net.append((j,w,i));nb[j].append(w);nb[w].append(j)
    dist={index[(0,tuple([0]*len(edge)))]:0};Q=deque(dist)
    while Q:
        i=Q.popleft()
        for j in nb[i]:
            if j not in dist:dist[j]=dist[i]+1;Q.append(j)
    assert len(dist)==len(vertices) and max(dist.values())<=m*(L+m)
    return heights,net,[m,len(edge),len(good),len(vertices),len(net),badjam,max(dist.values())]
def pulse_matrices(c):
    H=[c.sectors(i)[0] for i in range(3)]
    return H,[r*h for r,h in zip((1.,1/3,2/3),H)]
def path(h,U,base):
    A=base
    for j in range(-3,max(h)):
        for i in range(3):
            if h[i]>j:A=U[i]@A
    return A
def test(L,root,c,H,G):
    h,edges,counts=inspect(3,ring(3),L,root)
    total=len(h);d=c.D
    U=[expm(-1j*q/L) for q in G]
    weight=2*3*(L+3)*total
    dense=(root==0 and L<=8)
    if dense:
        # Assemble local moves before computing any trial histories.
        P=np.zeros((total*d,total*d),complex)
        for a,b,i in edges:
            x=slice(a*d,a*d+d);y=slice(b*d,b*d+d)
            P[x,x]+=.5*np.eye(d);P[y,y]+=.5*np.eye(d)
            P[y,x]-=.5*U[i];P[x,y]-=.5*adj(U[i])
    V=U[2]@U[1]@U[0]
    base=np.linalg.matrix_power(adj(V),3)
    W=[path(q,U,base) for q in h]
    col=np.arange(d)
    psi=np.exp(1j*col**2/13);psi/=norm(psi)
    f=np.array([v@psi for v in W])
    comm=max(sum(norm(G[i]@g-g@G[i],2) for g in G) for i in range(3))
    edge_error=max(norm(W[b]-U[i]@W[a],2) for a,b,i in edges)
    assert edge_error<=comm/L**2+1.e-10
    prop=weight*.5*sum(norm(f[b]-U[i]@f[a])**2 for a,b,i in edges)/total
    assert prop<=weight*1.5*(comm/L**2)**2+1.e-9
    q=0.
    for a in H:
        B=.5*(expm(1j*.8*a)-expm(1j*.8*a/3))
        q+=norm(f@B.T)**2/total
    # At a given local reading, average only over the unobserved edge memory.
    exact=expm(-1j*sum(G)/2)@psi
    obs=c.C[0,:,0]-c.C[0,:,1]
    sel=np.array([v for z,v in zip(h,f) if z[root]==L//2])
    assert len(sel)*(L+1)==total
    cond=float((abs(sel)**2@obs).mean());ref=float(abs(exact)**2@obs)
    maxvec=max(norm(v-exact) for v in sel)
    assert abs(cond-ref)<=2*max(abs(obs))*maxvec+1.e-10
    row=[L,root,float(edge_error),float(prop),float(q),float(maxvec),cond,ref]
    low=None
    if dense:
        ev,J=eigh(P,subset_by_index=(0,d))
        trial=f.ravel()/math.sqrt(total)
        val=np.vdot(trial,P@trial)
        assert abs(weight*val-prop)<1.e-9
        assert weight*ev[0]<prop+1.e-9
        probs=np.linalg.norm(J[:,0].reshape(total,d),axis=1)**2
        low=[L,len(P),float(weight*ev[0]),float(weight*ev[d]),float(max(abs(probs*total-1)))]
    return row,low
def main():
    if psutil.virtual_memory().available<3*2**30:raise MemoryError()
    print('EDGECLOCK',os.getpid(),flush=True)
    graphs=[inspect(m,ring(m),3,0)[2] for m in (3,4,5,6)]
    graphs.append(inspect(4,[(0,1),(1,2),(2,3)],3,0)[2])
    c=chain();H,G=pulse_matrices(c)
    rows=[];spectrum=[]
    for L in (2,4,8,16,32,64,128):
        for root in range(3):
            row,low=test(L,root,c,H,G)
            rows.append(row)
            if low:spectrum.append(low)
        print('EDGE',L,*['%.6g'%x for x in rows[-3][2:6]],flush=True)
    assert max(r[5] for r in rows[-3:])<max(r[5] for r in rows[:3])/30
    assert rows[-3][3]<rows[0][3]/1000
    save('edgeclock',dict(graph_fields=['vertices','edges','flat','states','moves','frozen_nonflat','root_distance'],
         graphs=graphs,columns=['L','root','edge_mismatch','propagation_energy','check_energy','max_vector_error','readout','ideal'],
         rows=rows,low_fields=['L','dimension','low','first_after_27','relative_marginal_error'],low=spectrum),
         ('quantum_core.py',))
if __name__=='__main__':
    if Path('edgeclock.json').exists():raise FileExistsError('Use a fresh directory')
    main()
