"""Saturating local start registers on the open clock. No global read in a move."""
from transport import *
def derive(z,C):
    r=[];u=0
    for x in z:
        u=min(C,u+x)
        r.append(u)
    return tuple(r)
def test(M,L):
    C=3*M
    cap,Q,idx,E=clock(M,L)
    R=[derive(z,C) for z in Q]
    earliest=L;last=-1
    for z,r in zip(Q,R):
        q=heights(z)
        assert r==tuple(min(C,k+x) for k,x in enumerate(q))
        if z[0]<=M:assert max(r)<C
        if z[0]>=C:assert min(r)==C
        if max(r)==C:earliest=min(earliest,z[0])
        if min(r)<C:last=max(last,z[0])
    saturated=0
    for i,j,x in E:
        # Locally verify the old and new value using the predecessor if needed.
        prev=R[i][x-1] if x else 0
        assert prev==(R[j][x-1] if x else 0)
        for a in (i,j):
            assert R[a][x]==min(C,prev+Q[a][x])
        for k in range(M):
            if k!=x:assert R[i][k]==R[j][k]
        if R[i][x]==R[j][x]:saturated+=1
        # In particular the backward move cannot be implemented by a bare decrement.
        assert R[i][x]==min(C,prev+Q[j][x]-1)
    assert earliest==M+2 and last==C-1
    return [M,L,len(Q),len(E),saturated,earliest,last]
if __name__=='__main__':
    if Path('prefix.json').exists():raise FileExistsError('Use a fresh folder')
    if psutil.virtual_memory().available<2**30:raise MemoryError()
    print('PREFIX',os.getpid(),flush=True)
    # A constant saturation threshold for signed heights fails to determine a child.
    h=9
    assert min(h,h)==min(h,h+1) and min(h,h-1)!=min(h,(h+1)-1)
    rows=[]
    for m in (2,3,4,5,6,7):
        r=test(m,4*m)
        print('ROW',r,flush=True);rows.append(r)
    save('prefix',dict(rows=rows,
        columns=['M','L','dimension','moves','saturated_moves','some_closed_at','last_active_at']),
        ('transport.py',))
