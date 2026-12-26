"""Exact triaxial massless-scalar solution with a non-diagonal spatial pullback."""
from adm_flow import Flow, rk4, largest, metric, torch, np, record


def reference(n, t):
    # X = L [x_i + a_i sin(x_i + phase_i)] is a torus diffeomorphism.
    a = np.array([.15, .11, .13])
    freq = np.arange(n)*2*np.pi/n
    x = np.stack(np.meshgrid(freq, freq, freq, indexing="ij"), -1)
    b = 1+a*np.cos(x+np.array([.11, .39, -.25]))
    u = b.prod(axis=-1)
    l = np.array([[1.,1.,1.],[0.,1.,1.],[0.,0.,1.]])
    chart = l*b[...,None,:]
    rev = np.linalg.inv(l)/b[..., :,None]
    moment = np.array([-.13,-.11,-.08])
    s = sum(moment)
    p = np.sqrt(s*s-2*(moment @ moment))
    w = 1+2*s*t
    lengths2 = w**((2*moment-s)/(2*s))
    g = chart.swapaxes(-1,-2) @ np.diag(lengths2) @ chart
    pi = u[...,None,None]*(rev @ np.diag(moment/lengths2) @ rev.swapaxes(-1,-2))
    def vec(h, mult):
        return [h[...,i,j]*(1. if i==j else mult) for i,j in
                ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))]
    z = np.zeros_like(u)
    q = np.stack(vec(g,1)+[z+p*np.log(w)/(2*s),z], -1)
    r = np.stack(vec(pi,2)+[p*u,z], -1)
    return (torch.tensor(q),torch.tensor(r)),torch.tensor(u**(-5)),torch.zeros((n,n,n,3))


def sample(n, r, steps):
    start, lapse, shift = reference(n, 0.)
    f = Flow(n,r,True)
    t = .10
    ci = f.constraints(*start)
    y = rk4(f,start,lapse,shift,t,steps)
    # Only read the terminal reference after the trajectory has been obtained.
    exact,_,_ = reference(n,t)
    c = f.constraints(*y)
    g = metric(y[0][...,:6])
    diffs = dict(metric=largest(y[0][...,:6]-exact[0][...,:6]),
                 momentum=largest(y[1][...,:6]-exact[1][...,:6]),
                 scalar=largest(y[0][...,6]-exact[0][...,6]),
                 scalar_momentum=largest(y[1][...,6]-exact[1][...,6]))
    assert min(torch.linalg.eigvalsh(g).amin().item(),float(y[1][...,6].min()))>0
    return dict(n=n, radius=r, steps=steps, duration=t, initial_constraint_max=largest(ci),
                C_max=largest(c[...,0]), D_max=largest(c[...,1:]),
                max_errors=diffs, min_metric=float(torch.linalg.eigvalsh(g).min())), y


def run():
    rows=[]
    fine=[]
    for n,r in [(9,1),(13,1),(17,1),(9,3),(13,3),(17,3),(13,5),(17,5),(17,7),(21,9)]:
        row, y = sample(n,r,16)
        rows.append(row)
        print('exact-comparison',n,r,row['C_max'],row['max_errors']['metric'],flush=True)
        if (n,r) in [(17,7),(21,9)]:
            hi, ref = sample(n,r,32)
            fine.append(dict(n=n,radius=r,refined=hi,
                             max_field_change=max(largest(x-z) for x,z in zip(y,ref))))
    return dict(cases=rows, doubled_steps=fine)


if __name__=='__main__':
    record('triaxial',run)
