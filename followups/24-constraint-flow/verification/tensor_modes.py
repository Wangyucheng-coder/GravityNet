"""Directional Hessians of the full generator, high-band tests and the A4 rescaling."""
from pathlib import Path
import json
import math

from adm_flow import Flow, symbols, metric, largest, record, np, torch


def entries(h):
    return torch.stack([h[...,i,j] for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))],-1)


def mode(n, r, k, correction=True, euclidean=False):
    model = Flow(n,r,correction=correction,euclidean=euclidean)
    g = torch.eye(3).reshape(1,1,1,3,3).expand(n,n,n,3,3)
    zeros = torch.zeros((n,n,n,2))
    flat = torch.cat((entries(g),zeros), -1)
    p = torch.zeros_like(flat)
    grid = torch.stack(torch.meshgrid(*([torch.arange(n)*2*math.pi/n]*3),indexing="ij"), -1)
    angle = grid @ torch.tensor(k,dtype=flat.dtype)
    co, si = angle.cos(),angle.sin()
    d = torch.tensor([model.dk[i] for i in k])
    w2 = float(sum(model.wk[i]**2 for i in k)) if correction else 0.
    d2 = float(d @ d)
    if d2 > 1e-16:
        u = d/math.sqrt(d2)
        v = torch.linalg.cross(u, torch.eye(3)[int(u.abs().argmin())])
        v /= torch.linalg.norm(v)
        t = torch.linalg.cross(u, v)
    else:
        u,v,t = torch.eye(3)
    out = torch.outer
    tensors = [out(u,u), (out(v,v)+out(t,t))/2, out(u,v)+out(v,u),
               out(u,t)+out(t,u), out(v,v)-out(t,t), out(v,t)+out(t,v)]
    def action(q):
        return model.c(q,p).mean()
    def accel(h):
        direction = torch.cat((entries(co[...,None,None]*h), zeros), -1)
        _, grad = torch.autograd.functional.hvp(action,flat,direction)
        pdot = metric(-grad[...,:6]*n**3, momentum=True)
        hddot = 2*pdot-torch.einsum("...ii->...",pdot)[...,None,None]*g
        symbol = torch.einsum("abc,abcij->ij",co,hddot)/(co**2).sum()
        density = -2*sum(model.dd(pdot[...,i,:],i) for i in range(3))
        gauge = (float(torch.linalg.norm((density*si[...,None]).sum((0,1,2)))/(si**2).sum())
                 if float((si**2).sum()) > 1.e-10 else 0.)
        return symbol, gauge
    if euclidean:
        hddot,_ = accel(torch.eye(3))
        return dict(trace_acceleration=float(torch.trace(hddot)/3),
                    predicted_unstable=w2/2, error=largest(hddot-.5*w2*torch.eye(3)))
    result = np.zeros((6,6))
    rows = []
    for j,h in enumerate(tensors):
        symbol, gauge = accel(h)
        result[:,j]=[float((x*symbol).sum()/(x*x).sum()) for x in tensors]
        rows.append(gauge)
    # Read the scalar value for the two polarizations before evaluating a target.
    omega = [-float(result[i,i]) for i in (4,5)]
    target = -np.diag([5*d2+w2]*2+[w2]*2+[d2+w2]*2)
    target[0,1] = -8*d2
    matrix_err = float(np.max(abs(result-target)))
    def scalar(q):
        return model.c(q,p).mean()
    vector = torch.zeros_like(flat)
    vector[...,6] = co
    _, hvp = torch.autograd.functional.hvp(scalar,flat,vector)
    matter = float(n**3*(co*hvp[...,6]).sum()/(co**2).sum())
    gauge_err = abs(rows[2]-math.sqrt(d2)*w2)
    assert max(matrix_err,abs(matter-d2-w2),gauge_err,max(rows[-2:])) < 5e-8
    return dict(n=n,radius=r,mode=k,correction=correction,d_squared=d2,w_squared=w2,
                tensor_squared=omega,scalar_matter_squared=matter,
                vector_momentum_drift=rows[2],predicted_drift=math.sqrt(d2)*w2,
                tensor_momentum_drift=max(rows[-2:]),scalar_block=result[:2,:2].tolist(),
                max_hessian_error=matrix_err)


def task():
    checks = []
    for n, r in [(12,2),(15,6),(23,10),(32,7),(63,12),(96,18)]:
        mat, wm, d, w, err = symbols(n,r)
        k = np.rint(np.fft.fftfreq(n)*n)
        z = np.hypot(d[1:],w[1:])/abs(k[1:])
        assert z.min() >= 1/math.sqrt(1+math.pi**2)-1e-10 and z.max()<math.sqrt(2)+1e-10
        assert max(abs(d[1:r+1]-k[1:r+1]))<1e-9 and max(abs(w[:r+1]))<1e-9
        checks.append(dict(n=n, radius=r, min_ratio=float(z.min()), max_ratio=float(z.max()),
                           max_low_error=err, skew_residual=largest(mat+mat.T),
                           symmetric_residual=largest(wm-wm.T)))
    low = mode(12,2,[1,2,1])
    high = mode(12,2,[5,3,1])
    bare = mode(12,2,[5,3,1],False)
    corner = mode(12,2,[6,0,0])
    zero = mode(12,2,[6,0,0],False)
    trace = mode(12,2,[6,0,0],True,True)
    assert high['vector_momentum_drift'] > 1 and bare['vector_momentum_drift'] < 1e-8
    assert abs(low['tensor_squared'][0]-6.)<1e-8
    assert max(abs(v) for v in zero['tensor_squared']) < 1e-8 and min(corner['tensor_squared'])>1.
    assert trace['trace_acceleration']>1 and trace['error']<1e-8
    published = json.loads(Path(__file__).with_name('dispersion.json').read_bytes())
    assert published['sources']==83
    values=next(a for a in published['angles'] if a['nu']==0.)
    mapped={k:[u/2 for u in values[k][:2]] for k in ['mean','axis','diag','iid']}
    return dict(stencils=checks,low=low,oblique=high,oblique_bare=bare,corner=corner,
                corner_bare=zero,positive_trace_control=trace,
                previous_event_count=published['sources'], A4_interval=published['all'][:3],
                continuous_time_R1_microns=mapped, priors=['flat_spacing','flat_squared_spacing'])


if __name__ == "__main__":
    record("tensor_modes",task,('dispersion.json',))
