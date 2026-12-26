"""Finite-range polynomial ADM Hamiltonian, all node modes retained, Lambda=0."""
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

from polynomial_adm import Model, metric, adjdet, jac, np, torch, psutil


def largest(x):
    return float(x.detach().abs().max())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(label, task, dependencies=()):
    if os.name != 'nt' or platform.node().split('.')[0].lower() != 'accel':
        raise SystemExit("This evidence run is bound to ACCEL.")
    if psutil.virtual_memory().available < 3*1024**3:
        raise RuntimeError("Less than 3 GiB free.")
    if len(sys.argv) != 2 or Path(sys.argv[1]).exists() or not __debug__:
        raise SystemExit("Require assertions and a fresh output file.")
    now, cpu = time.perf_counter(), time.process_time()
    entry = Path(sys.argv[0]).resolve()
    imports = sorted(set(['polynomial_adm.py', 'adm_flow.py', *dependencies]) - {entry.name})
    obj = dict(host=platform.node(), python=platform.python_version(), numpy=np.__version__,
               torch=torch.__version__, psutil=psutil.__version__,
               code_sha256=sha(entry), dependencies={name:sha(entry.with_name(name)) for name in imports},
               result=task(), resources=dict(wall_seconds=time.perf_counter()-now,
               cpu_seconds=time.process_time()-cpu,
               peak_working_set_bytes=psutil.Process().memory_info().peak_wset))
    with Path(sys.argv[1]).open("x", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, allow_nan=False, indent=2)
        f.write("\n")
    print("FLOW26_DONE", label, obj["resources"])


def symbols(n, r):
    if not 1 <= r < n/2:
        raise ValueError("Need positive radius below the Nyquist index.")
    # Newton form with positive divided differences, stable even when the
    # trigonometric interpolation linear system is poorly conditioned.
    a = 2*np.pi/n
    k = np.rint(np.fft.fftfreq(n)*n)
    x = np.sin(a*k/2)**2
    nodes = x[1:r+1]
    u, q = np.polynomial.legendre.leggauss(160)
    y = 1-((1+u)/2)**2
    coeff = q/2
    p = np.zeros_like(x)
    basis = np.ones_like(x)
    w = 2*x/a
    for node in nodes:
        coeff = coeff/(1-y*node)
        p += coeff.sum()*basis
        coeff = y*coeff
        basis *= x-node
        w *= (x-node)/(1-node)
    d = np.sin(a*k)*p/a
    if n % 2 == 0:
        d[n//2] = 0.
    err = float(max(abs(d[1:r+1]-k[1:r+1])))
    assert err < 5e-10
    def make(spec, radius, sign):
        row = np.fft.ifft(spec).real
        j = np.arange(n)
        outside = np.minimum(j, n-j) > radius
        assert np.max(np.abs(row[outside]), initial=0.) < 5e-10
        row[outside] = 0.
        b = row[(j[:,None]-j[None,:]) % n]
        return torch.tensor((b+sign*b.T)/2)
    return make(1j*d, r, -1), make(w, r+1, 1), d, w, err


class Flow(Model):
    def __init__(self, n, r, correction=True, wrong=1., euclidean=False):
        super().__init__(n)
        self.mat, self.wm, self.dk, self.wk, self.interpolation_error = symbols(n,r)
        self.correction, self.wrong_gradient, self.euclidean = correction, wrong, euclidean

    def high(self, v, axis):
        x = v.movedim(axis, 0)
        return (self.wm @ x.reshape(self.n, -1)).reshape(x.shape).movedim(0, axis)

    def c(self, q, p):
        g, pi = metric(q[...,:6]), metric(p[...,:6], momentum=True)
        adj, d = adjdet(g)
        kinetic = d*d*(jac(pi,g @ pi @ g)-jac(pi,g)**2/2+(p[...,6:]**2).sum(-1)/2)
        slope = self.grad(q[...,6:])
        matter = .5*d*d*torch.einsum('...ij,...ia,...ja,a->...', adj,slope,slope,
                                      torch.tensor([self.wrong_gradient,1.]))
        c = kinetic+matter-self.curv_poly(g,adj,d,self.grad(g))
        if self.correction:
            for ax in range(3):
                wq = self.high(q,ax)
                h = metric(wq[...,:6])
                # Inverse of the ADM kinetic form, including its trace sign.
                w = jac(h,h)
                if not self.euclidean:
                    w = w-torch.einsum('...ii->...',h)**2
                c = c+.25*w+.5*(wq[...,6:]**2).sum(-1)
        return c

    def constraints(self, q, p):
        return torch.cat((self.c(q,p)[...,None], self.densities(q,p)), dim=-1)

    def rhs(self, q, p, lapse, shift):
        q,p = q.detach().requires_grad_(), p.detach().requires_grad_()
        h = (lapse*self.c(q,p)).mean()+self.d(q,p,shift)
        dq, dp = torch.autograd.grad(h,(q,p))
        return dp*self.n**3, -dq*self.n**3

    def clock(self, q, p, detail=False):
        # Remove only the reference scalar; keep the second species and its energy.
        mask = torch.tensor([1.,1.,1.,1.,1.,1.,0.,1.])
        g = metric(q[...,:6])
        adj, d = adjdet(g)
        v = torch.sqrt(d)
        rest = self.constraints(q*mask,p*mask)
        c0 = rest[...,0]/d**2.5
        d0 = rest[...,1:]
        t = torch.einsum("...i,...ij,...j->...",d0,adj,d0)/d
        discr = c0*c0-t
        plus = -c0+torch.sqrt(discr)
        h = torch.sqrt(v*plus)
        if detail:
            # The reference high-pass potential was removed with the scalar.
            # Keep it explicitly when assessing the local branch.
            wphi = sum(self.high(q[...,6],i)**2 for i in range(3)) if self.correction else torch.zeros_like(h)
            return h, float(discr.min()), float(plus.min()), largest(wphi)
        return h

    def propagation(self, q, p, lapse, shift):
        rhs = self.rhs(q,p,lapse,shift)
        values, actual = torch.autograd.functional.jvp(self.constraints,(q,p),rhs)
        c, dc = values[...,0], values[...,1:]
        adj, d = adjdet(metric(q[...,:6]))
        flux = d[...,None]**4*torch.einsum('...ij,...i->...j',adj,dc)
        def div(vector):
            return sum(self.dd(vector[...,i],i) for i in range(3))
        target_c = ((flux*self.grad(lapse)).sum(-1)+div(flux*lapse[...,None])+
                    div(c[...,None]*shift)+5*c*div(shift))
        target_d = (c[...,None]*self.grad(lapse)+5*self.grad(lapse*c)
                    +torch.einsum('...j,...ij->...i',dc,self.grad(shift))
                    +sum(self.dd(shift[...,i,None]*dc,i) for i in range(3)))
        return largest(actual[...,0]-target_c), largest(actual[...,1:]-target_d)

    def clock_bracket(self,q,p,smear):
        a,b = q.detach().requires_grad_(),p.detach().requires_grad_()
        dh = torch.autograd.grad((smear*self.clock(a,b)).mean(), (a,b))
        dirs = (dh[1]*self.n**3,-dh[0]*self.n**3)
        _, val = torch.autograd.functional.jvp(self.clock,(q,p),dirs)
        return largest(val)


def initial(n):
    mesh = np.stack(np.meshgrid(*([np.arange(n)*2*np.pi/n]*3),indexing='ij'), -1)
    x,y,z = [torch.tensor(mesh[...,k]) for k in range(3)]
    eye = np.eye(3)
    lam = -.19
    shear = np.zeros((n,n,n,3,3))
    for j, amp in enumerate([.018,.024,.017]):
        a, b, u = eye[j], eye[(j+1)%3], eye[(j+2)%3]
        v = (a-b)/math.sqrt(2.)
        phase = (mesh @ (a+b)+.21*j)[...,None,None]
        shear += amp*((np.outer(u,u)-np.outer(v,v))*np.cos(phase)
                     +.8*(np.outer(u,v)+np.outer(v,u))*np.sin(phase))
    pi = torch.tensor(lam*eye+shear)
    hi = torch.tensor(shear)
    p2 = .035*torch.cos(x-y+z)
    p1 = torch.sqrt(3*lam**2-2*jac(hi,hi)-p2**2)
    one, zero = torch.ones_like(x), torch.zeros_like(x)
    q = torch.stack((one,one,one,zero,zero,zero,zero,zero), -1)
    p = torch.stack((pi[...,0,0],pi[...,1,1],pi[...,2,2],2*pi[...,0,1],
                     2*pi[...,0,2],2*pi[...,1,2],p1,p2), -1)
    lapse = 1+.09*torch.cos(x)*torch.sin(y)+.06*torch.cos(z)
    shift = .045*torch.stack((torch.sin(x+z),torch.cos(y-x),torch.sin(y+z)),-1)
    return (q,p),lapse,shift


def rk4(f, state, lapse, shift, duration, steps):
    dt = duration/steps
    def add(x,y,m):
        return tuple(a+m*b for a,b in zip(x,y))
    def rhs(y):
        return f.rhs(*y,lapse,shift)
    for _ in range(steps):
        k1 = rhs(state)
        k2 = rhs(add(state,k1,dt/2))
        k3 = rhs(add(state,k2,dt/2))
        k4 = rhs(add(state,k3,dt))
        state = tuple(v+dt*(a+2*b+2*c+d)/6 for v,a,b,c,d in zip(state,k1,k2,k3,k4))
    return state


def report(f, state, lapse, shift, control=False):
    q, p = state
    c = f.constraints(q,p)
    e1,e2 = f.propagation(q,p,lapse,shift)
    h, disc, plus, wphi = f.clock(q,p,True)
    assert torch.isfinite(h).all() and disc > 0 and plus > 0
    out = dict(C_max=largest(c[...,0]), D_max=largest(c[...,1:]),
               propagation_C=e1, propagation_D=e2, scalar_clock_error=largest(h-p[...,6]),
               scalar_clock_density_bracket=f.clock_bracket(q,p,lapse), min_discriminant=disc,
               reference_extra_square=wphi, min_metric=float(torch.linalg.eigvalsh(metric(q[...,:6])).min()),
               min_clock_p=float(p[...,6].min()))
    if control:
        wrong = Flow(f.n, control, correction=f.correction, wrong=1.25)
        out["matter_mismatch_C"] = wrong.propagation(q,p,lapse,shift)[0]
    return out


def analyze(n, r, steps, correction=True):
    state,lapse,shift = initial(n)
    model = Flow(n,r,correction)
    d0 = model.constraints(*state)
    init = largest(d0)
    assert init < 1e-10
    duration = .16
    end = rk4(model,state,lapse,shift,duration,steps)
    summary = report(model,end,lapse,shift,r)
    assert summary["min_metric"]>.5 and summary["min_clock_p"]>.15
    # These amplitudes in g were absent initially.
    fq = torch.fft.fftn(end[0][...,:6], dim=(0,1,2))/n**3
    mask = torch.fft.fftfreq(n, d=1/n).abs() > 1.5
    extra = largest(fq[mask])
    assert extra > 1e-7
    return dict(n=n, radius=r, steps=steps, high_term=correction, duration=duration,
                initial_constraint_max=init, generated_metric_amplitude=extra,
                interpolation_error=model.interpolation_error, **summary), end


def test():
    cases=[]
    comparison=[]
    for n,r in [(9,1),(13,1),(17,1),(9,3),(13,3),(17,3),(13,5),(17,5),(17,7)]:
        d, out = analyze(n,r,16)
        cases.append(d)
        print('flow',n,r,d['C_max'],d['D_max'],d['scalar_clock_density_bracket'],flush=True)
        if n==17 and r in (3,7):
            hi, out2 = analyze(n,r,32)
            difference = max(largest(x-y) for x,y in zip(out,out2))
            comparison.append(dict(radius=r, max_field_change=difference, refined=hi))
    raw, _ = analyze(17,7,16,False)
    return dict(cases=cases, step_checks=comparison, no_high_term=raw)


if __name__ == "__main__":
    record("adm_flow",test)
