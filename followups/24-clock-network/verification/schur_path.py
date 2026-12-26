"""Rebuild the cell by tensor products; independently eliminate the excited relays."""
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
          "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import psutil
import scipy
from scipy import sparse as sp


def norm(x):
    return float(np.linalg.norm(x, 2))


def run():
    # Local factors: four spherical relay bases, six matching labels, geometry.
    dims = 4*[4]+7*[2]
    dim = math.prod(dims)
    one = sp.eye(dim, format="csr")
    def prod(terms):
        a = sp.csr_matrix([[1.]])
        for i, d in enumerate(dims):
            b = sp.csr_matrix(terms[i]) if i in terms else sp.eye(d, format="csr")
            a = sp.kron(a, b, format="csr")
        return a
    x, z = np.array([[0., 1.], [1., 0.]]), np.diag([1., -1.])
    n = np.diag([0., 1.])
    up = np.array([[0., 0.], [1., 0.]])
    occ = [prod({i+4: n}) for i in range(6)]
    rn = sum(prod({e: np.diag([0., 1., 1., 1.])}) for e in range(4))
    rz = [prod({e: np.diag([0., 0., 1., -1.])}) for e in range(4)]
    nq = sum(occ[:3])+2*sum(occ[3:])-sum(rz[:2])-2*sum(rz[2:])
    charge = nq.diagonal()
    count = rn.diagonal()
    ix = np.flatnonzero(charge == 2)
    vac = ix[count[ix] == 0]
    exc = ix[count[ix] > 0]
    order = np.r_[vac, exc]
    assert len(vac) == 12 and len(ix) == 3108 and dim == 32768
    def restrict(a):
        return a.tocsr()[order][:, order].tocsr()
    def create(j):
        return np.outer(np.eye(4)[j], np.eye(4)[0])
    v = sp.csr_matrix((dim, dim))
    for e, (i, j) in enumerate([(4,5), (5,6), (7,8), (8,9)]):
        for p in (i, j):
            v += prod({e: create(1), p:z/2}) + prod({e: create(2), p:up/math.sqrt(2)})
            v += prod({e: create(3), p:up.T/math.sqrt(2)})
    v += v.T
    port = sum(prod({4+i:up.T, 4+(i+1)%3:up.T, 7+i:up}) for i in range(3))
    port = -.4*(port+port.T)
    g = prod({10: .58*x+.22*z})
    m = [1.18*np.eye(2)+.14*z, .83*np.eye(2)+.18*x, .99*np.eye(2)-.06*z]
    mean = sum(m)/3
    start = prod({10:mean}) @ (sum(occ[:3])+2*sum(occ[3:]))
    bare = sum(prod({4+i:n, 10:m[i]})+prod({7+i:n, 10:m[i]+m[(i+1)%3]})
               for i in range(3))
    bias = .4*(.5*sum(occ[:3])-sum(occ[3:]))
    gate = 6*(nq-2*one) @ (nq-2*one)
    block_error = max(float(sp.linalg.norm(nq @ f-f @ nq)) for f in
                      (v, port, g, bare, start, bias))
    assert block_error < 1e-12 and gate.diagonal()[ix].max() == 0.
    outside = float(gate.diagonal()[charge != 2].min())
    # Conservative bounds on the negative part of the three nonpositive terms.
    # Bias is largest on three occupied b sites, legible at every control value.
    outside_bound = outside-.8-1.2-1.2
    assert outside_bound > 2.7
    work = float(sp.linalg.norm(bare @ port-port @ bare))
    assert work < 1e-12
    core = [restrict(a) for a in (g, bare, start, bias, port)]
    qv = restrict(v)
    ds = count[exc]**(-.5)
    r = sp.diags(ds, format="csr")
    sx = restrict(rn)
    idem = sp.eye(len(order), format="csr")
    def solve(j, cost, phase, keep):
        hg, rates, uniform, direction, meet = core
        k = hg+uniform+phase*(rates-uniform)
        k += np.cos(phase*np.pi/2)*direction+np.sin(phase*np.pi/2)*meet
        k += 8*j*idem
        link = np.sqrt(j)*qv
        zeta = r @ link[12:, :12].toarray()
        y0 = k[:12, :12].toarray()
        x0 = (r @ (link[12:, 12:]/np.sqrt(cost)+k[12:, 12:]/cost) @ r).tocsr()
        m = y0-zeta.T @ zeta
        ref = np.linalg.eigvalsh(m)
        h = cost*sx+np.sqrt(cost)*link+k
        cap = 14+8*j
        radius = 2*(cap+8*j+1)
        xi = 4*np.sqrt(2*j/cost)+(cap+radius)/cost
        # In exact arithmetic this bounds the tail, not the floating-point roundoff.
        tail = float(8*j*xi**13/(1-xi))
        def feshbach(lam):
            h1 = x0-sp.diags(lam*ds**2/cost, format='csr')
            t = zeta
            for _ in range(12):
                t = zeta-h1 @ t
            a = y0-zeta.T @ t
            return (a+a.T)/2, t
        eig, states, discrepancies = [], [], []
        residuals = []
        for level in range(keep):
            guess = ref[level]
            for _ in range(5):
                a, t = feshbach(guess)
                guess = np.linalg.eigvalsh(a)[level]
            a, t = feshbach(guess)
            e, u = np.linalg.eigh(a)
            lo = u[:, level]
            full = np.r_[lo, -ds*(t @ lo)/math.sqrt(cost)]
            full /= np.linalg.norm(full)
            residuals.append(norm(h @ full-guess*full))
            discrepancies.append(float(abs(guess-e[level])))
            eig.append(float(guess))
            states.append(full)
        vectors = np.array(states).T
        assert max(residuals) < 5e-9 and max(discrepancies) < 1e-10
        assert norm(vectors.T @ vectors-np.eye(keep)) < 1e-9
        assert eig[0] > 0 and eig[1] < outside_bound and eig[1]-eig[0] > .5
        if phase == 0.:
            psi = np.linalg.eigh(.58*x+.22*z+2*mean)[1][:, 0]
            initial = np.zeros(12)
            # first three ordered vacuum configurations have one b and zero c.
            initial[:6] = np.tile(psi, 3)/np.sqrt(3)
            start_error = norm(vectors[:, 0]-np.r_[initial,np.zeros(len(exc))]*
                               (vectors[:12,0] @ initial))
        else:
            start_error = None
        d = dict(s=float(phase), levels=eig, gap=eig[1]-eig[0],
                 residual=max(residuals), fixed_point_residual=max(discrepancies),
                 truncation_bound=tail, start_error=start_error)
        if phase == 1.:
            energy_shift = [float(w @ (meet @ w)) for w in states[:2]]
            q = [1-m/e for m, e in zip(energy_shift, eig[:2])]
            d.update(port_response=energy_shift, ratio_missing=q, eta_missing=2*(q[0]-q[1])/sum(q))
        return d

    cases = []
    for j, cost in [(3, 100000), (12, 3000000), (24, 48000000)]:
        path = [solve(j, cost, s, 3 if s == 1. else 2) for s in np.linspace(0, 1, 9)]
        cases.append(dict(J=j, relay_cost=cost, start=path[0], end=path[-1],
                          gap_along_path=[t["gap"] for t in path],
                          max_residual=max(t["residual"] for t in path)))
    return dict(full_dimension=dim, charge_multiplicities={str(int(q)):int(np.sum(charge == q))
                 for q in np.unique(charge)}, charge_commutator=block_error,
                contact_work_residual=work, nonselected_energy_floor=outside_bound,
                neumann_degree=12, control_grid='s=0,1/8,...,1', cases=cases)


def main():
    if os.name != 'nt' or platform.node().split('.')[0].lower() != 'accel':
        raise SystemExit("Bound to the designated Windows PC.")
    if psutil.virtual_memory().available < 3*1024**3:
        raise RuntimeError("Less than 3 GiB available.")
    if len(sys.argv) != 2 or Path(sys.argv[1]).exists() or not __debug__:
        raise SystemExit("Use a fresh result path with assertions enabled.")
    t, c = time.perf_counter(), time.process_time()
    result = dict(host=platform.node(), python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__, psutil=psutil.__version__,
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  results=run(), resources=dict(wall_seconds=time.perf_counter()-t,
                  cpu_seconds=time.process_time()-c, peak_working_set_bytes=psutil.Process().memory_info().peak_wset))
    with Path(sys.argv[1]).open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print("NC26_SCHUR_COMPLETE", result["resources"])


if __name__ == "__main__":
    main()
