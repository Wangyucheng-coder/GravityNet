"""Fixed-number clock network: exact state counts and independent matrix tests."""
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import psutil
import scipy
from scipy import sparse as sp
from scipy.sparse.linalg import expm_multiply


def norm(a):
    return float(np.linalg.norm(a, 2))


def basis(n, m=None):
    return [x for x in itertools.product((0, 1), repeat=n)
            if m is None or sum(x) == m]


def link(states, i, j):
    # d = I-S, jump = |triplet 0><singlet|. No global clock projector.
    idx = {x: k for k, x in enumerate(states)}
    d = np.zeros((len(states), len(states)))
    jump = np.zeros_like(d)
    for k, x in enumerate(states):
        if x[i] == 1 and x[j] == 0:
            y = list(x)
            y[i], y[j] = 0, 1
            l = idx[tuple(y)]
            d[k, k] = d[l, l] = 1
            d[k, l] = d[l, k] = -1
            jump[k, k] = jump[l, k] = .5
            jump[k, l] = jump[l, l] = -.5
    return d, jump


def block_tests():
    # The Schmidt coefficients are obtained by counting bit strings.
    out = []
    for r in (1, 2, 3, 6, 12, 32, 64):
        mult = [math.comb(r, k) for k in range(r+1)]
        denom = math.comb(2*r, r)
        assert sum(x*x for x in mult) == denom
        first = sum(x*y for x, y in zip(mult, mult[1:]))
        assert first*(r+1) == denom*r
        step = 4*r+5
        theta = 2*np.pi*np.arange(step)/step
        a = np.array(mult, dtype=float)/math.sqrt(denom)
        amp = np.exp(1j*np.outer(theta, np.arange(r+1))) @ a
        dens = abs(amp)**2
        formula = (2*np.cos(theta/2))**(2*r)/float(denom)
        score = float(np.mean(np.cos(theta)*dens))
        assert abs(np.mean(dens)-1) < 1e-12 and abs(score-r/(r+1)) < 1e-12
        assert max(abs(dens-formula)) < 1e-11
        out.append(dict(r=r, score=score, exact_count_numerator=str(first),
                        exact_count_denominator=str(denom),
                        max_density_error=float(max(abs(dens-formula)))))
    return out


def open_graph():
    # Two interacting geometry qubits and four clock loops.
    I = np.eye(2)
    X = np.array([[0., 1.], [1., 0.]])
    Z = np.diag([1., -1.])
    kron = np.kron
    G = np.eye(4)
    hg = .27*kron(X, I)+.15*kron(Z, Z)+.33*kron(I, X)+.11*kron(I, Z)
    z1, x1, z2, x2 = kron(Z, I), kron(X, I), kron(I, Z), kron(I, X)
    w = [1.1*G+.14*z1, .95*G+.19*x1+.10*z2, 1.3*G+.12*x2]
    k = [1.1*G+.15*x1, 1.3*G+.12*z1+.05*x2, 1.2*G+.15*z2]
    edges = [(0, 1), (1, 2), (2, 3)]
    all_states = basis(4)
    states = basis(4, 2)
    inds = [all_states.index(b)*4+g for b in states for g in range(4)]
    q = np.diag([sum(x) for x in all_states])
    base = kron(np.eye(16), hg)+.83*kron(q, G)
    full = base.copy()
    jumps = []
    for (i, j), weight, rate in zip(edges, w, k):
        d, l = link(all_states, i, j)
        full += kron(d, weight)
        a, u = np.linalg.eigh(rate)
        jumps.append(kron(l, (u*np.sqrt(a)) @ u.T)[np.ix_(inds, inds)])
    h = full[np.ix_(inds, inds)]
    qfull = kron(q, G)
    comm = norm(qfull @ full-full @ qfull)
    assert comm < 1e-13
    size = h.shape[0]
    dstate = np.ones(6)/np.sqrt(6)
    emb = kron(dstate[:, None], G)
    proj = emb @ emb.T
    res = norm(h @ emb-emb @ (hg+2*.83*G))
    energy = float(np.linalg.eigvalsh(hg)[0]+2*.83)
    lower = min(np.linalg.eigvalsh(a)[0] for a in w)*(2-np.sqrt(2))
    upper = max(np.linalg.eigvalsh(a)[-1] for a in w)*(2-np.sqrt(2))
    v = np.linalg.eigh(proj)[1][:, :size-4]
    gap = float(np.linalg.eigvalsh(v.T @ h @ v)[0]-energy)
    assert res < 1e-12 and 0 < lower <= gap+1e-11 and gap <= upper+1e-11
    pairs = np.array([float(x[0]+x[1] == x[2]+x[3] == 1) for x in states])/2
    geom = np.array([1., 0., 0., 0.])
    psi = kron(pairs, geom)
    rho0 = np.outer(psi, psi)
    deficit = kron(sum(link(states, i, j)[0] for i, j in itertools.combinations(range(4), 2)), G)
    # Re(cosine moment) of the two canonical block phase measurements.
    cols = []
    for occ in range(3):
        col = np.array([float(sum(x[:2]) == occ) for x in states])
        cols.append(col/np.linalg.norm(col))
    moment = kron(sum((np.outer(a,b)+np.outer(b,a))*.5 for a,b in zip(cols,cols[1:])), G)
    assert norm(emb.T @ moment @ emb-2*G/3) < 1e-13
    assert abs(psi @ moment @ psi) < 1e-13
    generator_check = 1j*(h @ deficit-deficit @ h)
    for jump in jumps:
        m = jump.T @ jump
        generator_check += jump.T @ deficit @ jump-.5*(m @ deficit+deficit @ m)+2*m
    assert norm(generator_check) < 1e-11
    eye = sp.eye(size, format='csr')
    def sk(a, b):
        return sp.kron(a, b, format="csr")
    def evolve(he, jl, times):
        liou = -1j*(sk(eye, he)-sk(he.T, eye))
        for l in jl:
            m = l.T @ l
            liou += sk(l, l)-.5*(sk(eye, m)+sk(m.T, eye))
        rows = []
        state, t0 = rho0.ravel(order='F').astype(complex), 0.
        for t in times:
            if t:
                state = expm_multiply((t-t0)*liou, state)
            t0 = t
            rho = state.reshape((size, size), order='F')
            assert norm(rho-rho.conj().T) < 1e-10
            assert abs(np.trace(rho)-1) < 1e-10 and np.linalg.eigvalsh(rho)[0] > -1e-10
            def mean(a):
                return float(np.trace(a @ rho).real)
            rows.append(dict(time=t, deficit=mean(deficit), symmetric_weight=mean(proj),
                             block_cosine=mean(moment)))
        return rows
    rows = evolve(h, jumps, [0, 2, 8, 24, 72])
    cut = h-kron(link(states, 1, 2)[0], w[1])
    disconnected = evolve(cut, [jumps[0], jumps[-1]], [0, 24])[-1]
    unitary = evolve(h, [], [0, 24])[-1]
    rate_min = min(np.linalg.eigvalsh(a)[0] for a in k)
    for record in rows:
        assert record["deficit"] <= rows[0]["deficit"]*np.exp(
            -rate_min*(2-np.sqrt(2))*record["time"]/6)+1e-10
        assert 1-record["symmetric_weight"] <= record["deficit"]/4+1e-10
    assert abs(unitary["symmetric_weight"]-rows[0]["symmetric_weight"]) < 1e-10
    assert abs(disconnected["block_cosine"]) < 1e-10
    assert rows[-1]['symmetric_weight'] > .99 and abs(rows[-1]['block_cosine']-2/3) < .01
    return dict(full_dimension=64, fixed_charge_dimension=size, charge_commutator=comm,
                local_weights_commutator=norm(w[0] @ w[1]-w[1] @ w[0]),
                symmetric_block_residual=res, min_rate=float(rate_min),
                gap_lower=float(lower), complement_gap=gap, gap_upper=float(upper),
                generator_identity_residual=norm(generator_check),
                samples=rows, disconnected=disconnected, unitary_only=unitary)


def detuned(n):
    states = basis(n, n//2)
    edges = [(i, (i+1) % n) for i in range(n)]
    d = np.ones(len(states))/np.sqrt(len(states))
    h = sum(link(states, i, j)[0] for i, j in edges)
    deficit = sum(link(states, i, j)[0] for i, j in itertools.combinations(range(n), 2))
    field = np.cos(2*np.pi*np.arange(n)/n)
    v = np.asarray(states) @ field
    lam = 2*(1-np.cos(2*np.pi/n))
    assert norm(h @ (v*d)-lam*v*d) < 2e-12
    scale = n/(2*(n-1)*lam**2)
    rows = []
    for eps in [.01*lam, .001*lam]:
        e, u = np.linalg.eigh(h+eps*np.diag(v))
        psi = u[:, 0]
        loss = float(psi @ deficit @ psi/(n**2/4))
        assert loss > 0
        rows.append(dict(field_amplitude=float(eps), loss=loss,
                         loss_per_amplitude_squared=float(loss/eps**2),
                         ground_energy=float(e[0]), overlap_squared=float((psi @ d)**2)))
    assert abs(rows[-1]['loss_per_amplitude_squared']/scale-1) < 3e-5
    return dict(n=n, space=len(states), gap=float(lam),
                loss_coefficient=float(scale), samples=rows)


def main():
    if os.name != "nt" or platform.node().split('.')[0].lower() != 'accel':
        raise SystemExit("This evidence run is bound to the designated Windows PC.")
    if psutil.virtual_memory().available < 3*1024**3:
        raise RuntimeError("Less than 3 GiB available.")
    if len(sys.argv) != 2 or Path(sys.argv[1]).exists() or not __debug__:
        raise SystemExit("Run with assertions and one fresh result path.")
    t, c = time.perf_counter(), time.process_time()
    result = dict(host=platform.node(), python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, psutil=psutil.__version__,
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  block_counts_and_quadrature=block_tests(), geometry_and_preparation=open_graph(),
                  cycle_response=[detuned(n) for n in (4, 6, 8, 10)],
                  resources=dict(wall_seconds=time.perf_counter()-t, cpu_seconds=time.process_time()-c,
                                 peak_working_set_bytes=psutil.Process().memory_info().peak_wset))
    with Path(sys.argv[1]).open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print("NC26_COMPLETE", result["resources"])


if __name__ == "__main__":
    main()
