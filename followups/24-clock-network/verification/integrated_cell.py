"""One finite, time-independent realization with local vector relays and conversion."""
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
from scipy.sparse.linalg import eigsh

I = np.eye(2)
X = np.array([[0., 1.], [1., 0.]])
Z = np.diag([1., -1.])
G = .58*X+.22*Z
A = [1.18*I+.14*Z, .83*I+.18*X, .99*I-.06*Z]
B = [A[i]+A[(i+1) % 3] for i in range(3)]
g = .4
edges = [(0, 1), (1, 2), (3, 4), (4, 5)]
mu = [0, 0, 1, -1]  # vacuum, longitudinal, circular +, circular -


def norm(x):
    return float(np.linalg.norm(x, 2))


def all_blocks():
    spins = list(itertools.product((0, 1), repeat=6))
    relays = list(itertools.product(range(4), repeat=4))
    def charge(r, s):
        return sum(s[:3])+2*sum(s[3:])-sum((1+i//2)*mu[t] for i,t in enumerate(r))
    states = [(r, s) for r in relays for s in spins if charge(r, s) == 2]
    pos = {key: i for i, key in enumerate(states)}
    d = len(states)
    vacuum = [k for k,(r,s) in enumerate(states) if r == (0,)*4]
    assert vacuum == list(range(6))
    counts = np.array([sum(t != 0 for t in r) for r, s in states])
    v = sp.lil_matrix((d, d), dtype=float)
    port = sp.lil_matrix((d, d), dtype=float)
    diag = []
    for k, (r, s) in enumerate(states):
        diag.append(G+sum(t*a for t,a in zip(s,A+B)))
        for i in range(3):
            j = (i+1) % 3
            if s[i] and s[j] and not s[i+3]:
                t = list(s)
                t[i], t[j], t[i+3] = 0, 0, 1
                l = pos[(r, tuple(t))]
                port[k, l] = port[l, k] = -g
        for a, (i, j) in enumerate(edges):
            if r[a] != 0:
                continue
            q = list(r)
            q[a] = 1
            l = pos[(tuple(q), s)]
            v[k, l] = v[l, k] = 1-s[i]-s[j]
            for p in (i, j):
                q[a] = 2+s[p]
                t = list(s)
                t[p] = 1-s[p]
                l = pos[(tuple(q), tuple(t))]
                v[k, l] = v[l, k] = 1/math.sqrt(2)
    port = sp.kron(port.tocsr(), I, format="csr")
    bare = sp.block_diag(diag, format="csr")
    a = bare+port
    v = sp.kron(v.tocsr(), I, format="csr")
    number = sp.diags(np.repeat(counts, 2), format="csr")
    work = sp.linalg.norm(bare @ port-port @ bare)
    assert work < 1e-12 and sp.linalg.norm(v-v.T) == 0
    # Independent occupancy permutation matrix in the relay vacuum.
    lap = np.zeros((6, 6))
    for i in vacuum:
        r, s = states[i]
        for p, q in edges:
            t = list(s)
            t[p], t[q] = t[q], t[p]
            lap[i,i] += 1
            lap[i,pos[(r,tuple(t))]] -= 1
    col = v[:, :12]
    agreement = norm((col.T @ col).toarray()-np.kron(8*np.eye(6)-lap, I))
    assert agreement < 1e-12
    code = np.array([[int(sum(states[k][1][:3]) == j) for j in (2, 0)] for k in vacuum])/np.sqrt(3.)
    embed = np.kron(code, I)
    h0 = G+2*sum(A)/3
    ideal = np.kron(I, h0)-g*np.kron(X, I)
    eff = a[:12, :12].toarray()
    assert norm(embed.T @ eff @ embed-ideal) < 1e-12
    onehot = list(itertools.product((0, 1), repeat=3))
    local = np.array([[int(sum(x) == j) for j in range(4)] for x in onehot], dtype=float)
    local /= np.linalg.norm(local, axis=0)
    addresses = [(relays.index(r), onehot.index(s[:3]), onehot.index(s[3:])) for r,s in states]
    def conditional(psi, theta):
        # Trace out all relays, geometry and the measured layer. No postselection.
        y = np.zeros((256, 8, 8, 2))
        for k, idx in enumerate(addresses):
            y[idx] = psi[2*k:2*k+2]
        flat = y.transpose(1, 2, 0, 3).reshape(8, 8, -1)
        arm = local @ np.exp(1j*theta*np.arange(4))
        w = np.einsum("i,imr->mr", arm, flat)
        rest = ((np.eye(8)-local @ local.T) @ flat.reshape(8, -1)).reshape(8, 8, -1)
        return w @ w.conj().T+np.einsum("imr,inr->mn", rest, rest)
    def one(j, cost):
        # The scalar shift cancels the common -2J per link in second order.
        h = cost*number+math.sqrt(j*cost)*v+a+sp.eye(2*d,format='csr')*(8*j)
        ref = eff+j*np.kron(lap, I)
        er, ur = np.linalg.eigh(ref)
        eo, uo = np.linalg.eigh(ideal)
        capk = 14+8*j
        window = 2*(capk+8*j+1)
        xi = 4*math.sqrt(2*j/cost)+(capk+window)/cost
        defect = 8*j*((capk+window)/cost+xi**2/(1-xi))
        inner_gap = min(.8-2*.4**2/(j-.4), (j-.4)/2)
        isolated = inner_gap-2*defect
        assert xi < .5 and isolated > 0
        init = np.random.default_rng(241227).normal(size=2*d)
        ev, uv = eigsh(h, k=3, which='SA', v0=init, tol=5e-13, ncv=90, maxiter=1800)
        order = np.argsort(ev)
        ev, uv = ev[order], uv[:, order]
        res = norm(h @ uv-uv*ev)
        assert res < 1e-5 and norm(uv.T @ uv-np.eye(3)) < 1e-9
        assert max(abs(ev-er[:3])) < defect+2e-6
        assert ev[1]-ev[0] > isolated-2e-6 and ev[0] > 0
        psi = uv[:, 0]
        relay_weight = norm(psi[12:])**2
        assert relay_weight < (8*math.sqrt(2*j/cost))**2
        target = embed @ uo[:, 0]
        dist = math.sqrt(max(0.,1-float(target @ psi[:12])**2))
        error_bound = (8*math.sqrt(2*j/cost)+defect/(inner_gap-defect)
                       +.4/(j-.4)*math.sqrt(1+(.4/.8)**2))
        assert dist < error_bound
        rho = conditional(psi, 0.)
        amp = 2*abs(local[:,0] @ rho @ local[:,1])
        phi = .77
        phase = np.exp(-2j*phi*np.array([sum(m) for m in onehot]))
        cond_err = norm(conditional(psi, phi)-phase[:,None]*rho*phase.conj()[None,:])
        assert abs(np.trace(rho)-1) < 1e-9 and cond_err < 1e-10
        assert amp > .96
        # Omit only conversion from the response. Hellmann-Feynman in both bands.
        splittings = np.array([x @ (port @ x) for x in uv.T[:2]])
        ratio = (ev[:2]-splittings)/ev[:2]
        eta = 2*(ratio[0]-ratio[1])/(ratio[0]+ratio[1])
        assert eta > .25
        return dict(J=j, relay_cost=cost, sparse_nonzeros=h.nnz, eigenvalues=ev.tolist(),
                    low_reference=er[:3].tolist(), ideal_first_pair=eo[:2].tolist(),
                    eigensolve_residual=res, xi=xi, schur_error_bound=defect,
                    first_gap=float(ev[1]-ev[0]), gap_lower_bound=isolated,
                    first_two_separation=float(ev[2]-ev[1]),
                    relay_excitation_probability=relay_weight,
                    distance_to_ideal=dist, distance_upper_bound=error_bound,
                    unconditional_clock_visibility=float(amp), covariance_error=cond_err,
                    conversion_expectations=splittings.tolist(),
                    force_ratios_if_conversion_uncoupled=ratio.tolist(),
                    eta_if_conversion_uncoupled=float(eta))
    return dict(full_space=2*len(spins)*len(relays), charge_two_space=d*2,
                vacuum_space=12, contact_work_residual=float(work),
                bare_rate_geometry_commutator=norm(G @ A[0]-A[0] @ G),
                exchange_gram_error=agreement,
                cases=[one(j, cost) for j,cost in [(3, 100000), (12, 3000000), (24, 48000000)]])


def main():
    if os.name != "nt" or platform.node().split('.')[0].lower() != "accel":
        raise SystemExit("Bound to the designated Windows PC.")
    if psutil.virtual_memory().available < 3*1024**3:
        raise RuntimeError("Less than 3 GiB available.")
    if len(sys.argv) != 2 or Path(sys.argv[1]).exists() or not __debug__:
        raise SystemExit("Use a fresh result path with assertions enabled.")
    t, c = time.perf_counter(), time.process_time()
    result = dict(host=platform.node(), python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__, psutil=psutil.__version__,
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  results=all_blocks(), resources=dict(wall_seconds=time.perf_counter()-t,
                  cpu_seconds=time.process_time()-c, peak_working_set_bytes=psutil.Process().memory_info().peak_wset))
    with Path(sys.argv[1]).open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print("NC26_STATIC_COMPLETE", result["resources"])


if __name__ == "__main__":
    main()
