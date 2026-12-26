"""Independent checks for local relays and a reversible two-to-one energy port."""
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

eye = np.eye
X = np.array([[0., 1.], [1., 0.]])
Y = np.array([[0., -1j], [1j, 0.]])
Z = np.diag([1., -1.])


def tensor(*factors):
    out = factors[0]
    for f in factors[1:]:
        out = np.kron(out, f)
    return out


def norm(a):
    return float(np.linalg.norm(a, 2))


def adj(x):
    return x.conj().T


def ground(a):
    return float(np.linalg.eigvalsh(a)[0])


def exp_action(h, t, initial):
    eig, q = np.linalg.eigh(h)
    return q @ (np.exp(-1j*t*eig)[:, None]*(adj(q) @ initial))


def relay():
    # geometry x three loops, then two 4-level relay registers as outer factors.
    def op(i, a):
        return tensor(*(a if j == i else eye(2) for j in range(3)))
    edges = [(0, 1), (1, 2)]
    weights = [.38*eye(2)+.075*X, .51*eye(2)-.10*Z]
    k0 = tensor(.25*X+.11*Z, eye(8))
    for i in range(3):
        k0 += tensor((.16+.05*i)*eye(2)+.04*Z, op(i, (eye(2)-Z)/2))
    trial = k0.copy()
    excited = np.diag([0., 1., 1., 1.])
    number = tensor(excited, eye(4))+tensor(eye(4), excited)
    nrelay = tensor(number, eye(16))
    embed = tensor(eye(16)[:, :1], eye(16))
    red = np.diag([0. if x == 0 else 1/x for x in np.diag(number)])
    red = tensor(red, eye(16))
    k = tensor(eye(16), k0)
    v = np.zeros_like(k, dtype=complex)
    wrong = np.zeros_like(v)
    for e, (i, j) in enumerate(edges):
        vals, u = np.linalg.eigh(weights[e])
        amp = (u*np.sqrt(vals)) @ u.T
        # The swap is independently built by permuting the bit strings.
        strings = list(itertools.product((0, 1), repeat=3))
        s = np.zeros((8, 8))
        for a, x in enumerate(strings):
            y = list(x)
            y[i], y[j] = y[j], y[i]
            s[strings.index(tuple(y)), a] = 1.
        trial -= tensor(weights[e], eye(8)+s)
        for axis, pauli in enumerate((X, Y, Z), start=1):
            trans = np.zeros((4, 4))
            trans[0, axis] = trans[axis, 0] = 1.
            r = tensor(trans, eye(4)) if e == 0 else tensor(eye(4), trans)
            v += tensor(r, amp, (op(i, pauli)+op(j, pauli))/2)
            wrong += tensor(r, amp, (op(i, pauli)-op(j, pauli))/2)
    t1 = -red @ v @ embed
    t2 = -red @ v @ t1
    he = k0+adj(embed) @ v @ t1
    t3 = -red @ (v @ t2+k @ t1-t1 @ he)
    identity = norm(he-trial)
    odd = norm(adj(embed) @ v @ t2)
    opposite = norm(k0-adj(embed) @ wrong @ red @ wrong @ embed-trial)
    assert max(identity, odd) < 1e-12 and opposite > .5
    ts = 1.7
    samples = []
    vec = np.arange(1, 17)+1j*np.arange(16, 0, -1)
    vec /= np.linalg.norm(vec)
    ideal = exp_action(he, ts, eye(16))
    ref = ideal @ vec
    for cost in (16., 64., 256., 1024.):
        a = 1/math.sqrt(cost)
        h = cost*nrelay+v/a+k
        t = embed+a*t1+a**2*t2+a**3*t3
        residual = h @ t-t @ he
        expected = a**2*(v @ t3+k @ t2-t2 @ he)+a**3*(k @ t3-t3 @ he)
        diff = norm(residual-expected)
        assert diff < 1e-10
        defect = norm(expected)
        size = norm(t-embed)
        leakage_cap = 2*size+ts*defect
        vacuum_cap = size*leakage_cap+ts*defect
        out = exp_action(h, ts, embed)
        delta = norm(adj(embed) @ out-ideal)
        leakage = norm(out-embed @ (adj(embed) @ out))
        components = (out @ vec).reshape((16, 16))
        rho = components.T @ components.conj()
        dist = float(sum(abs(np.linalg.eigvalsh(rho-np.outer(ref, ref.conj()))))/2)
        assert leakage <= leakage_cap+1e-10 and delta <= vacuum_cap+1e-10
        assert dist <= delta+leakage**2/2+1e-10
        samples.append(dict(cost=cost, expansion_residual=diff, correction_norm=size,
                            intertwining_defect=defect, excited_amplitude=leakage,
                            excited_bound=leakage_cap, vacuum_error=delta, vacuum_bound=vacuum_cap,
                            reduced_trace_distance=dist, reduced_bound=vacuum_cap+leakage_cap**2/2))
    return dict(dimension=k.shape[0], weight_commutator=norm(weights[0] @ weights[1]-weights[1] @ weights[0]),
                second_order_error=identity, third_order_vacuum_residual=odd,
                reversed_end_disagreement=opposite, samples=samples)


def port(endpoints, detune=0.):
    n = 4
    g = .36
    hg = .32*X-.11*Z
    ai = [1.18*eye(2)+.10*Z, .9*eye(2)+.16*X, 1.04*eye(2)-.03*Z, .88*eye(2)+.085*X]
    bi = [ai[i]+ai[j]+detune*eye(2) for i, j in endpoints]
    states = [x for x in itertools.product((0, 1), repeat=2*n) if sum(x[:n])+2*sum(x[n:]) == 2]
    d = len(states)
    bare = np.zeros((d*2, d*2))
    swap = np.zeros((d, d))
    convert = np.zeros_like(swap)
    for k, s in enumerate(states):
        bare[2*k:2*k+2, 2*k:2*k+2] = sum(a*j for j, a in zip(s, ai+bi))
        for layer in (0, n):
            for e in range(n):
                i, j = layer+e, layer+(e+1) % n
                t = list(s)
                t[i], t[j] = t[j], t[i]
                swap[k, k] += 1
                swap[k, states.index(tuple(t))] -= 1
        for e, (i, j) in enumerate(endpoints):
            if s[i] and s[j] and not s[n+e]:
                t = list(s)
                t[i] = t[j] = 0
                t[n+e] = 1
                l = states.index(tuple(t))
                convert[k, l] = convert[l, k] = -g
    sym = np.array([[float(sum(x[n:]) == k) for k in (0, 1)] for x in states])
    sym /= np.linalg.norm(sym, axis=0)
    expand = tensor(sym, eye(2))
    p = expand @ expand.T
    q = eye(2*d)-p
    back = np.linalg.eigh(q)[1][:, 4:]
    contact = tensor(convert, eye(2))
    resid = norm(bare @ contact-contact @ bare)
    average_mismatch = norm(sum(bi)/n-2*sum(ai)/n)
    a = bare+contact+tensor(eye(d), hg)
    effective = expand.T @ a @ expand
    analytic = np.block([[hg+2*sum(ai)/n, -g*np.sqrt(2/(n-1))*eye(2)],
                         [-g*np.sqrt(2/(n-1))*eye(2), hg+sum(bi)/n]])
    check = norm(analytic-effective)
    assert check < 1e-12 and norm(swap @ sym) < 1e-12
    vals, u = np.linalg.eigh(effective)
    target = expand @ u[:, 0]
    b = norm(q @ a @ expand)
    kappa = float(vals[1]-vals[0])
    assert kappa > .1
    rows = []
    for j in (0, 5, 30, 150):
        h = a+j*tensor(swap, eye(2))
        e, vec = np.linalg.eigh(h)
        psi = vec[:, 0]
        aux = (expand.T @ psi).reshape((2, 2))
        fringe = 2*float(abs(aux[0] @ aux[1]))
        separation = ground(back.T @ h @ back)-float(vals[0])
        dist = norm(psi-target*(target @ psi))
        cap = None
        if separation > 1e-10:
            cap = b/separation*math.sqrt(1+(b/kappa)**2)
            assert dist <= cap+1e-10 and vals[0]-e[0] <= b*b/separation+1e-10
        rows.append(dict(J=j, distance=dist, bound=cap, effective_gap=kappa,
                         port_visibility=fringe, leakage=norm(q @ psi),
                         energy=float(e[0]), complement_separation=separation))
    return dict(charge_dimension=2*d, edges=endpoints, detune=detune,
                work_operator_norm=resid, mean_energy_defect=average_mismatch,
                contact_compression_error=check, contact_matrix_element=float(effective[0,2]),
                bare_exchange_commutator=norm(bare @ tensor(swap, eye(2))-tensor(swap, eye(2)) @ bare),
                results=rows)


def main():
    if os.name != 'nt' or platform.node().split('.')[0].lower() != 'accel':
        raise SystemExit("Bound to the designated Windows PC.")
    if psutil.virtual_memory().available < 3*1024**3:
        raise RuntimeError("Less than 3 GiB available.")
    if len(sys.argv) != 2 or Path(sys.argv[1]).exists() or not __debug__:
        raise SystemExit("Use a fresh result path with assertions enabled.")
    t, c = time.perf_counter(), time.process_time()
    ring = [(0, 1), (1, 2), (2, 3), (3, 0)]
    balanced, shifted = port(ring), port(ring, .7)
    unequal = port([(0, 1), (0, 1), (2, 3), (3, 0)])
    assert max(balanced["work_operator_norm"], balanced["mean_energy_defect"],
               unequal["work_operator_norm"]) < 1e-12
    assert unequal["mean_energy_defect"] > .01 and shifted["work_operator_norm"] > .1
    assert balanced["results"][-1]["port_visibility"] > .999
    assert shifted["results"][-1]["port_visibility"] < .8
    obj = dict(host=platform.node(), python=platform.python_version(), numpy=np.__version__,
               psutil=psutil.__version__, code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               relay=relay(), balanced=balanced, shifted=shifted, unbalanced=unequal,
               resources=dict(wall_seconds=time.perf_counter()-t, cpu_seconds=time.process_time()-c,
                              peak_working_set_bytes=psutil.Process().memory_info().peak_wset))
    with Path(sys.argv[1]).open("x", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")
    print("NC26_RELAY_COMPLETE", obj["resources"])


if __name__ == "__main__":
    main()
