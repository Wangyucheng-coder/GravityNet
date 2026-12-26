"""Test local ground-state selection and controlled preparation of the two-loop clock."""
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import psutil
import scipy
from scipy.integrate import solve_ivp
try:
    from .matching_clocks import (I, X, Z, HBAR, Ig, P, d, emb, bright, ket,
                                  qA, qB, xx, zz, norm)
except ImportError:
    from matching_clocks import (I, X, Z, HBAR, Ig, P, d, emb, bright, ket,
                                 qA, qB, xx, zz, norm)


def smallest(a):
    return float(np.linalg.eigvalsh(a)[0])


def check():
    hg = .7 * X + .12 * Z
    rate = 1.2 * I + .21 * Z
    gamma = .44 * I + .13 * X
    omega, penalty, exchange = 1.35, 3.5, .55
    i4 = np.eye(4)
    charge = qA + qB - i4
    penalty_term = np.kron(I, penalty * (charge @ charge))
    coflip = (np.outer(ket[:, 0], ket[:, 3]) + np.outer(ket[:, 3], ket[:, 0]))
    tilt = np.diag([1., 0., 0., -1.])
    reflection = np.kron(I, coflip + charge @ charge)
    bare = np.kron(hg, i4) + omega * np.kron(rate, qA + qB)
    relay = np.kron(gamma, xx + zz)
    active = bare + penalty_term + exchange * np.kron(I, coflip)
    full = active + relay
    hgeom = hg + omega * rate
    vals, geo = np.linalg.eigh(hgeom)
    ground = emb @ geo[:, 0]
    ed = float(vals[0] - exchange)
    complement = np.kron(I, np.column_stack((bright, ket[:, 1], ket[:, 2])))
    bright_gap = smallest(complement.T @ full @ complement) - ed
    b = penalty + exchange - omega * norm(rate)
    certified_gap = smallest(np.array([[2 * exchange, -2 * norm(gamma)],
                                       [-2 * norm(gamma), b]]))
    residual = norm(full @ ground - ed * ground)
    symmetry_residual = norm(full @ reflection - reflection @ full)
    assert norm((Ig - reflection) / 2 - P) < 1e-12
    assert residual < 1e-12 and symmetry_residual < 1e-12
    assert abs(smallest(full) - ed) < 1e-12
    assert 0 < certified_gap < bright_gap + 1e-12

    # Keep the penalty. Both the absence and the wrong sign of the pair exchange
    # are controls for the state-selection mechanism, with matching held fixed.
    controls = {}
    for label, sign in [('no_exchange', 0), ('opposite_exchange_sign', -1)]:
        h = bare + penalty_term + relay + sign * exchange * np.kron(I, coflip)
        dark_lowest = float(vals[0] - sign * exchange)
        controls[label + '_dark_minus_ground'] = dark_lowest - smallest(h)
        assert controls[label + '_dark_minus_ground'] > .01

    perturbation_checks = []
    for label, v in [('detuning', .08 * np.kron(rate, qA)),
                     ('unmatched_relay', .08 * np.kron(I, xx))]:
        _, vecs = np.linalg.eigh(full + v)
        leakage = norm((Ig - P) @ vecs[:, 0])
        eps = norm(v)
        bound = eps / (certified_gap - eps)
        assert .001 < leakage < bound
        perturbation_checks.append(dict(label=label, perturbation_norm=eps,
                                        ground_leakage_norm=leakage, bound=bound))

    # With the relay turned off, rotate the local bias into the coflip.
    # This evolves all eight states, starting from the product ground state.
    init = np.kron(geo[:, 0], ket[:, 0]).astype(complex)
    prep_base = bare + penalty_term
    assert norm((prep_base - exchange * np.kron(I, tilt)) @ init - ed * init) < 1e-12
    preparation = []
    for duration in [4., 12., 36.]:
        def rhs(t, psi):
            angle = np.pi * t / (2 * duration)
            h = prep_base + exchange * np.kron(I, np.sin(angle) * coflip - np.cos(angle) * tilt)
            return -1j * (h @ psi) / HBAR

        sol = solve_ivp(rhs, (0, duration), init, method='DOP853',
                        rtol=2e-12, atol=2e-13)
        assert sol.success
        loss = norm((Ig - P) @ sol.y[:, -1]) ** 2
        b_rot = HBAR * np.pi / (4 * duration)
        rotating_energy = np.hypot(exchange, b_rot)
        bound = (b_rot / rotating_energy) ** 2
        exact = float(bound * np.sin(rotating_energy * duration / HBAR) ** 2)
        assert abs(loss - exact) < 2e-11 and loss <= bound + 1e-12
        preparation.append(dict(duration=duration, loss=loss,
                                rotating_frame_loss=exact, upper_bound=float(bound)))

    return dict(physical_dimension=8, geometry_rate_commutator_norm=norm(hg @ rate - rate @ hg),
                geometry_relay_commutator_norm=norm(hgeom @ gamma - gamma @ hgeom),
                clock_sector_gap_lower_bound=certified_gap, clock_sector_gap_actual=bright_gap,
                full_ground_energy=smallest(full), full_first_gap=float(np.diff(np.linalg.eigvalsh(full))[0]),
                ground_state_residual=residual, reflection_commutator_norm=symmetry_residual,
                controls=controls, broken_matching=perturbation_checks, preparation=preparation)


def main():
    if os.name != 'nt' or platform.node().split('.')[0].casefold() != 'accel':
        raise SystemExit('The evidence replay is bound to the designated Windows PC.')
    if psutil.virtual_memory().available < 3 * 1024**3:
        raise RuntimeError('Available memory is below 3 GiB')
    out = Path(sys.argv[1]) if len(sys.argv) == 2 else Path('ground_clock.json')
    if len(sys.argv) > 2 or out.exists():
        raise SystemExit('Pass at most one new output path.')
    wall, cpu = time.perf_counter(), time.process_time()
    result = dict(evidence='numerical-evidence', host=platform.node(),
                  python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__, psutil=psutil.__version__, results=check(),
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  source_sha256=hashlib.sha256(Path(__file__).with_name('matching_clocks.py').read_bytes()).hexdigest(),
                  resources=dict(wall_seconds=time.perf_counter()-wall,
                                 cpu_seconds=time.process_time()-cpu,
                                 peak_working_set_bytes=getattr(psutil.Process().memory_info(), 'peak_wset', None)))
    with out.open('x', encoding='utf-8', newline='\n') as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write('\n')
    print('GN24_GROUND_DONE', result['resources'])


if __name__ == '__main__':
    main()
