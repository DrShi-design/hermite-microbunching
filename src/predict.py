import numpy as np
from kinetic_model import spectrum, hermite_readout
from continuous_dispersion import select_interval, interval_bound
from prefix_test import exclude_prefixes, envelope


def predict(q, theta, interval, tolerance=1e-4, *, chi=1., wall=1.2, modes=128,
            probes=241, intervals=128):
    lo, hi = map(float, interval)
    if not np.all(np.isfinite([q, theta, lo, hi, tolerance, chi, wall])):
        raise ValueError('Inputs must be finite')
    if q <= 0 or theta < 0 or lo > hi or not 0 < tolerance < 1:
        raise ValueError('Require q > 0, theta >= 0, ordered endpoints and 0 < tolerance < 1')
    if chi <= 0 or wall < 1:
        raise ValueError('Require chi > 0 and wall radius / beam radius >= 1')
    for key, value, limit in [('probes',probes,2),('modes',modes,1),('intervals',intervals,1)]:
        if not isinstance(value,(int,np.integer)) or value < limit:
            raise ValueError(f'{key} must be an integer >= {limit}')
    span = (lo, hi)
    lam, w, _ = spectrum(chi=chi, wall=wall, modes=modes)
    a = select_interval(lam, w, q, theta, span, tolerance, intervals=intervals)
    grid = np.linspace(lo, hi, probes)
    first, lower, idx = exclude_prefixes(lam, w, q, a, grid, tolerance)
    env = envelope(w, q, a, span)
    if not np.all(np.isfinite(env[1:])) or not np.all(np.isfinite(lower[1:])):
        raise ArithmeticError('Nonfinite bound')
    last = min(a['M'], int(np.flatnonzero(env <= tolerance)[0]))
    if first > last:
        raise ArithmeticError('Bounds disagree, check numerical precision')
    upper = min(interval_bound(lam,w,q,a['state'],a['residuals'],last,span)[0],env[last])
    return dict(q=q, interval=span, N=a['N'], M_minus=first, M_plus=last, M_P=a['M'],
                upper=float(upper), poisson_upper=a['bound'], evolution=a['evolution_bound'],
                coefficients=(w @ a['state'])[:last].copy(),
                lower=lower[1:], witness=grid[idx[1:]])


def evaluate(result, d):
    points = np.atleast_1d(np.asarray(d,dtype=float))
    lo, hi = result['interval']
    if points.ndim != 1 or not np.all((lo <= points) & (points <= hi)):
        raise ValueError('Supply a scalar or vector inside the selected interval')
    return hermite_readout(result['coefficients'],result['q'],points)

