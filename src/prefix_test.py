from pathlib import Path
import csv
import json
import numpy as np
from continuous_dispersion import interval_bound, select_interval
from controlled_hermite import observable_bound
from kinetic_model import spectrum, hermite_state, hermite_readout

ROOT = Path(__file__).resolve().parents[1]


def exclude_prefixes(lam, w, q, result, probes, tol):
    h = w @ result['state']
    n = len(h)
    x = q * np.asarray(probes)
    eta = observable_bound(lam, w, q, probes, result['residuals'])
    basis = np.empty((n, len(x)), complex)
    basis[0] = np.exp(-x**2 / 2)
    for k in range(1, n):
        basis[k] = basis[k-1] * (-1j*x) / np.sqrt(k)
    tail = np.zeros(len(x), complex)
    lower = np.zeros(n+1)
    arg = np.zeros(n+1, dtype=int)
    for k in range(n-1, 0, -1):
        tail += h[k]*basis[k]
        margin = abs(tail) - eta
        arg[k] = np.argmax(margin)
        lower[k] = max(0., margin[arg[k]])
    first = int(np.flatnonzero(lower[1:] <= tol)[0] + 1)
    return first, lower, arg


def envelope(w, q, result, interval):
    from scipy.special import gammaln
    lo, hi = interval
    ylo = 0. if lo <= 0 <= hi else (q*min(abs(lo), abs(hi)))**2
    yhi = (q*max(abs(lo), abs(hi)))**2
    k = np.arange(1, result['N'])
    z = np.clip(k, ylo, yhi)
    peak = np.zeros(len(k))
    take = z > 0
    peak[take] = np.exp(.5*(k[take]*np.log(z[take])-z[take]-gammaln(1+k[take])))
    terms = peak * np.abs((w @ result['state'])[1:])
    return np.r_[np.inf, np.cumsum(terms[::-1])[::-1], 0.] + result['evolution_bound']


def audit():
    lam, w, _ = spectrum(modes=128)
    interval = (-8., 4.)
    tol = 1.e-4
    probes = np.linspace(*interval, 241)
    fine = np.linspace(*interval, 2401)
    rows, examples = [], []
    from math import factorial
    direct_discrepancy = 0.
    for q in np.linspace(.1, 1., 19):
        for theta in np.linspace(.5, 6., 23):
            a = select_interval(lam, w, q, theta, interval, tol)
            n, m = a['N'], a['M']
            left, lower, idx = exclude_prefixes(lam, w, q, a, probes, tol)
            one = exclude_prefixes(lam, w, q, a, probes[:1], tol)[0]
            ends = exclude_prefixes(lam, w, q, a, probes[[0,-1]], tol)[0]
            assert one <= ends <= left <= m
            env = envelope(w,q,a,interval)
            reduced = min(m, int(np.flatnonzero(env <= tol)[0]))
            upper_new = min(a['bound'],env[m]) if m==reduced else env[reduced]
            assert left <= reduced <= m
            x = q*probes
            powers = np.vstack([(-1j*x)**k/np.sqrt(float(factorial(k))) for k in range(n)])
            partial = np.cumsum(powers*((w@a['state'])[:,None]),axis=0)*np.exp(-x*x/2)
            eta = observable_bound(lam,w,q,probes,a['residuals'])
            alt = np.maximum(0., np.max(abs(partial[-1]-partial)-eta,axis=1))
            assert int(np.flatnonzero(alt<=tol)[0]+1) == left
            direct_discrepancy = max(direct_discrepancy,float(np.max(abs(alt-lower[1:]))))
            assert direct_discrepancy < 2.e-12
            h = w @ a['state']
            ref = hermite_readout(hermite_state(lam, w, q, theta, 256)[0], q, fine)
            predicted = hermite_readout(h, q, fine, m)
            err = float(max(abs(predicted-ref)))
            assert lower[m] <= err + 2e-12 and err <= a['bound'] <= tol
            short = hermite_readout(h,q,fine,reduced)
            er2 = float(max(abs(short-ref)))
            assert lower[reduced] <= er2+2e-12 and er2 <= upper_new + 2e-12 and upper_new <= tol and er2 <= tol
            prev = min(lower[1:m], default=0.)
            rows.append(dict(q=q,theta=theta,N=n,M=m,Mlo=left,gap=m-left,
                             Mlo_left=one,Mlo_ends=ends,upper=a['bound'],error=err,
                             lower=lower[m],min_lower_shorter=prev,
                             refined_M=reduced,refined_gap=reduced-left,
                             refined_upper=upper_new,refined_error=er2,
                             sampled_bound_ratio=a['bound']/err))
            if np.isclose(q,.8) and theta == 6.:
                for k in range(1,n+1):
                    u=interval_bound(lam,w,q,a['state'],a['residuals'],k,interval)[0]
                    e=float(max(abs(hermite_readout(h,q,fine,k)-ref)))
                    assert lower[k] <= e+2e-12 and e <= u+2e-12
                    examples.append(dict(prefix=k,lower=lower[k],upper=u,
                                         sample_error=e,probe=probes[idx[k]],envelope=env[k]))
        print('completed q',q,flush=True)
    dest = ROOT/'results'
    dest.mkdir(exist_ok=True)
    for name, data in [('prefix_scan',rows),('prefix_example',examples)]:
        with (dest/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
            out=csv.DictWriter(f,fieldnames=data[0])
            out.writeheader()
            out.writerows(data)
    gaps = np.array([r['gap'] for r in rows])
    summary=dict(cases=len(rows),tolerance=tol,interval=interval,probe_count=len(probes),
                 check_count=len(fine),histogram=np.bincount(gaps).tolist(),
                 max_direct_discrepancy=direct_discrepancy,
                 max_excess=max(r['refined_error']-r['refined_upper'] for r in rows),
                 max_lower_excess=max(r['lower']-r['error'] for r in rows),
                 refined_hist=np.bincount([r['refined_gap'] for r in rows]).tolist(),
                 improved=sum(r['refined_M']<r['M'] for r in rows),
                 max_reduction=max(r['M']-r['refined_M'] for r in rows),
                 max_refined_error=max(r['refined_error'] for r in rows),
                 max_refined_upper=max(r['refined_upper'] for r in rows),
                 at_left=sum(r['M']==r['Mlo_left'] for r in rows),
                 at_ends=sum(r['M']==r['Mlo_ends'] for r in rows),
                 max_error=max(r['error'] for r in rows),
                 max_upper=max(r['upper'] for r in rows),
                 nearest_lower_threshold_gap=min(abs(r['min_lower_shorter']-tol) for r in rows),
                 ratio_quantiles_0_50_95_100=np.percentile(
                     [r['sampled_bound_ratio'] for r in rows],[0,50,95,100]).tolist(),
                 example=next(r for r in rows if np.isclose(r['q'],.8) and r['theta']==6.))
    (dest/'prefix_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    audit()

