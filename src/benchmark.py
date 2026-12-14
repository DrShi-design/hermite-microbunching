from pathlib import Path
from time import perf_counter_ns
import os, json, platform
import numpy as np
import scipy
from scipy.linalg import eigh_tridiagonal
from kinetic_model import spectrum, hermite_state, hermite_readout
from continuous_dispersion import select_interval
from prefix_test import exclude_prefixes, envelope

ROOT = Path(__file__).resolve().parents[1]
I = (-8., 4.)
LAM, W, _ = spectrum(modes=128)


def plain(q, theta, n):
    h = np.zeros(n, complex)
    off = q*np.sqrt(np.arange(1, n, dtype=float))
    for l, weight in zip(LAM, W):
        off[0] = np.sqrt(q*q+l)
        ev, v = eigh_tridiagonal(np.zeros(n), off)
        part = v @ (np.exp(-1j*ev*theta)*v[0])
        part[1:] *= np.sqrt(1+l/q**2)
        h += weight*part
    return h


def timings(functions, repeat=9):
    for f in functions.values():
        f()
    saved = {name: [] for name in functions}
    names = list(functions)
    for j in range(repeat):
        for name in names[j % len(names):]+names[:j % len(names)]:
            t = perf_counter_ns()
            functions[name]()
            saved[name].append((perf_counter_ns()-t)/1e6)
    return {k: dict(ms=v, median=float(np.median(v)),
                    quartiles=np.percentile(v,[25,75]).tolist()) for k,v in saved.items()}


def main():
    results = []
    d = np.linspace(*I,241)
    large = np.linspace(*I,24001)
    for q,theta in [(.25,3.),(.5,3.),(.8,6.),(1.,6.)]:
        ref = hermite_state(LAM,W,q,theta,256)[0]
        truth = hermite_readout(ref,q,d)
        hf = plain(q,theta,96)
        assert np.max(abs(hf-hermite_state(LAM,W,q,theta,96)[0])) < 1e-12
        for tol in [1.e-4,1.e-6]:
            a = select_interval(LAM,W,q,theta,I,tol)
            n,m = a['N'],a['M']
            h = W @ a['state']
            assert max(abs(h-plain(q,theta,n))) < 1e-12
            def selected():
                b = select_interval(LAM,W,q,theta,I,tol)
                return hermite_readout(W@b['state'],q,d,b['M'])
            def audited():
                b = select_interval(LAM,W,q,theta,I,tol)
                small = min(b['M'], int(np.flatnonzero(envelope(W,q,b,I)<=tol)[0]))
                lower = exclude_prefixes(LAM,W,q,b,d,tol)[0]
                return small,lower,hermite_readout(W@b['state'],q,d,small)
            short,low,reduced = audited()
            assert low <= short <= m
            ea=max(abs(reduced-truth))
            assert ea<=tol
            def fixed():
                return hermite_readout(plain(q,theta,96),q,d)
            err = max(abs(selected()-truth))
            ef = max(abs(fixed()-truth))
            assert err <= a['bound'] <= tol and ef <= tol
            cold = timings(dict(select=selected, fixed=fixed, audited=audited,
                                given_N=lambda: hermite_readout(plain(q,theta,n),q,d),
                                exclusion=lambda:exclude_prefixes(LAM,W,q,a,d,tol)))
            long_ref = hermite_readout(ref,q,large)
            long_err = max(abs(hermite_readout(h,q,large,m)-long_ref))
            long_ef = max(abs(hermite_readout(hf,q,large)-long_ref))
            assert long_err <= a['bound'] and long_ef <= tol
            cached={}
            for x in (d,large):
                cached[len(x)] = timings(dict(M=lambda: hermite_readout(h,q,x,m),Mplus=lambda: hermite_readout(h,q,x,short),
                                              N=lambda: hermite_readout(h,q,x),
                                              fixed=lambda: hermite_readout(hf,q,x)))
            results.append(dict(q=q,theta=theta,tol=tol,N=n,M=m,bound=a['bound'],
                                error=err,fixed_error=ef,checked_error=ea,Mplus=short,Mminus=low,long_error=long_err,
                                long_fixed_error=long_ef,cold=cold,cached=cached))
            print(q,theta,tol,n,m,[round(v['median'],3) for v in cold.values()],
                  [round(v['median'],3) for v in cached[len(large)].values()],flush=True)
    scale={}
    for n in [16,32,64,96,128]:
        from controlled_hermite import finite_state
        scale[n] = timings(dict(plain=lambda:plain(.8,6.,n),
                                monitored=lambda:finite_state(LAM,W,.8,6.,n)))
    meta=dict(platform=platform.system(),python=platform.python_version(),numpy=np.__version__,
              scipy=scipy.__version__,blas_threads=os.getenv('OPENBLAS_NUM_THREADS'),
              repeats=9, timer='perf_counter_ns',unit='ms',setup='one warmup per path, cyclic order',
              excluded='common radial spectrum, grid construction, reference, verification and I/O')
    out=ROOT/'results'
    out.mkdir(exist_ok=True)
    (out/'benchmark.json').write_text(json.dumps(dict(environment=meta,cases=results,
                                                     scaling=scale),indent=2))

if __name__=='__main__':
    main()

