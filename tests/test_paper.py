import sys
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from continuous_dispersion import finite_poisson_maximum,select_interval
from prefix_test import exclude_prefixes,envelope
from kinetic_model import spectrum,hermite_state,hermite_readout
from benchmark import plain
from predict import predict,evaluate


def check():
    assert finite_poisson_maximum(3,3,0.,10.)[0] == 0.
    assert finite_poisson_maximum(3,4,0.,0.)[0] == 0.
    l,w,_ = spectrum(modes=128)
    assert abs(w.sum()-1.) < 1e-13 and len(l)==129
    q=.8
    tol=1.e-4
    span=(-8.,4.)
    a=select_interval(l,w,q,6.,span,tol)
    first,lo,_=exclude_prefixes(l,w,q,a,np.linspace(*span,241),tol)
    assert (first,a['M'],a['N']) == (54,54,64)
    assert min(lo[1:54]) > tol > a['bound']
    assert abs(a['bound']-7.79732561e-5) < 2.e-11
    assert abs(lo[53]-1.05866333e-4)<2.e-11
    assert np.min(envelope(w,q,a,span)[1:54])>tol
    h=hermite_state(l,w,q,6.,256)[0]
    samples=hermite_readout(h,q,[0.,-6.55])
    assert np.allclose(samples,[-.0274081,1.36511],atol=6.e-6,rtol=0.)
    assert abs(hermite_readout(h,q,[-6.55],2)[0]+4.72e-7)<1.e-9
    assert np.max(abs(plain(q,6.,64)-w@a['state']))<2.e-12
    assert np.allclose(hermite_readout(h,q,[0.],1),[h[0].real])
    for span in [(-8.,-2.),(2.,8.),(-12.,12.),(0.,0.)]:
        a=select_interval(l,w,q,6.,span,tol)
        grid=np.linspace(*span,257)
        first,lo,_=exclude_prefixes(l,w,q,a,grid,tol)
        upper=envelope(w,q,a,span)
        assert first<=a['M']
        ref=hermite_readout(h,q,grid)
        for k in range(1,65):
            e=max(abs(hermite_readout(w@a['state'],q,grid,k)-ref))
            assert lo[k]-2.e-12<=e<=upper[k]+2.e-12
    try:
        select_interval(l,w,.8,6.,(-8.,4.),tol,orders=(8,))
    except RuntimeError:
        pass
    else:
        raise AssertionError('Insufficient evolution must be reported')
    stats=json.loads((root/'results/prefix_summary.json').read_text())
    assert stats['cases']==437 and stats['histogram']==[274,159,4]
    assert stats['refined_hist']==[430,7] and stats['improved']==157
    pred=predict(.8,6.,(-8.,4.))
    assert (pred['M_minus'],pred['M_plus'])==(54,54)
    assert abs(pred['upper']-7.03571407e-5)<2.e-11
    assert np.allclose(evaluate(pred,[0.,-6.55]),samples,rtol=0.,atol=1.e-4)
    uncertain=predict(.65,3.,(-8.,4.))
    assert (uncertain['M_minus'],uncertain['M_plus'])==(20,21)
    for invalid in [lambda:evaluate(pred,-8.1),lambda:predict(0.,6.,(-8.,4.)),
                    lambda:predict(.8,6.,(4.,-8.))]:
        try:
            invalid()
        except ValueError:
            continue
        raise AssertionError('Bad arguments must be rejected')
    scan=np.genfromtxt(root/'results/prefix_scan.csv',delimiter=',',names=True)
    old=np.load(root/'data/continuous_scan.npz')
    for key in ['M','N']:
        assert np.array_equal(scan[key],old[key].ravel())
    assert np.all(scan['refined_gap']>=0)
    assert np.bincount(scan['refined_gap'].astype(int)).tolist()==[430,7]
    assert np.max(scan['refined_upper'])<=tol
    assert np.max(scan['refined_error'])<=tol
    assert np.max(abs(scan['upper']-old['bound'].ravel()))<2.e-12
    timing=json.loads((root/'results/benchmark.json').read_text())
    for r in timing['cases']:
        assert max(r['error'],r['fixed_error'])<=r['tol']
        assert len(r['cold']['select']['ms'])==9
    print('PASS: analytic endpoints, modal normalization, known responses, interval tests,')
    print('prefix exclusions, sign-separated intervals, insufficient N, scan records, benchmarks.')


if __name__=='__main__':
    check()
