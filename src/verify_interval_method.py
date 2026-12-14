from pathlib import Path
import json
import numpy as np
from scipy.special import gammaln
from continuous_dispersion import finite_poisson_maximum,select_interval
from kinetic_model import spectrum,hermite_state,hermite_readout
R=Path(__file__).resolve().parents[1];D=R/'data';V=R/'checks'
rng=np.random.default_rng(20261204);checks=[]
for _ in range(80):
 m=int(rng.integers(1,85));n=m+int(rng.integers(1,45));lo=float(rng.uniform(0,80));hi=lo+float(rng.uniform(.1,120))
 val,yp=finite_poisson_maximum(m,n,lo,hi);yy=np.linspace(lo,hi,6001);js=np.arange(m,n)
 sampled=np.sum(np.exp(-yy[None,:]+js[:,None]*np.log(yy[None,:])-gammaln(js[:,None]+1)),axis=0)
 assert val+3e-13>=sampled.max();assert val-sampled.max()<2e-5
 checks.append(float(val-sampled.max()))
lam,w,_=spectrum(modes=128);cases=[]
for q,theta,interval,tol in [(.25,3.,(-8.,4.),1e-6),(.8,6.,(-8.,4.),1e-4),(.8,6.,(-12.,12.),1e-4),(1.,6.,(2.,8.),1e-6)]:
 a=select_interval(lam,w,q,theta,interval,tol);d=np.linspace(*interval,2401)
 ref=hermite_readout(hermite_state(lam,w,q,theta,256)[0],q,d)
 val=hermite_readout(w@a['state'],q,d,a['M']);err=float(max(abs(val-ref)))
 assert err<=a['bound']<=tol
 cases.append(dict(q=q,theta=theta,interval=interval,N=a['N'],M=a['M'],bound=a['bound'],sampled_error=err))
q=.8;theta=6.;d=np.linspace(-12,12,1201)
a=select_interval(np.array([0.]),np.array([1.]),q,theta,(-12.,12.),1e-6)
val=hermite_readout(a['state'][0],q,d,a['M']);exact=np.exp(-.5*q*q*(theta+d)**2)
assert max(abs(val-exact))<=a['bound']<=1e-6
out=dict(passed=True,analytic_maximum_cases=80,largest_dense_maximum_gap=max(checks),kinetic_cases=cases,force_free=dict(N=a['N'],M=a['M'],bound=a['bound'],sampled_error=float(max(abs(val-exact)))))
V.mkdir(exist_ok=True);(V/'interval_method_verification.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out,indent=2))
