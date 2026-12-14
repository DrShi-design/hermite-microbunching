from pathlib import Path
import json,numpy as np
from kinetic_model import spectrum,hermite_state,hermite_readout
from controlled_hermite import *
R=Path(__file__).resolve().parents[1];checks={}
closed=[]
for q in [.1,.5,1.]:
 for lam in [0.,.3,1.5]:
  h,upper,_=modal_finite(lam,q,2.3,2)
  om=np.sqrt(q*q+lam)
  exact=np.array([np.cos(om*2.3),-1j*om/q*np.sin(om*2.3)])
  closed.append(max(abs(h-exact)))
checks['two_coefficient_analytic_solution_error']=float(max(closed))
assert max(closed)<3e-14
ds=np.linspace(-8,4,241);free=[]
for q,th in [(.1,.5),(.5,3.),(1.,6.)]:
 a=select_orders(np.array([0.]),np.array([1.]),q,th,ds,1e-6)
 exact=np.exp(-.5*q*q*(th+ds)**2)
 e=abs(exact-a['response']);assert max(e)<=1e-6 and np.all(e<=a['bound']+2e-13)
 free.append(dict(q=q,theta=th,N=a['N'],M=a['M'],error=float(max(e)),bound=float(max(a['bound']))))
checks['free_streaming_against_analytic_characteristic_function']=free
quad=[]
for lam in [0.,.3,1.5]:
 for n in [16,64]:
  _,upper,info=modal_finite(lam,.8,6.,n,128)
  _,unused,fine=modal_finite(lam,.8,6.,n,2048)
  assert upper>=fine['raw_integral']-1e-13
  quad.append(dict(lam=lam,N=n,upper128=upper,raw2048=fine['raw_integral']))
checks['comparison_system_upper_vs_refined_integral']=quad
lam,w,_=spectrum(modes=128)
state,r,_=finite_state(lam,w,.8,6.,16)
sym=state.copy();sym[:,0]*=np.sqrt(1+lam/.8**2)
energy=np.sum(w[:,None]*abs(sym)**2)
checks['underresolved_positive_invariant_error']=float(abs(energy-(1+(w@lam)/.8**2)))
assert checks['underresolved_positive_invariant_error']<3e-13
worst=-np.inf
for chi in [.2,.5,1.,2.,5.]:
 for wall in [1.05,1.2,2.,5.]:
  ll,ww,_=spectrum(chi,wall,128)
  a=select_orders(ll,ww,.5,3.,ds,1e-4)
  ref=hermite_readout(hermite_state(ll,ww,.5,3.,256)[0],.5,ds)
  margin=float(max(abs(a['response']-ref)-a['bound']))
  worst=max(worst,margin);assert margin<3e-13
checks['geometry_pointwise_bound_check']=dict(cases=20,points_per_case=241,maximum_error_minus_bound=float(worst))
(R/'checks/controlled_independent_limits.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
print(json.dumps(checks,indent=2))
