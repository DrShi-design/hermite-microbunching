import numpy as np
from scipy.special import gammaln,logsumexp
from controlled_hermite import finite_state,observable_bound,finite_response

def finite_poisson_maximum(m,n,ymin,ymax):
 assert 1<=m<=n and 0<=ymin<=ymax
 if m==n:return 0.,float(ymin)
 critical=float(np.exp((gammaln(n)-gammaln(m))/(n-m)))
 y=float(np.clip(critical,ymin,ymax))
 if y==0:return 0.,y
 js=np.arange(m,n)
 value=float(np.exp(-y+logsumexp(js*np.log(y)-gammaln(js+1))))
 return value,y

def interval_bound(lam,w,q,states,residuals,m,interval):
 lo,hi=interval;assert lo<=hi
 amin=0. if lo<=0<=hi else min(abs(lo),abs(hi));amax=max(abs(lo),abs(hi))
 evolution=float(observable_bound(lam,w,q,[amax],residuals)[0])
 tail=float(np.sum(w[:,None]*abs(states[:,m:])**2))
 s,y=finite_poisson_maximum(m,states.shape[1],(q*amin)**2,(q*amax)**2)
 reconstruction=float(np.sqrt(tail*s))
 return evolution+reconstruction,evolution,reconstruction,y

def select_interval(lam,w,q,theta,interval,tolerance=1e-4,orders=(8,12,16,24,32,48,64,96,128),intervals=128):
 y=(q*theta)**2;ell=np.log(2/tolerance);guess=y+2*np.sqrt(y*ell)+ell
 first=next((i for i,n in enumerate(orders) if n>=guess),len(orders)-1)
 for n in orders[first:]:
  state,r,details=finite_state(lam,w,q,theta,n,intervals)
  evol=float(observable_bound(lam,w,q,[max(abs(x) for x in interval)],r)[0])
  if evol<=tolerance/2:break
 else:raise RuntimeError('No candidate evolution order met tolerance')
 for m in range(1,n+1):
  bound,evolution,reconstruction,yp=interval_bound(lam,w,q,state,r,m,interval)
  if bound<=tolerance:break
 return dict(N=int(n),M=int(m),bound=bound,evolution_bound=evolution,reconstruction_bound=reconstruction,y_peak=yp,state=state,residuals=r)

if __name__=='__main__':
 from pathlib import Path
 import json,time
 from kinetic_model import spectrum,hermite_state,hermite_readout
 R=Path(__file__).resolve().parents[1];D=R/'data'
 start=time.perf_counter();lam,w,_=spectrum(modes=128);rows=[]
 checks=[]
 for m,n,yl,yh in [(1,2,0,64),(2,16,0,64),(16,64,1,100),(54,64,0,40.96),(61,96,12,40.96),(64,64,0,64),(3,7,12,30)]:
  maximum,yp=finite_poisson_maximum(m,n,yl,yh);yy=np.linspace(yl,yh,20001)
  js=np.arange(m,n)
  if m==n:sample=np.zeros_like(yy)
  else:
   xx=np.maximum(yy,1e-300);sample=np.exp(-yy+logsumexp(js[:,None]*np.log(xx)[None,:]-gammaln(js[:,None]+1),axis=0));sample[yy==0]=0
  assert maximum+1e-13>=sample.max() and maximum-sample.max()<1e-5
  checks.append(dict(M=m,N=n,ymin=yl,ymax=yh,analytic_maximum=maximum,dense_maximum=float(sample.max()),maximizer=yp))
 d=np.linspace(-8,4,2401)
 for q,theta in [(.25,3.),(.5,3.),(.8,6.),(1.,6.)]:
  href=hermite_state(lam,w,q,theta,256)[0];reference=hermite_readout(href,q,d)
  for tolerance in [1e-3,1e-4,1e-5,1e-6]:
   a=select_interval(lam,w,q,theta,(-8.,4.),tolerance)
   response,pointwise,_,_=finite_response(lam,w,q,d,a['state'],a['residuals'],a['M'])
   error=float(max(abs(response-reference)));assert error<=a['bound']<=tolerance
   assert max(pointwise)<=a['bound']+1e-13
   row={k:a[k] for k in ['N','M','bound','evolution_bound','reconstruction_bound','y_peak']};row.update(q=q,theta=theta,tolerance=tolerance,dense_max_error=error,verification_points=len(d))
   rows.append(row);print(row,flush=True)
 out={'interval':[-8.,4.],'rows':rows,'analytic_maximization_checks':checks,'elapsed_seconds':time.perf_counter()-start,'bound_scope':'Continuous dispersion interval for the stated radial discretization and Gaussian linear model; time integration residual upper estimate included; spatial discretization and floating-point errors checked separately.'}
 (D/'continuous_dispersion_results.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
 print('CONTINUOUS INTERVAL CHECKS PASSED',out['elapsed_seconds'],flush=True)
