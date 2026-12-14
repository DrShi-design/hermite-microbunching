from pathlib import Path
import time,json,platform,os
import numpy as np
from continuous_dispersion import select_interval
from controlled_hermite import finite_response
from kinetic_model import spectrum,hermite_state,hermite_readout
R=Path(__file__).resolve().parents[1];D=R/'data'
lam,w,_=spectrum(modes=128)
grid=np.load(D/'controlled_scan.npz');rows=[]
d=np.linspace(-8,4,241)
Ns=np.zeros((len(grid['q']),len(grid['theta'])),int);Ms=Ns.copy()
errors=np.zeros_like(Ns,float);bounds=errors.copy()
for i,q in enumerate(grid['q']):
 for j,theta in enumerate(grid['theta']):
  a=select_interval(lam,w,float(q),float(theta),(-8.,4.),1e-4)
  ref=hermite_readout(hermite_state(lam,w,q,theta,256)[0],q,d)
  val=hermite_readout(w@a['state'],q,d,a['M'])
  err=float(np.max(abs(val-ref)));assert err<=a['bound']<=1e-4
  Ns[i,j]=a['N'];Ms[i,j]=a['M'];errors[i,j]=err;bounds[i,j]=a['bound']
 print('scan q',q,'max',errors[i].max(),flush=True)
np.savez_compressed(D/'continuous_scan.npz',q=grid['q'],theta=grid['theta'],d=d,N=Ns,M=Ms,error=errors,bound=bounds)
stress=[]
for q,theta,interval in [(.8,6.,(-12.,12.)),(.5,3.,(-16.,16.)),(1.,6.,(-16.,16.)),(.8,6.,(-8.,-2.)),(.8,6.,(2.,8.))]:
 dd=np.linspace(*interval,4001);a=select_interval(lam,w,q,theta,interval,1e-4)
 ref=hermite_readout(hermite_state(lam,w,q,theta,256)[0],q,dd)
 val=hermite_readout(w@a['state'],q,dd,a['M'])
 err=float(max(abs(val-ref)));assert err<=a['bound']<=1e-4
 row={k:a[k] for k in ['N','M','bound','evolution_bound','reconstruction_bound','y_peak']}
 row.update(q=q,theta=theta,interval=interval,dense_error=err,verification_points=len(dd));stress.append(row)
 print('stress',row,flush=True)
timings=[]
for q,theta in [(.25,3.),(.5,3.),(.8,6.),(1.,6.)]:
 def selected():
  a=select_interval(lam,w,q,theta,(-8.,4.),1e-6)
  return a,hermite_readout(w@a['state'],q,d,a['M'])
 def fixed():return hermite_readout(hermite_state(lam,w,q,theta,96)[0],q,d)
 selected();fixed();ts=[];tf=[]
 for k in range(7):
  t=time.perf_counter();a,val=selected();ts.append(time.perf_counter()-t)
  t=time.perf_counter();f=fixed();tf.append(time.perf_counter()-t)
 ref=hermite_readout(hermite_state(lam,w,q,theta,256)[0],q,d)
 row={k:a[k] for k in ['N','M','bound']};row.update(q=q,theta=theta,selected_error=float(max(abs(val-ref))),fixed_error=float(max(abs(f-ref))),selected_seconds=ts,fixed_seconds=tf,median_selected_ms=float(np.median(ts)*1000),median_fixed_ms=float(np.median(tf)*1000))
 timings.append(row);print('time',row,flush=True)
out=dict(scan_cases=int(Ns.size),scan_interval=[-8.,4.],scan_tolerance=1e-4,maximum_sampled_error=float(errors.max()),maximum_uniform_bound=float(bounds.max()),N_min=int(Ns.min()),N_max=int(Ns.max()),M_min=int(Ms.min()),M_max=int(Ms.max()),stress_cases=stress,timings=timings,environment=dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),processor=platform.processor(),BLAS_threads=os.environ.get('OPENBLAS_NUM_THREADS'),OMP_threads=os.environ.get('OMP_NUM_THREADS')),scope='Continuous-interval bound; sampled reference comparisons are numerical tests, not continuum proofs or experimental validation.')
(D/'interval_study.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print('ALL INTERVAL STUDIES PASSED',flush=True)
