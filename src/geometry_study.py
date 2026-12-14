from pathlib import Path
import json
from kinetic_model import *
R=Path(__file__).resolve().parents[1];O=R/'data'
chis=np.array([.2,.5,1.,2.,5.]);walls=np.array([1.05,1.2,2.,5.]);ds=np.linspace(-8,4,601)
err=np.empty((len(walls),len(chis)));rad=err.copy();var=err.copy();boundratio=err.copy()
rows=[]
for j,wall in enumerate(walls):
 for i,chi in enumerate(chis):
  l,w,meta=spectrum(float(chi),float(wall),128)
  h,m,_=hermite_state(l,w,.5,3,192);b=hermite_readout(h,.5,ds);b2=hermite_readout(h,.5,ds,2)
  ba=hermite_readout(hermite_state(np.array([1.]),np.array([1.]),.5,3,192)[0],.5,ds)
  err[j,i]=max(abs(b-b2));rad[j,i]=max(abs(b-ba));var[j,i]=meta['variance']
  rows.append(dict(chi=float(chi),wall=float(wall),q=.5,theta=3.,max_moment_error=err[j,i],max_radial_error=rad[j,i],variance=var[j,i],omitted_radial_mass=meta['omitted_mass']))
np.savez_compressed(O/'geometry_scan.npz',chi=chis,wall=walls,moment_error=err,radial_error=rad,variance=var)
(O/'geometry_scan.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
np.savetxt(O/'csv/geometry_scan.csv',np.array([[r[k] for k in ['chi','wall','q','theta','max_moment_error','max_radial_error','variance','omitted_radial_mass']] for r in rows]),delimiter=',',header='chi,wall,q,theta,max_moment_error,max_radial_error,variance,omitted_radial_mass',comments='')
print(json.dumps(rows,indent=2))

