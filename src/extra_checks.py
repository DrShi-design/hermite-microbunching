from kinetic_model import *
from pathlib import Path
from scipy.special import gammainc
import json
R=Path(__file__).resolve().parents[1];O=R/'data'
l,w,_=spectrum(modes=128);t=np.linspace(0,6,121)
b=[];bm=[]
for th in t:
 h,_,_=hermite_state(l,w,.8,th,192)
 b.append(hermite_readout(h,.8,[-th-.55])[0]);bm.append(hermite_readout(h,.8,[-th-.55],2)[0])
np.savez_compressed(O/'rephasing.npz',theta=t,B=b,Bmom=bm)
dd=np.linspace(-10,5,301);checks=[]
for q in [.1,.25,.5,.8]:
 a,_,_=hermite_state(l,w,q,6,256);b,_,_=hermite_state(l,w,q,6,384)
 checks.append(dict(q=q,theta=6,hermite256_vs384=float(max(abs(hermite_readout(a,q,dd)-hermite_readout(b,q,dd))))))
from scipy.special import eval_hermitenorm,gammaln
vv=np.linspace(-4.5,4.5,451)
h,_,_=hermite_state(l,w,.5,6,256)
def recon(n):
 return sum(h[m]*eval_hermitenorm(m,vv)*np.exp(-.5*gammaln(m+1)) for m in range(n))*np.exp(-vv*vv/2)/np.sqrt(2*np.pi)
result=dict(late_readout=checks,reconstruction100_vs160=float(max(abs(recon(100)-recon(160)))))
(R/'checks/extra_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
dd=np.linspace(-8,4,1201);h,_,hl=hermite_state(l,w,.5,3.,256)
b=hermite_readout(h,.5,dd);ms=np.arange(2,33);err=[];bounds=[]
for n in ms:
 err.append(max(abs(b-hermite_readout(h,.5,dd,int(n)))))
 tail=float(np.sum(w[:,None]*abs(hl[:,n:])**2))
 bounds.append(np.sqrt(tail*np.max(gammainc(n,(.5*dd)**2))))
np.savetxt(O/'csv/retained_moments.csv',np.c_[ms,err,bounds],delimiter=',',header='M,max_error,max_bound',comments='')
