import numpy as np
from scipy.linalg import eigh_tridiagonal, solve_banded
from scipy.special import gammainc
from kinetic_model import hermite_readout

def modal_finite(lam,q,theta,order,intervals=128,tail_rows=16):
    n=int(order);assert n>=2 and q>0 and theta>=0
    off=q*np.sqrt(np.arange(1,n,dtype=float));off[0]=np.sqrt(q*q+lam)
    ev,v=eigh_tridiagonal(np.zeros(n),off)
    scale=np.sqrt(1+lam/q**2)
    g=scale*(v@(np.exp(-1j*ev*theta)*v[0]))
    h=g.copy();h[0]/=scale
    if theta==0:return h,0.,dict(raw_integral=0.,quadrature_increment=0.)
    ts=np.linspace(0.,theta,intervals+1);dt=theta/intervals;c=dt/2
    first=max(0,n-tail_rows);b=off[first:]
    rowsum=np.zeros(n-first);rowsum[:-1]+=b;rowsum[1:]+=b
    assert c*max(rowsum,default=0)<1,'Refine the residual quadrature'
    hist=scale*((v[first:]*v[0])@np.exp(-1j*ev[:,None]*ts[None,:]))
    quadrature=np.trapezoid(abs(hist),ts,axis=1)
    rhs=quadrature.copy()
    if first>0:rhs[0]+=c*off[first-1]*theta*scale
    band=np.zeros((3,n-first));band[1]=1
    band[0,1:]=-c*b;band[2,:-1]=-c*b
    upper=solve_banded((1,1),band,rhs)
    boundary=q*np.sqrt(n)
    residual=boundary*upper[-1]
    raw=boundary*quadrature[-1]
    return h,float(residual),dict(raw_integral=float(raw),quadrature_increment=float(residual-raw))

def finite_state(lam,w,q,theta,order,intervals=128,tail_rows=16):
    states=[];residuals=[];details=[]
    for l in lam:
        h,r,info=modal_finite(l,q,theta,order,intervals,tail_rows)
        states.append(h);residuals.append(r);details.append(info)
    return np.array(states),np.array(residuals),details

def observable_bound(lam,w,q,d,residuals):
    x=q*np.atleast_1d(d)
    dual=np.sqrt(np.maximum(0.,1.-(lam/(q*q+lam))[:,None]*np.exp(-x*x)[None,:]))
    return (w*residuals)@dual

def finite_response(lam,w,q,d,states,residuals,retained=None):
    n=states.shape[1];m=n if retained is None else int(retained)
    assert 1<=m<=n
    mean=w@states
    value=hermite_readout(mean,q,d,m)
    evolution=observable_bound(lam,w,q,d,residuals)
    powers=np.sum(w[:,None]*abs(states[:,m:])**2)
    y=(q*np.atleast_1d(d))**2
    observation=np.sqrt(np.maximum(0.,powers*(gammainc(m,y)-gammainc(n,y)))) if m<n else np.zeros_like(y)
    return value,evolution+observation,evolution,observation

def select_orders(lam,w,q,theta,d,tolerance=1e-4,orders=(8,12,16,24,32,48,64,96,128),intervals=128,start_guess=True):
    attempts=[]
    y=(q*theta)**2;logtol=np.log(2/tolerance)
    guess=y+2*np.sqrt(y*logtol)+logtol if start_guess else 0.
    first=next((i for i,n in enumerate(orders) if n>=guess),len(orders)-1)
    for n in orders[first:]:
        state,r,details=finite_state(lam,w,q,theta,n,intervals)
        evol=observable_bound(lam,w,q,d,r)
        attempts.append(dict(order=int(n),maximum_evolution_bound=float(max(evol))))
        if max(evol)<=tolerance/2:break
    else:raise RuntimeError(('No finite order met the requested tolerance',q,theta,tolerance,attempts))
    for m in range(1,n+1):
        value,bound,evol,obs=finite_response(lam,w,q,d,state,r,m)
        if max(bound)<=tolerance:break
    return dict(N=int(n),M=int(m),state=state,residuals=r,response=value,bound=bound,evolution_bound=evol,reconstruction_bound=obs,attempts=attempts,quadrature_details=details)
