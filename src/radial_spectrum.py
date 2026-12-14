import numpy as np
from scipy.special import iv, kv, jn_zeros, jv
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss

def uniform_field(chi,pipe,r):
    if chi==0:return (1-r*r)/4+np.log(pipe)/2
    A=chi*(kv(1,chi)+kv(0,chi*pipe)/iv(0,chi*pipe)*iv(1,chi))
    return 1-A*iv(0,chi*r)

def uniform_moments(chi,pipe):
    x,w=leggauss(160);r=(x+1)/2;mass=w*r
    y=uniform_field(chi,pipe,r);mu=mass@y
    var=mass@((y-mu)**2)
    return float(mu),float(var)

def uniform_spectrum(chi,pipe,n=2000):
    if pipe==1:
        roots=jn_zeros(0,n+1)
        weights=4/roots[:n]**2
    else:
        if chi==0:robin=1/np.log(pipe)
        else:
            q=kv(0,chi*pipe)/iv(0,chi*pipe)
            robin=chi*(kv(1,chi)+q*iv(1,chi))/(kv(0,chi)-q*iv(0,chi))
        left=np.r_[0.,jn_zeros(1,n)]
        right=jn_zeros(0,n+1)
        roots=np.array([brentq(lambda z:z*jv(1,z)-robin*jv(0,z),lo+1e-11,hi-1e-11,xtol=1e-13)
                        for lo,hi in zip(left,right)])
        weights=4*robin**2/(roots[:n]**2*(roots[:n]**2+robin**2))
    vals=(1/(roots**2) if chi==0 else chi**2/(roots**2+chi**2))
    tail=max(0.,1-float(weights.sum()))
    return np.r_[vals[:n],0.],np.r_[weights,tail],float(vals[n]),tail

