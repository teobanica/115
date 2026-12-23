"""Test of the formulas for the mean velocity V and for the dispersion sigma A^{-1}, on random triples of light cones through a point (x,t), and of
the example of 3 equal charges at (-1,0),(1,0),(0,h) where 2 equilibria on the axis meet."""
import numpy as np
from velocity import Field
from scipy.optimize import brentq
F=Field(400000,seed=2); x=np.array([.3+.5j,-.2+.3j,.1-.4j]); G=np.random.default_rng(7)
for t in (0.,.5):
    a,z,g,w=F.cones(x,t); p=w/w.sum(); A=np.einsum('n,nk,nl->kl',p,g.conj(),g); V=F.V(x,t); s=(p*np.abs((g*(V-F.b)).sum(1))**2).sum()
    T=G.choice(len(p),(3000000,3),p=p); M=g[T]; d=np.linalg.det(M); o=np.abs(d)>1e-9; M,d,T=M[o],d[o],T[o]; v=np.linalg.solve(M,(M*F.b[T]).sum(2)[...,None])[...,0]-V; W=np.abs(d)**2/(np.abs(d)**2).sum()
    print("t =",t,"mean of v-V",np.abs((W[:,None]*v).sum(0)).max()); print(" dispersion, from triples\n",np.round(np.einsum('n,nk,nl->kl',W,v,v.conj()),3)); print(" from the formula\n",np.round(s*np.linalg.inv(A),3))
    for u in (3,6,12): print("  probability of |v-V|>",u,W[np.linalg.norm(v,axis=1)>u].sum()*u**4,"/ u^4")
y=brentq(lambda y:1-2*y*y-(2*y)**1.5*(1+y*y)**.25,.1,.7); g=2*y/(1+y*y)**1.5; h=y+g**-.5; print("3 equal charges: y",y,"h",h)
