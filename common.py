"""The common points of 3 random light cones which are at a given point x at the time 0, with their right law, followed up to the time 1:
mean and spread of the displacements, to compare with the zeros."""
import numpy as np,sys
from velocity import Field
def run(x,K=4000,steps=2000,seed=5):
    F=Field(400000,seed=9); G=np.random.default_rng(seed); a,z,g,w=F.cones(x,0.); p=w/w.sum(); T=G.choice(len(p),(400000,3),p=p); W=np.abs(np.linalg.det(g[T]))**2; T=T[G.choice(len(T),K,p=W/W.sum())]
    A,B=a[T],F.b[T]; C=1-(B**2).sum(2); X=np.repeat(x[None],K,0).astype(complex); out=[]
    def ev(X,t): Z=X[:,None]-A-t*B; b=(B*Z).sum(2); M=C[...,None]*Z+B*b[...,None]; return (M*Z).sum(2),2*M
    t=np.zeros(K); h=np.full(K,1e-3); hist={}
    for tg in (.5,1.):
        act=t<tg-1e-13
        while act.any():
            hh=np.minimum(h,tg-t); hh[~act]=0; L,J=ev(X,t[:,None,None]); v=np.linalg.solve(J,(J*B).sum(2)[...,None])[...,0]; Y=X+hh[:,None]*v; tt=t+hh; f=np.zeros(K)
            for i in range(4): L,J=ev(Y,tt[:,None,None]); d=np.linalg.solve(J,L[...,None])[...,0]; f=np.linalg.norm(d,axis=1) if i==0 else f; Y=Y-d
            ok=(f<.01)&(np.linalg.norm(d,axis=1)<1e-9); X[ok&act]=Y[ok&act]; t[ok&act]=tt[ok&act]; h=np.where(ok,np.minimum(1.5*h,.02),h/2); act=t<tg-1e-13
        hist[tg]=X.copy()
    return hist
if __name__=="__main__":
    for x in (np.array([.3+.5j,-.2+.3j,.1-.4j]),np.array([.5+.2j,.1+.6j,-.3+.3j])):
        H=run(x)
        for t in (.5,1.): d=H[t]-x; m=d.mean(0); r=np.linalg.norm(d-m,axis=1); print("t",t,"mean",np.round(m,3),"rms %.3f median %.3f"%((r**2).mean()**.5,np.median(r)))
