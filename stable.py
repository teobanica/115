"""The field at the point x0 at the time 0, for random charges with random signs, divided by N^(3/4): quantiles of the length, and the tail u^(4/3)P(|E|>uN^(3/4))."""
import numpy as np
x=np.array([.3+.5j,-.2+.3j,.1-.4j]); G=np.random.default_rng(4)
def ball(n,R): u=G.normal(size=(n,3)); return u*(R*G.uniform(size=n)**(1/3)/np.linalg.norm(u,axis=1))[:,None]
for N,K in ((100,40000),(1000,20000),(10000,4000)):
    r=np.empty(K); ph=np.empty(K)
    for k in range(K):
        a,b=ball(N,1),ball(N,.9); c=1-(b*b).sum(1); z=x-a; bz=(b*z).sum(1); Q=c*(z*z).sum(1)+bz*bz; q=G.uniform(.5,2,N)*G.choice([-1,1],N); E=((q*c*Q**-1.5)[:,None]*z).sum(0)/N**.75; r[k]=np.linalg.norm(E); ph[k]=np.angle(E[0])
    print("N",N,"quantiles 1/4 1/2 3/4:",np.round(np.quantile(r,[.25,.5,.75]),2),"tail at u=20,50,100:",[round((r>u).mean()*u**(4/3),1) for u in (20,50,100)],"mean of e^{i phase}, e^{2i phase}",np.round([np.exp(1j*ph).mean(),np.exp(2j*ph).mean()],2))
