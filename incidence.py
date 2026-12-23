"""Light cones which pass through 2 points, or which are tangent to a direction (Section 7).
(1) The formulas L_p=-(1-b^2)<P',P'> and g_p.(V-b)=-2(1-b^2)<P',(1,V)>, with P' the part of P=(t,x-a) orthogonal to u=(1,b)/sqrt(1-b^2).
(2) The dimension of the set of the p=(a,b) with L_p(w)=0 and g_p.(V-b)=0, and of the set with L_p(w)=L_p(w')=0, at random solutions with |b|<1."""
import numpy as np
G=np.random.default_rng(0); lo=lambda X,Y:X[0]*Y[0]-X[1:]@Y[1:]
def L(a,b,x,t): z=x-a-t*b; return (1-b@b)*(z@z)+(b@z)**2,2*((1-b@b)*z+b*(b@z))
cn=lambda:G.normal(size=3)+1j*G.normal(size=3)
def check(K=1000):
    m=0
    for _ in range(K):
        b=G.normal(size=3); b*=.95*G.uniform()/np.linalg.norm(b); a=G.normal(size=3); x,V=cn(),cn(); t=G.normal()+1j*G.normal(); u=np.r_[1,b]/np.sqrt(1-b@b); P=np.r_[t,x-a]; P=P-lo(P,u)*u; l,g=L(a,b,x,t)
        m=max(m,abs(l+(1-b@b)*lo(P,P)),abs(g@(V-b)+2*(1-b@b)*lo(P,np.r_[1,V])))
    print("largest error in the 2 formulas %.1e"%m)
def dims(name,f,K):
    D={}; low=9; tot=0
    while tot<K:
        F=f(); q=.5*G.normal(size=6)
        for _ in range(150):
            J=np.array([(F(q+1e-6*e)-F(q-1e-6*e))/2e-6 for e in np.eye(6)]).T; q=q-np.clip(np.linalg.pinv(J)@F(q),-.3,.3)
        if np.abs(F(q)).max()>1e-9 or q[3:]@q[3:]>.99: continue
        s=np.linalg.svd(J)[1]; r=6-(s>1e-6*s[0]).sum(); D[int(r)]=D.get(int(r),0)+1; low=min(low,s[-1]/s[0]); tot+=1
    print(name,"dimension: number of solutions",D,"smallest relative singular value %.1e"%low)
def tangent():
    x,V=cn(),.5*cn(); t=.3+.4j
    def F(q): l,g=L(q[:3],q[3:],x,t); v=g@(V-q[3:]); return np.array([l.real,l.imag,v.real,v.imag])
    return F
def twopoints():
    x,y=cn(),cn(); t,s=0.,1.
    def F(q): l,k=L(q[:3],q[3:],x,t)[0],L(q[:3],q[3:],y,s)[0]; return np.array([l.real,l.imag,k.real,k.imag])
    return F
if __name__=="__main__": check(); dims("tangent light cones,",tangent,100); dims("light cones through 2 points,",twopoints,100)
