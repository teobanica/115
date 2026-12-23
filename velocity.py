"""The mean velocity V(x,t) of the zeros which are at x at the time t, for charges with positions uniform in the unit ball and velocities
uniform in the ball of radius 0.9 (c=1). V minimizes the mean of |g.(V-beta)|^2 over the charges whose light cone contains (x,t), with
g=M(x-a-t beta) the normal to the light cone and M=(1-beta^2)+beta beta^T."""
import numpy as np
class Field:
    def __init__(s,n=200000,seed=0,b=.9):
        g=np.random.default_rng(seed); u=g.normal(size=(n,3)); s.b=u*(b*g.uniform(size=n)**(1/3)/np.linalg.norm(u,axis=1))[:,None]; s.phi=g.uniform(0,2*np.pi,n)
        s.c=1-(s.b**2).sum(1); s.r=np.sqrt(s.c)
    def cones(s,x,t):             # the charges on the light cone: z = x-a-t beta with Q(Re z)=Q(Im z), B(Re z,Im z)=0
        b,c,r=s.b,s.c,s.r; e=x.imag; be=b@e; b2=(b*b).sum(1)
        S=lambda u: r[:,None]*u+b*(((1-r)/np.maximum(b2,1e-300))*(b*u).sum(1))[:,None]            # square root of M
        I=lambda u: u/r[:,None]+b*(((1-1/r)/np.maximum(b2,1e-300))*(b*u).sum(1))[:,None]          # its inverse
        E=S(np.broadcast_to(e,b.shape)); R=np.linalg.norm(E,axis=1); n=E/R[:,None]; k=np.eye(3)[np.argmin(np.abs(n),axis=1)]
        p=np.cross(n,k); p/=np.linalg.norm(p,axis=1)[:,None]; q=np.cross(n,p); X=I(R[:,None]*(np.cos(s.phi)[:,None]*p+np.sin(s.phi)[:,None]*q))
        a=x.real-t*b-X; w=((a*a).sum(1)<1)/(R*c); z=X+1j*e; g=c[:,None]*z+b*(b*z).sum(1)[:,None]; return a,z,g,w
    def V(s,x,t):
        a,z,g,w=s.cones(x,t); A=np.einsum('n,ni,nj->ij',w,g.conj(),g); B=np.einsum('n,ni,n->i',w,g.conj(),(g*s.b).sum(1)); return np.linalg.solve(A,B)
    def flow(s,x,t0,t1,n=60):
        h=(t1-t0)/n; t=t0; X=[x]
        for _ in range(n):
            k1=s.V(x,t); k2=s.V(x+h/2*k1,t+h/2); k3=s.V(x+h/2*k2,t+h/2); k4=s.V(x+h*k3,t+h); x=x+h/6*(k1+2*k2+2*k3+k4); t+=h; X.append(x)
        return np.array(X)
if __name__=="__main__":
    F=Field(); x=np.array([.3+.5j,-.2+.3j,.1-.4j]); a,z,g,w=F.cones(x,0.); print("on the cones:",np.abs((g*z).sum(1)).max()); print("V",F.V(x,0.)); print("other sample",Field(seed=1).V(x,0.))
    # direct test: mean velocity of the common points of 3 light cones through x, weighted by the squared jacobian
    G=np.random.default_rng(5); k=np.where(w>0)[0]; p=w[k]/w[k].sum(); T=G.choice(k,(400000,3),p=p); M=g[T]; d=np.linalg.det(M); o=np.abs(d)>1e-12; T,M,d=T[o],M[o],d[o]; v=np.linalg.solve(M,(M*F.b[T]).sum(2)[...,None])[...,0]; W=np.abs(d)**2
    print("mean velocity of the common points",(W[:,None]*v).sum(0)/W.sum()," root mean square deviation",np.sqrt((W*(np.abs(v-F.V(x,0.))**2).sum(1)).sum()/W.sum()))
    X=F.flow(x,0.,1.); print("flow from 0 to 1:",X[-1],"displacement",np.linalg.norm(X[-1]-X[0]))
