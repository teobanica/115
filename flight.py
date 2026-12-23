"""The limiting jump process of the light cones at a fixed point w of complex spacetime, for one large charge (Section 7). The state is a triple of
light cones through w with 3 cube roots. The next light cone comes at a random time, and the exchange is computed from the equation of the passage.
We compare the time average of the velocity v of the common point with the mean velocity V(w), and the time averages for 2 kinds of initial triples.
The second argument chooses the law of the velocities: ball (radius 0.9), or 2balls (2 disjoint balls, the set of the incident light cones is then
not connected). flight.py walkers law time seed"""
import numpy as np,sys
av=sys.argv; sys.argv=av[:1]
import limit as M
sys.argv=av
w3=np.exp(2j*np.pi/3)
K=int(sys.argv[1]); law=sys.argv[2]; T=float(sys.argv[3]); G=np.random.default_rng(int(sys.argv[4])); x=np.array([.3+.5j,-.2+.3j,.1-.4j]); t=.5+.1j; KP=1500
c1=np.array([.45,.2,0.])
def draw(n):                 # light cones through w with their weights m
    if law=="ball": b=ball(n,.9); den=1.
    else: b=ball(n,.35)+c1*G.choice([-1,1],n)[:,None]
    c=1-(b*b).sum(1); rt=np.sqrt(c); b2=(b*b).sum(1); f=lambda u,s:s[:,None]*u+b*(((1-s)/b2)*(b*u).sum(1))[:,None]
    e=x.imag-t.imag*b; E=f(e,rt); R=np.linalg.norm(E,axis=1); n0=E/R[:,None]; p=np.cross(n0,[.3,.5,.81]); p/=np.linalg.norm(p,axis=1)[:,None]; pp=np.cross(n0,p); ph=G.uniform(0,2*np.pi,n)[:,None]
    X=f(R[:,None]*(np.cos(ph)*p+np.sin(ph)*pp),1/rt); a=x.real-t.real*b-X; W=((a*a).sum(1)<1)/(c*R); return a,b,W
def ball(n,R): u=G.normal(size=(n,3)); return u*(R*G.uniform(size=n)**(1/3)/np.linalg.norm(u,axis=1))[:,None]
def pool(n):
    a,b,W=draw(3*n); i=G.choice(len(W),n,p=W/W.sum()); return a[i],b[i]
def geo(a,b): return M.cone(a,b,x,t)
P=400000; pa,pb=pool(P); z,g,L,c=geo(pa,pb); assert np.abs(L).max()<1e-9
A=np.einsum('ij,ik->jk',g.conj(),g)/P; B=np.einsum('ij,i->j',g.conj(),(g*pb).sum(1))/P; V=np.linalg.solve(A,B); s2=(np.abs((g*(V-pb)).sum(1))**2).mean(); disp=np.sqrt(s2*np.trace(np.linalg.inv(A)).real)
aa,bb,W=draw(P); mass=1.   # the time is measured in units in which m has mass 1
b0=np.array([.2,-.1,.3]); a0=np.array([-.4,.3,.2]); z0,_,L0,cc0=geo(a0,b0); e=cc0*z0*L0**-1.5
def triples(n,only=None):    # law |det G|^2 m^3
    m=400*n if only is None else 4000*n; i=G.integers(0,P,(m,3)); 
    if only is not None: i=i[(pb[i]@c1>0).all(1)]
    w=np.abs(np.linalg.det(g[i]))**2; return i[G.choice(len(i),n,p=w/w.sum())]
def run(I,T):
    n=len(I); a,b=pa[I].copy(),pb[I].copy(); q=G.uniform(.5,2,(n,3))*G.choice([-1,1],(n,3)); z,g3,_,c3=geo(a,b); mu=q*c3; ga=np.linalg.solve(z.transpose(0,2,1),np.tile(-e,(n,1))[...,None])[...,0]; X=(ga/mu)**(1/3)*w3**G.integers(0,3,(n,3))
    clock=np.zeros(n); S=np.zeros((n,3),complex); ex=np.zeros(n,int); fail=0; tot=0
    marks=[T/16,T/4,T]; out=np.zeros((3,n,3),complex)
    while (clock<T).any():
        J=np.where(clock<T)[0]; k=len(J); z,g3,_,_=geo(a[J],b[J]); v=np.linalg.solve(g3,(g3*b[J]).sum(-1)[...,None])[...,0]; ga=np.linalg.solve(z.transpose(0,2,1),np.tile(-e,(k,1))[...,None])[...,0]
        i=G.integers(0,P,(k,KP)); z4,g4,_,c4=geo(pa[i],pb[i]); om=(g4*(v[:,None]-pb[i])).sum(-1); q4=G.uniform(.5,2,(k,KP))*G.choice([-1,1],(k,KP)); mu4=q4*c4
        cc=np.linalg.solve(z.transpose(0,2,1),z4.transpose(0,2,1)).transpose(0,2,1); CC=np.linalg.solve(g3.transpose(0,2,1),g4.transpose(0,2,1)).transpose(0,2,1)
        A=2**(2/3)*np.abs(CC/X[J][:,None]**2).sum(-1); is_=2*np.abs(cc/ga[:,None]).max(-1); R0=2*A+2*np.abs(mu4*is_)**(2/3); w=np.abs(om)*2*R0; rate=w.mean(1); dt=G.exponential(size=k)/rate
        for h,mk in enumerate(marks): out[h][J]+=v*np.clip(np.minimum(clock[J]+dt,mk)-clock[J],0,None)[:,None]
        clock[J]+=dt; ch=np.array([G.choice(KP,p=w[r]/w[r].sum()) for r in range(k)]); r=np.arange(k); bbb=G.uniform(-1,1,k)*R0[r,ch]; sg=G.choice([-1,1],k)
        o,bad=M.follow(np.column_stack([mu[J],mu4[r,ch]]),ga,cc[r,ch],CC[r,ch],X[J],sg,om[r,ch]/np.abs(om[r,ch]),bbb,6*R0[r,ch]); fail+=bad.sum(); tot+=k
        j0=np.abs(o).argmin(1); 
        for r_ in range(k):
            if bad[r_]: continue
            l=J[r_]; Y=o[r_,:3].copy()
            if j0[r_]<3: j=j0[r_]; Y[j]=o[r_,3]; a[l,j]=pa[i[r_,ch[r_]]]; b[l,j]=pb[i[r_,ch[r_]]]; mu[l,j]=mu4[r_,ch[r_]]; ex[l]+=clock[l]<=T
            zz=geo(a[l],b[l])[0]; gg=np.linalg.solve(zz.T,-e); Z=(gg/mu[l])**(1/3); X[l]=Z*w3**np.round(np.angle(Y/Z)/(2*np.pi/3))
    return [out[h]/mk for h,mk in enumerate(marks)],marks,ex,fail/tot
print("law",law,"V(w)",np.round(V,3),"dispersion of v",round(disp,3))
for name,only in (("stationary start",None),)+((("start in the first ball",1),) if law!="ball" else ()):
    m,marks,ex,f=run(triples(K,only),T)
    for h,mk in enumerate(marks): d=m[h]-V; print(name,"time %.3g"%mk,"mean of the time averages",np.round(m[h].mean(0),3),"distance to V: root mean square %.3f median %.3f"%(np.sqrt((np.abs(d)**2).sum(1).mean()),np.median(np.linalg.norm(d,axis=1))),flush=True)
    print("   exchanges per walker %.1f failed passages %.4f"%(ex.mean(),f),flush=True)
