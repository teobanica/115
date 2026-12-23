"""The exchange of light cones for random quadruples through a point, and one direction of the lines. The 216 solutions close to the poles are followed
along 40 parallel lines. The script checks that each line gives a bijection, and that all the solutions are connected by these passages.
quadruples.py number"""
import numpy as np,sys
G=np.random.default_rng(3); w3=np.exp(2j*np.pi/3)
def ball(R): u=G.normal(size=3); return u*R*G.uniform()**(1/3)/np.linalg.norm(u)
def gL(a,b,x,t): z=x-a-t*b; c=1-b@b; g=2*(c*z+b*(b@z)); return z,g,(g@z)/2
def germs(con,lin,s,lam):  # 216 starts
    X=[];y=[];lab=[]
    for k in range(4):
        y0=-con[k]/lin[k]; o=[j for j in range(4) if j!=k]
        for m in range(27):
            for sg in(1,-1):
                x=np.zeros(4,complex); x[k]=sg*np.sqrt(s[k]/lam)
                for q,j in enumerate(o): x[j]=(con[j]+lin[j]*y0)**(1/3)*w3**((m//3**q)%3)
                X.append(x); y.append(y0+x[k]**3/lin[k]); lab.append((k,m,sg))
    return np.array(X),np.array(y)
def newt(X,y,lam,con,lin,s,n):
    first=None
    for _ in range(n):
        e=X**3-(con+lin*y[:,None]); f=(s/X**2).sum(1)-lam
        A=(-2*s/X**3*lin/(3*X**2)).sum(1); B=(2*s/X**3*e/(3*X**2)).sum(1); dy=(-f-B)/A
        dX=(lin*dy[:,None]-e)/(3*X**2); r=np.abs(dX/X).max(1); first=r if first is None else first; X=X+dX; y=y+dy
    return X,y,first,r
for trial in range(int(sys.argv[1])):
    t=0. if trial%2 else .1+.2j
    while 1:
        p=[(ball(1),ball(.9)) for _ in range(5)]; x=G.normal(size=3)+1j*G.normal(size=3)
        # put cone 4 through the common point of 1,2,3 : find x common to 3, then shift a4 on its circle by Newton in a4
        for _ in range(200):
            r=[gL(a,b,x,t) for a,b in p[:3]]; d=np.linalg.solve(np.array([q[1] for q in r]),np.array([q[2] for q in r])); x=x-d*min(1,.5/np.linalg.norm(d))
        a=p[3][0].copy()
        for _ in range(100):
            z,g,L=gL(a,p[3][1],x,t); J=np.array([-g.real,-g.imag]); a=a-np.linalg.pinv(J)@np.array([L.real,L.imag])
        p[3]=(a,p[3][1])
        if np.linalg.norm(d)<1e-10 and abs(gL(*p[3],x,t)[2])<1e-10 and abs(x).max()<3: break
    Z=np.array([gL(*q,x,t)[0] for q in p]); g=np.array([gL(*q,x,t)[1] for q in p]); L0=gL(*p[4],x,t)[2]
    e=(1-p[4][1]@p[4][1])*Z[4]*L0**-1.5; mu=G.uniform(.5,2,4)*G.choice([-1,1],4)*np.array([1-q[1]@q[1] for q in p[:4]])
    ga=np.linalg.solve(Z[:3].T,-e); c=np.linalg.solve(Z[:3].T,Z[3]); C=np.linalg.solve(g[:3].T,g[3]); v=np.linalg.solve(g[:3],np.array([g[j]@p[j][1] for j in range(3)])); om=g[3]@(v-p[3][1]); d=om/abs(om)
    con=np.append(ga/mu[:3],0); lin=np.append(-c/mu[:3],1/mu[3]); s=np.append(-C,1.)
    scale=max(abs(s[j])*np.abs((con[j]-lin[j]*con[k]/lin[k]))**(-2/3) for j in range(4) for k in range(4) if j!=k)
    LL=300*scale; par=list(range(216))
    def fi(i):
        while par[i]!=i: i=par[i]
        return i
    bij=True; nb=0; NB=40; hist=[]
    for b in np.concatenate([np.sinh(np.linspace(-1,1,NB)*4)/np.sinh(4)*8*scale]):
        l0=d*(-LL+1j*b); l1=d*(LL+1j*b); X,y=germs(con,lin,s,l0); X,y,_,r=newt(X,y,l0,con,lin,s,40)
        E,ye=germs(con,lin,s,l1); E,ye,_,r2=newt(E,ye,l1,con,lin,s,40)
        tau=np.full(216,-LL); h=np.full(216,.02*LL); act=np.ones(216,bool); bad=~(r<1e-8)
        for it in range(20000):
            if not act.any(): break
            hh=np.where(act,np.minimum(h,LL-tau),0); lam=d*(tau+hh+1j*b); A=(-2*s/X**3*lin/(3*X**2)).sum(1); dy=d*hh/A; dX=lin*dy[:,None]/(3*X**2)
            Xn,yn,f,r=newt(X+dX,y+dy,lam,con,lin,s,4); ok=act&(np.abs(dX/X).max(1)<.2)&(f<.02)&(r<1e-9)&(np.abs(Xn/X-1).max(1)<.25)
            X[ok]=Xn[ok]; y[ok]=yn[ok]; tau[ok]=(tau+hh)[ok]; h=np.where(ok,h*1.6,h*.35); bad|=act&(h<1e-10*LL); act=(tau<LL*(1-1e-12))&~bad
        D=np.abs(X[:,None]/E[None]-1).max(2); m=D.argmin(1); good=~bad&(D.min(1)<1e-4); nb+=(~good).sum()
        if good.all(): bij&=len(set(m))==216
        for i in np.where(good)[0]: par[fi(i)]=fi(int(m[i]))
        hist.append(((m[:]//54)!=(np.arange(216)//54)).sum())
    roots={fi(i) for i in range(216)}
    # orbits on the 108 poles: merge the 2 signs
    for i in range(0,216,2): par[fi(i)]=fi(i+1)
    print("t",t,"orbits on germs",len(roots),"on poles",len({fi(i) for i in range(216)}),"bijective",bij,"lost",nb,"max exchanged",max(hist),flush=True)
