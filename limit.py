"""The limit N->infinity for one large charge of size M=(N/c)^(3/2). A zero is attached to the common point of the light cones of a random triple, with 3
cube roots. The visits of the other light cones are independent of each other, and each passage is computed from the equation
(mu4/y)^(2/3)-sum_j C_j (mu_j/(gamma_j-c_j y))^(2/3)=lambda, where lambda moves on a line. The visits are found as in the paper: we take n random charges,
independent of the path of the common point on [0,1], and eps=c/n. For the light cones which come at distance |L_p|=eps |b| with |b|<R_0 we solve the equation.
The path is replaced by a polygon with T sides. Output: probability to be still with the triple.
limit.py states seed n T : number of states, of light cones and of sides, for example limit.py 500 21 20000 200"""
import numpy as np,sys
G=np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 1); w3=np.exp(2j*np.pi/3)
def ball(shape,R): u=G.normal(size=shape+(3,)); return u*(R*G.uniform(size=shape)**(1/3)/np.linalg.norm(u,axis=-1))[...,None]
def cone(a,b,x,t):
    z=x-a-t*b; bz=(b*z).sum(-1); c=1-(b*b).sum(-1); g=2*(c[...,None]*z+b*bz[...,None]); return z,g,(g*z).sum(-1)/2,c
def points(a,b):                                  # one random common point at time 0 for each triple
    K=len(a); out=np.full((K,3),np.nan+0j); found=[[] for _ in range(K)]
    for it in range(3000):
        X=(G.normal(size=(K,3))+1j*G.normal(size=(K,3)))*10**(2.2*G.uniform(size=(K,1))**2)
        for _ in range(60):
            _,g,L,_=cone(a,b,X[:,None],0.); d=np.linalg.solve(g+1e-300,L[...,None])[...,0]; n=np.linalg.norm(d,axis=1); X=X-d*np.minimum(1,.5*(1+np.linalg.norm(X,axis=1))/np.maximum(n,1e-300))[:,None]
        for k in np.where(n<1e-11*(1+np.linalg.norm(X,axis=1)))[0]:
            if len(found[k])<8 and all(np.linalg.norm(X[k]-y)>1e-7 for y in found[k]): found[k].append(X[k])
        if all(len(f)==8 for f in found): break
    ok=np.array([len(f)==8 for f in found])
    for k in np.where(ok)[0]: out[k]=found[k][G.integers(8)]
    return out,ok
def path(a,b,x,T=200,sub=20):                     # the common point on a grid of times
    K=len(a); X=[x]; h=1/(T*sub); t=0.
    for i in range(T):
        for _ in range(sub):
            _,g,L,_=cone(a,b,x[:,None],t); v=np.linalg.solve(g,(g*b).sum(-1)[...,None])[...,0]; x=x+h*v; t+=h
            for _ in range(3): _,g,L,_=cone(a,b,x[:,None],t); x=x-np.linalg.solve(g,L[...,None])[...,0]
        X.append(x)
    return np.array(X)                            # T+1,K,3
def follow(mu,ga,c,C,X0,sg,d,b,L):                # the passage; X=(cube roots of (ga-c y)/mu, y/mu4)
    K=len(b); tau=-L.copy(); lam=d*(tau+1j*b); X=np.column_stack([X0,sg/np.sqrt(lam)]); lin=np.column_stack([-c/mu[:,:3],1/mu[:,3]]); con=np.column_stack([ga/mu[:,:3],np.zeros(K)]); CC=np.column_stack([-C,np.ones(K)]); y=mu[:,3]*X[:,3]**3
    def corr(X,y,lam,n):
        first=None
        for _ in range(n):
            # unknown y, X_j=closest cube roots, by Newton in (X,y)
            f=(CC/X**2).sum(1)-lam; e=X**3-(con+lin*y[:,None]); # dX_j=(lin dy - e)/(3X^2)
            A=(-2*CC/X**3*lin/(3*X**2)).sum(1); B=(-2*CC/X**3*(-e)/(3*X**2)).sum(1); dy=(-f-B)/A; dX=(lin*dy[:,None]-e)/(3*X**2); r=np.abs(dX/X).max(1)
            if first is None: first=r
            X=X+dX; y=y+dy
        return X,y,first,r
    X,y,_,r=corr(X,y,lam,40); bad=~(r<1e-8)|~(np.abs(X[:,:3]/X0-1).max(1)<.5); h=.02*L; act=~bad
    for it in range(20000):
        if not act.any(): break
        hh=np.where(act,np.minimum(h,L-tau),0); t2=tau+hh; lam=d*(t2+1j*b); A=(-2*CC/X**3*lin/(3*X**2)).sum(1); dy=d*hh/A; dX=lin*dy[:,None]/(3*X**2); small=np.abs(dX/X).max(1)<.25; Xn,yn,f,r=corr(X+dX,y+dy,lam,4); ok=act&small&(f<.03)&(r<1e-9)&(np.abs(Xn/X-1).max(1)<.3)
        X=np.where(ok[:,None],Xn,X); y=np.where(ok,yn,y); tau=np.where(ok,t2,tau); h=np.where(ok,h*1.6,h*.35); bad|=act&(h<1e-9*L); act=(tau<L*(1-1e-12))&~bad
    return X,bad|act               # the unfinished passages are also counted as failed
def features(a,b):          # L_p(x,t) is a scalar product of 25 functions of p=(a,b) with 25 functions of (x,t)
    B=(b*b).sum(1); c=1-B; ab=(a*b).sum(1); P=[(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]
    return np.column_stack([c,c[:,None]*a,c*(a*a).sum(1),c[:,None]*b,c*ab,c*B]+[b[:,i]*b[:,j] for i,j in P]+[b*ab[:,None],b*B[:,None],ab**2,B*ab,B*B])
def features2(x,t):
    o=np.ones(len(t)); P=[(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]
    return np.column_stack([(x*x).sum(1),-2*x,o,-2*t[:,None]*x,2*t,t*t]+[x[:,i]*x[:,j]*(1+(i!=j)) for i,j in P]+[-2*x,-2*t[:,None]*x,o,2*t,t*t])
def visits(x,ts,eps,n,bound):      # light cones of n random charges with |L_p|<eps*bound on a side of the polygon: p, number of the side, position, signed distance/eps
    a=ball((n,),1.); b=ball((n,),.9); L=features(a,b)@features2(x,ts).T; d=L[:,1:]-L[:,:-1]; q=L[:,:-1]*d.conj(); D=np.abs(d)**2; near=np.abs(q.imag)<eps*bound*np.sqrt(D); i,k=np.nonzero(near&(q.real<=0)&(-q.real<D)); return a[i],b[i],k,-q.real[i,k]/D[i,k],q.imag[i,k]/np.sqrt(D[i,k])/eps
def run(K,cs,n=40000,T=200):
    a=ball((K,3),1.); b=ball((K,3),.9); x,ok=points(a,b); a,b,x=a[ok],b[ok],x[ok]; K=len(a); a0,b0=ball((K,),1.),ball((K,),.9); q=G.uniform(.5,2,(K,3))*G.choice([-1,1],(K,3)); s0=G.choice([-1,1],K)
    X=path(a,b,x,T); ts=np.arange(T+1)/T; XX=X.transpose(1,0,2)                    # K,T+1,3
    z,g,L,c=cone(a[:,None],b[:,None],XX[:,:,None],ts[None,:,None,None]); z0,_,L0,c0=cone(a0[:,None],b0[:,None],XX,ts[None,:,None]); r0=np.sqrt(L0)
    for i in range(1,T+1): r0[:,i]=np.where((r0[:,i]*r0[:,i-1].conj()).real<0,-r0[:,i],r0[:,i])
    e=(s0[:,None]*c0/r0**3)[...,None]*z0; ga=np.linalg.solve(z.transpose(0,1,3,2),-e[...,None])[...,0]; mu=(q*(1-(b*b).sum(-1)))[:,None]*np.ones((1,T+1,1)); X3=((ga/mu)**(1/3)*w3**G.integers(0,3,(K,1,3))).astype(complex)
    for i in range(1,T+1): X3[:,i]*=w3**np.round(np.angle(X3[:,i-1]/X3[:,i])/(2*np.pi/3))
    v=np.linalg.solve(g,(g*b[:,None]).sum(-1)[...,None])[...,0]; cm=max(cs); V=[]
    for k in range(K):                             # the visits for the largest c, for each state
        Gi=np.linalg.inv(g[k]); Zi=np.linalg.inv(z[k]); zm=np.linalg.norm(XX[k],axis=1)+2       # g4=sum C_j g_j, so C=g4 Gi, and c=z4 Zi
        bd=2*2**(2/3)*2*zm*(np.linalg.norm(Gi,axis=1)/np.abs(X3[k])**2).sum(-1)+2*(2*zm*2*(np.linalg.norm(Zi,axis=1)/np.abs(ga[k])).max(-1))**(2/3); bd=np.maximum(bd[1:],bd[:-1])
        a4,b4,side,s,dist=visits(XX[k],ts,cm/n,n,bd[None]); i=np.minimum(side+(s>.5),T); z4,g4,_,c4=cone(a4,b4,XX[k][i],ts[i][:,None]); om=(g4*(v[k][i]-b4)).sum(-1); m=len(a4); mu4=G.uniform(.5,2,m)*G.choice([-1,1],m)*c4
        cc=np.einsum('ij,ijl->il',z4,Zi[i]); CC=np.einsum('ij,ijl->il',g4,Gi[i]); A=2**(2/3)*np.abs(CC/X3[k][i]**2).sum(-1); R0=2*A+2*(np.abs(mu4)*2*np.abs(cc/ga[k][i]).max(-1))**(2/3); o=np.nonzero(np.abs(dist)<R0)[0]; o=o[np.argsort((side+s)[o])]
        V.append(dict(t=((side+s)/T)[o],i=i[o],mu4=mu4[o],cc=cc[o],CC=CC[o],om=om[o],b=dist[o],R0=R0[o],sg=G.choice([-1,1],m)[o],u=G.uniform(size=m)[o]))
    res=[]
    for c in cs:                                   # each visit is kept with probability c/cm
        W=[np.nonzero(w['u']<c/cm)[0] for w in V]; lab=np.zeros((K,3),int); alive=np.ones(K,bool); lch=nb=0; tim=np.full(K,2.)
        for r in range(max(map(len,W))):
            J=np.array([j for j in range(K) if alive[j] and r<len(W[j])])
            if len(J)==0: break
            f=lambda key:np.array([V[j][key][W[j][r]] for j in J]); i=f('i'); om=f('om'); R0=f('R0'); Xi=X3[J,i]*w3**lab[J]
            out,bad=follow(np.column_stack([mu[J,i],f('mu4')]),ga[J,i],f('cc'),f('CC'),Xi,f('sg'),om/np.abs(om),f('b'),6*R0); nb+=bad.sum()
            j0=np.abs(out).argmin(1); kept=(j0==3)|bad; nl=np.round(np.angle(out[:,:3]/Xi)/(2*np.pi/3)).astype(int); nl[bad]=0; lch+=(kept&(nl%3).any(1)).sum(); lab[J[kept]]=(lab[J[kept]]+nl[kept])%3; alive[J[~kept]]=False; tim[J[~kept]]=f('t')[~kept]
        res.append([(tim>t).mean() for t in (.25,.5,.75,1)]); print("c",c,"zeros",K,"passages",sum(map(len,W)),"failed",nb,"label changes without exchange",lch,"| still with the triple at 1/4,1/2,3/4,1:",np.round(res[-1],3),"+-",round((res[-1][3]*(1-res[-1][3])/K)**.5,3),flush=True)
if __name__=="__main__": av=[int(k) for k in sys.argv[1:]]; run(av[0],[.1,.3,1.,3.],*av[2:])
