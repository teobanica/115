"""The zeros in a hyperplane t=l(x)+s of complex space-time, for N-1 small charges and a large one, constructed from the limit points: 5 kinds of
points for the charges, pairs and triples. Their number must be 2^(N-1)(5m+27C(m,2)+27C(m,3)), m=N-1, equal to Z_N plus the number of visits to infinity."""
import numpy as np, itertools, sys
from math import comb
N=int(sys.argv[1]) if len(sys.argv)>1 else 4; G=np.random.default_rng(3); m=N-1; eps=1e-9
ball=lambda R:(lambda u:u*R*G.uniform()**(1/3)/np.linalg.norm(u))(G.normal(size=3))
a=np.array([ball(1) for _ in range(N)]); b=np.array([ball(.9) for _ in range(N)]); c=1-(b*b).sum(1); q=np.append(eps*G.choice([-1,1],m)*G.uniform(.5,2,m),1.)
l=.2*(G.normal(size=3)+1j*G.normal(size=3)); s=.3+.4j; M=np.array([c[i]*np.eye(3)+np.outer(b[i],b[i]) for i in range(N)]); P=np.array([np.eye(3)-np.outer(b[i],l) for i in range(N)])
z=lambda x:x-a-b*(l@x+s)
Q=lambda x:np.einsum('ik,ikl,il->i',z(x),M,z(x)); dQ=lambda x:2*np.einsum('ik,ikl,ilj->ij',z(x),M,P)
cross=lambda i,j:(lambda x:np.cross(z(x)[i],z(x)[j]))
def solve(f,num,starts=6000):          # all solutions of 3 equations f=0, by Newton's method with numerical derivatives
    S=[]
    for _ in range(starts):
        x=2*(G.normal(size=3)+1j*G.normal(size=3))*G.uniform()**.5*G.choice([1,5,30])
        for it in range(60):
            v=f(x); h=1e-7*(1+np.abs(x).max()); J=np.array([(f(x+h*e)-v)/h for e in np.eye(3)]).T
            try: d=np.linalg.solve(J,v)
            except np.linalg.LinAlgError: break
            n=np.linalg.norm(d); x=x-d*min(1,.5*(1+np.linalg.norm(x))/n if n>0 else 1)
            if n<1e-11*(1+np.linalg.norm(x)): break
        else: continue
        if np.abs(f(x)).max()<1e-8*(1+np.abs(x).max())**2 and np.isfinite(x).all() and np.abs(z(x)).sum(1).min()>1e-6 and all(np.abs(x-y).max()>1e-6*(1+np.abs(x).max()) for y in S): S.append(x)
        if len(S)==num: break
    return S
Z=[]
def newton(x,r):                        # zeros of the field on the sheet of r
    for it in range(60):
        zz=z(x); QQ=Q(x); w=np.sqrt(QQ+0j); w=np.where((w*r.conj()).real<0,-w,w); f=q*c/(QQ*w); E=(f[:,None]*zz).sum(0); D=np.einsum('i,ikl->kl',f,P)-1.5*np.einsum('i,ik,il->kl',f/QQ,zz,dQ(x)); d=np.linalg.solve(D,E); x=x-d; r=w
        if np.linalg.norm(d)<1e-14*(1+np.linalg.norm(x)): return x,r
    return None
def add(x,r):
    o=newton(x,r)
    if o is None: return 0
    x,r=o; r=r*np.sign((r[-1]*np.exp(.1j)).real)
    if any(np.linalg.norm(x-y)<1e-13 and np.abs(r-u).max()<1e-6*np.abs(r).min() for y,u in Z): return 0
    Z.append((x,r)); return 1
mu=q*c; w3=np.exp(2j*np.pi*np.arange(3)/3); pts={}
def attach(S,X):                        # the zeros near the limit point X, for the set S of vanishing distances
    zz=z(X); QQ=Q(X); n=0; A=zz[list(S)].T; g=np.linalg.lstsq(A,-zz[-1],rcond=None)[0]
    others=[j for j in range(m) if j not in S]
    for sg in itertools.product([1,-1],repeat=len(others)):
        r=np.sqrt(QQ+0j); r[others]*=sg; R=r[-1]
        for k in itertools.product(range(3),repeat=len(S)):
            rr=np.array([(mu[i]*R**3/(mu[-1]*g[j]))**(1/3)*w3[k[j]] for j,i in enumerate(S)]); r2=r.copy(); r2[list(S)]=rr
            f=lambda x:np.array([Q(x)[i]-rr[j]**2 for j,i in enumerate(S)]); x=X.copy()
            if len(S)==3:
                for _ in range(3): x=x-np.linalg.solve(dQ(x)[list(S)],f(x))
            elif len(S)==2:
                h=lambda x:np.append(f(x),np.linalg.det(np.array([z(x)[S[0]],z(x)[S[1]],z(x)[-1]])))
                for _ in range(4): v=h(x); J=np.array([(h(x+1e-6*e)-v)/1e-6 for e in np.eye(3)]).T; x=x-np.linalg.solve(J,v)
            else:
                h=lambda x:np.append(f(x),np.cross(z(x)[S[0]],z(x)[-1])@W)
                W=G.normal(size=(3,2))
                for _ in range(4): v=h(x); J=np.array([(h(x+1e-6*e)-v)/1e-6 for e in np.eye(3)]).T; x=x-np.linalg.solve(J,v)
            n+=add(x,r2)
    return n
tot=[0]*4; num=[[],[],[],[]]
for i in range(m):
    X=np.linalg.solve(P[i],a[i]+b[i]*s); zz=z(X); QQ=Q(X); n=0
    for sg in itertools.product([1,-1],repeat=m-1):
        r=np.sqrt(QQ+0j); r[[j for j in range(m) if j!=i]]*=sg; F=mu[-1]*zz[-1]/r[-1]**3
        for k in range(4): rho=(mu[i]**2/(F@M[i]@F))**.25*1j**k; r2=r.copy(); r2[i]=rho; n+=add(X+np.linalg.solve(P[i],-rho**3/mu[i]*F),r2)
    tot[0]+=n; num[0].append(n)
    W=G.normal(size=(3,2)); f=lambda x:np.append(Q(x)[i],np.cross(z(x)[i],z(x)[-1])@W); S=[x for x in solve(f,99,800) if np.abs(np.cross(z(x)[i],z(x)[-1])).max()<1e-7]
    n=sum(attach((i,),X) for X in S); tot[1]+=n; num[1].append((len(S),n))
for S in itertools.combinations(range(m),2):
    f=lambda x:np.append(Q(x)[list(S)],np.linalg.det(np.array([z(x)[S[0]],z(x)[S[1]],z(x)[-1]]))); X=solve(f,12); n=sum(attach(S,x) for x in X); tot[2]+=n; num[2].append((len(X),n))
for S in itertools.combinations(range(m),3):
    X=solve(lambda x:Q(x)[list(S)],8); n=sum(attach(S,x) for x in X); tot[3]+=n; num[3].append((len(X),n))
ZN=2**(N-2)*(N-1)*(9*(N-2)**2+4) if N>=2 else 0; IN=3*2**(N-1)*(N-1)*(3*N-5)
print("N",N,"near the charges",num[0],"points on lines, zeros",num[1],"pairs",num[2],"triples",num[3]); print("different zeros",len(Z),"expected",2**m*(5*m+27*comb(m,2)+27*comb(m,3)),"Z_N+I_N",ZN+IN)
