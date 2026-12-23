"""The exchange of 2 light cones: solutions of alpha X^-2 - Y^-2 = lambda on the cubic X^3+Y^3=1, followed when lambda moves on a line.
Start: X close to 0, Y=1. End: X close to 0 with Y=w^j (cone 1 kept, label j) or Y close to 0 with X=w^k (cone 1 exchanged)."""
import numpy as np
w3=np.exp(2j*np.pi/3)
def follow(al,th,b,sg,L=200.):
    # vectorized in b and th; lambda = e^{i th}(tau + i b), tau from -L to L
    d=np.exp(1j*th); tau=-L*np.ones_like(b); lam=d*(tau+1j*b); X=sg*np.sqrt(al/lam); Y=np.ones_like(X)
    for _ in range(50):                      # initial correction
        f1=al/X**2-1/Y**2-lam; f2=X**3+Y**3-1; a,bb,c,e=-2*al/X**3,2/Y**3,3*X**2,3*Y**2; D=a*e-bb*c; X,Y=X-(f1*e-bb*f2)/D,Y-(a*f2-c*f1)/D
    h=np.full(b.shape,1.); act=tau<L; bad=np.zeros(b.shape,bool); it=0
    while act.any() and it<200000:
        it+=1; hh=np.where(act,np.minimum(h,L-tau),0); t2=tau+hh; lam=d*(t2+1j*b); x,y=X.copy(),Y.copy(); 
        a,bb,c,e=-2*al/x**3,2/y**3,3*x**2,3*y**2; D=a*e-bb*c; dl=d*hh; x=x+dl*e/D; y=y-dl*c/D; first=None
        for k in range(4):
            f1=al/x**2-1/y**2-lam; f2=x**3+y**3-1; a,bb,c,e=-2*al/x**3,2/y**3,3*x**2,3*y**2; D=a*e-bb*c; dx,dy=(f1*e-bb*f2)/D,(a*f2-c*f1)/D; x,y=x-dx,y-dy
            r=np.hypot(abs(dx)/np.abs(X),abs(dy)/np.abs(Y))
            if first is None: first=r
        ok=(first<.02)&(r<1e-9)&act&(np.abs(x-X)<.2*np.abs(X))&(np.abs(y-Y)<.2*np.abs(Y)); X=np.where(ok,x,X); Y=np.where(ok,y,Y); tau=np.where(ok,t2,tau); h=np.where(ok,h*1.5,h*.4); bad|=(h<1e-9)&act; act=(tau<L-1e-12)&~bad
    out=np.where(np.abs(X)<np.abs(Y),np.round(np.angle(Y)/(2*np.pi/3))%3,10+np.round(np.angle(X)/(2*np.pi/3))%3); return np.where(bad,-1,out).astype(int)
h1,h2=(2*np.sin(np.pi/5))**(5/3),(2*np.sin(2*np.pi/5))**(5/3)
def F(th,d):       # number of the 6 solutions which go from the points P to the points Q along the line e^{i th}(s+id), 0<th<pi/6, d>0
    p,m=np.sin(np.pi/6+th),np.sin(np.pi/6-th); return (d<h1*np.cos(th)).astype(int)+(d<h2*np.cos(th))+(d<np.maximum(h1*m,h2*p))+(d<np.maximum(h2*m,h1*p))
def test(K=6000):  # comparison of F with the continuation; (X,Y)->(w3^j X,w3^j Y) multiplies h by w3^j, so we can always start at Y=1
    G=np.random.default_rng(1); th=G.uniform(0,np.pi/6,K); d=G.uniform(0,3.1,K); n=np.zeros(K,int); bad=np.zeros(K,bool)
    for j in range(3):
        for sg in (1,-1): o=follow(1.,th-2*np.pi*j/3,d,sg); n+=o>=10; bad|=o<0
    print("random lines",K,"failed",bad.sum(),"different from the formula for F",(n!=F(th,d))[~bad].sum(),"| lines with F=0,1,2,3,4:",np.bincount(n))
def ratios():      # the critical values of al X^-2-Y^-2 outside of the poles, for al=Q^(2/3): with u=(Y/X)^3 we have u^5=-al^-3 and h^3=al^3 (1+u)^5
    phi=(1+5**.5)/2
    for Q in (1.1,2.,3.,phi**2.5,phi**-2.5):
        al=Q**(2/3); t=al**-.2*np.exp(1j*np.pi*(2*np.arange(5)+1)/5); X=(1/(1+t**3))**(1/3); h3=(al*X**-2-(t*X)**-2)**3; print("ratio of the charges %.6f"%Q,"number of critical values",3*len(np.unique(np.round(h3,8))),"error in the formula %.0e"%np.abs(h3-al**3*(1+t**3)**5).max())
if __name__=="__main__":
    r=np.exp(1j*np.pi*np.array([1,3,7,9])/5); V=np.array([((1/(1+r**3))**(1/3)*w3**j)**-2*(1-r**-2) for j in range(3)]).ravel(); print("critical values: moduli",np.unique(np.round(abs(V),6)),"angles in degrees",np.unique(np.round(np.degrees(np.angle(V)),4)))
    ratios(); test(); print("h1,h2",h1,h2,"mean length of the lines with an exchange",2/np.pi*np.sqrt(h1*h1+h1*h2+h2*h2))
    B=3.; nb=601; nt=72; b=np.linspace(-B,B,nb)
    for al in (1.,.5,2.):
        print("alpha",al); 
        for sg in (1,-1):
            th=np.repeat(2*np.pi*np.arange(nt)/nt+.01,nb); bb=np.tile(b,nt); o=follow(al,th,bb,sg).reshape(nt,nb)
            print(" sign",sg,"measure in b, averaged over the direction:",{int(k):round((o==k).mean()*2*B,3) for k in np.unique(o)})
            for k in (10,11,12,1,2): 
                m=(o==k).sum(1)*2*B/(nb-1); 
                if m.any(): print("   outcome",k,"directions (degrees) with measure>0:",[int(360*i/nt) for i in np.where(m>0)[0]][:40])
