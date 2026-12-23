"""The clouds of zeros in the files of track.c: mean displacements, with the errors from the variation between the samples of the charges, and spreads."""
import numpy as np,sys,glob
from velocity import Field
F=Field(400000); second=sys.argv[1]=="second"; x=np.array([.5+.2j,.1+.6j,-.3+.3j] if second else [.3+.5j,-.2+.3j,.1-.4j])
X=F.flow(x,0.,1.,40); print("flow: x(1/2)-x(0)",np.round(X[20]-x,3),"x(1)-x(0)",np.round(X[-1]-x,3),"lengths",np.linalg.norm(X[20]-x),np.linalg.norm(X[-1]-x))
for n in sys.argv[1+second:]:
    D=[]
    for f in sorted(glob.glob(f"c_{n}.txt" if second else f"a_{n}_*.txt")):
        A=np.array([list(map(float,l.split())) for l in open(f) if l[0]!='#']); A[:,0]+=1000*len(D); D.append(A)
    D=np.concatenate(D); g=lambda k: D[:,k:k+6:2]+1j*D[:,k+1:k+7:2]; a,b,c=g(1),g(7),g(13); K=len(set(D[:,0]))
    for nm,d in (("1/2",b-a),("1",c-a)):
        cl=np.array([d[D[:,0]==i].mean(0) for i in sorted(set(D[:,0]))]); m=d.mean(0); r=np.linalg.norm(d-m,axis=1)
        print(n,"clouds",K,"zeros",len(d),"t",nm,"mean",np.round(m,3),"error",np.round(cl.std(0)/K**.5,3),"error of the real parts",np.round(cl.real.std(0,ddof=1)/K**.5,3),"of the imaginary parts",np.round(cl.imag.std(0,ddof=1)/K**.5,3),"spread rms %.3f median %.3f"%((r**2).mean()**.5,np.median(r)))
    print("   changes of closest cone, median",np.median(D[:,19]))
