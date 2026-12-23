"""The first coordinate of the zeros at the time 1, for zeros which are close to one point at the time 0, for N=100 and N=10000, with the path of the flow."""
import numpy as np,glob
from velocity import Field
x=np.array([.3+.5j,-.2+.3j,.1-.4j]); X=Field(400000).flow(x,0.,1.,20)[:,0]; X0,X1,Y0,Y1=-.95,1.75,-.45,1.55; S=2.6
f=lambda z,o:"(%.2f,%.2f)"%((z.real-X0)*S+o,(z.imag-Y0)*S); print(r"\begin{figure}[ht]\centering\begin{tikzpicture}[scale=.98]")
for n,o,c in ((100,0,"blue"),(10000,7.9,"magenta")):
    D=np.concatenate([[list(map(float,l.split())) for l in open(g) if l[0]!='#'] for g in sorted(glob.glob(f"a_{n}_*.txt"))]); z=(D[:,13]+1j*D[:,14])[:80 if n>100 else None]
    if n==100: z=z[::11][:80]
    W,H=(X1-X0)*S,(Y1-Y0)*S; k=0; print(r"\draw[brown] (%.2f,0) rectangle (%.2f,%.2f);"%(o,o+W,H))
    for v in (-.5,0,.5,1,1.5): print(r"\draw[brown] (%.2f,0)--(%.2f,-.1) node[below] {\small $%g$};"%(o+(v-X0)*S,o+(v-X0)*S,v))
    for v in (0,.5,1,1.5): print(r"\draw[brown] (%.2f,%.2f)--(%.2f,%.2f) node[left] {\small $%g$};"%(o,(v-Y0)*S,o-.1,(v-Y0)*S,v))
    for w in z:
        if X0<w.real<X1 and Y0<w.imag<Y1: print(r"\fill[%s] %s circle (.05);"%(c,f(w,o))); k+=1
    print(r"\draw[brown,very thick,->] "+"--".join(f(w,o) for w in X[::2])+";"); print(r"\node at (%.2f,%.2f) {$N=%d$};"%(o+1,H-.4,n)); print("%% %d of %d in the window"%(k,len(z)))
print(r"\end{tikzpicture}\caption{The first coordinate of $80$ zeros at the time $1$, in the complex plane. At the time $0$ they are at distances of order $N^{-1/2}$ from the point where the arrow begins. The arrow is the solution of $\dot x=V(x,t)$.}\label{fig1}\end{figure}")
