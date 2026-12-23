"""Regression of the displacement of the zeros on the displacement of the flow, for |x(0)|<1.5 and displacements of length less than 4."""
import numpy as np,sys
for f in sys.argv[1:]:
    D=np.array([list(map(float,l.split())) for l in open(f)]); D=D[np.isfinite(D).all(1)]; z=lambda k:D[:,k:k+6:2]+1j*D[:,k+1:k+7:2]; a,b,c=z(0),z(6),z(12); n=np.linalg.norm(a,axis=1)<1.5; d,g=(b-a)[n],(c-a)[n]
    w=np.linalg.norm(d,axis=1)<4; d,g=d[w],g[w]; s=np.sum(d*g.conj(),1).real; N=len(s); G=np.random.default_rng(1); q=np.sum(abs(g)**2,1); bs=[ (lambda i:s[i].sum()/q[i].sum())(G.integers(0,N,N)) for _ in range(500)]; print(f,N,"coefficient",(s.sum()/q.sum()).round(3),"+-",np.std(bs).round(3))
