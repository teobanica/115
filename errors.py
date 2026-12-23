"""The distances at the time 1 between the zeros and the flow of V, from the files of typical.c and flow.c. In a few rows the starting point is
far away and the flow is not computed. They are omitted, and they all have |x(0)|>1.5."""
import numpy as np,sys
for f in sys.argv[1:]:
    D=np.array([list(map(float,l.split())) for l in open(f)]); z=lambda k:D[:,k:k+6:2]+1j*D[:,k+1:k+7:2]; a,b,c=z(0),z(6),z(12); ok=np.isfinite(D).all(1); e=np.linalg.norm(b-c,axis=1); d=np.linalg.norm(b-a,axis=1); R=np.linalg.norm(a,axis=1); near=ok&(R<1.5); q=lambda v:np.round(np.quantile(v,[.25,.5,.75]),3)
    boot=np.random.default_rng(0).choice(e[near],(400,near.sum())); print(f,"rows",len(D),"with finite outputs",ok.sum(),"near",near.sum(),"| distance to the flow, all",q(e[ok]),"near",q(e[near]),"+-",np.round(np.median(boot,axis=1).std(),3),"| displacement near",q(d[near]))
