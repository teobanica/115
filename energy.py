"""The mean of |v|^2 at the time 0 for uniformly chosen zeros and for common points of 3 light cones, with |x|<1.5, from results/energy.npz.
The arrays have the columns Re x1,Im x1,...,Im x3,Re v1,...,Im v3 and come from typical.c, see results/commands.txt."""
import numpy as np
D=np.load("results/energy.npz")
for k in D.files:
    d=D[k].astype(float); near=(d[:,:6]**2).sum(1)<1.5**2; e=(d[near,6:]**2).sum(1); print(k,"number",len(d),"near",near.sum(),"mean of |v|^2 %.3f +- %.3f"%(e.mean(),e.std()/len(e)**.5),"median of |v| %.3f"%np.median(e)**.5)
