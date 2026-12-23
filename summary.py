"""The integer counts behind the tables in Sections 7 and 9: summary.py [folder with exchange.txt, limit.txt, folds.txt]"""
import re,sys,math
D=(sys.argv[1] if len(sys.argv)>1 else 'results')+'/'
R=lambda f:open(D+f).read().splitlines()
se=lambda a,n:math.sqrt(a/n*(1-a/n)/n)
T={}
for l in R('exchange.txt'):
    if l.startswith('N '):
        x=[int(v) for v in re.findall(r' (\d+)(?= |$)',l.split('samples')[1].replace('1/4,1/2,3/4,1:','').replace('the 4 times','the times'))]
        k=tuple(float(v) for v in l.split()[1:4:2]); T[k]=[a+b for a,b in zip(T.get(k,[0]*len(x)),x)]
print('exchange.c, pooled over the seeds')
print('     N    c  samples  continuation failed  initial test failed  other losses  zeros | with the triple at the time 1 | after the current visit | not decided')
for (N,c),x in sorted(T.items()):
    K,cont,init,oth,n=x[:5]; assert cont+init+oth+n==K and len(x)==15
    t,v,u=x[8],x[13],x[14]
    print('%6d %4g %8d %20d %20d %13d %6d | %5d  %.4f +- %.4f        | %5d  %.4f +- %.4f  | %4d'%(N,c,K,cont,init,oth,n,t,t/n,se(t,n),v,v/n,se(v,n),u),' discarded %.3f'%((cont+init)/K))
    print('%12s after the visits at 1/4,1/2,3/4,1:'%'',*['%.4f'%(a/n) for a in x[10:14]])
print('limit.py, pooled over the seeds: states, and those without exchange until 1/4,1/2,3/4,1')
L={}
for l in R('limit.txt'):
    n=int(re.search(r'zeros (\d+)',l)[1]); a=[round(float(v)*n) for v in re.search(r'\[(.*?)\]',l)[1].split()]; c=float(l.split()[1])
    L[c]=[p+q for p,q in zip(L.get(c,[0]*5),[n]+a)]        # 3 decimals determine the integers, for n<1000
for c,x in sorted(L.items()): print('%11g %8d |'%(c,x[0]),*x[1:],'|',*['%.4f'%(a/x[0]) for a in x[1:]],'+- %.4f'%se(x[4],x[0]))
F=R('folds.txt'); m=0
for i,l in enumerate(F):
    if l.startswith('N='):
        x=[int(v) for v in re.findall(r'(\d+)\(\d+\)',F[i-1])]; b,d=map(int,re.search(r'births (\d+) deaths (\d+)',l).groups()); n=len(x); e=sum(x)/n
        assert n==int(F[i-2].split()[2]) and sum(x)==b+d and abs(e-float(l.split()[3]))<.000501 and abs(math.sqrt(sum((v-e)**2 for v in x))/n-float(l.split()[5]))<.000501; m+=1
print('folds.c:',m,'rows agree with the numbers for each sample')
