/* One large charge of size M=(N/c)^(3/2) among N charges, c=1 for the light. Positions uniform in the unit ball, velocities uniform in the ball
   of radius 0.9, the other charges +-[1/2,2]. A typical zero is attached to the common point of the light cones of 3 random charges.
   exchange N samples seed c [show] : takes typical zeros at the time 0, follows them to the time 1, and tests at 4 times if they are still with
   their triple. With a fifth argument the positions at the times 0 and 1 are printed.
   exchange N samples seed c Mf : the same, but at the time 0 the large charge is first decreased continuously to the size Mf (to a random size in
   [1/2,2] if Mf=0). With Mf=v only the position and the velocity at the time 0 are printed, and with V the same without decreasing the charge. This is a bijection between the zeros, so we obtain uniformly chosen zeros. Here c must be small. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <complex.h>
typedef double complex C; typedef unsigned long long u64;
static u64 s; static double U(void){ s^=s<<13; s^=s>>7; s^=s<<17; return (s>>11)*0x1p-53; }
static double G(void){ double u=U()+1e-300,v=U(); return sqrt(-2*log(u))*cos(6.283185307179586*v); }
static void ball(double*x,double R){ double g[3],n=0; for(int i=0;i<3;i++){ g[i]=G(); n+=g[i]*g[i]; } double f=R*cbrt(U())/sqrt(n); for(int i=0;i<3;i++) x[i]=g[i]*f; }
static const C w3=-.5+I*.8660254037844386;
typedef struct { double a[3],b[3],c,q; } P;
static P newp(void){ P p; ball(p.a,1); ball(p.b,.9); p.c=1-p.b[0]*p.b[0]-p.b[1]*p.b[1]-p.b[2]*p.b[2]; p.q=(.5+1.5*U())*(U()<.5?-1:1); return p; }
static C cone(const P*p,const C*x,double t,C*z,C*g){ C bz=0,L=0; for(int k=0;k<3;k++){z[k]=x[k]-p->a[k]-t*p->b[k];bz+=p->b[k]*z[k];} for(int k=0;k<3;k++){g[k]=2*(p->c*z[k]+p->b[k]*bz);L+=g[k]*z[k]/2;} return L; }
static C solve3(C D[3][3],const C*e,C*y){ C A[3][3]; for(int i=0;i<3;i++)for(int j=0;j<3;j++){int i1=(i+1)%3,i2=(i+2)%3,j1=(j+1)%3,j2=(j+2)%3;A[j][i]=D[i1][j1]*D[i2][j2]-D[i1][j2]*D[i2][j1];} C d=D[0][0]*A[0][0]+D[0][1]*A[1][0]+D[0][2]*A[2][0]; for(int i=0;i<3;i++){y[i]=0;for(int j=0;j<3;j++)y[i]+=A[i][j]*e[j];y[i]/=d;} return d; }
static double norm(const C*x){ double n=0; for(int i=0;i<3;i++)n+=creal(x[i]*conj(x[i])); return sqrt(n); }
/* one of the 8 common points at the time 0, uniformly */
static int common(const P*S,C*x){ C X[8][3]; int m=0; for(int it=0;it<40000&&m<8;it++){ C y[3]; double f=pow(10,2.2*U()*U()); for(int k=0;k<3;k++)y[k]=f*(G()+I*G()); double n=1; for(int j=0;j<60&&n>1e-13*(1+norm(y));j++){ C D[3][3],L[3],z[3],d[3]; for(int i=0;i<3;i++)L[i]=cone(S+i,y,0,z,D[i]); solve3(D,L,d); n=norm(d); double h=n>.5*(1+norm(y))?.5*(1+norm(y))/n:1; for(int k=0;k<3;k++)y[k]-=h*d[k]; if(!(n<1e9))break; } if(!(n<1e-11*(1+norm(y))))continue; int old=0; for(int j=0;j<m;j++){ C d[3]; for(int k=0;k<3;k++)d[k]=y[k]-X[j][k]; if(norm(d)<1e-7)old=1; } if(!old)memcpy(X[m++],y,sizeof y); }
  if(m<8)return 0; memcpy(x,X[(int)(8*U())],3*sizeof(C)); return 1; }
static int N; static P*p; static C*r,*tr;
static double field(const C*x,double t,C*E,C D[3][3],C*Et){ double dmax=0; for(int k=0;k<3;k++){E[k]=Et[k]=0;for(int l=0;l<3;l++)D[k][l]=0;}
  double X[3],Y[3]; for(int k=0;k<3;k++){X[k]=creal(x[k]);Y[k]=cimag(x[k]);} double Er[3]={0},Ei[3]={0},Dr[9]={0},Di[9]={0},Tr[3]={0},Ti[3]={0},sr=0,si=0;
  for(int i=0;i<N;i++){ const double*A=p[i].a,*B=p[i].b; double c=p[i].c,zr[3],mr[3],mi[3],br=0,bi=0,Qr=0,Qi=0; for(int k=0;k<3;k++){zr[k]=X[k]-A[k]-t*B[k];br+=B[k]*zr[k];bi+=B[k]*Y[k];} for(int k=0;k<3;k++){mr[k]=c*zr[k]+B[k]*br;mi[k]=c*Y[k]+B[k]*bi;Qr+=zr[k]*mr[k]-Y[k]*mi[k];Qi+=zr[k]*mi[k]+Y[k]*mr[k];}
    double m=sqrt(Qr*Qr+Qi*Qi),ur=sqrt(.5*(m+fabs(Qr))),ui=Qi/(2*ur); if(Qr<0){double h=ur;ur=fabs(ui);ui=Qi>=0?h:-h;} double rr=creal(r[i]),ri=cimag(r[i]); if(ur*rr+ui*ri<0){ur=-ur;ui=-ui;} tr[i]=ur+I*ui; double a1=ur-rr,a2=ui-ri,rel=(a1*a1+a2*a2)/m; if(rel>dmax)dmax=rel;
    double er=Qr*ur-Qi*ui,ei=Qr*ui+Qi*ur,f=p[i].q*c/(er*er+ei*ei),wr=er*f,wi=-ei*f,im=1/(m*m),vr=3*(wr*Qr+wi*Qi)*im,vi=3*(wi*Qr-wr*Qi)*im; sr+=wr;si+=wi; double gr=0,gi=0; for(int k=0;k<3;k++){gr+=mr[k]*B[k];gi+=mi[k]*B[k];}
    for(int k=0;k<3;k++){ double pr=vr*zr[k]-vi*Y[k],pi=vr*Y[k]+vi*zr[k]; Er[k]+=wr*zr[k]-wi*Y[k];Ei[k]+=wr*Y[k]+wi*zr[k]; for(int l=0;l<3;l++){Dr[3*k+l]-=pr*mr[l]-pi*mi[l];Di[3*k+l]-=pr*mi[l]+pi*mr[l];} Tr[k]+=-wr*B[k]+pr*gr-pi*gi;Ti[k]+=-wi*B[k]+pr*gi+pi*gr; } }
  for(int k=0;k<3;k++){E[k]=Er[k]+I*Ei[k];Et[k]=Tr[k]+I*Ti[k];for(int l=0;l<3;l++)D[k][l]=Dr[3*k+l]+I*Di[3*k+l]+(k==l?sr+I*si:0);} return sqrt(dmax); }
/* is the zero attached to the triple 0,1,2 : the field of each of the 3 cones is close to what it must be against the large charge */
static int attached(const C*x,double t){ C e[3],Z[3][3],z[3],g[3],y[3]; cone(p+N-1,x,t,z,g); for(int l=0;l<3;l++)e[l]=-p[N-1].q*p[N-1].c*z[l]/(r[N-1]*r[N-1]*r[N-1]); for(int j=0;j<3;j++){cone(p+j,x,t,z,g);for(int l=0;l<3;l++)Z[l][j]=z[l];} solve3(Z,e,y); for(int j=0;j<3;j++)if(cabs(y[j]*r[j]*r[j]*r[j]/(p[j].q*p[j].c)-1)>.5)return 0; return 1; }
static void direct(int K,double c,int show,double Mf){ p=malloc(N*sizeof(P));r=malloc(N*sizeof(C));tr=malloc(N*sizeof(C)); double M=pow(N/c,1.5),eps=c/N; int start=0,miss=0,lost=0; double T[4]={.25,.5,.75,1}; int kt[4]={0};
  for(int k=0;k<K;k++){ for(int i=0;i<N;i++)p[i]=newp(); p[N-1].q=p[N-1].q>0?M:-M; C x[3],E[3],D[3][3],Et[3],y[3],z[3],g[3]; if(!common(p,x)){lost++;continue;}
    for(int i=0;i<N;i++){ r[i]=csqrt(cone(p+i,x,0,z,g)); if(U()<.5)r[i]=-r[i]; } C e[3],Z[3][3]; C r0=r[N-1]; cone(p+N-1,x,0,z,g); for(int l=0;l<3;l++)e[l]=-p[N-1].q*p[N-1].c*z[l]/(r0*r0*r0); for(int j=0;j<3;j++){cone(p+j,x,0,z,g);for(int l=0;l<3;l++)Z[l][j]=z[l];} solve3(Z,e,y);
    C R[3]; for(int j=0;j<3;j++){ R[j]=cpow(p[j].q*p[j].c/y[j],1./3)*cpow(w3,(int)(3*U())); r[j]=R[j]; } for(int it=0;it<20;it++){ C L[3],d[3]; for(int j=0;j<3;j++)L[j]=cone(p+j,x,0,z,D[j])-R[j]*R[j]; solve3(D,L,d); for(int l=0;l<3;l++)x[l]-=d[l]; if(norm(d)<1e-15)break; }
    double n=1; int ok=0; /* the other charges are switched on gradually */
    double*q0=malloc(N*sizeof(double)); for(int i=0;i<N;i++)q0[i]=p[i].q; double w=0,dw=.05; for(int it=0;it<4000;it++){ double w1=w+dw>1?1:w+dw; for(int i=3;i<N-1;i++)p[i].q=q0[i]*w1; C xx[3]={x[0],x[1],x[2]}; double dr=1; int good=0; for(int j=0;j<12;j++){ dr=field(xx,0,E,D,Et); if(dr>.3)break; solve3(D,E,y); n=norm(y); for(int l=0;l<3;l++)xx[l]-=y[l]; if(!(n<1e3))break; if(n<1e-13*(1+norm(xx))){good=1;break;} }
      if(good){ memcpy(x,xx,sizeof x); field(x,0,E,D,Et); memcpy(r,tr,N*sizeof(C)); w=w1; dw*=1.5; if(w>=1){ok=1;break;} } else { dw*=.4; if(dw<1e-7)break; } } for(int i=0;i<N;i++)p[i].q=q0[i]; free(q0);
    if(!ok||!attached(x,0)){miss++;continue;} start++;
    if(Mf>=0){ double q1=p[N-1].q>0?1:-1,l0=log(M),l1=Mf>0?log(Mf):log(.5+1.5*U()),l=l0,dl=.05; int good=1; while(l>l1){ double l2=l-dl<l1?l1:l-dl; C xx[3]={x[0],x[1],x[2]},Eq[3]; p[N-1].q=q1*exp(l); field(x,0,E,D,Et); cone(p+N-1,x,0,z,g); for(int j=0;j<3;j++)Eq[j]=p[N-1].q*p[N-1].c*z[j]/(r[N-1]*r[N-1]*r[N-1]); solve3(D,Eq,y); for(int j=0;j<3;j++)xx[j]+=(l-l2)*y[j]; p[N-1].q=q1*exp(l2); double nn=0,dr=0; for(int it=0;it<4;it++){ dr=field(xx,0,E,D,Et); solve3(D,E,y); nn=norm(y); for(int j=0;j<3;j++)xx[j]-=y[j]; if(nn<1e-13*(1+norm(xx))||dr>.2)break; }
        if(nn<1e-10*(1+norm(xx))&&dr<.2){ memcpy(x,xx,sizeof x); field(x,0,E,D,Et); memcpy(r,tr,N*sizeof(C)); l=l2; if(dr<.08)dl*=1.4; } else { dl*=.4; if(dl<1e-11){good=0;break;} } } if(!good){lost++;start--;continue;} }
    if(show==2){ field(x,0,E,D,Et); solve3(D,Et,y); for(int l=0;l<3;l++)printf("%.6f %.6f ",creal(x[l]),cimag(x[l])); for(int l=0;l<3;l++)printf("%.6f %.6f ",-creal(y[l]),-cimag(y[l])); printf("\n"); continue; }
    C xs[3]={x[0],x[1],x[2]}; double t=0,h=Mf>=0?1e-3/sqrt(N):.05*eps; long st=0; int bad=0,ki=0,alive=1,K4[4];
    while(t<1){ if(++st>3000000||h<1e-14){bad=1;break;} double hh=h; if(t+hh>T[ki])hh=T[ki]-t; field(x,t,E,D,Et); solve3(D,Et,y); C X[3]; for(int l=0;l<3;l++)X[l]=x[l]-hh*y[l]; double nn=0,dr=0,first=0; for(int it=0;it<4;it++){ dr=field(X,t+hh,E,D,Et); solve3(D,E,y); nn=norm(y); if(!it)first=nn; for(int l=0;l<3;l++)X[l]-=y[l]; if(nn<1e-12||dr>.2)break; }
      if(nn<1e-9&&dr<.2&&first<.03/sqrt(N)){ memcpy(x,X,sizeof x); field(x,t+hh,E,D,Et); memcpy(r,tr,N*sizeof(C)); t+=hh; if(dr<.08&&first<.01/sqrt(N))h*=1.4; while(ki<4&&t>=T[ki]-1e-14){ alive=attached(x,t); K4[ki]=alive; ki++; } if(ki==4)break; } else h=hh*.4; }
    if(bad){lost++;start--;continue;} for(int j=0;j<4;j++)kt[j]+=K4[j]; if(show){ for(int l=0;l<3;l++)printf("%.6f %.6f ",creal(xs[l]),cimag(xs[l])); for(int l=0;l<3;l++)printf("%.6f %.6f ",creal(x[l]),cimag(x[l])); printf("%d\n",K4[3]); fflush(stdout);} }
  printf("# N %d c %g M %.4g samples %d attached at the start %d not %d lost %d | still with the triple at 1/4,1/2,3/4,1: ",N,c,M,K,start,miss,lost); for(int j=0;j<4;j++)printf("%.3f ",(double)kt[j]/start); printf("+- %.3f\n",sqrt((double)kt[3]/start*(1-(double)kt[3]/start)/start)); }
int main(int ac,char**av){ N=atoi(av[1]); s=0x9E3779B97F4A7C15ULL*(u64)(atoi(av[3])+1); for(int i=0;i<20;i++)U(); direct(atoi(av[2]),atof(av[4]),ac>5&&(av[5][0]=='v'||av[5][0]=='V')?2:ac>5,ac>5&&av[5][0]!='s'&&av[5][0]!='v'&&av[5][0]!='V'?atof(av[5]):ac>5&&av[5][0]=='v'?0:-1); return 0; }
