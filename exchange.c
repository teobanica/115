/* One large charge of size M=(N/c)^(3/2) among N charges, c=1 for the light. Positions uniform in the unit ball, velocities uniform in the ball
   of radius 0.9, the other charges +-[1/2,2]. A typical zero is attached to the common point of the light cones of 3 random charges.
   exchange N samples seed c [show] : takes typical zeros at the time 0, follows them to the time 1, and tests at 4 times if they are still with
   their triple: the fields of the 3 charges must balance the field of the large charge. With a fifth argument the positions at the times 0 and 1 are printed.
   If a zero is attached to no triple at one of the 4 times, then we follow it until the end of the current visit, and we look at its triple then.
   Output, as integers: the trials in which the zero is not found, or fails the test at the time 0, and the numbers of the zeros which pass the tests. */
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
/* 1 if the zero is attached to the initial triple 0,1,2, 0 if it is attached to another triple, -1 if it is attached to no triple (during a visit).
   A zero which is attached to no triple between the times 1 and 1.25 has left its triple. */
static int status(const C*x,double t){ if(attached(x,t))return 1; int J[3]={-1,-1,-1}; double F[3]={0,0,0}; for(int i=0;i<N-1;i++){ C z[3],g[3]; cone(p+i,x,t,z,g); double a=cabs(r[i]),f=fabs(p[i].q)*p[i].c*norm(z)/(a*a*a); for(int j=0;j<3;j++)if(f>F[j]){ for(int k=2;k>j;k--){F[k]=F[k-1];J[k]=J[k-1];} F[j]=f;J[j]=i;break; } }
  C e[3],Z[3][3],z[3],g[3],y[3]; cone(p+N-1,x,t,z,g); for(int l=0;l<3;l++)e[l]=-p[N-1].q*p[N-1].c*z[l]/(r[N-1]*r[N-1]*r[N-1]); for(int j=0;j<3;j++){cone(p+J[j],x,t,z,g);for(int l=0;l<3;l++)Z[l][j]=z[l];} solve3(Z,e,y); for(int j=0;j<3;j++){ C R=r[J[j]]; if(cabs(y[j]*R*R*R/(p[J[j]].q*p[J[j]].c)-1)>.5)return -1; } return 0; }
static void direct(int K,double c,int show,int seed){ p=malloc(N*sizeof(P));r=malloc(N*sizeof(C));tr=malloc(N*sizeof(C)); double M=pow(N/c,1.5),eps=c/N; int start=0,miss=0,lost=0,cont=0,timeout=0; double T[4]={.25,.5,.75,1}; int kt[4]={0},all=0,kr[4]={0};
  for(int k=0;k<K;k++){ for(int i=0;i<N;i++)p[i]=newp(); p[N-1].q=p[N-1].q>0?M:-M; C x[3],E[3],D[3][3],Et[3],y[3],z[3],g[3]; if(!common(p,x)){lost++;continue;}
    for(int i=0;i<N;i++){ r[i]=csqrt(cone(p+i,x,0,z,g)); if(U()<.5)r[i]=-r[i]; } C e[3],Z[3][3]; C r0=r[N-1]; cone(p+N-1,x,0,z,g); for(int l=0;l<3;l++)e[l]=-p[N-1].q*p[N-1].c*z[l]/(r0*r0*r0); for(int j=0;j<3;j++){cone(p+j,x,0,z,g);for(int l=0;l<3;l++)Z[l][j]=z[l];} solve3(Z,e,y);
    C R[3]; for(int j=0;j<3;j++){ R[j]=cpow(p[j].q*p[j].c/y[j],1./3)*cpow(w3,(int)(3*U())); r[j]=R[j]; } for(int it=0;it<20;it++){ C L[3],d[3]; for(int j=0;j<3;j++)L[j]=cone(p+j,x,0,z,D[j])-R[j]*R[j]; solve3(D,L,d); for(int l=0;l<3;l++)x[l]-=d[l]; if(norm(d)<1e-15)break; }
    double n=1; int ok=0; /* the other charges are switched on gradually */
    double*q0=malloc(N*sizeof(double)); for(int i=0;i<N;i++)q0[i]=p[i].q; double w=0,dw=.05; for(int it=0;it<4000;it++){ double w1=w+dw>1?1:w+dw; for(int i=3;i<N-1;i++)p[i].q=q0[i]*w1; C xx[3]={x[0],x[1],x[2]}; double dr=1; int good=0; for(int j=0;j<12;j++){ dr=field(xx,0,E,D,Et); if(dr>.3)break; solve3(D,E,y); n=norm(y); for(int l=0;l<3;l++)xx[l]-=y[l]; if(!(n<1e3))break; if(n<1e-13*(1+norm(xx))){good=1;break;} }
      if(good){ memcpy(x,xx,sizeof x); field(x,0,E,D,Et); memcpy(r,tr,N*sizeof(C)); w=w1; dw*=1.5; if(w>=1){ok=1;break;} } else { dw*=.4; if(dw<1e-7)break; } } for(int i=0;i<N;i++)p[i].q=q0[i]; free(q0);
    if(!ok||!attached(x,0)){cont+=!ok;miss++;continue;} start++;
    C xs[3]={x[0],x[1],x[2]}; double t=0,h=.05*eps; long st=0; int bad=0,ki=0,kj=0,alive=1,K4[4],S4[4];
    while(kj<4){ if(t>1.25){ timeout++; while(kj<4)S4[kj++]=0; break; } if(++st>3000000||h<1e-14){ if(ki==4){ while(kj<4)S4[kj++]=0; break; } bad=1;break;} double hh=h; if(ki<4&&t+hh>T[ki])hh=T[ki]-t; field(x,t,E,D,Et); solve3(D,Et,y); C X[3]; for(int l=0;l<3;l++)X[l]=x[l]-hh*y[l]; double nn=0,dr=0,first=0; for(int it=0;it<4;it++){ dr=field(X,t+hh,E,D,Et); solve3(D,E,y); nn=norm(y); if(!it)first=nn; for(int l=0;l<3;l++)X[l]-=y[l]; if(nn<1e-12||dr>.2)break; }
      if(nn<1e-9&&dr<.2&&first<.03/sqrt(N)){ memcpy(x,X,sizeof x); field(x,t+hh,E,D,Et); memcpy(r,tr,N*sizeof(C)); t+=hh; if(dr<.08&&first<.01/sqrt(N))h*=1.4; while(ki<4&&t>=T[ki]-1e-14){ alive=attached(x,t); K4[ki]=alive; ki++; } if(kj<ki){ int u=status(x,t); if(u>=0)while(kj<ki)S4[kj++]=u; } } else h=hh*.4; }
    if(bad){lost++;start--;continue;} for(int j=0;j<4;j++){kt[j]+=K4[j];kr[j]+=S4[j];} all+=K4[0]&&K4[1]&&K4[2]&&K4[3]; if(show){ for(int l=0;l<3;l++)printf("%.6f %.6f ",creal(xs[l]),cimag(xs[l])); for(int l=0;l<3;l++)printf("%.6f %.6f ",creal(x[l]),cimag(x[l])); printf("%d\n",K4[3]); fflush(stdout);} }
  printf("N %d c %g seed %d samples %d | continuation failed %d initial test failed %d other losses %d zeros %d",N,c,seed,K,cont,miss-cont,lost,start);
  printf(" | with the triple at 1/4,1/2,3/4,1: %d %d %d %d at all the 4 times %d | after the current visit: %d %d %d %d not decided %d\n",kt[0],kt[1],kt[2],kt[3],all,kr[0],kr[1],kr[2],kr[3],timeout); }
int main(int ac,char**av){ N=atoi(av[1]); s=0x9E3779B97F4A7C15ULL*(u64)(atoi(av[3])+1); for(int i=0;i<20;i++)U(); direct(atoi(av[2]),atof(av[4]),ac>5,atoi(av[3])); return 0; }
