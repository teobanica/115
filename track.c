/* Follows complex zeros of the electric field of N charges in uniform motion (c=1), for real times 0<t<1, on random sheets.
   track N clouds zeros seed x1..x6(real and imaginary parts of the starting point) : for each cloud new random charges, positions
   uniform in the unit ball, velocities uniform in the ball of radius 0.9, charges +-[1/2,2]. The zeros start at distance about
   N^(-1/2) from the given point. An optional last argument multiplies the first charge. Output: cloud, x(0), x(1/2), x(1), number of changes of the closest cone, steps. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex.h>
typedef double complex C; typedef unsigned long long u64;
static u64 s; static double U(void){ s^=s<<13; s^=s>>7; s^=s<<17; return (s>>11)*0x1p-53; }
static double G(void){ double u=U()+1e-300,v=U(); return sqrt(-2*log(u))*cos(6.283185307179586*v); }
static int N,big; static double *a,*b,*cc,*q; static double *rr,*ri,*tr,*ti;       /* square roots r_i, for the sheets */
static void ball(double*x,double R){ double g[3],n=0; for(int i=0;i<3;i++){ g[i]=G(); n+=g[i]*g[i]; } double f=R*cbrt(U())/sqrt(n); for(int i=0;i<3;i++) x[i]=g[i]*f; }
/* field, derivative in x, derivative in t; new roots in tr,ti, chosen close to rr,ri; returns largest relative change of a root */
static double field(const C*x,double t,C*E,C D[3][3],C*Et,int*near){
  double Er[3]={0},Ei[3]={0},Dr[9]={0},Di[9]={0},Tr[3]={0},Ti[3]={0},sr=0,si=0,dmax=0,best=1e300; int bi=0;
  double X[3],Y[3]; for(int k=0;k<3;k++){X[k]=creal(x[k]);Y[k]=cimag(x[k]);}
  for(int i=0;i<N;i++){
    const double*A=a+3*i,*B=b+3*i; double c=cc[i],zr[3],mr[3],mi[3],br=0,bi_=0;
    for(int k=0;k<3;k++){ zr[k]=X[k]-A[k]-t*B[k]; br+=B[k]*zr[k]; bi_+=B[k]*Y[k]; }
    double Qr=0,Qi=0; for(int k=0;k<3;k++){ mr[k]=c*zr[k]+B[k]*br; mi[k]=c*Y[k]+B[k]*bi_; Qr+=zr[k]*mr[k]-Y[k]*mi[k]; Qi+=zr[k]*mi[k]+Y[k]*mr[k]; }
    double m=hypot(Qr,Qi),ur=sqrt(.5*(m+fabs(Qr))),ui; if(ur<1e-300)ur=1e-300; ui=Qi/(2*ur); if(Qr<0){ double h=ur; ur=fabs(ui); ui=Qi>=0?h:-h; }
    if(ur*rr[i]+ui*ri[i]<0){ur=-ur;ui=-ui;} tr[i]=ur; ti[i]=ui;
    double dr=ur-rr[i],di=ui-ri[i],rel=(dr*dr+di*di)/m; if(rel>dmax)dmax=rel; double nn=m*pow(fabs(q[i]),-2./3); if(nn<best&&(i||!big)){best=nn;bi=i;}
    /* w=q c/(Q r), v=3w/Q */
    double er=Qr*ur-Qi*ui,ei=Qr*ui+Qi*ur,f=q[i]*c/(er*er+ei*ei),wr=er*f,wi=-ei*f,im=1/(m*m),vr=3*(wr*Qr+wi*Qi)*im,vi=3*(wi*Qr-wr*Qi)*im;
    sr+=wr; si+=wi; double gr=0,gi=0; for(int k=0;k<3;k++){ gr+=mr[k]*B[k]; gi+=mi[k]*B[k]; }
    for(int k=0;k<3;k++){ double pr=vr*zr[k]-vi*Y[k],pi=vr*Y[k]+vi*zr[k]; Er[k]+=wr*zr[k]-wi*Y[k]; Ei[k]+=wr*Y[k]+wi*zr[k];
      for(int l=0;l<3;l++){ Dr[3*k+l]-=pr*mr[l]-pi*mi[l]; Di[3*k+l]-=pr*mi[l]+pi*mr[l]; }
      Tr[k]+=-wr*B[k]+pr*gr-pi*gi; Ti[k]+=-wi*B[k]+pr*gi+pi*gr; } }
  for(int k=0;k<3;k++){ E[k]=Er[k]+I*Ei[k]; Et[k]=Tr[k]+I*Ti[k]; for(int l=0;l<3;l++) D[k][l]=Dr[3*k+l]+I*Di[3*k+l]+(k==l?sr+I*si:0); }
  if(near)*near=bi; return sqrt(dmax); }
static void solve(C D[3][3],const C*e,C*y){ C A[3][3]; for(int i=0;i<3;i++)for(int j=0;j<3;j++){ int i1=(i+1)%3,i2=(i+2)%3,j1=(j+1)%3,j2=(j+2)%3; A[j][i]=D[i1][j1]*D[i2][j2]-D[i1][j2]*D[i2][j1]; }
  C d=D[0][0]*A[0][0]+D[0][1]*A[1][0]+D[0][2]*A[2][0]; for(int i=0;i<3;i++){ y[i]=0; for(int j=0;j<3;j++) y[i]+=A[i][j]*e[j]; y[i]/=d; } }
static double norm(const C*x){ double n=0; for(int i=0;i<3;i++) n+=creal(x[i])*creal(x[i])+cimag(x[i])*cimag(x[i]); return sqrt(n); }
int main(int ac,char**av){ N=atoi(av[1]); big=ac>11; int K=atoi(av[2]),Z=atoi(av[3]); s=0x9E3779B97F4A7C15ULL*(u64)(atoi(av[4])+1); for(int i=0;i<20;i++)U(); C x0[3]; for(int k=0;k<3;k++) x0[k]=atof(av[5+k])+I*atof(av[8+k]);
  a=malloc(24*N);b=malloc(24*N);cc=malloc(8*N);q=malloc(8*N);rr=malloc(8*N);ri=malloc(8*N);tr=malloc(8*N);ti=malloc(8*N); double L=1/sqrt(N);
  for(int cl=0;cl<K;cl++){
    for(int i=0;i<N;i++){ ball(a+3*i,1); ball(b+3*i,.9); double*B=b+3*i; cc[i]=1-B[0]*B[0]-B[1]*B[1]-B[2]*B[2]; q[i]=(.5+1.5*U())*(U()<.5?-1:1); } if(ac>11) q[0]=atof(av[11]);
    for(int z=0,tries=0;z<Z&&tries<200*Z;tries++){
      C x[3],E[3],D[3][3],Et[3],y[3]; for(int k=0;k<3;k++) x[k]=x0[k]+L*.7*(G()+I*G());
      for(int i=0;i<N;i++){ rr[i]=1e-9; ri[i]=0; } field(x,0,E,D,Et,0); for(int i=0;i<N;i++){ int f=U()<.5?-1:1; rr[i]=f*tr[i]; ri[i]=f*ti[i]; }
      double n=1; for(int it=0;it<80&&n>1e-12;it++){ field(x,0,E,D,Et,0); solve(D,E,y); n=norm(y); double f=n>.05*L?.05*L/n:1; for(int k=0;k<3;k++) x[k]-=f*y[k]; for(int i=0;i<N;i++){rr[i]=tr[i];ri[i]=ti[i];} }
      C d0[3]; for(int k=0;k<3;k++) d0[k]=x[k]-x0[k]; if(!(n<1e-10)||norm(d0)>3*L) continue;
      C xs[3]={x[0],x[1],x[2]},xh[3]; double t=0,h=.002*L; int near,last=-1,ch=0,half=0; long st=0; int bad=0;
      while(t<1){ if(++st>4000000||h<1e-11){bad=1;break;} double hh=h; if(!half&&t+hh>=.5) hh=.5-t; if(t+hh>1) hh=1-t; if(hh<=0){hh=1e-15;}
        field(x,t,E,D,Et,&near); if(near!=last){ch+=last>=0;last=near;} solve(D,Et,y); C X[3]; for(int k=0;k<3;k++) X[k]=x[k]-hh*y[k]; double first=0,nn=0,dr=0;
        for(int it=0;it<3;it++){ dr=field(X,t+hh,E,D,Et,0); solve(D,E,y); nn=norm(y); if(!it)first=nn; for(int k=0;k<3;k++) X[k]-=y[k]; if(nn<1e-11)break; if(dr>.4)break; }
        if(nn<1e-9&&dr<.3&&first<.03*L){ for(int k=0;k<3;k++) x[k]=X[k]; field(x,t+hh,E,D,Et,0); for(int i=0;i<N;i++){rr[i]=tr[i];ri[i]=ti[i];} t+=hh; if(!half&&t>=.5-1e-14){ half=1; for(int k=0;k<3;k++) xh[k]=x[k]; } if(dr<.12&&first<.01*L) h*=1.4; }
        else h=hh*.4; }
      if(bad){ printf("# lost\n"); z++; continue; }
      printf("%d",cl); for(int k=0;k<3;k++) printf(" %.6f %.6f",creal(xs[k]),cimag(xs[k])); for(int k=0;k<3;k++) printf(" %.6f %.6f",creal(xh[k]),cimag(xh[k])); for(int k=0;k<3;k++) printf(" %.6f %.6f",creal(x[k]),cimag(x[k])); printf(" %d %ld\n",ch,st); fflush(stdout); z++; } }
  return 0; }
