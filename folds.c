/* Births and deaths of pairs of equilibria for N charges in uniform motion (c=1), 0<t<1.
   folds N samples seed sign starts     : all of them, for sign=0 (random signs) or 1 (all positive), Newton from the given number of starts
   folds N boxes seed sign starts h     : in random boxes of side h of space-time, with weights; new charges for each box
   Positions uniform in the unit ball, velocities uniform in the ball of radius 0.9, |q| uniform in [1,2]. At a birth or death E=0 and
   D n=0 for a unit vector n, D the derivative of E in x. A solution is a birth if the pair exists after it. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
typedef unsigned long long u64; static u64 s; static double U(void){ s^=s<<13; s^=s>>7; s^=s<<17; return (s>>11)*0x1p-53; }
static double G(void){ double u=U()+1e-300,v=U(); return sqrt(-2*log(u))*cos(6.283185307179586*v); }
static int N; static double far0=100; static double *a,*b,*cc,*q;
static void ball(double*x,double R){ double g[3],n=0; for(int i=0;i<3;i++){ g[i]=G(); n+=g[i]*g[i]; } double f=R*cbrt(U())/sqrt(n); for(int i=0;i<3;i++) x[i]=g[i]*f; }
static void charges(int sign){ for(int i=0;i<N;i++){ ball(a+3*i,1); ball(b+3*i,.9); double*B=b+3*i; cc[i]=1-B[0]*B[0]-B[1]*B[1]-B[2]*B[2]; q[i]=(1+U())*(sign?1:(U()<.5?-1:1)); } }
/* E, D[k][l] with l=3 the time derivative, and H[k][l] = derivative of (D n)_k in the direction l */
static void eval(const double*u,const double*n,double*E,double D[3][4],double H[3][4],int second){
  for(int k=0;k<3;k++){E[k]=0;for(int l=0;l<4;l++)D[k][l]=H[k][l]=0;}
  for(int i=0;i<N;i++){ const double*A=a+3*i,*B=b+3*i; double z[3],m[4],bz=0; for(int k=0;k<3;k++){z[k]=u[k]-A[k]-u[3]*B[k];bz+=B[k]*z[k];}
    double Q=0; for(int k=0;k<3;k++){m[k]=cc[i]*z[k]+B[k]*bz;Q+=m[k]*z[k];} m[3]=-(m[0]*B[0]+m[1]*B[1]+m[2]*B[2]);
    double r=1/Q,w=q[i]*cc[i]*r*sqrt(r),w1=-3*w*r,w2=-5*w1*r; for(int k=0;k<3;k++)E[k]+=w*z[k];
    for(int l=0;l<4;l++){ double p=w1*m[l]; for(int k=0;k<3;k++)D[k][l]+=p*z[k]; if(l<3)D[l][l]+=w; else for(int k=0;k<3;k++)D[k][3]-=w*B[k]; }
    if(second){ double bn=B[0]*n[0]+B[1]*n[1]+B[2]*n[2],mn=m[0]*n[0]+m[1]*n[1]+m[2]*n[2],Mn[4]; for(int k=0;k<3;k++)Mn[k]=cc[i]*n[k]+B[k]*bn; Mn[3]=-(Mn[0]*B[0]+Mn[1]*B[1]+Mn[2]*B[2]);
      for(int l=0;l<4;l++){ double f=w2*mn*m[l]+w1*Mn[l],g=w1*m[l],h=w1*mn; for(int k=0;k<3;k++)H[k][l]+=f*z[k]+g*n[k]; if(l<3)H[l][l]+=h; else for(int k=0;k<3;k++)H[k][3]-=h*B[k]; } } } }
static int lin(double M[7][8]){ for(int i=0;i<7;i++){ int p=i; for(int j=i+1;j<7;j++) if(fabs(M[j][i])>fabs(M[p][i]))p=j; if(fabs(M[p][i])<1e-300)return 0; if(p!=i)for(int k=0;k<8;k++){double x=M[i][k];M[i][k]=M[p][k];M[p][k]=x;}
    for(int j=0;j<7;j++)if(j!=i){double f=M[j][i]/M[i][i];for(int k=i;k<8;k++)M[j][k]-=f*M[i][k];} } for(int i=0;i<7;i++)M[i][7]/=M[i][i]; return 1; }
static void nullv(double D[3][4],double*n){ double A[3][3]; for(int i=0;i<3;i++)for(int j=0;j<3;j++){A[i][j]=0;for(int k=0;k<3;k++)A[i][j]+=D[k][i]*D[k][j];} double tr=A[0][0]+A[1][1]+A[2][2]; for(int i=0;i<3;i++)A[i][i]+=1e-12*tr;
  double C[3][3]; for(int i=0;i<3;i++)for(int j=0;j<3;j++){int i1=(i+1)%3,i2=(i+2)%3,j1=(j+1)%3,j2=(j+2)%3;C[j][i]=A[i1][j1]*A[i2][j2]-A[i1][j2]*A[i2][j1];} for(int k=0;k<3;k++)n[k]=G();
  for(int it=0;it<30;it++){double m[3],r=0;for(int i=0;i<3;i++){m[i]=0;for(int j=0;j<3;j++)m[i]+=C[i][j]*n[j];r+=m[i]*m[i];}r=sqrt(r);for(int i=0;i<3;i++)n[i]=m[i]/r;} }
static int newton(double*u,double*n,double L,int*type){ double E[3],D[3][4],H[3][4],M[7][8]; eval(u,n,E,D,H,0); nullv(D,n); double st=1e9; double u0[4]={u[0],u[1],u[2],u[3]};
  for(int it=0;it<60;it++){ eval(u,n,E,D,H,1); double sc=0; for(int k=0;k<3;k++)for(int l=0;l<3;l++)sc+=D[k][l]*D[k][l]; sc=sqrt(sc);
    for(int k=0;k<3;k++){ for(int l=0;l<4;l++){M[k][l]=D[k][l];M[3+k][l]=H[k][l];} double dn=0; for(int l=0;l<3;l++){M[k][4+l]=0;M[3+k][4+l]=D[k][l];dn+=D[k][l]*n[l];} M[k][7]=-E[k]; M[3+k][7]=-dn; }
    for(int l=0;l<4;l++)M[6][l]=0; for(int l=0;l<3;l++)M[6][4+l]=n[l]; M[6][7]=0; if(!lin(M))return 0; st=0; for(int l=0;l<4;l++)st+=M[l][7]*M[l][7]; st=sqrt(st); double sn=sqrt(M[4][7]*M[4][7]+M[5][7]*M[5][7]+M[6][7]*M[6][7]);
    double f=1; if(st>.3*L)f=.3*L/st; if(sn*f>.5)f=.5/sn; double r=0; for(int l=0;l<4;l++)u[l]+=f*M[l][7]; for(int l=0;l<3;l++){n[l]+=f*M[4+l][7];r+=n[l]*n[l];} r=sqrt(r); for(int l=0;l<3;l++)n[l]/=r;
    double far=0; for(int l=0;l<4;l++)far+=(u[l]-u0[l])*(u[l]-u0[l]); if(far>far0*L*L)return 0; if(st+sn<1e-11){ eval(u,n,E,D,H,1); double T[3][4],y[3]; for(int i=0;i<3;i++)for(int j=0;j<3;j++)T[j][i]=D[i][j]; T[0][3]=T[1][3]=T[2][3]=0; nullv(T,y); double res=0,p=0,c=0,nd=0; for(int k=0;k<3;k++){double dn=0;for(int l=0;l<3;l++)dn+=D[k][l]*n[l];nd+=dn*dn;res+=E[k]*E[k];p+=y[k]*D[k][3];for(int l=0;l<3;l++)c+=y[k]*H[k][l]*n[l];} if(sqrt(res)>1e-8*sc||sqrt(nd)>1e-8*sc)return 0; *type=(p*c<0)?1:-1; return 1; } }
  return 0; }
int main(int ac,char**av){ N=atoi(av[1]); int K=atoi(av[2]),sign=atoi(av[4]),S=atoi(av[5]); double h=ac>6?atof(av[6]):0; if(h>0)far0=6; s=0x9E3779B97F4A7C15ULL*(u64)(atoi(av[3])+1); for(int i=0;i<20;i++)U();
  a=malloc(24*N);b=malloc(24*N);cc=malloc(8*N);q=malloc(8*N); double sum=0,sq=0,half=0; double (*f)[5]=malloc(5*8*100000); double L=1.6*pow(N,-1./3); long births=0,deaths=0;
  for(int k=0;k<K;k++){ charges(sign); int m=0,m1=0; double w=1,c[4];
    if(h>0){ c[3]=U(); double R=1.05+.9*c[3]; ball(c,R); w=4.18879020478639*R*R*R/(h*h*h*h); }
    for(int i=0;i<S;i++){ double u[4],n[3]; int ty; if(i==S/2)m1=m;
      if(h>0){ for(int l=0;l<4;l++)u[l]=c[l]+1.3*h*(U()-.5); } else { u[3]=U(); int j=U()*N,j2=U()*N; if(j2==j)j2=(j+1)%N; double p=U(),d=0,e[3]; for(int l=0;l<3;l++){ double A=a[3*j+l]+u[3]*b[3*j+l],B=a[3*j2+l]+u[3]*b[3*j2+l]; e[l]=B-A; d+=e[l]*e[l]; } d=sqrt(d);
          if(U()<.5) for(int l=0;l<3;l++)u[l]=a[3*j+l]+u[3]*b[3*j+l]+p*e[l]+.3*d*G()*p; else { double g=L*exp(1.2*G()-.7); for(int l=0;l<3;l++)u[l]=a[3*j+l]+u[3]*b[3*j+l]+g*G(); } }
      if(!newton(u,n,h>0?h:L,&ty))continue; if(h>0){ int in=1; for(int l=0;l<4;l++)in&=fabs(u[l]-c[l])<h/2; if(!in)continue; } else if(u[3]<0||u[3]>1)continue;
      int nw=1; for(int j=0;j<m;j++){ double d=0; for(int l=0;l<4;l++)d+=fabs(u[l]-f[j][l]); if(d<1e-6*L){nw=0;break;} } if(nw&&m<100000){ for(int l=0;l<4;l++)f[m][l]=u[l]; f[m++][4]=ty; if(ty>0)births++; else deaths++; } }
    sum+=w*m; sq+=w*m*w*m; half+=w*m1; if(h==0){ printf("%d(%d) ",m,m1); fflush(stdout);} }
  double me=sum/K,er=sqrt((sq/K-me*me)/K); printf("\nN=%d sign=%d mean %.3f +- %.3f (first half of the starts %.3f) births %ld deaths %ld | /N^(4/3) %.4f +- %.4f | /N %.4f\n",N,sign,me,er,half/K,births,deaths,me/pow(N,4./3),er/pow(N,4./3),me/N); return 0; }
