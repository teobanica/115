/* flow n < file : reads lines with x(0) and x(1), 12 numbers, and writes x(0), x(1), and the solution at time 1 of dx/dt=V(x,t) which starts at x(0),
   for positions uniform in the unit ball and velocities uniform in the ball of radius 0.9. V is computed with n quasirandom light cones. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex.h>
typedef double complex C; static int n; static double *b,*c,*r,*cp,*sp;
static void V(const C*x,double t,C*v){ double e[3]={cimag(x[0]),cimag(x[1]),cimag(x[2])},ar[9]={0},ai[9]={0},br[3]={0},bi[3]={0};
  for(int i=0;i<n;i++){ const double*B=b+3*i; double be=B[0]*e[0]+B[1]*e[1]+B[2]*e[2],b2=1-c[i],k=(1-r[i])/b2,E[3],R=0; for(int j=0;j<3;j++){E[j]=r[i]*e[j]+B[j]*k*be;R+=E[j]*E[j];} R=sqrt(R); double u[3]={E[0]/R,E[1]/R,E[2]/R},p[3],q[3]; if(fabs(u[2])<.6){p[0]=-u[1];p[1]=u[0];p[2]=0;}else{p[0]=0;p[1]=-u[2];p[2]=u[1];} double m=1/sqrt(p[0]*p[0]+p[1]*p[1]+p[2]*p[2]); for(int j=0;j<3;j++)p[j]*=m; q[0]=u[1]*p[2]-u[2]*p[1];q[1]=u[2]*p[0]-u[0]*p[2];q[2]=u[0]*p[1]-u[1]*p[0];
    double Y[3],by=0; for(int j=0;j<3;j++){Y[j]=R*(cp[i]*p[j]+sp[i]*q[j]);by+=B[j]*Y[j];} double a2=0,k2=(1-1/r[i])/b2,X[3]; for(int j=0;j<3;j++){X[j]=Y[j]/r[i]+B[j]*k2*by;double a=creal(x[j])-t*B[j]-X[j];a2+=a*a;} if(a2>=1)continue; double w=1/(R*c[i]);
    /* g = M^(1/2)(Y+iE) up to a factor */ double gr[3],gi[3],bE=B[0]*E[0]+B[1]*E[1]+B[2]*E[2],hr=0,hi=0; for(int j=0;j<3;j++){gr[j]=r[i]*Y[j]+B[j]*k*by;gi[j]=r[i]*E[j]+B[j]*k*bE;hr+=gr[j]*B[j];hi+=gi[j]*B[j];}
    for(int j=0;j<3;j++){for(int l=0;l<3;l++){ar[3*j+l]+=w*(gr[j]*gr[l]+gi[j]*gi[l]);ai[3*j+l]+=w*(gr[j]*gi[l]-gi[j]*gr[l]);} br[j]+=w*(gr[j]*hr+gi[j]*hi);bi[j]+=w*(gr[j]*hi-gi[j]*hr);} }
  C D[3][3],A[3][3]; for(int j=0;j<9;j++)D[j/3][j%3]=ar[j]+I*ai[j]; for(int i=0;i<3;i++)for(int j=0;j<3;j++){int i1=(i+1)%3,i2=(i+2)%3,j1=(j+1)%3,j2=(j+2)%3;A[j][i]=D[i1][j1]*D[i2][j2]-D[i1][j2]*D[i2][j1];} C d=D[0][0]*A[0][0]+D[0][1]*A[1][0]+D[0][2]*A[2][0]; for(int i=0;i<3;i++){v[i]=0;for(int j=0;j<3;j++)v[i]+=A[i][j]*(br[j]+I*bi[j]);v[i]/=d;} }
int main(int ac,char**av){ n=atoi(av[1]); b=malloc(24*n);c=malloc(8*n);r=malloc(8*n);cp=malloc(8*n);sp=malloc(8*n); double g=1.1673039782614187,al[4]={1/g,1/(g*g),1/(g*g*g),1/(g*g*g*g)}; /* additive quasirandom sequence in dimension 4 */
  for(int i=0;i<n;i++){ double u[4]; for(int k=0;k<4;k++){u[k]=.5+(i+1)*al[k];u[k]-=floor(u[k]);} double R=.9*cbrt(u[0]),z=2*u[1]-1,s=sqrt(1-z*z),f=6.283185307179586*u[2]; b[3*i]=R*s*cos(f);b[3*i+1]=R*s*sin(f);b[3*i+2]=R*z; c[i]=1-R*R; r[i]=sqrt(c[i]); cp[i]=cos(6.283185307179586*u[3]);sp[i]=sin(6.283185307179586*u[3]); }
  char L[4096]; while(fgets(L,4096,stdin)){ if(L[0]=='#')continue; double a[12]; char*q=L; for(int i=0;i<12;i++)a[i]=strtod(q,&q); C x[3],k1[3],k2[3],k3[3],k4[3],y[3]; for(int j=0;j<3;j++)x[j]=a[2*j]+I*a[2*j+1]; int S=20; double h=1./S; for(int i=0;i<S;i++){ double t=i*h; V(x,t,k1); for(int j=0;j<3;j++)y[j]=x[j]+h/2*k1[j]; V(y,t+h/2,k2); for(int j=0;j<3;j++)y[j]=x[j]+h/2*k2[j]; V(y,t+h/2,k3); for(int j=0;j<3;j++)y[j]=x[j]+h*k3[j]; V(y,t+h,k4); for(int j=0;j<3;j++)x[j]+=h/6*(k1[j]+2*k2[j]+2*k3[j]+k4[j]); }
    for(int i=0;i<12;i++)printf("%.6f ",a[i]); for(int j=0;j<3;j++)printf("%.6f %.6f ",creal(x[j]),cimag(x[j])); printf("\n"); fflush(stdout); } return 0; }
