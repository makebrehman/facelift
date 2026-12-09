#include <math.h>
#include <stdint.h>
// Orthographic triangle rasterization. Interpolate attributes at pixel centers after the depth test.
void raster(int w,int h,int nv,const float *xyz,const int *tri,int nf,const float *attrs,int nc,float *image,float *depth){
 for(int f=0;f<nf;f++){
  int ia=tri[3*f],ib=tri[3*f+1],ic=tri[3*f+2];
  const float *a=xyz+3*ia,*b=xyz+3*ib,*c=xyz+3*ic;
  float e1x=b[0]-a[0],e1y=b[1]-a[1],e2x=c[0]-a[0],e2y=c[1]-a[1];
  float det=e1x*e2y-e1y*e2x;if(fabs(det)<0.000001)continue;
  int x0=fmax(0,ceil(fmin(a[0],fmin(b[0],c[0])))),x1=fmin(w-1,floor(fmax(a[0],fmax(b[0],c[0]))));
  int y0=fmax(0,ceil(fmin(a[1],fmin(b[1],c[1])))),y1=fmin(h-1,floor(fmax(a[1],fmax(b[1],c[1]))));
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
   float dx=x-a[0],dy=y-a[1],s=(dx*e2y-dy*e2x)/det,t=(e1x*dy-e1y*dx)/det,r=1-s-t;
   if(s<-.00001||t<-.00001||r<-.00001)continue;
   float z=r*a[2]+s*b[2]+t*c[2];int p=y*w+x;if(z<depth[p])continue;depth[p]=z;
   for(int k=0;k<nc;k++)image[p*nc+k]=r*attrs[ia*nc+k]+s*attrs[ib*nc+k]+t*attrs[ic*nc+k];
  }
 }
}
