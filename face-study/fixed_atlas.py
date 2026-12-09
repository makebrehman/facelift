"""Bake a static cylindrical UV texture, then spin the same textured bust for every frame."""
from pathlib import Path
import subprocess,sys
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.interpolate import RBFInterpolator
from turn import D,W,H,front,fp,align,scale,raster,mesh_raster,silhouette,smooth,f32,pivot

OUT=D.parent/'shared'
AW,AH=2048,1152
YMIN,YMAX=24.,961.
ARC=np.deg2rad(122.)
def remap(im,x,y):
 return cv2.remap(im,f32(x),f32(y),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def edge_curves(im):
 m=silhouette(im)
 ids=np.flatnonzero(m.any(1))
 left=np.argmax(m,axis=1);right=W-1-np.argmax(m[:,::-1],axis=1)
 left=np.interp(np.arange(H),ids,left[ids]);right=np.interp(np.arange(H),ids,right[ids])
 top=ids[0];center=(left[top]+right[top])*.5
 left[:top],right[:top]=center-.5,center+.5
 return gaussian_filter1d(left,.9),gaussian_filter1d(right,.9),top
def subject_colors(image):
 # Pad the edge with foreground colors so texture filtering never pulls in studio gray.
 m=cv2.erode(silhouette(image),np.ones((5,5),"uint8"))
 b,g,r=cv2.split(image.astype("f"))
 m[(b>r+6)&(b>126)&(g>r+1)]=0
 good=m.astype(bool);idx=distance_transform_edt(~good,return_distances=False,return_indices=True)
 return np.ascontiguousarray(image[tuple(idx)])
def rot(points,angle):
 angle=np.deg2rad(angle)
 co,si=np.cos(angle),np.sin(angle);x,y,z=np.moveaxis(points,-1,0)
 return np.stack([pivot[0]+(x-pivot[0])*co+(z-pivot[2])*si,y,
                  pivot[2]-(x-pivot[0])*si+(z-pivot[2])*co],axis=-1)
class Bust:
 def __init__(self):
  self.left,self.right,self.top=edge_curves(front)
  self.left=gaussian_filter1d(self.left,2.15);self.right=gaussian_filter1d(self.right,2.15)
  v=np.load(D/'fit.npy')*scale
  _,depth=raster(v,v[:,:2],W,H)
  good=depth>-1e7
  nearest=distance_transform_edt(~good,return_distances=False,return_indices=True)
  self.sidecams=[align(sign) for sign in [-1,1]]
  self.sides=[(cam[0],*edge_curves(cam[1])) for cam in self.sidecams]
  self.depth=cv2.GaussianBlur(depth[tuple(nearest)],(0,0),1.1)
  self.inside=cv2.GaussianBlur(cv2.distanceTransform(good.astype('uint8'),cv2.DIST_L2,5),(0,0),2.)
 def surface(self,theta,y):
  l=np.interp(y,np.arange(H),self.left);r=np.interp(y,np.arange(H),self.right)
  mid=(r+l)/2;rx=(r-l)/2
  x=mid+rx*np.sin(theta)
  # Give the shoulders and hair a rounded back. The fitted facial scan supplies the relief at the front.
  cz=-145.-25*smooth((y-490)/90)
  rz=rx*1.11
  approx=cz+rz*np.cos(theta)
  zscan=remap(self.depth,x,y)
  valid=smooth(remap(self.inside,x,y)/13)*smooth((np.cos(theta)-.18)/.5)
  valid*=smooth((y-135)/70)*(1-smooth((y-595)/65))*(1-smooth((np.abs(np.sin(theta))-.55)/.4))
  z=approx+(zscan-approx)*valid
  # The visible contour in each side reference constrains the volume across the cheek and temple.
  # Easing the clipping over several pixels keeps the grazing contour smooth.
  for angle,ls,rs,top in self.sides:
   a=np.deg2rad(angle);sx=pivot[0]+np.cos(a)*(x-pivot[0])
   row=y+(top-self.top)*(1-smooth((y-self.top)/235))
   l=np.interp(row,np.arange(H),ls)-1.5;r=np.interp(row,np.arange(H),rs)+1.5
   z1=pivot[2]+(l-sx)/np.sin(a);z2=pivot[2]+(r-sx)/np.sin(a)
   ztarget=np.clip(z,np.minimum(z1,z2),np.maximum(z1,z2))
   z+=.67*smooth((y-65)/75)*smooth((600-y)/50)*(ztarget-z)
  return np.stack([x,y,z],axis=-1)
 def grid(self,nx,ny):
  theta,y=np.meshgrid(np.linspace(-ARC,ARC,nx),np.linspace(self.top,YMAX,ny));return theta,y,self.surface(theta,y)
 def bake(self, blend=None, save=True):
  theta,y,p=self.grid(AW,AH);x=p[:,:,0];ix=np.clip(y.round().astype(int),0,H-1)
  atlas=remap(subject_colors(front),x,y).astype('f')
  for sign in [-1,1]:
   ang,im,land=self.sidecams[(sign+1)//2]
   proj=rot(p,ang)
   xx=proj[:,:,0];lo=xx.min(1);hi=xx.max(1)
   le,ri,top=edge_curves(im)
   row=y[:,0]+(top-self.top)*(1-smooth((y[:,0]-self.top)/235))
   ls=np.interp(row,np.arange(H),le);rs=np.interp(row,np.arange(H),ri)
   def calibrated(x,y):
    ya=y+(top-self.top)*(1-smooth((y-self.top)/235))
    mn=np.interp(y,rowgrid,lo);mx=np.interp(y,rowgrid,hi)
    l=np.interp(ya,np.arange(H),le);r=np.interp(ya,np.arange(H),ri)
    return l+(x-mn)/np.maximum(mx-mn,.5)*(r-l),ya
   rowgrid=y[:,0]
   tx=ls[:,None]+(xx-lo[:,None])/np.maximum(hi-lo,.5)[:,None]*(rs-ls)[:,None]
   ty=np.broadcast_to(row[:,None],tx.shape).copy()
   # Calibrate the projection to matching anatomical features. Silhouette anchors keep
   # the camera fit from pulling the photographed backdrop onto the ear or hair.
   ids=[1,2,4,10,33,133,263,362,61,291,152,234,454,70,105,107,336,334,300,50,280,101,330,58,288,172,397,150,379,148,377,168,127,356]
   p0=rot(fp[ids],ang)
   sx,sy=calibrated(p0[:,0],p0[:,1]);anchors=np.column_stack([sx,sy]);delta=land[ids]-anchors
   ax=[];ds=[]
   for j in range(12,AH,48):
    for edge in [ls[j],rs[j]]:
     ax.append([edge,row[j]]);ds.append([0,0])
   # Restrict the fit to movements that can be supported by these three photographs.
   ap=np.vstack([anchors,ax]);dp=np.vstack([np.clip(delta,-18,18),ds])
   fit=RBFInterpolator(ap/120.,dp,kernel='thin_plate_spline',smoothing=.07)
   gy,gx=np.mgrid[0:H:8,0:W:8];field=fit(np.stack((gx,gy),-1).reshape(-1,2)/120).reshape(*gx.shape,2).astype('f')
   offset=remap(field,tx/8,ty/8)
   tx+=offset[:,:,0];ty+=offset[:,:,1]
   # Clamp to the subject's visible span, extending chroma from inside its edge.
   low=np.interp(ty,np.arange(H),le);high=np.interp(ty,np.arange(H),ri)
   tx=np.maximum(low+2,np.minimum(high-2,tx))
   side=remap(subject_colors(im),tx,ty).astype('f')
   deg=-sign*np.rad2deg(theta)
   weight=smooth((deg-49)/26)*smooth((560-y)/72)
   # Match the broad lighting difference across the overlap before the texture is baked.
   # The frontal eyes, nostrils and mouth are taken from exactly one image.
   prob=(deg>38)&(deg<56)&(y>320)&(y<455)
   shift=np.median((atlas-side)[prob],axis=0)
   side=np.clip(side+np.clip(shift,-16,16),0,255)
   if blend is None:
    atlas+=weight[:,:,None]*(side-atlas)
   else:
    atlas=blend(atlas,side,weight)
  self.atlas=np.uint8(np.clip(atlas+.5,0,255))
  if save: cv2.imwrite(str(OUT/'Portrait-skin-atlas.png'),self.atlas)
 def prepare(self):
  self.atlas=cv2.imread(str(OUT/'Portrait-skin-atlas.png'))
  theta,y,self.xyz=self.grid(385,481)
  u=(theta/ARC+1)*.5*(AW-1);v=(y-self.top)/(YMAX-self.top)*(AH-1)
  self.uv=f32(np.stack([u,v],-1).reshape(-1,2))
  indices=np.arange(theta.size).reshape(theta.shape)
  a=indices[:-1,:-1].ravel();b=a+1;c=a+theta.shape[1];d=c+1
  self.tri=np.ascontiguousarray(np.concatenate([np.stack([a,c,b],1),np.stack([b,c,d],1)]),'i')
  jaw=fp[[234,93,132,58,172,136,150,149,176,148,152,377,400,378,379,365,397,288,361,323,454],:2]
  jawy=np.interp(self.xyz[:,:,0],jaw[:,0],jaw[:,1],left=435,right=435)
  cutoff=np.maximum(jawy,425)+48
  self.neck=smooth((cutoff+48-y)/80)*smooth((650-y)/65)
  # Fill exposed background from the two strips of studio wall at the same height.
  wallL=np.median(front[:,:12],axis=1);wallR=np.median(front[:,-12:],axis=1)
  mix=np.linspace(0,1,W)[None,:,None]
  self.bg=np.clip(wallL[:,None,:]*(1-mix)+wallR[:,None,:]*mix,0,255).astype('uint8')
  self.bg[572:]=self.bg[571]
 def frame(self,angle):
  pts=rot(self.xyz,angle*self.neck)
  uv,z=mesh_raster(pts.reshape(-1,3),self.tri,self.uv)
  face=cv2.remap(self.atlas,uv,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
  coverage=(z>-1e7).astype('f')
  # Edge antialiasing acts only on the silhouette.
  alpha=np.minimum(coverage,cv2.GaussianBlur(coverage,(3,3),.56))[:,:,None]
  return np.uint8(face*alpha+self.bg*(1-alpha)+.5)[12:812,60:660]
def render():
 b=Bust()
 if 'bake' in sys.argv:b.bake()
 b.prepare()
 if 'frames' in sys.argv:
  frames=[b.frame(a) for a in [-23,0,26]]
  cv2.imwrite('/tmp/locked-poses.jpg',np.hstack([cv2.resize(img,(258,344)) for img in frames]))
  cv2.imwrite('/tmp/locked-peak.jpg',frames[-1])
 if 'movie' in sys.argv:
  out=OUT/'Portrait-locked-skin.mp4'
  enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','600x800','-r','48','-i','-','-c:v','libx264','-crf','16','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart','-metadata','comment=Single baked UV texture. Depth fit uses the Lee Perry-Smith / Infinite-Realities head scan.',str(out)],stdin=subprocess.PIPE)
  def ease(t,a,b):
   u=np.clip((t-a)/(b-a),0,1);return u**3*(10-15*u+6*u*u)
  for i in range(288):
   t=i/48;angle=-23*ease(t,.35,1.43)+49*ease(t,1.86,3.96)-26*ease(t,4.42,5.60)
   enc.stdin.write(b.frame(angle).tobytes())
  enc.stdin.close();assert enc.wait()==0
if __name__=='__main__':render()
