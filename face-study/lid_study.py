"""Two independently edged skin patches using the bust's fixed atlas and rest surface."""
from fixed_atlas import Bust, OUT, W,H, mesh_raster, f32
from study import lib
from scipy.interpolate import PchipInterpolator
import cv2,numpy as np,subprocess
b=Bust();b.prepare()
base=b.frame(0)
uv,z=mesh_raster(b.xyz.reshape(-1,3),b.tri,b.uv)
attr=np.dstack((uv,z))
# Trace the photographed lash margins, in the fixed portrait camera.
ex=np.array([202,209,218,228,238,248,257,265,272])
up=[326,324,318,314,312,313,317,322,326]
lo=[326,326,328,329.4,330,329,327.5,325.7,326]
patches=[]
for lower,edge,extent in [(True,lo,75),(False,up,30)]:
 xs=np.linspace(183,286,105);steps=np.linspace(0,1,68)
 x,t=np.meshgrid(xs,steps)
 y=PchipInterpolator(ex,edge)(np.clip(x,ex[0],ex[-1]))+(1 if lower else -1)*extent*t
 worldxy=f32(np.dstack([x+60,y+12]));rest=cv2.remap(attr,worldxy,None,cv2.INTER_LINEAR)
 vertices=np.dstack((worldxy,rest[:,:,2]))
 gate=np.sin(np.pi*np.clip((x-ex[0])/(ex[-1]-ex[0]),0,1))**.85
 cheek=np.exp(-((x-233)/30)**2)
 fall=(1-t)**2
 dy=((-6.5*gate*(1-t)**5-3.2*cheek*np.sin(np.pi*t)*fall) if lower else 2.6*gate*fall)
 dx=(-1.12*cheek*np.sin(np.pi*t)*fall if lower else 0*dy)
 dz=2.8*cheek*np.sin(np.pi*t)*fall if lower else 1.2*gate*fall
 delta=np.dstack([dx,dy,dz])
 ix=np.arange(x.size).reshape(x.shape)[:-1,:-1].ravel();n=len(xs)
 tri=np.vstack([np.stack([ix,ix+1,ix+n],1),np.stack([ix+1,ix+n+1,ix+n],1)])
 patches.append((vertices,delta,tri,rest[:,:,:2].reshape(-1,2)))
def frame(amount):
 img=base.copy()
 if amount:
  for v,d,tri,uvs in patches:
   roi=img[270:410,175:297]
   high=cv2.resize(roi,None,fx=3,fy=3,interpolation=cv2.INTER_LINEAR)
   h,w=high.shape[:2]
   pts=f32((v+amount*d).reshape(-1,3));pts[:,:2]=(pts[:,:2]-[235,282])*3+1
   tris=np.ascontiguousarray(tri,'i');attrs=f32(uvs);m=np.zeros((h,w,2),'f');depth=np.full((h,w),-1e8,'f')
   lib.raster(w,h,len(pts),pts.ctypes.data,tris.ctypes.data,len(tris),attrs.ctypes.data,2,m.ctypes.data,depth.ctypes.data)
   mask=depth>-1e7
   high[mask]=cv2.remap(b.atlas,m,None,cv2.INTER_CUBIC)[mask]
   changed=cv2.resize(mask.astype('f'),(roi.shape[1],roi.shape[0]),interpolation=cv2.INTER_AREA)>0
   roi[changed]=cv2.resize(high,(roi.shape[1],roi.shape[0]),interpolation=cv2.INTER_AREA)[changed]
 return img
def ease(x):
 x=np.clip(x,0,1);return x**3*(10-15*x+6*x*x)
peak=frame(1)
assert np.array_equal(base[319:322,235:241],peak[319:322,235:241])
assert np.array_equal(base[410:],peak[410:])
cv2.imwrite('/tmp/squint-check.jpg',np.hstack([cv2.resize(im[285:377,174:295],(363,276)) for im in [base,peak]]))
out=OUT/'Portrait-one-eye-squint.mp4'
enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','600x800','-r','48','-i','-','-c:v','libx264','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
for i in range(192):
 t=i/48
 enc.stdin.write(frame(ease((t-.5)/.72)-ease((t-2.18)/.82)).tobytes())
enc.stdin.close();assert enc.wait()==0
