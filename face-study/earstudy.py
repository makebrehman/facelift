from fixed_atlas import *
from study import V,F,U,smoothnormals
from turn import align
from scipy.ndimage import distance_transform_edt
rest=np.load(D/'fit.npy')*scale
cams=[align(s) for s in [-1,1]]
scan=cv2.imread(str(D/'scan.jpg'))
def sample(im,uv):
 return cv2.remap(im,f32(uv[:,:,0]),f32(uv[:,:,1]),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def debug():
 imgs=[]
 for ang,im,_ in cams:
  m,z=raster(rot(rest,ang),U,W,H)
  tex=sample(scan,np.dstack([m[:,:,0]*1023,(1-m[:,:,1])*1023]));tex[z<-1e6]=170
  for v in [tex,im.copy()]:
   for y in range(260,480,20):
    for x in range(100,640,20):
     cv2.circle(v,(x,y),1,(0,200,255),-1)
     if y%40==0 and x%40==0:cv2.putText(v,f'{x}',(x,y),0,.26,(0,220,255),1)
   imgs.append(v[260:480])
 cv2.imwrite('/tmp/ear-fit.jpg',np.vstack(imgs))
if __name__=='__main__':debug()

def raster_any(xyz,faces,attrs,w,h):
 from study import lib
 xyz=f32(xyz);faces=np.ascontiguousarray(faces,'i');attrs=f32(attrs);n=attrs.shape[-1]
 m=np.zeros((h,w,n),'f');z=np.full((h,w),-1e8,'f')
 lib.raster(w,h,len(xyz),xyz.ctypes.data,faces.ctypes.data,len(faces),attrs.ctypes.data,n,m.ctypes.data,z.ctypes.data)
 return m,z
def match_ears(p):
 q=p.copy()
 for side,(ang,im,_) in zip([1,-1],cams):
  cam=rot(p,ang);x,y=cam[:,:2].T
  cx=552 if side==1 else 161
  amp=np.exp(-.5*((x-cx)/44)**4-.5*((y-369)/85)**6)*smooth((-p[:,2]-65)/80)
  dx=(7+(y-368)*-.055) if side==1 else (-4+(y-368)*.23)
  dy=(-3) if side==1 else (-5+.12*(y-368))
  q[:,0]+=np.cos(np.deg2rad(ang))*dx*amp;q[:,2]+=np.sin(np.deg2rad(ang))*dx*amp;q[:,1]+=dy*amp
 return q
def bake_head(p):
 n=2048
 # Rasterize the actual scan in UV space. Each texel now has a point on the head.
 xy=np.column_stack((U[:,0]*(n-1),(1-U[:,1])*(n-1),np.zeros(len(U))))
 world,depth=raster_any(xy,F,p,n,n)
 x,y,z=np.moveaxis(world,2,0)
 skin=sample(subject_colors(front),world[:,:,:2]).astype('f')
 for side,(ang,im,land) in zip([1,-1],cams):
  cp=rot(world,ang);side_uv=f32(cp[:,:,:2])
  # Keep the face features from the frontal texture; side samples take over before the auricle.
  source=sample(subject_colors(im),side_uv).astype('f')
  weight=smooth((side*(x-363)-122)/33)*smooth((590-y)/85)*smooth((85-z)/75)
  overlap=(weight>.25)&(weight<.75)&(y>360)&(y<435)&(depth>-1e6)
  offset=np.clip(np.median((skin-source)[overlap],axis=0),-12,12)
  delta=source+offset-skin
  blur=cv2.GaussianBlur(delta,(0,0),5)
  skin+=blur*weight[...,None]+(delta-blur)*smooth((weight-.35)/.3)[...,None]
 # Preserve the scan's ear folds on surfaces hidden in the reference cameras.
 native=cv2.resize(scan,(n,n)).astype('f')
 ear=smooth((np.abs(x-363)-137)/22)*smooth((-z-56)/77)*smooth((y-260)/35)*smooth((462-y)/42)
 for sign in [-1,1]:
  e=(ear>.85)&(sign*(x-363)>0)&(depth>-1e6)
  off=np.median(skin[e],axis=0)-np.median(native[e],axis=0)
  cam=cams[0 if sign==1 else 1][0]
  # Confine ear material to the pinna; avoid tinting the scalp above its helix.
  outline=([[576,305],[589,311],[595,328],[590,353],[581,380],[561,406],[543,427],[525,432],[521,421],[530,392],[539,356],[549,330],[561,313]] if sign==1 else [[142,303],[131,307],[123,319],[123,340],[131,371],[149,399],[177,426],[193,436],[204,428],[196,405],[185,383],[178,349],[163,323]])
  mask=np.zeros((H,W),'uint8');cv2.fillPoly(mask,[np.array(outline,'int32')],255)
  mask=cv2.GaussianBlur(mask,(0,0),3).astype('f')/255
  m=rot(world,cam)
  w=ear*(sign*(x-363)>0)*sample(mask,m[:,:,:2])
  norm,_=raster_any(xy,F,smoothnormals(p),n,n)
  strength=np.clip(.77+.29*(norm[:,:,0]*sign*.65-norm[:,:,1]*.48+norm[:,:,2]*.56),.52,1.15)
  scanned=(native+off)*strength[:,:,None]
  clean=smooth((skin[:,:,2]-70)/60)
  skin+=(scanned-skin)*w[:,:,None]*(1-.43*clean[:,:,None])
 skin=np.uint8(np.clip(skin,0,255))
 idx=distance_transform_edt(depth<-1e6,return_distances=False,return_indices=True)
 return skin[tuple(idx)]
def prepare():
 p=match_ears(rest);headtex=bake_head(p)
 bust=Bust();bust.prepare()
 # Cut a separate hair surface from the fitted outer volume using its baked material.
 hair=bust.atlas.copy();b,g,r=cv2.split(hair.astype('f'))
 theta,y=np.meshgrid(np.linspace(-ARC,ARC,AW),np.linspace(bust.top,YMAX,AH))
 cutoff=195+125*smooth((abs(theta)-.48)/.69)+90*smooth((abs(theta)-1.02)/.62)
 darkness=smooth((132-r)/37)*smooth((104-g)/35)
 alpha=darkness*smooth((cutoff+13-y)/18)
 alpha=np.maximum(alpha,smooth((148-y)/18))
 # All hair pixels are attached to the hair surface; the ear occupies a separate depth layer.
 hairrgba=np.dstack([hair,np.uint8(255*alpha)])
 uv=(U*np.array([2047,-2047])+[0,2047]).astype('f')
 background=bust.bg.copy()
 # Keep the photographic shoulders stationary with a softly occluded neck base.
 shirt=(np.max(front,axis=2)<85)&(np.arange(H)[:,None]>535)
 background[shirt]=front[shirt]
 def frame(angle):
  ht=smooth((675-p[:,1])/115)
  m,d=raster_any(rot(p,angle*ht),F,uv,W,H)
  head=sample(headtex,m);img=background.copy()
  # Let the stationary shirt cover the lower chest at the real neckline.
  valid=(d>-1e7)&(np.indices((H,W))[0]<735)&(~shirt)
  img[valid]=head[valid]
  # Use the fixed-atlas bust below the jaw, where the scanned neck meets the shirt.
  under=bust.frame(angle)
  sub=img[12:812,60:660]
  lower=smooth((np.arange(800)[:,None]-(435+85*np.exp(-((np.arange(600)-305)/99)**2)))/44)[:,:,None]
  sub[:]=np.uint8(sub*(1-lower)+under*lower+.5)
  hp=rot(bust.xyz,angle*bust.neck)
  mh,zh=mesh_raster(hp.reshape(-1,3),bust.tri,bust.uv)
  rgba=sample(hairrgba,mh)
  # Keep stray photographed ear shadows off the outer hair layer.
  ring=mh[:,:,0]/(AW-1)*2-1
  cutoff=300+60*smooth((np.abs(ring)-.67)/.16)
  earband=smooth((np.abs(ring)-.38)/.13)
  keep=1-earband*smooth((np.indices((H,W))[0]-cutoff)/30)
  a=rgba[:,:,3].astype('f')/255*(zh>d-2)*(zh>-1e7)*keep
  return np.uint8(img*(1-a[:,:,None])+rgba[:,:,:3]*a[:,:,None]+.5)[12:812,60:660]
 sil=silhouette(front)
 return frame
if __name__=='__main__' and 'render' in sys.argv:
 frame=prepare()
 poses=[frame(a) for a in [-27,0,28]]
 cv2.imwrite('/tmp/ear-v2.jpg',np.hstack([cv2.resize(im,(240,320)) for im in poses]))
 if 'video' in sys.argv:
  out=OUT/'Portrait-ear-fit.mp4'
  enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','600x800','-r','36','-i','-','-c:v','libx264','-crf','15','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart','-metadata','comment=Lee Perry-Smith / Infinite-Realities base scan; fitted portrait with separate hair surface.',str(out)],stdin=subprocess.PIPE)
  for i in range(216):
   t=i/36;ang=-27*smooth((t-.25)/1.3)+55*smooth((t-1.85)/2.15)-28*smooth((t-4.4)/1.35)
   enc.stdin.write(frame(ang).tobytes())
  enc.stdin.close();assert enc.wait()==0
