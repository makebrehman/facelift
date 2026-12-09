from study import photo,D,target,lib,f32,raster,F as scan_faces
import numpy as np,cv2,ctypes,subprocess,sys
from scipy.spatial import Delaunay,cKDTree
from scipy.interpolate import RBFInterpolator
from scipy.optimize import least_squares, isotonic_regression
from scipy.ndimage import distance_transform_edt
cv2.setNumThreads(2)
W,H=720,960
scale=W/photo.shape[1];front=cv2.resize(photo,(W,H),interpolation=cv2.INTER_AREA)
fp=np.load(D/'points.npy')*scale
pivot=np.array([W*.507,480,-118.])
def rotate(p,angle):
 a=np.deg2rad(angle);c=np.cos(a);s=np.sin(a)
 return (p-pivot)@np.array([[c,0,-s],[0,1,0],[s,0,c]])+pivot
views=cv2.imread(str(D/'turn-references.jpg'))
def align(sign):
 s=views[:,:768] if sign<0 else views[:,768:]
 sp=np.load('/tmp/angle'+str(sign)+'.npy')[:,:2]
 ids=np.arange(468)
 def err(q):
  ang,k,ox,oy=q
  return (rotate(fp[ids],ang)[:,:2]*k+[ox,oy]-sp[ids]).ravel()
 angle,k,ox,oy=least_squares(err,[sign*31,1.1,0,0],loss='soft_l1',f_scale=4).x
 affine=np.array([[1/k,0,-ox/k],[0,1/k,-oy/k]])
 image=cv2.warpAffine(s,affine,(W,H),borderMode=cv2.BORDER_REPLICATE)
 print('camera angle',round(angle,2),'scale',round(k,2),flush=True)
 return angle,image,(sp-[ox,oy])/k
if __name__=='__main__' and 'ref' in sys.argv:
 for s in [-1,1]:
  a,im,p=align(s);cv2.imwrite('/tmp/side'+str(s)+'.jpg',im)
def silhouette(im):
 # Segment the light, cool studio backdrop from skin, dark hair and clothing.
 b,g,r=cv2.split(im.astype('float32'))
 raw=((r>b-2) | (b<126)).astype('uint8')
 raw=cv2.morphologyEx(raw,cv2.MORPH_CLOSE,np.ones((7,7),'uint8'))
 cont=max(cv2.findContours(raw,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],key=cv2.contourArea)
 m=np.zeros((H,W),'uint8');cv2.drawContours(m,[cont],-1,1,-1)
 return m
def contour_pairs(frontMask,sideMask):
 def first(m):return int(np.where(m.max(axis=1)>0)[0][0])
 y0,y1=first(frontMask),first(sideMask)
 rows=np.linspace(y0+4,H-3,55)
 src=[];dst=[]
 for y in rows:
  v=(y-y0)/(H-y0);sy=y+(y1-y0)*(1-v)**3
  xx=np.flatnonzero(frontMask[round(y)]);sx=np.flatnonzero(sideMask[round(sy)])
  if len(xx)<2 or len(sx)<2 or sx[0]==0 or xx[0]==0:continue
  src.extend([[xx[0],y],[xx[-1],y]]);dst.extend([[sx[0],sy],[sx[-1],sy]])
 return src,dst
def mesh_raster(xyz,tri,attr):
 xyz=f32(xyz);tri=np.ascontiguousarray(tri,'i');attr=f32(attr)
 maps=np.zeros((H,W,attr.shape[1]),'f');depth=np.full((H,W),-1e8,'f')
 lib.raster(W,H,len(xyz),xyz.ctypes.data,tri.ctypes.data,len(tri),attr.ctypes.data,attr.shape[1],maps.ctypes.data,depth.ctypes.data)
 return maps,depth
def smooth(x):
 x=np.clip(x,0,1);return x*x*(3-2*x)
def uv_lookup(m,p):
 return cv2.remap(m,f32(p).reshape(-1,1,2),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,m.shape[-1])
def neck_line(im):
 b,g,r=cv2.split(im.astype('float32'))
 m=(r>b+12)&(r>68)
 xs=np.arange(W)
 bot=np.max(np.where(m,np.arange(H)[:,None],0),axis=0)
 use=xs[bot>595]
 xx=np.linspace(use[0]+2,use[-1]-2,19)
 return np.column_stack((xx, np.interp(xx,xs,bot)))
def ordered_map(field):
 # Enforce continuous source coordinates where an ear disappears behind a cheek.
 # Competing landmark extrapolations at the silhouette can otherwise fold over.
 gx=np.arange(W);gy=np.arange(H);f=field.copy()
 for k in range(2):
  for y in range(H):
   f[y,:,0]=isotonic_regression(f[y,:,0]-.16*gx).x+.16*gx
  for x in range(W):
   f[:,x,1]=isotonic_regression(f[:,x,1]-.32*gy).x+.32*gy
  f=cv2.GaussianBlur(f,(0,0),1.3)
 return f
class PhotoHead:
 def __init__(self,sign):
  self.angle,self.side,land=align(sign)
  fm= silhouette(front);sm=silhouette(self.side)
  cp,cq=contour_pairs(fm,sm)
  cp.extend(neck_line(front));cq.extend(neck_line(self.side))
  detailFront=[[195,296],[194,352],[199,403],[201,420],[525,295],[531,351],[526,402],[515,421],[239,183],[310,165],[409,162],[471,182]]
  # Front-view temples and ear rims move in opposite directions at the two turns.
  detailLeft=[[221,287],[223,345],[228,392],[231,416],[569,308],[570,355],[549,405],[534,435],[227,176],[277,164],[378,161],[471,176]]
  detailRight=[[152,308],[153,350],[173,402],[183,429],[507,295],[506,350],[507,391],[506,415],[265,178],[341,164],[438,162],[487,179]]
  cp.extend(detailFront);cq.extend(detailLeft if sign<0 else detailRight)
  # Source features and matching turn-view features anchor the projected texture.
  # Dense geo is sampled from the fitted full-head scan. Additional vertices cover hair.
  v=np.load(D/'fit.npy')*scale
  _,dep=raster(v,v[:,:2],W,H)
  valid=dep>-1e6; near=distance_transform_edt(~valid,return_distances=False,return_indices=True);dep=dep[tuple(near)]
  dep=cv2.GaussianBlur(dep,(0,0),1.5)
  ys,xs=np.mgrid[0:H:10,0:W:10]
  borders=np.array([[x,y] for x in [-35,W+35] for y in np.linspace(-25,H+25,16)]+[[x,y] for y in [-25,H+25] for x in np.linspace(-30,W+30,12)])
  verts=np.unique(np.round(np.vstack([fp[:,:2],np.stack([xs.ravel(),ys.ravel()],1),cp,borders]),3),axis=0)
  tri=Delaunay(verts).simplices
  z=uv_lookup(dep[...,None],verts).ravel()
  self.p=np.column_stack((verts,z))
  self.F=tri
  # Head, neck and shoulders have separate amounts of rotation around the neck.
  mask=cv2.GaussianBlur(fm.astype('f'),(0,0),13)
  self.mobile=smooth((700-verts[:,1])/125)*uv_lookup(mask[...,None],verts).ravel()
  def project(q):
   return self.project_xy(q,self.p,self.mobile)
  controls=np.vstack([fp[:,:2],cp,borders])
  cdepth=uv_lookup(dep[...,None],controls).ravel()
  cm=smooth((700-controls[:,1])/125)*uv_lookup(mask[...,None],controls).ravel()
  pred=self.project_xy(self.angle,np.column_stack([controls,cdepth]),cm)
  # Preserve the observed profiles of the hair, ear, and neck across the turn.
  dst=np.vstack([land,cq,borders])
  # Fit loose outer-region correspondences, with stronger data in the eyes and lips.
  residual=RBFInterpolator(controls/130., dst-pred, kernel='thin_plate_spline',smoothing=.001,neighbors=60)(verts/130.)
  self.suv=project(self.angle)+residual
  # Resolve small photometric-detail offsets once, in the reference cameras.
  m,_=mesh_raster(self.p,tri,self.suv)
  m=ordered_map(m)
  inside=((verts[:,0]>=2)&(verts[:,0]<W-2)&(verts[:,1]>=2)&(verts[:,1]<H-2))
  self.suv[inside]=uv_lookup(m,verts[inside])
  warped=cv2.remap(self.side,m,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
  dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
  flow=dis.calc(cv2.cvtColor(front,cv2.COLOR_BGR2GRAY),cv2.cvtColor(warped,cv2.COLOR_BGR2GRAY),None)
  flow=cv2.GaussianBlur(flow,(0,0),2)
  flow*=np.minimum(1,10/np.maximum(np.linalg.norm(flow,axis=2),.01))[...,None]
  updated=uv_lookup(m,verts+uv_lookup(flow,verts))
  interior=((verts[:,0]>12)&(verts[:,0]<W-12)&(verts[:,1]>12)&(verts[:,1]<H-12))[:,None]
  self.suv+=interior*np.clip(updated-self.suv,-11,11)
  m,_=mesh_raster(self.p,tri,self.suv)
  self.suv[inside]=uv_lookup(ordered_map(m),verts[inside])
  self.residual=self.suv-project(self.angle)
  self.uvs=f32(np.column_stack((verts,self.suv)))
  self.torso=smooth((830-verts[:,1])/96)
  self.sign=sign
  self.cache={}
  self.basegrid=np.dstack(np.meshgrid(np.arange(W,dtype='f'),np.arange(H,dtype='f')))
 def project_xy(self,angle,p,m):
  return p[:,:2]+(rotate(p,angle)[:,:2]-p[:,:2])*m[:,None]
 def candidates(self,u):
  # Rotate the depth-fitted surface, then apply a continuous view-calibration residual.
  xyz=rotate(self.p,u*self.angle)
  pos=self.project_xy(u*self.angle,self.p,self.mobile)+self.residual*(u*self.torso)[:,None]
  xyz[:,:2]=pos
  maps,depth=mesh_raster(xyz,self.F,self.uvs)
  a=cv2.remap(front,maps[:,:,:2],None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
  b=cv2.remap(self.side,maps[:,:,2:],None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
  return a,b,maps[:,:,1]
 def correction(self,index):
  if index not in self.cache:
   a,b,_=self.candidates(index/12)
   small=(W//2,H//2)
   a=cv2.cvtColor(cv2.resize(a,small),cv2.COLOR_BGR2GRAY)
   b=cv2.cvtColor(cv2.resize(b,small),cv2.COLOR_BGR2GRAY)
   dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
   dis.setFinestScale(0)
   def flow(i,j):
    v=cv2.GaussianBlur(dis.calc(i,j,None),(0,0),1.0)
    return np.float16(v)
   self.cache[index]=(flow(a,b),flow(b,a))
  return self.cache[index]
 def frame(self,u):
  if u<.0001:return front.copy()
  a,b,uy=self.candidates(u)
  lo=int(np.floor(u*12));hi=min(12,lo+1);t=u*12-lo
  flows=[2*cv2.resize(p.astype('f')*(1-t)+q.astype('f')*t,(W,H)) for p,q in zip(self.correction(lo),self.correction(hi))]
  # Use the nearer reference where it reveals the ear; retain the frontal view
  # longer at the opposite temple, which turns out of sight.
  x=self.basegrid[:,:,0]; visibility=np.clip(self.sign*(365-x)/155,-1,1)
  w=(smooth((u-.13+.12*visibility)/(.78+.10*visibility))*smooth((821-uy)/90))[...,None].astype('f')
  def align_sample(im,flow,amt):
   shift=flow*amt
   lookup=self.basegrid-shift
   for _ in range(2):
    lookup=self.basegrid-cv2.remap(shift,lookup,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
   return cv2.remap(im,lookup,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
  a=align_sample(a,flows[0],w)
  b=align_sample(b,flows[1],1-w)
  return np.uint8(a+(b.astype('float32')-a)*w+.5)
if __name__=='__main__' and ('poses' in sys.argv or 'movie' in sys.argv):
 heads={s:PhotoHead(s) for s in [-1,1]}
 if 'poses' in sys.argv:
  imgs=[heads[-1].frame(1),heads[-1].frame(.54),front,heads[1].frame(.54),heads[1].frame(1)]
  cv2.imwrite('/tmp/turn-check.jpg',np.hstack([cv2.resize(i,(200,267)) for i in imgs]))
 if 'movie' in sys.argv:
  out=D.parent/'shared/Portrait-head-turn.mp4'
  def ease(t,a,b):
   u=np.clip((t-a)/(b-a),0,1);return u**3*(10-15*u+6*u*u)
  enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','600x800','-r','48','-i','-','-c:v','libx264','-crf','16','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart','-metadata','comment=View-dependent portrait textures on a fitted surface. Base scan by Lee Perry-Smith / Infinite-Realities.',str(out)],stdin=subprocess.PIPE)
  for i in range(288):
   t=i/48;v=-ease(t,.35,1.43)+2*ease(t,1.86,3.96)-ease(t,4.42,5.60)
   enc.stdin.write(heads[1 if v>=0 else -1].frame(abs(v))[12:812,60:660].tobytes())
  enc.stdin.close();assert enc.wait()==0
