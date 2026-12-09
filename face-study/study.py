from pathlib import Path
import ctypes,struct,json,sys,subprocess
import numpy as np
import cv2
from scipy.interpolate import RBFInterpolator
import mediapipe as mp
D=Path(__file__).resolve().parent
photo=cv2.imread(str(D.parent/'face-studio/public/portrait.jpg'))
target=np.load(D/'points.npy')[:468]
def read_model():
 raw=(D/'head.glb').read_bytes()
 length=struct.unpack_from('<I',raw,12)[0]
 model=json.loads(raw[20:20+length]);binary=memoryview(raw)[28+length:]
 def acc(i):
  a=model['accessors'][i];v=model['bufferViews'][a['bufferView']]
  data=np.frombuffer(binary,dtype={5123:'<u2',5126:'<f4'}[a['componentType']],offset=v.get('byteOffset',0)+a.get('byteOffset',0),count=a['count']*{'VEC3':3,'VEC2':2,'SCALAR':1}[a['type']]);return data.reshape(a['count'],-1)
 return acc(1).copy(),acc(0).reshape(-1,3).astype('i'),acc(3)
V,F,U=read_model()
f32=lambda x:np.ascontiguousarray(x,dtype=np.float32)
lib=ctypes.CDLL(str(D/'raster.so')); ci=ctypes.c_int;ptr=ctypes.c_void_p
lib.raster.argtypes=[ci,ci,ci,ptr,ptr,ci,ptr,ci,ptr,ptr]
def raster(xyz,attributes,w,h):
 xyz=f32(xyz);attributes=f32(attributes);nc=attributes.shape[1];a=np.zeros((h,w,nc),'f');depth=np.full((h,w),-1e8,'f')
 lib.raster(w,h,len(xyz),xyz.ctypes.data,F.ctypes.data,len(F),attributes.ctypes.data,nc,a.ctypes.data,depth.ctypes.data)
 return a,depth
def template_face():
 verts=V*np.array([100,-100,100])+[450,418,0]
 uv,depth=raster(verts,U,900,850)
 scan=cv2.imread(str(D/'scan.jpg'))
 img=cv2.remap(scan,uv[:,:,0]*(scan.shape[1]-1),(1-uv[:,:,1])*(scan.shape[0]-1),cv2.INTER_LINEAR)
 img[depth<-1e7]=160
 cv2.imwrite(str(D/'template-front.jpg'),img)
 with mp.solutions.face_mesh.FaceMesh(static_image_mode=True,refine_landmarks=True,max_num_faces=1) as estimator:
  lm=estimator.process(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)).multi_face_landmarks[0].landmark
 landmarks=np.array([[i.x*900,i.y*850] for i in lm[:468]])
 xy=landmarks.round().astype(int); z=depth[xy[:,1],xy[:,0]]
 print('hits:',(z>-1e7).sum(),flush=True)
 # Fit the full scanned head from corresponding front-view facial features.
 # Exclude silhouettes whose depth sampling can intersect the rear surface.
 valid=z>-100
 src=np.column_stack((landmarks,z))[valid];dst=target[valid]
 scale=np.linalg.lstsq(np.c_[src[:,:2],np.ones(len(src))],dst[:,:2],rcond=None)[0]
 sz=np.mean([scale[0,0],scale[1,1]])
 tz=np.median(dst[:,2]-sz*src[:,2])
 def base(s):return np.column_stack((np.c_[s[:,:2],np.ones(len(s))]@scale,s[:,2]*sz+tz))
 # Keep remote areas close to the original skull proportions.
 anchors=np.array([[x,y,z] for x in [160,450,740] for y in [35,400,800] for z in [-300,-130]])
 obs=np.vstack((src,anchors));res=np.vstack((dst-base(src),np.zeros((len(anchors),3))))
 spline=RBFInterpolator(obs/150,res,kernel='thin_plate_spline',smoothing=.085)
 residual=spline(verts/150)
 # A single view constrains projected features more reliably than depth.
 # Preserve fine scan relief around the nose and lips.
 residual[:,2]*=.50
 out=base(verts)+residual
 np.save(D/'fit.npy',out)
if __name__=='__main__' and 'fit' in sys.argv:template_face()

# Each pose is an evaluated 3D vertex array. Rest-pose image coordinates are permanent UVs.
def displacement(rest):
 x,y,z=rest.T
 # The lift peaks at the brow and tapers smoothly through the forehead and temple.
 def brow(cx,cy,width):
  arch=cy+.0014*(x-cx)**2
  field=np.exp(-.5*((x-cx)/width)**2-.5*((y-arch)/29)**2)
  fade=np.clip((431-y)/17,0,1);fade=fade**2*(3-2*fade)
  depth=np.clip((z+50)/50,0,1)
  return field*fade*depth
 a=brow(373,387,39);b=brow(568,383,40)
 return np.array([-2.1*a+.9*b,-16*a-5*b,4.2*a+1.8*b]).T
def s_curve(t,lo,hi):
 u=np.clip((t-lo)/(hi-lo),0,1)
 return u**3*(10-15*u+6*u*u)
def amount(t):
 return s_curve(t,.48,1.09)-.17*s_curve(t,1.09,1.48)-.83*s_curve(t,2.26,3.14)
def smoothnormals(verts):
 tri=verts[F]
 normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
 result=np.zeros_like(verts)
 for k in range(3):np.add.at(result,F[:,k],normals)
 # Screen coordinates have downward-positive Y.
 return -result/np.maximum(np.linalg.norm(result,axis=1)[:,None],1e-6)
def make_frames():
 rest=np.load(D/'fit.npy')
 disp=displacement(rest)
 # Larger left frame uses exactly the same source crop for the static scene and the UV projection.
 w,h=660,760;scale=.78;center=np.array([470,476])
 grid=np.indices((h,w),dtype='f')[::-1].transpose((1,2,0))
 cam=np.array([w/2,h/2]);srcGrid=f32((grid-cam)/scale+center)
 plate=cv2.remap(photo,srcGrid,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
 xy=f32(rest[:,:2]);theta=np.deg2rad(28);rot=np.array([[np.cos(theta),0,np.sin(theta)],[0,1,0],[-np.sin(theta),0,np.cos(theta)]])
 rw=540;rh=h
 y,x=np.mgrid[:rh,:rw];bg=np.uint8(39-10*np.minimum(1,np.hypot((x-rw*.5)/400,(y-rh*.4)/600)))
 background=np.stack([bg+5,bg+2,bg],axis=-1)
 def frame(t):
  verts=rest+disp*amount(t)
  projected=verts.copy();projected[:,:2]=(verts[:,:2]-center)*scale+cam
  mapped,depth=raster(projected,xy,w,h)
  valid=depth>-1e7
  # A static background and the mapped face meet exactly in the same camera projection.
  mapped[~valid]=srcGrid[~valid]
  front=cv2.remap(photo,mapped,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
  model=(verts-[474,484,-65])@rot.T
  model[:,:2]=model[:,:2]*.66+[rw*.5,rh*.48]
  normal,cz=raster(model,smoothnormals(verts)@rot.T,rw,rh)
  normal/=np.maximum(np.linalg.norm(normal,axis=2,keepdims=True),.0001)
  direct=np.clip(normal@np.array([-.47,-.57,.67]),0,1)
  fill=np.clip(normal@np.array([.8,-.3,.25]),0,1)
  shine=np.maximum(0,normal@np.array([-.26,-.32,.91]))**20
  light=(.36+.65*direct+.13*fill+.11*shine)[...,None]
  clay=np.where((cz>-1e7)[...,None],np.clip(light*np.array([170,185,198]),0,255).astype('uint8'),background)
  combined=np.concatenate([front,clay],axis=1)
  footer=np.full((60,w+rw,3),[35,31,29],dtype='uint8')
  for label,pos in [('Photograph on fitted mesh',24),('Same geometry  /  28-degree view',w+22)]:
   cv2.putText(footer,label,(pos,36),cv2.FONT_HERSHEY_SIMPLEX,.61,(232,232,232),1,cv2.LINE_AA)
  return np.concatenate([combined,footer],axis=0)
 return frame
if __name__=='__main__' and ('still' in sys.argv or 'video' in sys.argv):
 frame=make_frames()
 if 'still' in sys.argv:
  cv2.imwrite('/tmp/mesh-test.jpg',frame(1.13))
 if 'video' in sys.argv:
  path=D.parent/'shared/Face-mesh-study.mp4'
  enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1200x820','-r','60','-i','-','-c:v','libx264','-crf','16','-preset','fast','-pix_fmt','yuv420p','-metadata','comment=Base head scan by Lee Perry-Smith / Infinite-Realities, via three.js. Frontal portrait projection and direct mesh animation.', '-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
  for i in range(216):enc.stdin.write(frame(i/60).tobytes())
  enc.stdin.close();assert enc.wait()==0
