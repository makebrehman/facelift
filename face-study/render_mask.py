"""Render a GLB from its embedded geometry and texture, without source photographs."""
from pathlib import Path
import cv2,numpy as np,ctypes,subprocess,struct,json,sys
glb=Path(sys.argv[1]).read_bytes();size=struct.unpack_from('<I',glb,12)[0];doc=json.loads(glb[20:20+size]);blob=memoryview(glb)[28+size:]
def view(i):
 v=doc['bufferViews'][i];k=v['byteOffset'];return blob[k:k+v['byteLength']]
def data(i):
 a=doc['accessors'][i];return np.frombuffer(view(a['bufferView']),'<f4' if a['componentType']==5126 else '<u4').reshape(a['count'],-1)
p=doc['meshes'][0]['primitives'][0];attrs=p['attributes'];xyz=data(attrs['POSITION'])/.0004;uv=data(attrs['TEXCOORD_0']);weight=data(attrs['_TURN']).ravel();tri=data(p['indices']).reshape(-1,3)
atlas=cv2.imdecode(np.frombuffer(view(doc['images'][0]['bufferView']),np.uint8),1);uv=np.ascontiguousarray(uv*[atlas.shape[1],atlas.shape[0]]-.5,'f')
lib=ctypes.CDLL(str(Path(__file__).with_name('raster.so')));ptr=ctypes.c_void_p;ci=ctypes.c_int;lib.raster.argtypes=[ci,ci,ci,ptr,ptr,ci,ptr,ci,ptr,ptr]
W,H=600,800
def frame(t):
 def ease(a,b):
  u=np.clip((t-a)/(b-a),0,1);return u**3*(10-15*u+6*u*u)
 angle=np.deg2rad(-23*ease(.25,1.55)+46*ease(1.85,4.15)-23*ease(4.45,5.75))*weight
 c,s=np.cos(angle),np.sin(angle);x,y,z=xyz.T
 proj=np.ascontiguousarray(np.column_stack((305+x*c+z*s,468-y,z*c-x*s)),'f')
 m=np.zeros((H,W,2),'f');d=np.full((H,W),-1e8,'f')
 lib.raster(W,H,len(x),proj.ctypes.data,tri.ctypes.data,len(tri),uv.ctypes.data,2,m.ctypes.data,d.ctypes.data)
 pic=cv2.remap(atlas,m,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE);pic[d<-1e7]=[190,185,179]
 return pic
enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','600x800','-r','48','-i','-','-c:v','libx264','-crf','16','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',sys.argv[2]],stdin=subprocess.PIPE)
for i in range(288):enc.stdin.write(frame(i/48).tobytes())
enc.stdin.close();assert enc.wait()==0
