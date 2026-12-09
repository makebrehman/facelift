from pathlib import Path
import numpy as np,cv2,ctypes,struct,json,sys,subprocess
root=Path(__file__).parent
src=Path(sys.argv[1]).read_bytes();k=struct.unpack_from('<I',src,12)[0];doc=json.loads(src[20:20+k]);buf=memoryview(src)[28+k:]
def block(i):
 v=doc['bufferViews'][i];j=v.get('byteOffset',0);return buf[j:j+v['byteLength']]
def arr(i):
 a=doc['accessors'][i];return np.frombuffer(block(a['bufferView']),{5123:'<u2',5126:'<f4'}[a['componentType']]).reshape(a['count'],-1)
primitive=doc['meshes'][0]['primitives'][0];attrs=primitive['attributes']
xyz=arr(attrs['POSITION'])/.0004;normals=arr(attrs['NORMAL']);weights=arr(attrs['WEIGHTS_0'])[:,1];indices=np.ascontiguousarray(arr(primitive['indices']).reshape(-1,3),'i')
tex=cv2.imdecode(np.frombuffer(block(doc['images'][0]['bufferView']),np.uint8),1);uv=arr(attrs['TEXCOORD_0'])*[tex.shape[1]-1,tex.shape[0]-1]
anim=doc['animations'][0]['samplers'][0];times=arr(anim['input']).ravel();quats=arr(anim['output']);angles=2*np.arctan2(quats[:,1],quats[:,3])
fn=ctypes.CDLL(str(root/'raster.so')).raster
I=ctypes.c_int;P=ctypes.c_void_p
fn.argtypes=[I,I,I,P,P,I,P,I,P,P];W,H=600,800
def frame(t):
 angle=np.interp(t,times,angles);c,s=np.cos(angle),np.sin(angle)
 def deform(v):
  x,y,z=v.T
  return v+weights[:,None]*(np.column_stack([c*x+s*z,y,c*z-s*x])-v)
 p=deform(xyz);n=deform(normals)
 pr=np.ascontiguousarray(np.column_stack((305+p[:,0],468-p[:,1],p[:,2])),'f')
 attr=np.ascontiguousarray(np.column_stack((uv,n)),'f')
 m=np.zeros((H,W,5),'f');d=np.full((H,W),-1e8,'f')
 fn(W,H,len(p),pr.ctypes.data,indices.ctypes.data,len(indices),attr.ctypes.data,5,m.ctypes.data,d.ctypes.data)
 normal=m[:,:,2:];normal/=np.maximum(np.linalg.norm(normal,axis=2,keepdims=True),.001)
 illum=.87+.17*np.maximum(0,normal@[-.38,.44,.81])
 col=cv2.remap(tex,np.ascontiguousarray(m[:,:,:2]),None,cv2.INTER_CUBIC)
 result=np.uint8(np.clip(col*illum[...,None],0,255));result[d<-1e7]=[190,185,179]
 return result
if len(sys.argv)==2:cv2.imwrite('/tmp/double-poses.jpg',np.hstack([cv2.resize(frame(t),(225,300)) for t in [1.7,0,4.3]]))
else:
 enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','600x800','-r','36','-i','-','-c:v','libx264','-crf','15','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',sys.argv[2]],stdin=subprocess.PIPE)
 for i in range(216):enc.stdin.write(frame(i/36).tobytes())
 enc.stdin.close();assert enc.wait()==0
