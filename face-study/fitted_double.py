"""Fit a scan prior jointly to three calibrated views; export a portable skinned head."""
from earstudy import *
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
import json, struct
def fit():
 p=match_ears(rest)
 _,depth=raster(p,p[:,:2],W,H)
 xy=fp[:468,:2];ij=np.rint(xy).astype(int);z=depth[ij[:,1],ij[:,0]]
 valid=z>-1e6
 anchors=np.column_stack((xy,z))[valid]
 proj=[(0,xy[valid])]+[(a,points[:468,:2][valid]) for a,_,points in cams]
 A=[];errors=[]
 for a,ob in proj:
  rad=np.deg2rad(a)
  A.extend([[np.cos(rad),0,np.sin(rad)],[0,1,0]])
  errors.extend((ob-rot(anchors,a)[:,:2]).T)
 A=np.array(A);e=np.asarray(errors)
 delta=np.linalg.solve(A.T@A+np.diag([.45,.55,.8]),A.T@e).T
 # Regularized offsets are shared by every camera and decay away from the face.
 guards=np.array([[x,y,z] for x in (145,365,585) for y in (60,370,685) for z in (-350,-170)])
 control=np.vstack((anchors,guards))
 spline=RBFInterpolator(control/115,np.vstack((delta,np.zeros_like(guards))),smoothing=.048)
 p+=spline(p/115)
 # Sculpt the scalp and outer head to the measured silhouettes of all three views.
 p[:,1]-=40*smooth((260-p[:,1])/180)
 for _ in range(6):
  correction=np.zeros_like(p)
  for angle,image in [(0,front)]+[(a,i) for a,i,_ in cams]:
   proj=rot(p,angle)
   _,d=raster(proj,p[:,:2],W,H)
   inside=d>-1e7
   left=np.argmax(inside,1);right=W-1-np.argmax(inside[:,::-1],1)
   l,r,_=edge_curves(image)
   ys=np.clip(proj[:,1].astype(int),0,H-1);x=proj[:,0]
   dl=gaussian_filter1d(np.clip(l-left,-28,28),5);dr=gaussian_filter1d(np.clip(r-right,-28,28),5)
   dx=dl[ys]*np.exp(-((x-left[ys])/53)**2)+dr[ys]*np.exp(-((x-right[ys])/53)**2)
   # Preserve the folds of the scan's ears and the center of the face.
   dx*=.21*(1-.7*np.exp(-((ys-365)/63)**4))*smooth((930-ys)/120)
   correction[:,0]+=np.cos(np.deg2rad(angle))*dx
   correction[:,2]+=np.sin(np.deg2rad(angle))*dx
  p+=correction
 return p
def bake(p):
 N=1536;uvxy=np.column_stack([U[:,0]*(N-1),(1-U[:,1])*(N-1),np.zeros(len(U))])
 world,valid=raster_any(uvxy,F,p,N,N); n,_=raster_any(uvxy,F,smoothnormals(p),N,N)
 n/=np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-6)
 x,y,z=np.moveaxis(world,-1,0)
 # Prior only for unobserved areas. No eyes/ears projected onto the rear scalp.
 nat=cv2.resize(scan,(N,N)).astype('f')
 patch=front[63:137,302:412];ix,iy=np.meshgrid(np.arange(N),np.arange(N))
 hair=patch[np.abs((iy%146)-73),np.abs((ix%218)-109)].astype('f')
 back=smooth((440-y)/45)[...,None];prior=nat*(1-back)+hair*back
 prior=np.where((y>635)[...,None],np.array([25,25,25],'f'),prior)
 cols=[];scores=[]
 for angle,img in [(0,front)]+[(a,i) for a,i,_ in cams]:
  q=rot(world,angle); projected=rot(p,angle)
  _,dep=raster(projected,p[:,:2],W,H)
  uv=f32(q[:,:,:2]);zd=sample(dep,uv)
  facing=n[:,:,2]*np.cos(np.deg2rad(angle))-n[:,:,0]*np.sin(np.deg2rad(angle))
  visible=np.exp(-np.maximum(0,zd-q[:,:,2]-2)**2/85)*np.clip(facing,0,1)
  lateral=smooth((abs(x-365)-91)/68)
  pref=(1.7-.95*lateral) if angle==0 else (.12+1.4*lateral*smooth((-(x-365)*np.sign(angle)+10)/80))
  scores.append(visible*pref)
  col=sample(subject_colors(img),uv).astype('f')
  if angle:
   mid=(y>346)&(y<425)&(abs(x-365)>85)&(abs(x-365)<125)&(visible>.55)&(valid>-1e7)
   if mid.any():col+=np.clip(np.median((cols[0]-col)[mid],axis=0),-15,15)
  cols.append(col)
 scores=np.stack(scores);confidence=scores.max(0)
 w=scores**9;w/=np.maximum(w.sum(0),1e-15)
 color=sum(c*wt[...,None] for c,wt in zip(cols,w))
 # At concave eyelid, nose and jaw folds a camera can miss a texel by a
 # fraction of a pixel. Extend nearby observed colors instead of exposing
 # the unrelated skin color of the template in these holes.
 central=smooth((155-abs(x-365))/33)*smooth((z+155)/60)
 neck=smooth((y-496)/65)*smooth((z+289)/55)
 use_front=np.maximum(central,neck)*smooth((y-170)/48)
 color=color*(1-use_front[...,None])+cols[0]*use_front[...,None]
 confidence=np.maximum(confidence,use_front)
 # Remove a conservative estimate of frontal studio shading from the color map.
 illumination=np.clip(.87+.17*np.maximum(0,n@[-.38,-.44,.81]),.85,1.06)
 blend=smooth(confidence/.19)[...,None]
 tex=np.uint8(np.clip((color*blend+prior*(1-blend))/illumination[...,None],0,255))
 pad=distance_transform_edt(valid<-1e7,return_distances=False,return_indices=True)
 return tex[tuple(pad)]
# glTF uses two joints, one for the stationary body and one rotating about the neck.
def save(p,tex):
 buf=bytearray();views=[];acc=[]
 def block(raw):
  buf.extend(bytes((-len(buf))%4));views.append(dict(buffer=0,byteOffset=len(buf),byteLength=len(raw)));buf.extend(raw);return len(views)-1
 def attr(data,kind,code,dtype):
  a=np.ascontiguousarray(data,dtype=dtype)
  acc.append(dict(bufferView=block(a.tobytes()),count=len(a),componentType=code,type=kind))
  if kind!='MAT4':acc[-1].update(min=a.reshape(len(a),-1).min(0).tolist(),max=a.reshape(len(a),-1).max(0).tolist())
  return len(acc)-1
 xyz=(p-pivot)*[.0004,-.0004,.0004];pos=attr(xyz,'VEC3',5126,'<f4')
 norm=attr(smoothnormals(p)*[1,-1,1],'VEC3',5126,'<f4');uv=attr(np.column_stack([U[:,0],1-U[:,1]]),'VEC2',5126,'<f4')
 ix=attr(F.flatten(),'SCALAR',5123,'<u2')
 w=smooth((672-p[:,1])/(672-(526+58*smooth((p[:,2]+150)/145))))
 weights=attr(np.column_stack((1-w,w,0*w,0*w)),'VEC4',5126,'<f4')
 joints=attr(np.tile([0,1,0,0],(len(w),1)),'VEC4',5121,'u1')
 inv=attr(np.repeat(np.eye(4)[None],2,0),'MAT4',5126,'<f4')
 times=np.linspace(0,6,145)
 a=np.deg2rad(-27*smooth((times-.25)/1.3)+54*smooth((times-1.85)/2.15)-27*smooth((times-4.4)/1.35))
 t=attr(times,'SCALAR',5126,'<f4');quat=attr(np.column_stack([0*a,np.sin(a/2),0*a,np.cos(a/2)]),'VEC4',5126,'<f4')
 # Artist-adjustable expressions on the same mesh. Each target moves the
 # surrounding forehead gradually and anchors the eyelid margin and mouth.
 targets=[]
 for center in [fp[105,0],fp[334,0]]:
  x,y,z=p.T
  arch=296+.0016*(x-center)**2
  fall=np.exp(-.5*((x-center)/33)**2-.5*((y-arch)/22)**2)*smooth((330-y)/14)*smooth((z+70)/65)
  motion=np.column_stack((np.zeros_like(x),9*fall,2.2*fall))*.0004
  targets.append(dict(POSITION=attr(motion,'VEC3',5126,'<f4')))
 image=block(cv2.imencode('.png',tex)[1].tobytes())
 doc=dict(asset=dict(version='2.0',copyright='Base scan: Lee Perry-Smith / Infinite-Realities'),scene=0,scenes=[dict(nodes=[0,1])],nodes=[dict(mesh=0,skin=0,name='Fitted portrait'),dict(name='Torso',children=[2]),dict(name='Head')],skins=[dict(joints=[1,2],inverseBindMatrices=inv,skeleton=1)],meshes=[dict(weights=[0,0],extras=dict(targetNames=['Brow lift screen left','Brow lift screen right']),primitives=[dict(attributes=dict(POSITION=pos,NORMAL=norm,TEXCOORD_0=uv,JOINTS_0=joints,WEIGHTS_0=weights),indices=ix,material=0,targets=targets)])],materials=[dict(doubleSided=True,pbrMetallicRoughness=dict(baseColorTexture=dict(index=0),metallicFactor=0,roughnessFactor=.93))],textures=[dict(source=0)],images=[dict(bufferView=image,mimeType='image/png')],animations=[dict(name='Turn at the neck',samplers=[dict(input=t,output=quat,interpolation='LINEAR')],channels=[dict(sampler=0,target=dict(node=2,path='rotation'))])],accessors=acc,bufferViews=views,buffers=[dict(byteLength=len(buf))])
 j=json.dumps(doc).encode();j+=b' '*((-len(j))%4);buf.extend(bytes((-len(buf))%4))
 path=OUT/'Fitted-digital-mask.glb';path.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(j)+len(buf))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
if __name__=='__main__':
 p=fit();save(p,bake(p))
