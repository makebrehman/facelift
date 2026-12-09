from fixed_atlas import Bust,AW,AH,OUT,pivot
import struct,json,cv2,numpy as np
def stitch(a,b,w):
 # Narrow transition for pores and outlines. Broad transition for illumination.
 coarseA=cv2.GaussianBlur(a,(0,0),9)
 coarseB=cv2.GaussianBlur(b,(0,0),9)
 fine=np.clip((w-.46)/.08,0,1)[...,None]
 return a+(coarseB-coarseA)*w[...,None]+((b-coarseB)-(a-coarseA))*fine
b=Bust();b.prepare();b.bake(stitch,save=False)
buf=bytearray();views=[];access=[]
def block(data):
 buf.extend(bytes((-len(buf))%4));views.append(dict(buffer=0,byteOffset=len(buf),byteLength=len(data)));buf.extend(data);return len(views)-1
def field(a,kind,typ):
 a=np.ascontiguousarray(a);access.append(dict(bufferView=block(a.tobytes()),type=kind,componentType=typ,count=len(a),min=a.min(axis=0).reshape(-1).tolist(),max=a.max(axis=0).reshape(-1).tolist()));return len(access)-1
pos=field(((b.xyz.reshape(-1,3)-pivot)*[.0004,-.0004,.0004]).astype('<f4'),'VEC3',5126)
uv=field(((b.uv+.5)/[AW,AH]).astype('<f4'),'VEC2',5126)
turn=field(b.neck.flatten().astype('<f4'),'SCALAR',5126)
idx=field(b.tri[:,::-1].flatten().astype('<u4'),'SCALAR',5125)
tex=block(cv2.imencode('.png',b.atlas)[1].tobytes())
doc=dict(asset=dict(version='2.0',copyright='Base head scan: Lee Perry-Smith / Infinite-Realities'),extensionsUsed=['KHR_materials_unlit'],scene=0,scenes=[dict(nodes=[0])],nodes=[dict(mesh=0,name='Portrait mask')],meshes=[dict(primitives=[dict(attributes=dict(POSITION=pos,TEXCOORD_0=uv,_TURN=turn),indices=idx,material=0)])],materials=[dict(doubleSided=True,pbrMetallicRoughness=dict(baseColorTexture=dict(index=0),metallicFactor=0),extensions={'KHR_materials_unlit':{}})],images=[dict(bufferView=tex,mimeType='image/png')],textures=[dict(source=0)],accessors=access,bufferViews=views,buffers=[dict(byteLength=len(buf))])
j=json.dumps(doc).encode();j+=b' '*((-len(j))%4);buf.extend(bytes((-len(buf))%4));(OUT/'Portrait-mask.glb').write_bytes(struct.pack('<4sII',b'glTF',2,28+len(j)+len(buf))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
