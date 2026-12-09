"""Join the scalp, scanned face and neck along one opaque silhouette per scanline."""
from earstudy import *
from scipy.ndimage import gaussian_filter1d
class Portrait:
 def __init__(self):
  self.p=match_ears(rest);self.skin=bake_head(self.p)
  self.b=Bust();self.b.prepare()
  # Give each high-frequency curl one reference in the overlap. Mix only its
  # broad brightness across the wider area to keep the strand pattern clear.
  def curl_stitch(base,source,w):
   low=cv2.GaussianBlur(source-base,(0,0),6)
   fine=smooth((w-.43)/.14)
   return base+low*w[...,None]+(source-base-low)*fine[...,None]
  self.b.bake(curl_stitch,save=False)
  hair=self.b.atlas
  b,g,r=cv2.split(hair.astype('f'))
  yy=np.linspace(self.b.top,YMAX,AH)[:,None]
  stray=((b>r+2)&(g>r-1)&(b>83)&(yy<180)).astype('uint8')
  self.b.atlas=cv2.inpaint(hair,stray,3,cv2.INPAINT_TELEA)
  self.uv=f32(U*[2047,-2047]+[0,2047])
  self.weight=smooth((675-self.p[:,1])/115)
  self.X,self.Y=np.meshgrid(np.arange(W,dtype='f'),np.arange(H,dtype='f'))
 @staticmethod
 def edges(depth):
  valid=depth>-1e7
  lo=np.argmax(valid,axis=1);hi=W-1-np.argmax(valid[:,::-1],axis=1)
  good=np.flatnonzero(valid.any(1));rows=np.arange(H)
  return np.interp(rows,good,lo[good]),np.interp(rows,good,hi[good])
 def frame(self,a):
  b=self.b;x,y=self.X,self.Y
  um,d=raster_any(rot(self.p,a*self.weight),F,self.uv,W,H)
  vm,e=mesh_raster(rot(b.xyz,a*b.neck).reshape(-1,3),b.tri,b.uv)
  scanCol=sample(self.skin,um);shellCol=sample(b.atlas,vm)
  L,R=self.edges(d);l,r=self.edges(e)
  row=np.arange(H)
  # One outside contour. Let the detailed scan own the ears, the cap own the
  # curls, and the bust own the neck. Nothing translucent over the wall.
  ear=smooth((row-264)/55)*(1-smooth((row-425)/107))
  left=l+(L-l)*ear;right=r+(R-r)*ear
  left=gaussian_filter1d(left,1.45);right=gaussian_filter1d(right,1.45)
  # Remap only a narrow strip near each outline. The eye and mouth coordinates
  # stay in the original camera projection.
  kL=np.exp(-np.maximum(0,x-left[:,None])**2/(2*39**2))
  kR=np.exp(-np.maximum(0,right[:,None]-x)**2/(2*39**2))
  def conform(rgb,lo,hi):
   src=x+kL*(lo-left)[:,None]+kR*(hi-right)[:,None]
   src=np.clip(src,lo[:,None]+1,hi[:,None]-1)
   return remap(rgb,src,y)
  skin=conform(scanCol,L,R).astype('f');outer=conform(shellCol,l,r).astype('f')
  side=np.maximum(kL,kR)
  # The outer shell supplies the complete hairline including the skin immediately
  # below it. The material transition takes place on the forehead and temple.
  top=195+95*side
  bottom=548-84*side
  use=smooth((y-top)/33)*(1-smooth((y-bottom)/80))
  # Honor the exact contour source in the outermost strip.
  # Keep the entire jaw and neck on the same continuous surface. Use the
  # anatomically scanned ear across its projected footprint and sideburn.
  temple=np.maximum(np.exp(-np.maximum(0,x-left[:,None])**2/(2*68**2)),
                    np.exp(-np.maximum(0,right[:,None]-x)**2/(2*68**2)))
  edge_distance=np.minimum(x-left[:,None],right[:,None]-x)
  lateral=1-smooth((edge_distance-67)/44)
  w=(lateral*smooth((y-(193+74*side))/34)*(1-smooth((y-435)/69)))[:,:,None]
  rgb=outer+w*(skin-outer)
  coverage=np.clip(np.minimum(x-left[:,None]+.5,right[:,None]-x+.5),0,1)
  coverage*=smooth((y-b.top+1)/1.5)
  return np.uint8(np.clip(rgb*coverage[:,:,None]+b.bg*(1-coverage[:,:,None]),0,255)+.5)[12:812,60:660]
if __name__=='__main__':
 portrait=Portrait()
 for i,a in enumerate([-27,0,28]):cv2.imwrite('/tmp/new-side%d.jpg'%i,portrait.frame(a))
 if 'video' in sys.argv:
  path=OUT/'Portrait-refined-turn.mp4'
  cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','600x800','-r','48','-i','-','-c:v','libx264','-crf','15','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart','-metadata','comment=Fitted Lee Perry-Smith / Infinite-Realities scan and fixed photographic materials.',str(path)]
  enc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
  for i in range(288):
   t=i/48;a=-27*smooth((t-.25)/1.3)+55*smooth((t-1.85)/2.15)-28*smooth((t-4.4)/1.35)
   enc.stdin.write(portrait.frame(a).tobytes())
  enc.stdin.close();assert enc.wait()==0
