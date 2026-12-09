// Pixel coordinates in the source portrait remain fixed on a gently curved surface.
// Rotation is applied to the surface. Eye animation changes only its texture coordinates.
class PortraitRenderer {
  constructor(canvas) {
    this.canvas = canvas
    const gl = canvas.getContext('webgl', {alpha:false, antialias:false, preserveDrawingBuffer:true})
    if (!gl) throw Error('This browser needs WebGL enabled to render the portrait.')
    this.gl = gl
    const vertex = `
      precision highp float;
      attribute vec2 grid;
      uniform vec2 frame, center, eyesMid, angle;
      uniform float span;
      varying vec2 photo;
      void main() {
        vec2 p = center + (grid - 0.5) * frame * 1.16;
        vec2 q = (p - eyesMid) / span;
        // A smooth cap forms the cranium, with localized relief for the muzzle and nose.
        float radius = length((q - vec2(0.,-.13)) / vec2(1.46,2.02));
        float head = 1. - smoothstep(.88,1.35,radius);
        float depth = .31 + .40 * exp(-dot(q,q)*.42);
        vec2 nose = (q - vec2(0.,.53)) / vec2(.28,.64);
        depth += .34 * exp(-dot(nose,nose));
        vec3 v = vec3(q.x,q.y-.3,depth);
        float cy=cos(angle.x), sy=sin(angle.x), cp=cos(angle.y), sp=sin(angle.y);
        float z = cy*v.z - sy*v.x;
        vec2 turned = vec2(cy*v.x + sy*v.z, cp*v.y + sp*z);
        vec2 outPos = p + (turned-v.xy) * head * span;
        vec2 clip = (outPos - center) / frame * 2.;
        gl_Position = vec4(clip.x,-clip.y,0.,1.);
        photo = p;
      }`
    const fragment = `
      precision highp float;
      uniform sampler2D picture;
      uniform vec2 size, gaze;
      uniform vec4 eyeA,eyeB;
      uniform vec2 pivotA,pivotB;
      uniform float blink;
      varying vec2 photo;
      vec2 deformEye(vec2 p,vec4 corners,vec2 pivot) {
        vec2 axis=normalize(corners.zw-corners.xy);
        vec2 down=vec2(-axis.y,axis.x);
        float width=length(corners.zw-corners.xy);
        float x=dot(p-corners.xy,axis)/width;
        if(x<=0. || x>=1.) return p;
        float a=dot(pivot-corners.xy,axis)/width;
        float eyeArch=pow(max(0.,sin(x*3.14159)),.76);
        float y=dot(p-corners.xy,down)/width;
        float yc=dot(pivot-corners.xy,down)/width * eyeArch;
        float top=yc-.119*eyeArch, bot=yc+.132*eyeArch;
        // The upper and lower lids meet along a curved seam. Sample their original skin.
        float seam=yc+.070*eyeArch;
        float topNow=mix(top,seam,blink), botNow=mix(bot,seam,blink);
        float pad=.23*eyeArch;
        float srcY=y;
        if(y<topNow) {
          srcY=y-(topNow-top)*smoothstep(top-pad,topNow,y);
        } else if(y>botNow) {
          srcY=y+(bot-botNow)*(1.-smoothstep(botNow,bot+pad,y));
        } else {
          srcY=mix(top,bot,clamp((y-topNow)/max(.00001,botNow-topNow),0.,1.));
        }
        float srcX=x;
        if(y>=topNow && y<=botNow) {
          float rim=smoothstep(0.,.037,min(srcY-top,bot-srcY));
          // Keep both corners fixed while translating the photographed iris between them.
          float moved=clamp(a+gaze.x*.118,.20,.80);
          float lookup=x<moved ? x*a/moved : a+(x-moved)*(1.-a)/(1.-moved);
          srcX=mix(x,lookup,rim);
          srcY-=gaze.y*.034*eyeArch*rim;
        }
        return corners.xy+(axis*srcX+down*srcY)*width;
      }
      void main(){
        vec2 p=deformEye(photo,eyeA,pivotA);
        p=deformEye(p,eyeB,pivotB);
        // Continue the edge of the studio backdrop beyond the source crop.
        float outside=max(-p.x,p.x-size.x);
        if(outside<=0.) {
          gl_FragColor=texture2D(picture,p/size);
        } else {
          float edge=p.x<0. ? 0. : size.x;
          float signIn=p.x<0. ? 1. : -1.;
          float band=min(outside*.24,size.x*.06);
          vec4 color=vec4(0.);
          for(int i=0;i<12;i++){
            float k=(float(i)+.5)/12.;
            vec2 samplePos=vec2(edge+signIn*k*band,p.y-outside*.85+(k-.5)*band);
            color+=texture2D(picture,clamp(samplePos/size,vec2(.0001),vec2(.9999)));
          }
          gl_FragColor=color/12.;
        }
      }`
    const program = gl.createProgram()
    for (const [kind,source] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]) {
      const shader=gl.createShader(kind)
      gl.shaderSource(shader,source)
      gl.compileShader(shader)
      if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader))
      gl.attachShader(program,shader)
    }
    gl.linkProgram(program)
    if(!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program))
    gl.useProgram(program)
    this.uniforms=Object.fromEntries('frame center eyesMid angle span size gaze eyeA eyeB pivotA pivotB blink'.split(' ').map(k=>[k,gl.getUniformLocation(program,k)]))
    const vertices=[], n=96, rows=68
    for(let y=0;y<rows;y++) {
      if(y) vertices.push(0,y/rows)
      for(let x=0;x<=n;x++) vertices.push(x/n,y/rows,x/n,(y+1)/rows)
      if(y<rows-1) vertices.push(1,(y+1)/rows)
    }
    const buffer=gl.createBuffer()
    gl.bindBuffer(gl.ARRAY_BUFFER,buffer)
    gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(vertices),gl.STATIC_DRAW)
    const pos=gl.getAttribLocation(program,'grid')
    gl.enableVertexAttribArray(pos)
    gl.vertexAttribPointer(pos,2,gl.FLOAT,false,0,0)
    this.count=vertices.length/2
    this.texture=gl.createTexture()
    gl.bindTexture(gl.TEXTURE_2D,this.texture)
    for(const dir of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D,dir,gl.CLAMP_TO_EDGE)
    for(const filter of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D,filter,gl.LINEAR)
  }
  setPortrait(img,points) {
    const gl=this.gl,u=this.uniforms
    const [a,b,c,d,e,f]=points
    const width=img.naturalWidth, height=img.naturalHeight
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGB,gl.RGB,gl.UNSIGNED_BYTE,img)
    gl.uniform2f(u.size,width,height)
    gl.uniform4f(u.eyeA,...a,...c)
    gl.uniform4f(u.eyeB,...d,...f)
    gl.uniform2f(u.pivotA,...b)
    gl.uniform2f(u.pivotB,...e)
    const span=Math.hypot(b[0]-e[0],b[1]-e[1])
    const mid=[(b[0]+e[0])/2,(b[1]+e[1])/2]
    gl.uniform1f(u.span,span); gl.uniform2f(u.eyesMid,...mid)
    this.viewHeight=Math.min(height,span*6.15)
    this.center=[mid[0],Math.max(this.viewHeight/2,Math.min(height-this.viewHeight/2,mid[1]+span*.68))]
  }
  draw(pose) {
    if(!this.center) return
    const c=this.canvas, gl=this.gl, u=this.uniforms
    const ratio=Math.min(1.6,devicePixelRatio||1)
    const w=Math.max(2,Math.round(c.clientWidth*ratio/2)*2), h=Math.max(2,Math.round(c.clientHeight*ratio/2)*2)
    if(c.width!==w || c.height!==h){c.width=w;c.height=h}
    gl.viewport(0,0,w,h)
    gl.uniform2f(u.frame,this.viewHeight*w/h,this.viewHeight)
    gl.uniform2f(u.center,...this.center)
    gl.uniform2f(u.angle,pose.yaw*Math.PI/180,pose.pitch*Math.PI/180)
    // Target is in camera space. Subtract head orientation to retain fixation.
    const limit=x=>Math.max(-1,Math.min(1,x))
    gl.uniform2f(u.gaze,limit((pose.gx-pose.yaw)/28),limit((pose.gy-pose.pitch)/18))
    gl.uniform1f(u.blink,pose.blink)
    gl.drawArrays(gl.TRIANGLE_STRIP,0,this.count)
  }
}
