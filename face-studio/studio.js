'use strict'
const $=id=>document.getElementById(id)
const clamp=(v,min,max)=>Math.max(min,Math.min(max,v))
const rest=()=>({gx:0,gy:0,yaw:0,pitch:0,blink:0})
function ease(t,a,b){const x=clamp((t-a)/(b-a),0,1);return x*x*(3-2*x)}
function glance(t){
  const eye=ease(t,.45,.57)-ease(t,2.75,2.90)
  const head=ease(t,.72,1.38)-ease(t,2.94,3.62)
  return {gx:23*eye,gy:-2*eye,yaw:15*head,pitch:-1.3*head,blink:ease(t,2.65,2.73)-ease(t,2.73,2.89)}
}
let renderer, pose=rest(), t=0, playing=false, ready=false, started=0, blinkAt=null, anim=0, recorder=null
const duration=4
const message=m=>{$('notice').textContent=m}
function fill(input){input.style.setProperty('--fill',((+input.value-input.min)/(input.max-input.min)*100)+'%')}
function display(){
  if(!ready) return
  renderer.draw(pose)
  for(const id of ['yaw','pitch']){$(id).value=pose[id];$(id+'Val').textContent=pose[id].toFixed(1)+'°';fill($(id))}
  $('target').style.left=clamp(50+pose.gx*50/28,2,98)+'%'
  $('target').style.top=clamp(50+pose.gy*50/18,3,97)+'%'
  $('gazeOut').textContent=Math.round(pose.gx)+'°, '+Math.round(pose.gy)+'°'
  $('viewlabel').textContent=Math.abs(pose.yaw)<.1 && Math.abs(pose.pitch)<.1?'Front view':'Head turn'
  $('seek').value=t; fill($('seek'));$('time').textContent=t.toFixed(2)+' / 4.00 s'
  $('play').setAttribute('aria-label',playing?'Pause glance':'Play off-camera glance')
  $('playicon').innerHTML=playing?'<path d="M6 4h4v16H6zm8 0h4v16h-4z"/>':'<path d="M8 4l12 8-12 8z"/>'
}
function tick(now){
  anim=0
  if(playing){t=Math.min(duration,(now-started)/1000);pose=glance(t)}
  if(blinkAt!==null){
    const s=(now-blinkAt)/1000
    pose.blink=Math.max(playing?pose.blink:0,ease(s,0,.085)-ease(s,.1,.25))
    if(s>=.25)blinkAt=null
  }
  if(t>=duration && playing){playing=false;if(recorder?.state==='recording')recorder.stop()}
  display()
  if(playing || blinkAt!==null || recorder?.state==='recording') schedule()
}
function schedule(){if(!anim)anim=requestAnimationFrame(tick)}
function manual(){playing=false;blinkAt=null;pose.blink=0}
function stopCapture(){if(recorder?.state==='recording')recorder.stop()}
function reset(){stopCapture();manual();pose=rest();t=0;display()}
function startPlay(){if(!ready)return;if(t>=duration)t=0;blinkAt=null;started=performance.now()-t*1000;playing=true;schedule();display()}
$('play').onclick=()=>{if(playing){playing=false;stopCapture();display()}else startPlay()}
$('seek').oninput=()=>{manual();stopCapture();t=+$('seek').value;pose=glance(t);display()}
$('reset').onclick=reset
for(const id of ['yaw','pitch'])$(id).oninput=()=>{manual();pose[id]=+$(id).value;display()}
$('blink').onclick=()=>{if(ready){blinkAt=performance.now();schedule()}}
const pad=$('pad')
function aim(event){if(!ready)return;manual();const b=pad.getBoundingClientRect();pose.gx=clamp((event.clientX-b.left)/b.width*2-1,-1,1)*28;pose.gy=clamp((event.clientY-b.top)/b.height*2-1,-1,1)*18;display()}
pad.onpointerdown=e=>{pad.setPointerCapture(e.pointerId);aim(e)}
pad.onpointermove=e=>{if(pad.hasPointerCapture(e.pointerId))aim(e)}
pad.onkeydown=e=>{
  if(!['Home','ArrowLeft','ArrowRight','ArrowDown','ArrowUp'].includes(e.key))return
  e.preventDefault();manual()
  if(e.key==='Home'){pose.gx=0;pose.gy=0}
  if(e.key==='ArrowLeft')pose.gx=clamp(pose.gx-2,-28,28)
  if(e.key==='ArrowRight')pose.gx=clamp(pose.gx+2,-28,28)
  if(e.key==='ArrowDown')pose.gy=clamp(pose.gy+2,-18,18)
  if(e.key==='ArrowUp')pose.gy=clamp(pose.gy-2,-18,18)
  display()
}
function expand(value){document.querySelector('.view').classList.toggle('expanded',value);$('expand').setAttribute('aria-label',value?'Restore portrait view':'Expand portrait view');$('expand').title=$('expand').getAttribute('aria-label');display()}
$('expand').onclick=()=>expand(!document.querySelector('.view').classList.contains('expanded'))
window.addEventListener('keydown',e=>{if(e.key==='Escape')expand(false)})
new ResizeObserver(display).observe($('face'))

function setRecording(active){
  $('record').classList.toggle('recording',active);$('recText').textContent=active?'Stop take':'Record take'
  for(const id of ['source','seek','play','reset','expand'])$(id).disabled=active
}
$('record').onclick=()=>{
  if(recorder?.state==='recording'){playing=false;stopCapture();display();return}
  if(!ready)return
  let stream
  try{
    stream=$('face').captureStream(30)
    const mime=['video/webm;codecs=vp9','video/webm;codecs=vp8','video/mp4','video/webm'].find(m=>MediaRecorder.isTypeSupported(m))
    recorder=new MediaRecorder(stream,mime?{mimeType:mime}:undefined)
    const chunks=[], active=recorder
    active.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)}
    active.onstop=()=>{
      stream.getTracks().forEach(track=>track.stop());setRecording(false);recorder=null
      const blob=new Blob(chunks,{type:active.mimeType})
      if(!blob.size){message('The browser returned an empty recording. Try another browser.');return}
      if(clipUrl)URL.revokeObjectURL(clipUrl)
      clipUrl=URL.createObjectURL(blob)
      const a=document.createElement('a');a.href=clipUrl;a.download='stillform-glance.'+(active.mimeType.includes('mp4')?'mp4':'webm');a.textContent='Download recorded take'
      $('notice').replaceChildren(a);a.click()
    }
    active.onerror=()=>{message('Recording interrupted.');stopCapture()}
    t=0;pose=rest();display();active.start();setRecording(true);message('Recording the glance. Move a control to take over, then choose Stop take.');startPlay()
  }catch(err){stream?.getTracks().forEach(track=>track.stop());setRecording(false);message('Recording is unavailable in this browser. '+err.message)}
}
let clipUrl
if(!window.MediaRecorder || !$('face').captureStream){$('record').disabled=true;$('record').title='Video recording is unavailable in this browser.'}
const instructions=[
  'On the eye at the left of the image, click the left corner.',
  'Click the center of that eye’s pupil.',
  'Click the right corner of that same eye.',
  'On the eye at the right of the image, click the left corner.',
  'Click the center of that eye’s pupil.',
  'Click the right corner of that same eye.'
]
let uploadUrl,points=[],pendingPhoto
function showStep(){const i=points.length;$('prompt').textContent=instructions[i];$('step').textContent=(i+1)+' of 6';$('back').disabled=!i;$('marks').replaceChildren()
  for(const [x,y] of points){const mark=document.createElement('span');mark.className='point';mark.style.left=x/pendingPhoto.naturalWidth*100+'%';mark.style.top=y/pendingPhoto.naturalHeight*100+'%';$('marks').append(mark)}
}
async function loadImage(url){const image=new Image();image.src=url;await image.decode();return image}
$('source').onchange=async()=>{
  const file=$('source').files[0];$('source').value='';if(!file)return
  stopCapture();playing=false;display()
  try{
    uploadUrl=URL.createObjectURL(file);pendingPhoto=await loadImage(uploadUrl)
    const max=renderer.gl.getParameter(renderer.gl.MAX_TEXTURE_SIZE)
    if(Math.max(pendingPhoto.width,pendingPhoto.height)>max)throw Error('Image is too large for the local renderer. Resize it below '+max+' pixels on each side.')
    points=[];$('calPhoto').src=uploadUrl;showStep();$('calib').showModal()
  }catch(e){if(uploadUrl)URL.revokeObjectURL(uploadUrl);message(e.message)}
}
$('calWrap').onclick=e=>{
  const b=$('calPhoto').getBoundingClientRect()
  const p=[(e.clientX-b.left)/b.width*pendingPhoto.naturalWidth,(e.clientY-b.top)/b.height*pendingPhoto.naturalHeight]
  if(points.length && p[0]<=points.at(-1)[0]+1){$('prompt').textContent='Choose a point farther to the right. '+instructions[points.length];return}
  points.push(p)
  if(points.length===6){renderer.setPortrait(pendingPhoto,points);ready=true;reset();$('calib').close();message('Portrait aligned. Drag the gaze target or play the glance.')}
  else showStep()
}
$('back').onclick=()=>{points.pop();showStep()}
$('cancel').onclick=()=>$('calib').close()
$('calib').onclose=()=>{if(uploadUrl){URL.revokeObjectURL(uploadUrl);uploadUrl=null}}
;(async()=>{
  try{
    renderer=new PortraitRenderer($('face'))
    const image=await loadImage(window.EMBEDDED_PORTRAIT || 'public/portrait.jpg')
    renderer.setPortrait(image,[[340,440],[387,431],[435,441],[517,440],[565,431],[615,440]])
    ready=true;display()
  }catch(e){message(e.message);for(const el of document.querySelectorAll('main input, main button'))el.disabled=true}
})()
