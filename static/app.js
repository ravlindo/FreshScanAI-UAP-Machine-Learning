'use strict';
const $ = id => document.getElementById(id);
const form = $('uploadForm'), file = $('file'), nativeCamera = $('camera'), video = $('liveVideo');
const results = $('results'), empty = $('empty'), status = $('status'), submit = $('submit');
const ready = form.dataset.ready === 'true';
let selected = null, source = '', previewUrl = null, stream = null, mode = 'upload';
let busy = false, starting = false, cameraGeneration = 0, auto = false, timer = null, history = [];
const say = text => { status.textContent = text; };
const hasFrame = () => Boolean(stream && video.readyState >= 2 && video.videoWidth && video.videoHeight);
function controls() {
  submit.disabled = !ready || busy || auto || !selected;
  $('startCamera').disabled = starting || Boolean(stream) || busy;
  $('stopCamera').disabled = !stream && !starting;
  $('capture').disabled = !hasFrame() || busy || auto;
  $('autoScan').disabled = !auto && (!hasFrame() || busy || !ready);
  $('autoScan').textContent = auto ? 'Hentikan auto-scan' : 'Mulai auto-scan';
  file.disabled = busy; nativeCamera.disabled = busy;
  $('resetPhoto').disabled = busy || auto;
  $('uploadMode').disabled = busy; $('liveMode').disabled = busy;
}
function node(tag, text, cls) { const el = document.createElement(tag); if(text !== undefined) el.textContent = text; if(cls) el.className = cls; return el; }
function stopAuto() { auto = false; clearTimeout(timer); timer = null; controls(); }
function stopCamera() {
  stopAuto(); cameraGeneration++; starting = false;
  if(stream) stream.getTracks().forEach(track => track.stop());
  stream = null; video.srcObject = null; video.hidden = true;
  $('cameraEmpty').hidden = false; $('cameraGuide').hidden = true; $('liveBadge').hidden = true; controls();
}
function setMode(next) {
  if(busy) return;
  mode = next;
  if(mode === 'upload') stopCamera();
  $('uploadPane').hidden = mode !== 'upload'; $('livePane').hidden = mode !== 'live';
  for(const [id, value] of [['uploadMode','upload'],['liveMode','live']]) {
    $(id).classList.toggle('active',mode === value); $(id).setAttribute('aria-pressed',String(mode === value));
  }
  controls();
}
function choose(f, from) {
  if(!f) return false;
  if(!['image/jpeg','image/png','image/webp'].includes(f.type) || f.size > 7.9*1024*1024) {
    say('Pilih JPG, PNG atau WEBP hingga sekitar 8 MB.'); return false;
  }
  selected = f; source = from;
  if(previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(f); $('preview').src = previewUrl; $('previewPanel').hidden = false;
  results.replaceChildren(); empty.hidden = false; say('Foto siap dianalisis: ' + f.name); controls(); return true;
}
function resetPhoto() {
  selected = null; source = ''; file.value = ''; nativeCamera.value = '';
  if(previewUrl) URL.revokeObjectURL(previewUrl); previewUrl = null;
  $('preview').removeAttribute('src'); $('previewPanel').hidden = true;
  results.replaceChildren(); empty.hidden = false; say('Pilih foto atau ambil gambar dari kamera.'); controls();
}
$('uploadMode').addEventListener('click', () => setMode('upload'));
$('liveMode').addEventListener('click', () => setMode('live'));
file.addEventListener('change', () => choose(file.files[0], 'Unggah'));
nativeCamera.addEventListener('change', () => choose(nativeCamera.files[0], 'Kamera HP'));
$('resetPhoto').addEventListener('click', resetPhoto);
for(const event of ['dragover','dragenter']) $('drop').addEventListener(event, e => {e.preventDefault(); if(!busy) $('drop').classList.add('drag');});
for(const event of ['dragleave','drop']) $('drop').addEventListener(event, e => {e.preventDefault(); $('drop').classList.remove('drag'); if(event==='drop' && !busy) choose(e.dataTransfer.files[0], 'Unggah');});
async function startCamera() {
  if(!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) { say('Kamera memerlukan localhost atau HTTPS dan browser yang mendukung.'); return; }
  if(starting || stream) return;
  starting = true; const generation = ++cameraGeneration; controls(); say('Meminta izin kamera…');
  try {
    const candidate = await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:'environment'},width:{ideal:1280},height:{ideal:720}}});
    if(generation !== cameraGeneration || mode !== 'live') { candidate.getTracks().forEach(t => t.stop()); return; }
    stream = candidate; video.srcObject = stream; video.hidden = false; $('cameraEmpty').hidden = true;
    for(const track of stream.getVideoTracks()) track.addEventListener('ended', () => {if(stream===candidate){stopCamera();say('Kamera terputus. Aktifkan kembali.');}});
    await video.play();
    if(generation !== cameraGeneration) return;
    $('cameraGuide').hidden = false; $('liveBadge').hidden = false; say('Kamera aktif. Ambil foto atau mulai auto-scan.');
  } catch(err) {
    if(generation !== cameraGeneration) return;
    stopCamera(); say(err.name==='NotAllowedError' ? 'Izin kamera ditolak. Izinkan kamera melalui pengaturan situs browser.' : 'Kamera tidak dapat dibuka: '+err.message);
  } finally { if(generation===cameraGeneration) starting=false; controls(); }
}
$('startCamera').addEventListener('click', startCamera);
$('stopCamera').addEventListener('click', () => {stopCamera();say('Kamera dimatikan.');});
for(const event of ['loadeddata','playing','resize']) video.addEventListener(event, controls);
async function captureFrame(from) {
  if(!hasFrame()) throw new Error('Kamera belum siap.');
  const generation = cameraGeneration, canvas = document.createElement('canvas');
  const scale = Math.min(1,960/Math.max(video.videoWidth,video.videoHeight));
  canvas.width = Math.round(video.videoWidth*scale); canvas.height = Math.round(video.videoHeight*scale);
  canvas.getContext('2d').drawImage(video,0,0,canvas.width,canvas.height);
  const blob = await new Promise(resolve => canvas.toBlob(resolve,'image/jpeg',0.88));
  if(generation!==cameraGeneration || !stream) return false;
  if(!blob) throw new Error('Gagal mengambil frame kamera.');
  return choose(new File([blob],`kamera-${Date.now()}.jpg`,{type:'image/jpeg'}),from);
}
$('capture').addEventListener('click', async () => {if(busy||auto) return; try{await captureFrame('Webcam');}catch(err){say(err.message);}});
function render(r) {
  const panel = node('article',undefined,'model');
  panel.append(node('div',r.model,'step'),node('h3',r.label),node('strong',(r.confidence*100).toFixed(1)+'%','confidence'));
  if(r.low_confidence) panel.append(node('p','Confidence rendah (<65%). Ambil foto lebih jelas; ambang ini hanya heuristik.','warning'));
  const details=node('details'); details.append(node('summary','Probabilitas 6 kelas'));
  for(const p of [...r.probabilities].sort((a,b)=>b.score-a.score)) {const row=node('div',undefined,'prob');row.append(node('span',p.label),node('span',(p.score*100).toFixed(1)+'%'));const bar=node('progress');bar.max=1;bar.value=p.score;row.append(bar);details.append(row);}
  panel.append(details);
  if(r.gradcam && r.gradcam.startsWith('data:image/png;base64,')) {const heat=node('img');heat.src=r.gradcam;heat.alt='Peta Grad-CAM '+r.model;heat.className='heat';const link=node('a','Unduh heatmap PNG');link.href=r.gradcam;link.download=`gradcam-${r.key}.png`;const tools=node('div',undefined,'heat-tools');tools.append(link);panel.append(node('h4','Grad-CAM'),heat,tools);}
  return panel;
}
function updateHistory() {
  $('totalCount').textContent=history.length; $('agreeCount').textContent=history.filter(h=>!h.diff).length; $('diffCount').textContent=history.filter(h=>h.diff).length;
  $('exportHistory').disabled=!history.length; $('clearHistory').disabled=!history.length;
  const body=$('historyRows'); body.replaceChildren();
  if(!history.length){const row=node('tr'),cell=node('td','Belum ada analisis.');cell.colSpan=6;row.append(cell);body.append(row);return;}
  for(const h of history){const row=node('tr');for(const v of [new Date(h.time).toLocaleTimeString('id-ID'),h.source,h.cnn,h.eff,h.diff?'Berbeda':'Sepakat',h.ms]) row.append(node('td',String(v)));body.append(row);}
}
async function analyze() {
  if(!ready || !selected || busy) return false;
  busy=true; controls(); say('Menganalisis gambar dengan dua model…'); results.replaceChildren(); empty.hidden=true;
  const data=new FormData(), origin=source, start=performance.now(); data.append('image',selected);
  try {
    const response=await fetch('/api/predict',{method:'POST',body:data});
    const payload=await response.json(); if(!response.ok) throw new Error(payload.error||'Prediksi gagal.');
    if(payload.supported === false) { results.append(node('p',payload.message || 'Tidak terdeteksi buah yang didukung.','warning')); say(payload.message || 'Tidak terdeteksi.'); return true; }
    const cnn=payload.results.find(r=>r.key==='cnn'), eff=payload.results.find(r=>r.key==='efficientnet');
    if(!cnn||!eff) throw new Error('Respons kedua model tidak lengkap.');
    const diff=cnn.class!==eff.class, ms=Math.round(performance.now()-start);
    results.append(node('p',diff?'Model berbeda pendapat. Tinjau foto dan hasil secara hati-hati.':'Kedua model sepakat: '+cnn.label,diff?'warning':'agreement'));
    results.append(node('p',`Durasi permintaan: ${ms.toLocaleString('id-ID')} ms · ${origin}`,'result-meta'));
    for(const r of payload.results) results.append(render(r));
    history.unshift({time:new Date().toISOString(),source:origin,cnn:`${cnn.label} (${(cnn.confidence*100).toFixed(1)}%)`,eff:`${eff.label} (${(eff.confidence*100).toFixed(1)}%)`,diff,ms});
    history=history.slice(0,100); updateHistory(); say('Analisis selesai.'); return true;
  } catch(err) {say(err.message); empty.hidden=false; return false;}
  finally {busy=false;controls();}
}
form.addEventListener('submit', async e => {e.preventDefault();if(!auto) await analyze();});
async function tick() {
  if(!auto || !hasFrame()) {stopAuto();return;}
  try {if(!await captureFrame('Auto-scan') || !auto) return; if(!await analyze()){stopAuto();return;}}
  catch(err){stopAuto();say(err.message);return;}
  if(auto) timer=setTimeout(tick,2000);
}
$('autoScan').addEventListener('click',()=>{if(auto){stopAuto();say('Auto-scan dihentikan. Prediksi yang sedang berjalan dapat selesai.');return;}if(!ready||!hasFrame()||busy)return;auto=true;controls();void tick();});
$('clearHistory').addEventListener('click',()=>{history=[];updateHistory();});
$('exportHistory').addEventListener('click',()=>{
  const quote=v=>'"'+String(v).replaceAll('"','""')+'"';
  const rows=[['waktu','sumber','cnn','efficientnet','kesepakatan','durasi_ms'],...history.map(h=>[h.time,h.source,h.cnn,h.eff,h.diff?'Berbeda':'Sepakat',h.ms])];
  const url=URL.createObjectURL(new Blob(['\uFEFF'+rows.map(r=>r.map(quote).join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}));
  const a=node('a');a.href=url;a.download='freshscan-riwayat.csv';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
});
window.addEventListener('pagehide',()=>{stopCamera();if(previewUrl)URL.revokeObjectURL(previewUrl);});
document.addEventListener('visibilitychange',()=>{if(document.hidden && stream){stopCamera();say('Kamera dimatikan saat halaman tidak aktif.');}});
controls();updateHistory();
