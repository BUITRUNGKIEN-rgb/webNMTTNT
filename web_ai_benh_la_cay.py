from pathlib import Path
from functools import lru_cache
from io import BytesIO
import base64
import json
import os
import time
import warnings
from threading import Lock
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn
from field_inference import field_views, image_quality, summarize_views, validate_probabilities

BASE = Path(os.getenv('LEAF_PROJECT_DIR', Path(__file__).resolve().parent))
for k,v in {'TF_CPP_MIN_LOG_LEVEL':'2','TF_NUM_INTRAOP_THREADS':'1','TF_NUM_INTEROP_THREADS':'1','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':'-1'}.items():
    os.environ.setdefault(k,v)
INFERENCE_LOCK = Lock()
MODELS = {'mobilenetv2': BASE / 'mobilenetv2.keras' if (BASE/'mobilenetv2.keras').is_file() else BASE / 'ket_qua_mobilenet/mobilenetv2.keras',
          'cnn': BASE / 'cnn.keras' if (BASE/'cnn.keras').is_file() else BASE / 'ket_qua_cnn/cnn.keras'}
DISPLAY = {'mobilenetv2': 'MobileNetV2', 'cnn': 'Custom CNN'}
NAMES = ['Đốm vi khuẩn', 'Cháy lá sớm', 'Mốc sương', 'Mốc lá', 'Đốm lá Septoria',
         'Nhện hai chấm', 'Đốm dạng bia', 'Virus xoăn vàng lá', 'Virus khảm cà chua', 'Lá khỏe']
EXPECTED = ['Tomato___Bacterial_spot','Tomato___Early_blight','Tomato___Late_blight',
'Tomato___Leaf_Mold','Tomato___Septoria_leaf_spot','Tomato___Spider_mites Two-spotted_spider_mite',
'Tomato___Target_Spot','Tomato___Tomato_Yellow_Leaf_Curl_Virus','Tomato___Tomato_mosaic_virus','Tomato___healthy']
MAX_BYTES = 10 * 1024**2
Image.MAX_IMAGE_PIXELS = 24_000_000
app = FastAPI(title='LeafVision AI', docs_url=None, redoc_url=None)

@lru_cache(maxsize=1)
def load_model(key, modified):
    import tensorflow as tf
    names = BASE / 'ket_qua_chia_tap/class_names.json'
    if not names.is_file():
        raise FileNotFoundError('Thiếu ket_qua_chia_tap/class_names.json')
    if json.loads(names.read_text(encoding='utf-8-sig')) != EXPECTED:
        raise ValueError('Thứ tự nhãn không khớp với cấu hình huấn luyện.')
    model = tf.keras.models.load_model(MODELS[key], compile=False, safe_mode=True)
    if tuple(model.input_shape[1:]) != (224,224,3) or model.output_shape[-1] != 10:
        raise ValueError('Checkpoint không khớp mô hình 224×224×3, 10 lớp.')
    return model

def prepare(image,key):
    import tensorflow as tf
    rgb = np.asarray(ImageOps.exif_transpose(image).convert('RGB'), dtype=np.uint8)
    raw = tf.clip_by_value(tf.image.resize(rgb,(224,224),antialias=True)[None,...],0.,255.)
    x = raw/255. if key=='cnn' else tf.keras.applications.mobilenet_v2.preprocess_input(raw)
    return raw,x

def gradcam(model,x,key,pred,raw):
    import tensorflow as tf
    from matplotlib import colormaps
    if key=='cnn':
        target=model.get_layer('block4_relu')
        extractor=tf.keras.Model(model.inputs,target.output)
    else:
        target=next(l for l in model.layers if isinstance(l,tf.keras.Model))
        extractor=target
    features=extractor(x,training=False)
    tail=model.layers[model.layers.index(target)+1:-1]
    classifier=model.get_layer('predictions')
    with tf.GradientTape() as tape:
        tape.watch(features)
        z=features
        for layer in tail:
            z=layer(z,training=False)
        logits=tf.matmul(z,classifier.kernel)
        if classifier.use_bias: logits=logits+classifier.bias
        score=logits[:,pred]
    np.testing.assert_allclose(tf.nn.softmax(logits).numpy(),model(x,training=False).numpy(),rtol=1e-4,atol=1e-5)
    grads=tape.gradient(score,features)
    if grads is None: raise ValueError('Không tính được gradient.')
    heat=tf.nn.relu(tf.reduce_sum(features*tf.reduce_mean(grads,axis=(1,2),keepdims=True),axis=-1)[0])
    peak=float(tf.reduce_max(heat))
    if peak<=1e-12: return None
    h=tf.image.resize((heat/peak)[...,None],(224,224)).numpy().squeeze()
    colors=colormaps['jet'](np.clip(h,0,1))[...,:3]
    blended=np.clip(.6*raw[0].numpy()/255.+.4*colors,0,1)
    buf=BytesIO(); Image.fromarray((blended*255).astype(np.uint8)).save(buf,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode('ascii')

def predict(image,key,explain,mode='field'):
    model=load_model(key,MODELS[key].stat().st_mtime_ns)
    issues,hints=image_quality(image)
    raw,x=prepare(image,key)
    start=time.perf_counter()
    original=validate_probabilities(model(x,training=False).numpy()[0])
    results=[original]
    if mode=='field':
        for _,view in field_views(image):
            if view is image:
                continue
            _,transformed=prepare(view,key)
            results.append(validate_probabilities(model(transformed,training=False).numpy()[0]))
        p,decision=summarize_views(results,issues)
        accepted=decision['accepted']
    else:
        p=original
        _,decision=summarize_views(results,issues)
        accepted=True  # đối chiếu với quy trình gốc, không áp dụng bộ lọc
    elapsed=(time.perf_counter()-start)*1000
    pred=int(p.argmax()); overlay=None; note=None
    if explain and accepted:
        try:
            overlay=gradcam(model,x,key,pred,raw)
            if not overlay: note='Không có kích hoạt dương đủ lớn để tạo Grad-CAM.'
        except Exception as exc:
            note='Không tạo được Grad-CAM: '+str(exc)
    elif explain:
        note='Không hiển thị Grad-CAM vì hệ thống chưa đủ tin cậy để đưa ra một nhãn.'
    return {'model':DISPLAY[key],'mode':mode,'accepted':accepted,
            'label':NAMES[pred] if accepted else None,'class_id':pred if accepted else None,
            'candidate_label':NAMES[pred], 'candidate_id':pred, 'score':float(p[pred]),
            'original_label':NAMES[int(original.argmax())], 'original_score':float(original.max()),
            'margin':decision['margin'], 'views':decision['views'], 'votes':decision['votes'],
            'agreement':decision['agreement'], 'reasons':decision['reasons'] if mode=='field' else [],
            'quality_hints':hints+(issues if mode=='original' else []),
            'probabilities':[{'label':NAMES[i],'score':float(p[i])} for i in np.argsort(-p)],
            'inference_ms':round(elapsed,1),'gradcam':overlay,'gradcam_note':note}

@app.get('/api/status')
def status():
    return {'models':{k:p.is_file() for k,p in MODELS.items()},'labels_ready':(BASE/'ket_qua_chia_tap/class_names.json').is_file()}

@app.post('/api/predict')
def api_predict(image:UploadFile=File(...), model:str=Form('mobilenetv2'), explain:bool=Form(True), mode:str=Form('field')):
    if mode not in {'field','original'}:
        return JSONResponse({'error':'Chế độ phân tích không hợp lệ.'},400)
    if model not in MODELS:
        return JSONResponse({'error':'Mô hình không hợp lệ.'},400)
    if not MODELS[model].is_file():
        return JSONResponse({'error':f'Thiếu checkpoint {MODELS[model].relative_to(BASE)}. Hãy đặt web trong thư mục dự án gốc.'},503)
    data=image.file.read(MAX_BYTES+1)
    if len(data)>MAX_BYTES: return JSONResponse({'error':'Ảnh vượt quá 10 MB.'},413)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error',Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as im:
                if im.format not in {'JPEG','PNG','WEBP'}: raise ValueError('Chỉ hỗ trợ JPG, PNG, WEBP.')
                rgb=ImageOps.exif_transpose(im).convert('RGB')
    except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError,Image.DecompressionBombWarning) as exc:
        return JSONResponse({'error':'Ảnh không hợp lệ hoặc quá lớn. '+str(exc)},400)
    try:
        with INFERENCE_LOCK:
            return predict(rgb,model,explain,mode)
    except Exception as exc:
        return JSONResponse({'error':'Không thể suy luận: '+str(exc)},500)

PAGE = r'''<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>LeafVision AI | Nhận diện bệnh lá cà chua</title>
<style>
:root{--ink:#17352d;--muted:#5b7069;--green:#176a4d;--light:#e7f3ec;--line:#dce8e0;--bg:#f5f8f5;--white:#fff}*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);background:var(--bg);line-height:1.55}button,input,select{font:inherit}header{background:white;border-bottom:1px solid var(--line)}nav{max-width:1200px;margin:auto;padding:18px 28px;display:flex;align-items:center;justify-content:space-between;gap:20px}.brand{font-size:21px;font-weight:800;letter-spacing:-.6px;display:flex;gap:10px;align-items:center}.logo{background:var(--green);color:white;border-radius:12px;width:40px;height:40px;display:grid;place-items:center}.links{display:flex;gap:24px}.links a{color:var(--muted);text-decoration:none;font-size:14px;font-weight:600}.links a:hover{color:var(--green)}main{max-width:1200px;margin:auto;padding:30px 28px 50px}.hero{background:#163e32;color:#fff;border-radius:22px;padding:36px 38px;display:grid;grid-template-columns:1.6fr 1fr;gap:30px;align-items:center;overflow:hidden}.eyebrow{font-size:12px;letter-spacing:2px;font-weight:750;color:#b1d7c1}.hero h1{font-size:clamp(28px,4vw,44px);line-height:1.15;letter-spacing:-1.4px;margin:12px 0 16px}.hero p{max-width:630px;color:#d6e7de;margin:0;font-size:15px}.hero-stat{border-left:1px solid #5a7a6a;padding-left:26px;display:grid;gap:16px}.hero-stat strong{font-size:32px;display:block;line-height:1.15}.hero-stat span{font-size:13px;color:#c3dacd}.heading{display:flex;justify-content:space-between;align-items:end;gap:12px;margin:28px 0 14px}.heading h2{margin:0;font-size:23px;letter-spacing:-.5px}.heading p{margin:0;color:var(--muted);font-size:13px}.workspace{display:grid;grid-template-columns:1fr 1.15fr;gap:18px}.card{background:#fff;border:1px solid var(--line);border-radius:18px;padding:24px;box-shadow:0 5px 18px #143a2910;min-width:0}.card h3{font-size:17px;margin:0 0 12px}.drop{border:2px dashed #a7c7b4;border-radius:14px;min-height:240px;display:grid;place-items:center;text-align:center;position:relative;background:#f7fbf8;overflow:hidden;padding:20px;cursor:pointer}.drop:hover,.drop.drag{border-color:var(--green);background:#edf7ef}.drop input{position:absolute;inset:0;opacity:0;width:100%;height:100%;cursor:pointer}.drop .uploadicon{font-size:35px;color:var(--green)}.drop small,.muted{color:var(--muted);font-size:13px}.drop img{max-width:100%;max-height:240px;object-fit:contain;border-radius:8px}.control{margin:18px 0 12px}label{font-size:14px;font-weight:650}select{display:block;width:100%;padding:11px;border-radius:9px;border:1px solid var(--line);color:var(--ink);background:white;margin-top:6px}button{cursor:pointer}button.primary{background:var(--green);color:#fff;border:0;border-radius:10px;width:100%;padding:14px;font-weight:700;margin-top:16px}button.primary:disabled{opacity:.5;cursor:not-allowed}.check{display:flex;align-items:center;gap:9px;font-weight:500;font-size:14px;color:var(--muted)}.check input{accent-color:var(--green);width:17px;height:17px}.empty{display:grid;place-items:center;min-height:350px;text-align:center;color:var(--muted);padding:30px}.empty svg{opacity:.45}.status{font-size:13px;color:var(--muted);margin-top:12px}.error{padding:12px;background:#fff1ec;color:#922e20;border-radius:8px;white-space:pre-wrap;overflow-wrap:anywhere}.resultTop{display:flex;justify-content:space-between;gap:10px;align-items:center;background:var(--light);padding:17px;border-radius:12px}.resultTop.uncertain{background:#fff4dc;border:1px solid #ecd39a}.resultTop.uncertain .score{color:#805320}.evidence{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin:14px 0}.evidence div{border:1px solid var(--line);border-radius:10px;padding:10px;font-size:13px}.evidence strong{display:block;font-size:16px;color:var(--ink)}.resultTop h3{margin:3px 0 0;font-size:22px}.score{font-size:30px;line-height:1;font-weight:800;color:var(--green);text-align:right;white-space:nowrap}.small{font-size:12px;color:var(--muted)}.barrow{margin:10px 0}.barlabel{display:flex;justify-content:space-between;font-size:13px;gap:10px}.track{height:8px;background:#e8efea;border-radius:12px;margin-top:5px;overflow:hidden}.fill{background:#3d9870;height:100%;border-radius:12px}.cam{margin-top:22px}.cam img{width:100%;max-width:270px;border-radius:12px;display:block;margin:10px auto}.note{background:#fff8e8;border:1px solid #f1e3bd;border-radius:12px;padding:12px 16px;font-size:13px;color:#6d5422;margin:18px 0 0}.metrics{display:grid;grid-template-columns:repeat(2,1fr);gap:18px}.metricrow{display:flex;justify-content:space-between;align-items:center;border-top:1px solid var(--line);padding:10px 0;font-size:14px}.metricrow strong{font-size:17px}.tag{display:inline-block;background:var(--light);padding:4px 10px;font-size:12px;border-radius:20px;color:var(--green);font-weight:650}.classes{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}.classitem{background:white;border:1px solid var(--line);border-radius:10px;padding:12px 16px;font-size:14px}.classitem b{display:inline-block;color:var(--green);min-width:30px}footer{border-top:1px solid var(--line);text-align:center;color:var(--muted);padding:22px;font-size:13px}html{scroll-behavior:smooth}button:focus-visible,a:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #7cbd94;outline-offset:3px}@media(max-width:760px){nav{padding:12px 16px}.links{display:none}main{padding:18px 14px 30px}.hero{grid-template-columns:1fr;padding:24px}.hero-stat{border-left:0;border-top:1px solid #5a7a6a;padding:16px 0 0;grid-template-columns:1fr 1fr}.workspace,.metrics{grid-template-columns:1fr}.card{padding:18px}.heading{display:block}.classes{grid-template-columns:1fr}.score{font-size:25px}}
</style></head><body><header><nav><div class="brand"><span class="logo"><svg width="26" height="26" viewBox="0 0 32 32" fill="none"><path d="M26 5C11 5 5 12 8 21c8 6 18-1 18-16Z" stroke="white" stroke-width="2.2"/><path d="M5 27 22 10" stroke="white" stroke-width="2.2" stroke-linecap="round"/></svg></span>LeafVision AI</div><div class="links"><a href="#scan">Nhận diện</a><a href="#research">Thực nghiệm</a><a href="#classes">Danh mục lớp</a></div><span class="tag">UNETI · AI</span></nav></header>
<main><section class="hero"><div><div class="eyebrow">THỊ GIÁC MÁY TÍNH · HỌC SÂU</div><h1>Nhận diện tình trạng<br>lá cà chua bằng AI</h1><p>Phân tích ảnh lá cà chua mới chụp với nhiều biến thể ảnh; cảnh báo nếu kết quả không đủ tin cậy. Có thể đối chiếu với mô hình gốc và xem Grad-CAM.</p></div><div class="hero-stat"><div><strong>91,76%</strong><span>Accuracy MobileNetV2 trên tập Test PlantVillage</span></div><div><strong>10 lớp</strong><span>8 bệnh, 1 nhóm nhện hại và lá khỏe</span></div></div></section>
<div class="heading" id="scan"><h2>Phân tích ảnh</h2><p>Ảnh được xử lý tại máy chạy máy chủ AI.</p></div><div class="workspace"><section class="card"><h3>Tải ảnh đầu vào</h3><form id="form"><div class="drop" id="drop"><div id="placeholder"><div class="uploadicon">⇧</div><b>Kéo thả hoặc nhấn để chọn ảnh</b><br><small>JPG, PNG, WEBP · Tối đa 10 MB</small></div><img id="preview" alt="Ảnh lá đã chọn" hidden><input id="file" type="file" accept="image/jpeg,image/png,image/webp" aria-label="Chọn ảnh lá cà chua"></div><div class="status" id="filename">Chưa chọn ảnh</div><p class="small">Chụp gần một lá cà chua, đủ sáng, rõ nét; tránh ảnh nhiều lá hoặc vật thể khác.</p><div class="control"><label for="mode">Chế độ phân tích</label><select id="mode"><option value="field">Ảnh thực tế — 5 biến thể, kiểm tra độ ổn định</option><option value="original">Mô hình gốc — 1 ảnh, để đối chiếu</option></select></div><div class="control"><label for="model">Mô hình AI</label><select id="model"><option value="mobilenetv2">MobileNetV2 — Mô hình chính</option><option value="cnn">Custom CNN — Mô hình cơ sở</option></select></div><label class="check"><input type="checkbox" id="explain" checked> Hiển thị bản đồ nhiệt Grad-CAM</label><button class="primary" id="submit" type="submit">Phân tích bằng AI</button><div class="status" id="status" aria-live="polite">Đang kiểm tra checkpoint...</div></form></section><section class="card"><h3>Kết quả phân loại</h3><div id="result" aria-live="polite"><div class="empty"><div><svg width="70" height="70" viewBox="0 0 70 70" fill="none" stroke="currentColor" stroke-width="2"><rect x="10" y="10" width="50" height="50" rx="12"/><path d="M20 43l10-13 8 7 12-16M20 51h30"/></svg><p>Chưa có kết quả.<br>Chọn ảnh và nhấn <b>Phân tích bằng AI</b>.</p></div></div></div></section></div><div class="note">Phạm vi: 10 lớp lá cà chua. Chế độ ảnh thực tế dùng TTA và các ngưỡng thử nghiệm (điểm ≥ 70%, chênh lệch ≥ 20 điểm %, thống nhất ≥ 4/5). Đây không phải bộ phát hiện mọi ảnh lạ; ảnh ngoài phạm vi vẫn có thể cho điểm cao. Chưa có kết quả đánh giá trên tập ảnh thực địa độc lập.</div>
<div class="heading" id="research"><h2>Kết quả thực nghiệm của nhóm</h2><p>2.671 ảnh Test · Hai checkpoint gốc</p></div><div class="metrics"><div class="card"><span class="tag">Mô hình cơ sở</span><h3 style="margin-top:12px">Custom CNN</h3><div class="metricrow">Test Accuracy<strong>79,78%</strong></div><div class="metricrow">Test Macro F1<strong>75,09%</strong></div><div class="metricrow">Số tham số<strong>99.450</strong></div></div><div class="card"><span class="tag">Chọn theo Validation</span><h3 style="margin-top:12px">MobileNetV2</h3><div class="metricrow">Test Accuracy<strong>91,76%</strong></div><div class="metricrow">Test Macro F1<strong>89,98%</strong></div><div class="metricrow">Số tham số<strong>2.270.794</strong></div></div></div><p class="muted">Các số liệu trên là kết quả Test PlantVillage đã lưu, không phải độ chính xác của riêng ảnh vừa tải lên hay ảnh thực địa.</p><div class="heading" id="classes"><h2>10 lớp nhận diện</h2></div><div class="classes" id="classlist"></div></main><footer>LeafVision AI · Chuyên đề Nhập môn Trí tuệ nhân tạo · UNETI</footer>
<script>
const $=id=>document.getElementById(id), names=['Đốm vi khuẩn','Cháy lá sớm','Mốc sương','Mốc lá','Đốm lá Septoria','Nhện hai chấm','Đốm dạng bia','Virus xoăn vàng lá','Virus khảm cà chua','Lá khỏe'];
function node(tag,cls,txt){const e=document.createElement(tag);if(cls)e.className=cls;if(txt!==undefined)e.textContent=txt;return e}names.forEach((n,i)=>{const a=node('div','classitem');a.append(node('b','',String(i).padStart(2,'0')),document.createTextNode(n));$('classlist').append(a)});
let selected=null, url=null, busy=false, ready=null;
function updateStatus(){const k=$('model').value;if(!ready){$('status').textContent='Đang kiểm tra checkpoint...';$('submit').disabled=true;return;}const ok=ready.models[k]&&ready.labels_ready;$('status').textContent=ok?'Đã tìm thấy checkpoint và tệp nhãn.':'Thiếu checkpoint hoặc class_names.json trong thư mục dự án.';$('submit').disabled=busy||!ok||!selected;}
fetch('/api/status').then(r=>r.json()).then(v=>{ready=v;updateStatus()}).catch(()=>{$('status').textContent='Không kết nối được máy chủ.';$('submit').disabled=true});
$('model').addEventListener('change',updateStatus);$('submit').disabled=true;
function error(msg){$('result').replaceChildren(node('div','error',msg));}
function choose(f){selected=null;if(url){URL.revokeObjectURL(url);url=null;}$('preview').hidden=true;$('placeholder').hidden=false;if(!f){$('filename').textContent='Chưa chọn ảnh';updateStatus();return;}if(f.size>10*1024*1024||!['image/jpeg','image/png','image/webp'].includes(f.type)){error('Vui lòng chọn ảnh JPG, PNG hoặc WEBP không quá 10 MB.');$('filename').textContent='Ảnh chưa hợp lệ';updateStatus();return;}selected=f;url=URL.createObjectURL(f);$('preview').src=url;$('preview').hidden=false;$('placeholder').hidden=true;$('filename').textContent=f.name;$('result').replaceChildren(node('p','muted','Ảnh mới đã được chọn. Nhấn Phân tích bằng AI.'));updateStatus();}
$('file').addEventListener('change',()=>choose($('file').files[0]));for(const ev of ['dragover','dragenter'])$('drop').addEventListener(ev,e=>{e.preventDefault();$('drop').classList.add('drag')});for(const ev of ['dragleave','drop'])$('drop').addEventListener(ev,e=>{e.preventDefault();$('drop').classList.remove('drag')});$('drop').addEventListener('drop',e=>{if(!busy)choose(e.dataTransfer.files[0])});
function show(d){
 const r=$('result');r.replaceChildren();
 const top=node('div','resultTop'+(d.accepted?'':' uncertain')),label=node('div');
 label.append(node('span','small',d.model+' · '+(d.mode==='field'?'Ảnh thực tế':'Đối chiếu mô hình gốc')),node('h3','',d.accepted?d.label:'Chưa đủ tin cậy'));
 const right=node('div');right.append(node('div','score',(d.score*100).toFixed(1)+'%'),node('div','small',d.mode==='field'?'Điểm tổng hợp':'Điểm Softmax'));top.append(label,right);r.append(top);
 if(!d.accepted){r.append(node('p','note','Ứng viên cao nhất: '+d.candidate_label+'. Không coi đây là kết luận bệnh. '+d.reasons.join(' ')+' Hãy thử chụp gần và rõ một lá cà chua.'))}
 if(d.mode==='field'){
  const evidence=node('div','evidence');
  for(const [title,value] of [['Thống nhất giữa các biến thể',d.votes+'/'+d.views],['Chênh lệch hai lớp đầu',(d.margin*100).toFixed(1)+' điểm %']]){
   const a=node('div');a.append(node('span','small',title),node('strong','',value));evidence.append(a)
  }
  r.append(evidence,node('p','muted','Mô hình gốc (1 ảnh): '+d.original_label+' · '+(d.original_score*100).toFixed(1)+'%.'));
 }else{
  r.append(node('p','note','Chế độ gốc không từ chối ảnh thiếu chắc chắn; chỉ dùng để so sánh với chế độ ảnh thực tế.'));
 }
 for(const hint of d.quality_hints||[])r.append(node('p','note',hint));
 r.append(node('p','muted','Xử lý suy luận (không tính nạp mô hình và Grad-CAM): '+d.inference_ms+' ms'));
 r.append(node('h3','',d.mode==='field'?'Top 3 ứng viên · điểm tổng hợp':'Top 3 ứng viên · Softmax'));
 d.probabilities.slice(0,3).forEach(p=>{const row=node('div','barrow'),lab=node('div','barlabel');lab.append(node('span','',p.label),node('span','',(p.score*100).toFixed(2)+'%'));const track=node('div','track'),fill=node('div','fill');fill.style.width=Math.max(0,Math.min(100,p.score*100))+'%';track.append(fill);row.append(lab,track);r.append(row)});
 const details=node('details');details.append(node('summary','small','Xem đủ 10 lớp'));
 for(const p of d.probabilities){const row=node('div','barlabel');row.append(node('span','',p.label),node('span','',(p.score*100).toFixed(2)+'%'));details.append(row)}r.append(details);
 if(d.gradcam){const c=node('div','cam');c.append(node('h3','','Giải thích Grad-CAM'));const im=node('img');im.src=d.gradcam;im.alt='Grad-CAM của lớp được chọn trên ảnh gốc';c.append(im,node('p','small','Grad-CAM trên ảnh gốc cho lớp được chọn, không phải bản đồ của điểm tổng hợp hay vùng bệnh đã xác thực.'));r.append(c);}
 if(d.gradcam_note)r.append(node('p','note',d.gradcam_note));
}

$('form').addEventListener('submit',async e=>{e.preventDefault();if(!selected||busy)return;busy=true;$('submit').textContent='Đang phân tích...';$('file').disabled=true;$('model').disabled=true;$('mode').disabled=true;$('explain').disabled=true;updateStatus();$('result').replaceChildren(node('p','muted','AI đang nạp mô hình và phân tích ảnh.'));try{const f=new FormData();f.append('image',selected);f.append('model',$('model').value);f.append('mode',$('mode').value);f.append('explain',String($('explain').checked));const res=await fetch('/api/predict',{method:'POST',body:f});const d=await res.json();if(!res.ok)throw Error(d.error||'Lỗi máy chủ');show(d)}catch(e){error(e.message)}finally{busy=false;$('submit').textContent='Phân tích bằng AI';$('file').disabled=false;$('model').disabled=false;$('mode').disabled=false;$('explain').disabled=false;updateStatus()}});</script></body></html>'''

@app.get('/',response_class=HTMLResponse)
def index(): return PAGE

@app.get('/healthz')
def healthz():
    return {'ok': True, 'models_ready': all(p.is_file() for p in MODELS.values()), 'labels_ready': (BASE/'ket_qua_chia_tap/class_names.json').is_file()}

if __name__=='__main__':
    print('LeafVision AI: http://127.0.0.1:8000')
    uvicorn.run(app,host='0.0.0.0' if os.getenv('PORT') else '127.0.0.1',port=int(os.getenv('PORT','8000')))
