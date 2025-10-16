# ui_only_app.py
# Flask + Ultralytics YOLOv8 — Upload -> Predict -> TH names + rule-based menu suggestions
# (partial-match + missing-ingredients hints, robust EN->TH normalize)
# (+) Manual Confidence & Image-size selector

import os
import time
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory, Response
from werkzeug.utils import secure_filename
from ultralytics import YOLO

# ---------------------- PATHS ----------------------
BASE_DIR   = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.pt"          # เปลี่ยนชื่อได้หากโมเดลชื่ออื่น
STATIC_DIR = BASE_DIR / "static"
RESULT_DIR = STATIC_DIR / "results"
UPLOAD_DIR = BASE_DIR / "uploads"

STATIC_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------- CLASS NAMES (TH) ----------------------
THAI_NAMES = {
    0:  "กะหล่ำปลี",
    1:  "ไก่",
    2:  "พริก",
    3:  "ผักชี",
    4:  "แตงกวา",
    5:  "มะเขือ",
    6:  "กระเทียม",
    7:  "คะน้า",
    8:  "ถั่วฝักยาว",
    9:  "เนื้อหมู",
    10: "หัวไชเท้า",
    11: "ใบกะเพรา",
    12: "มะเขือเทศ",
    13: "ผักบุ้ง",
    14: "บวบ",
    15: "บวบ",
}
# ---------------------- EN → TH NORMALIZE ----------------------
EN2TH_NORMALIZE = {
    "cabbage": "กะหล่ำปลี",
    "kale": "คะน้า",
    "radish": "หัวไชเท้า",
    "cilantro": "ผักชี",
    "coriander": "ผักชี",
    "cucumber": "แตงกวา",
    "eggplant": "มะเขือ",
    "tomato": "มะเขือเทศ",
    "tomatoes": "มะเขือเทศ",
    "tomaoto": "มะเขือเทศ",   # typo ที่พบบ่อย
    "tomoato": "มะเขือเทศ",
    "tomatoe": "มะเขือเทศ",
    "water spinach": "ผักบุ้ง",
    "morning glory": "ผักบุ้ง",
    "zucchini": "บวบ",
    "garlic": "กระเทียม",
    "long bean": "ถั่วฝักยาว",
    "long beans": "ถั่วฝักยาว",

    # โปรตีน
    "pork": "เนื้อหมู",
    "pig": "เนื้อหมู",
    "หมู": "เนื้อหมู",
    "chicken": "ไก่",

    # กลุ่มใบหอม → ใบกะเพรา
    "thai basil": "ใบกะเพรา",
    "sweet basil": "ใบกะเพรา",
    "holy basil": "ใบกะเพรา",
    "basil": "ใบกะเพรา",
    "โหระพา": "ใบกะเพรา",
    "โหระพาหวาน": "ใบกะเพรา",
    "ใบกระเพรา": "ใบกะเพรา",

    # พริก (+ กัน typo)
    "pepper": "พริก",
    "chili": "พริก",
    "chilli": "พริก",
    "cchili": "พริก",
    "red chili": "พริก",
    "bitter": "พริก",
}

# ---------------------- MENU RULES ----------------------
RECIPE_RULES = [
    {"requires": {"ไก่","ใบกะเพรา","พริก","กระเทียม"},       "title":"ผัดกะเพราไก่"},
    {"requires": {"เนื้อหมู","ใบกะเพรา","พริก","กระเทียม"},  "title":"ผัดกะเพราหมู"},
    {"requires": {"เนื้อหมู","กระเทียม"},                      "title":"หมูผัดกระเทียม"},
    {"requires": {"ไก่","กระเทียม"},                           "title":"ไก่ผัดกระเทียม"},
    {"requires": {"ถั่วฝักยาว","เนื้อหมู","กระเทียม"},         "title":"ผัดถั่วฝักยาวหมู"},
    {"requires": {"ถั่วฝักยาว","ไก่","กระเทียม"},              "title":"ผัดถั่วฝักยาวไก่"},
    {"requires": {"คะน้า","เนื้อหมู","กระเทียม"},              "title":"คะน้าผัดหมู"},
    {"requires": {"คะน้า","ไก่","กระเทียม"},                   "title":"คะน้าผัดไก่"},
    {"requires": {"กะหล่ำปลี","ไก่","กระเทียม"},                "title":"กะหล่ำปลีผัดไก่"},
    {"requires": {"กะหล่ำปลี","เนื้อหมู","กระเทียม"},           "title":"กะหล่ำปลีผัดหมู"},
    {"requires": {"มะเขือ","เนื้อหมู","กระเทียม"},              "title":"มะเขือผัดหมู"},
    {"requires": {"มะเขือ","ไก่","กระเทียม"},                    "title":"มะเขือผัดไก่"},
    {"requires": {"ผักบุ้ง","เนื้อหมู","กระเทียม"},             "title":"ผัดผักบุ้งหมู"},
    {"requires": {"แตงกวา","ไก่","กระเทียม"},                   "title":"ผัดแตงกวาไก่"},
    {"requires": {"บวบ","ไก่","กระเทียม"},                       "title":"ผัดบวบไก่"},
    {"requires": {"มะเขือเทศ","ไก่","กระเทียม"},                 "title":"มะเขือเทศผัดไก่"},
    {"requires": {"คะน้า","เนื้อหมู","กระเทียม"},      "title":"คะน้าผัดน้ำมันหอย"},
    {"requires": {"กะหล่ำปลี","เนื้อหมู","กระเทียม"},  "title":"กะหล่ำปลีผัดน้ำปลาใส่หมู"},
    {"requires": {"ถั่วฝักยาว","เนื้อหมู","กระเทียม"}, "title":"ถั่วฝักยาวผัดน้ำมันหอยหมู"},
    {"requires": {"แตงกวา","เนื้อหมู","กระเทียม"},     "title":"แตงกวาผัดหมู"},
    {"requires": {"บวบ","เนื้อหมู","กระเทียม"},         "title":"ผัดบวบหมู"},
    {"requires": {"มะเขือ","เนื้อหมู","กระเทียม"},      "title":"มะเขือผัดหมู"},
    {"requires": {"มะเขือ","ไก่","กระเทียม"},            "title":"มะเขือผัดไก่"},
    {"requires": {"คะน้า","เนื้อหมู","กระเทียม"},       "title":"คะน้าผัดหมู"},
    {"requires": {"คะน้า","ไก่","กระเทียม"},            "title":"คะน้าผัดไก่"},
    {"requires": {"กะหล่ำปลี","เนื้อหมู","กระเทียม"},   "title":"กะหล่ำปลีผัดหมู"},
    {"requires": {"ผักบุ้ง","พริก","กระเทียม"},                "title":"ผัดผักบุ้งไฟแดง"},
    {"requires": {"ถั่วฝักยาว","เนื้อหมู","พริก","กระเทียม"},  "title":"ถั่วฝักยาวผัดพริกหมู"},
    {"requires": {"เนื้อหมู","พริก","กระเทียม"},               "title":"หมูผัดพริก"},
    {"requires": {"ไก่","พริก","กระเทียม"},                    "title":"ไก่ผัดพริก"},
    {"requires": {"มะเขือ","พริก","กระเทียม"},                  "title":"มะเขือผัดพริก"},
    {"requires": {"คะน้า","พริก","กระเทียม"},                   "title":"คะน้าผัดพริก"},
    {"requires": {"แตงกวา","พริก","กระเทียม"},                  "title":"แตงกวาคั่วพริกเกลือ"},
    {"requires": {"บวบ","พริก","กระเทียม"},                     "title":"บวบคั่วพริกเกลือ"},
    {"requires": {"หัวไชเท้า","เนื้อหมู","ผักชี"},              "title":"ต้มจืดหัวไชเท้าหมูสับ","note":"โรยผักชี"},
    {"requires": {"กะหล่ำปลี","เนื้อหมู","ผักชี"},              "title":"ต้มจืดกะหล่ำปลีหมู","note":"โรยผักชี"},
    {"requires": {"บวบ","เนื้อหมู","กระเทียม"},                 "title":"ต้มจืดบวบหมูสับ"},
    {"requires": {"แตงกวา","เนื้อหมู","กระเทียม"},             "title":"ต้มจืดแตงกวายัดไส้หมู"},
    {"requires": {"คะน้า","เนื้อหมู","ผักชี"},                   "title":"ต้มจืดคะน้าหมู"},
    {"requires": {"ไก่","มะเขือเทศ","กระเทียม"},                "title":"ซุปไก่มะเขือเทศ"},
    {"requires": {"แตงกวา","เนื้อหมู","พริก"},                  "title":"ยำแตงกวาหมูสับ"},
    {"requires": {"แตงกวา","ไก่","พริก"},                       "title":"ยำแตงกวาไก่ฉีก"},
    {"requires": {"มะเขือ","พริก","ผักชี"},                      "title":"ยำมะเขือ"},
    {"requires": {"มะเขือเทศ","เนื้อหมู","พริก"},               "title":"ยำมะเขือเทศใส่หมู"},
    {"requires": {"คะน้า","พริก","ผักชี"},                       "title":"ยำคะน้าลวก"},
    {"requires": {"ผักบุ้ง","พริก","ผักชี"},                     "title":"ยำผักบุ้งลวก"},
    {"requires": {"ถั่วฝักยาว","ไก่","กระเทียม"},               "title":"ผัดถั่วฝักยาวไก่"},
    {"requires": {"ถั่วฝักยาว","เนื้อหมู","กระเทียม"},          "title":"ผัดถั่วฝักยาวหมู"},
    {"requires": {"แตงกวา","ไก่","กระเทียม"},                   "title":"ผัดแตงกวาไก่"},
    {"requires": {"บวบ","ไก่","กระเทียม"},                       "title":"ผัดบวบไก่"},
    {"requires": {"คะน้า","ถั่วฝักยาว","กระเทียม"},             "title":"คะน้าผัดถั่วฝักยาว"},
    {"requires": {"กะหล่ำปลี","ไก่","กระเทียม"},                 "title":"กะหล่ำปลีผัดไก่"},
    {"requires": {"ผักบุ้ง","เนื้อหมู","กระเทียม"},              "title":"ผัดผักบุ้งหมู"},
    {"requires": {"ผักบุ้ง","ไก่","กระเทียม"},                   "title":"ผัดผักบุ้งไก่"},
    {"requires": {"มะเขือเทศ","ไก่","กระเทียม"},                 "title":"มะเขือเทศผัดไก่"},
]

# ---------------------- LOAD MODEL ----------------------
SUGGEST_LIMIT = 5
ALLOWED_IMG_SIZES = {320, 416, 640, 800 ,900}

model = None
model_load_error = None
try:
    model = YOLO(str(MODEL_PATH))
except Exception as e:
    model_load_error = str(e)

# ---------------------- FLASK APP ----------------------
app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")

# ---------------------- UI (HTML) ----------------------
HTML = """<!DOCTYPE html>
<html lang="th">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>🌿 What eat food</title>
  <link href="https://fonts.googleapis.com/css2?family=Prompt:wght@300;400;600;700&display=swap" rel="stylesheet">
  <style>
    :root{ --paper:#fff7ed; --border:#fdba74; --p:#fb923c; --p2:#f97316; --text:#7c2d12; --soft:#ea580c; }
    *{box-sizing:border-box}
    body{ font-family:'Prompt',system-ui,sans-serif; background:var(--paper); margin:0; min-height:100vh; display:flex; align-items:center; justify-content:center; padding:24px; }
    .card{ width:min(720px,95vw); background:#fff; border-radius:20px; border:1px solid var(--border); box-shadow:0 12px 32px rgba(251,146,60,.15); padding:24px; }
    h1{ margin:.2rem 0; color:var(--p); } .sub{ color:var(--soft); }
    .row{ display:flex; gap:.75rem; align-items:center; margin:14px 0; }
    input[type=file]{display:none}
    .btn{ background:linear-gradient(90deg,var(--p),var(--p2)); color:#fff; border:none; border-radius:12px; padding:.75rem 1rem; font-weight:700; cursor:pointer; }
    .box{ flex:1; border:1px solid var(--border); border-radius:12px; padding:.75rem 1rem; color:var(--soft); min-height:44px; display:flex; align-items:center; background:#fff3e0; }
    .note{ margin-top:12px; color:var(--soft); background:#fff3e0; border:1px dashed var(--border); border-radius:12px; padding:.75rem .9rem; }
    .preview{ margin-top:14px; text-align:center; } img{ max-width:100%; border-radius:12px; border:1px solid var(--border); box-shadow:0 2px 12px rgba(251,146,60,.10); }
    .det{ margin-top:10px; font-size:.95rem; color:var(--text); text-align:left; } ul{ margin:8px 0 0 18px; }
    .controls{ display:grid; grid-template-columns: 1fr 1fr; gap:12px; margin:12px 0 6px; background:#fff3e0; border:1px dashed var(--border); border-radius:12px; padding:12px; }
    .controls .cell{ display:flex; flex-direction:column; gap:6px; } .controls label{ font-weight:600; color:#9a3412; }
    .controls output{ font-variant-numeric: tabular-nums; color:#7c2d12; }
    @media (max-width: 640px){ .controls{ grid-template-columns: 1fr; } }
    select { padding:.5rem; border-radius:8px; border:1px solid #fbbf24; background:#fff; }
  </style>
</head>
<body>

  <div class="card">
    <h1>🌱 What eat food</h1>
    <div class="sub">อัปโหลดรูป → รัน AI (YOLOv8) → แสดงชื่อวัตถุดิบ + เมนูแนะนำ</div>

    <div class="row">
      <label class="btn" for="fileInput">เลือกรูปภาพ</label>
      <input id="fileInput" type="file" accept="image/*" />
      <div id="fileName" class="box">ยังไม่ได้เลือกรูปภาพ</div>
    </div>

    <!-- controls: Confidence + Image size -->
    <div class="controls">
      <div class="cell">
        <label for="confRange">Confidence Threshold: <output id="confOut">0.25</output></label>
        <input id="confRange" type="range" min="1" max="99" value="25" />
        <small style="color:#b45309">ค่าต่ำ = ตรวจเจอเยอะขึ้น (เสี่ยงมั่ว) • ค่าสูง = แม่นขึ้น (อาจตกหล่น)</small>
      </div>
      <div class="cell">
        <label for="imgSize">Image Size (px): <output id="imgOut">640</output></label>
        <select id="imgSize">
          <option value="320">320</option>
          <option value="416">416</option>
          <option value="640" selected>640</option>
          <option value="800">800</option>
        </select>
        <small style="color:#b45309">ขนาดภาพที่ใช้รันโมเดล — เล็ก=เร็ว, ใหญ่=แม่นขึ้น</small>
      </div>
    </div>

    <button id="uploadBtn" class="btn" style="width:100%">อัปโหลด</button>

    <div class="note" id="status">พร้อมที่จะแนะนำเมนูแล้วนะจ๊ะ</div>

    <div class="preview" id="preview"></div>
    <div id="menusBox" class="det"></div>
    <footer style="margin-top:10px;color:#ea580c">© What eat food</footer>
  </div>

<script>
const fileInput = document.getElementById('fileInput');
const fileName  = document.getElementById('fileName');
const uploadBtn = document.getElementById('uploadBtn');
const statusEl  = document.getElementById('status');
const preview   = document.getElementById('preview');
const menusBox  = document.getElementById('menusBox');

const confRange = document.getElementById('confRange');
const confOut   = document.getElementById('confOut');
const imgSize   = document.getElementById('imgSize');
const imgOut    = document.getElementById('imgOut');

function pctToFloat(v){ return Math.max(0.01, Math.min(0.99, (parseInt(v||"0",10)/100))); }
function fmt(x){ return (Math.round(x*100)/100).toFixed(2); }

confRange.addEventListener('input', ()=> confOut.textContent = fmt(pctToFloat(confRange.value)));
imgSize.addEventListener('change', ()=> imgOut.textContent = imgSize.value);

confOut.textContent = fmt(pctToFloat(confRange.value));
imgOut.textContent = imgSize.value;

fileInput.addEventListener('change', () => {
  const f = fileInput.files?.[0];
  fileName.textContent = f ? f.name : 'ยังไม่ได้เลือกรูปภาพ';
});

uploadBtn.addEventListener('click', async () => {
  const f = fileInput.files?.[0];
  if(!f){ alert('กรุณาเลือกไฟล์ก่อน'); return; }

  statusEl.textContent = 'กำลังอัปโหลด...';
  const fd = new FormData();
  fd.append('file', f);
  fd.append('conf', String(pctToFloat(confRange.value)));
  fd.append('imgsz', String(imgSize.value));

  try{
    const res = await fetch('/api/predict', { method:'POST', body: fd });
    const data = await res.json();
    if(!res.ok){ throw new Error(data.error || 'predict error'); }

    const namesText = (data.names && data.names.length) ? data.names.join(', ') : 'ไม่พบวัตถุ';
    statusEl.textContent = `สำเร็จ!  ตรวจพบ ${data.count} วัตถุ `;

    preview.innerHTML = `
      <img src="${data.annotated_url}" alt="result"/>
      <div class="det"><b>วัตถุดิบที่พบ:</b> ${namesText}</div>
    `;

    const done = data.menus || [];
    const sug  = data.suggest || [];

    let html = '';
    if (done.length) {
      html += `<b>เมนูทำได้เลย (${done.length})</b><ul>` +
        done.map(m => `<li><b>${m.title}</b> <span style="color:#166534">${m.note||''}</span></li>`).join('') +
        `</ul>`;
    }

    if (sug.length) {
      html += `<div class="note" style="margin-top:10px;background:#fff7ed;border-color:#f59e0b">
        <b>เมนูที่สามารถได้ — ไปหาเพิ่มหน่อย (${sug.length})</b>
        <ul style="margin:6px 0 0 18px;">
          ${sug.map(m => {
            const missing = (m.missing && m.missing.length) ? m.missing.join(', ') : '-';
            const have    = (m.have && m.have.length) ? m.have.join(', ') : '-';
            return `<li><b>${m.title}</b> <small>(ขาด: ${missing}; มีแล้ว: ${have})</small></li>`;
          }).join('')}
        </ul>
      </div>`;
    }

    menusBox.innerHTML = html || `<span style="color:#9a3412">ยังจับคู่เมนูไม่เจอ ลองอัปโหลดรูปอื่น หรือเพิ่มวัตถุดิบบางอย่างดูนะ</span>`;
  }catch(err){
    console.error(err);
    statusEl.textContent = 'เกิดข้อผิดพลาด: ' + err.message;
  }
});
</script>
</body>
</html>
"""

@app.get("/")
def index():
    return Response(HTML, mimetype="text/html; charset=utf-8")

# ---------------------- Helpers ----------------------
ALLOWED_EXT = {"jpg","jpeg","png","webp","bmp"}

def _normalize_name(raw_name: str) -> str:
    """แปลงชื่อคลาสดิบ (อังกฤษ/ผสม) ให้เป็นชื่อไทยตาม EN2TH_NORMALIZE"""
    if not raw_name:
        return raw_name
    k = raw_name.strip().lower()
    return EN2TH_NORMALIZE.get(k, raw_name)

def _to_float(v, default):
    try:
        return float(v)
    except:
        return float(default)

def _to_int(v, default):
    try:
        return int(v)
    except:
        return int(default)

def _clamp(x, lo, hi):
    return max(lo, min(hi, x))

# ---------------------- API ----------------------
@app.post("/api/predict")
def api_predict():
    if model is None:
        return jsonify({"error": f"model load error: {model_load_error}"}), 500

    if "file" not in request.files:
        return jsonify({"error":"no file part"}), 400

    f = request.files["file"]
    if not f or f.filename.strip() == "":
        return jsonify({"error":"empty filename"}), 400

    ext = f.filename.rsplit(".", 1)[-1].lower()
    if ext not in ALLOWED_EXT:
        return jsonify({"error":"unsupported file type"}), 400

    # read user controls: conf + imgsz
    conf_thres = _clamp(_to_float(request.form.get("conf", 0.25), 0.25), 0.01, 0.99)
    imgsz_in   = _to_int(request.form.get("imgsz", 640), 640)
    # validate against allowed set; fallback to 640
    imgsz = imgsz_in if imgsz_in in ALLOWED_IMG_SIZES else 640

    # save upload
    ts = int(time.time()*1000)
    raw_name = f"{ts}_{secure_filename(f.filename)}"
    in_path = UPLOAD_DIR / raw_name
    f.save(str(in_path))

    # predict (+ save annotated)
    t0 = time.time()
    try:
        results = model.predict(
            source=str(in_path),
            imgsz=imgsz,
            conf=conf_thres,
            save=True,
            project=str(RESULT_DIR),
            name=str(ts),
            exist_ok=True
        )
    except Exception as e:
        return jsonify({"error": f"model predict error: {e}"}), 500

    took_ms = int((time.time()-t0)*1000)

    # annotated image path
    out_dir = RESULT_DIR / str(ts)
    out_files = list(out_dir.glob("*.jpg")) + list(out_dir.glob("*.png")) + list(out_dir.glob("*.jpeg"))
    if not out_files:
        return jsonify({"error":"no annotated file produced"}), 500
    annotated_rel = f"/static/results/{ts}/{out_files[0].name}"

    # detections -> normalized TH names
    names_only = []
    try:
        r0 = results[0]
        names_map = getattr(r0, "names", {}) or {}
        for i in range(len(r0.boxes)):
            cls_id = int(r0.boxes.cls[i].item())
            name_raw = names_map.get(cls_id, THAI_NAMES.get(cls_id, str(cls_id)))
            name = _normalize_name(name_raw)
            names_only.append(name)
    except Exception:
        pass

    # build menus (complete + almost)
    names_set = set(names_only)
    complete = []
    almost = []

    for rule in RECIPE_RULES:
        req = set(rule["requires"])
        present = sorted(list(req & names_set))
        missing = sorted(list(req - names_set))
        if present:
            item = {
                "title": rule["title"],
                "note": rule.get("note",""),
                "have": present,
                "missing": missing,
                "score": round(len(present) / max(1, len(req)), 3)
            }
            if not missing:
                complete.append(item)
            else:
                almost.append(item)

    if not complete and not almost:
        fallback = []
        for rule in RECIPE_RULES:
            req = set(rule["requires"])
            fallback.append({
                "title": rule["title"],
                "note": rule.get("note",""),
                "have": [],
                "missing": sorted(list(req)),
                "score": 0.0
            })
        fallback.sort(key=lambda x: (len(x["missing"]), x["title"]))
        almost = fallback

    def _dedup_by_title(items):
        best = {}
        for it in items:
            t = it["title"].strip()
            prev = best.get(t)
            if (prev is None or
                (it.get("score", 0), -len(it.get("missing", ()))) >
                (prev.get("score", 0), -len(prev.get("missing", ())))):
                best[t] = it
        return list(best.values())

    complete = _dedup_by_title(complete)
    almost   = _dedup_by_title(almost)

    complete.sort(key=lambda x: x["title"])
    almost.sort(key=lambda x: (-x["score"], len(x["missing"]), x["title"]))

    try:
        limit = SUGGEST_LIMIT
    except NameError:
        limit = 3
    almost = almost[:limit]

    return jsonify({
        "filename": f.filename,
        "count": len(names_only),
        "names": names_only,
        "menus": [{"title": x["title"], "note": x.get("note","")} for x in complete],
        "suggest": almost,
        "annotated_url": annotated_rel,
        "took_ms": took_ms,
        "used": { "conf": round(conf_thres,3), "imgsz": imgsz }  # echo ค่า
    })

# ---------------------- Health & Static ----------------------
@app.get("/health")
def health():
    return {
        "ok": model is not None,
        "model": os.path.basename(MODEL_PATH),
        "error": model_load_error,
        "thai_names_override": list(THAI_NAMES.items())
    }

@app.get("/static/<path:filename>")
def static_files(filename):
    return send_from_directory(str(STATIC_DIR), filename)

# ---------------------- Run ----------------------
if __name__ == "__main__":
    # เปิด http://127.0.0.1:8000
    app.run(host="0.0.0.0", port=8000, debug=True)
