from flask import Flask, request, jsonify, send_file, render_template_string
import cv2
import numpy as np
from PIL import Image
import io
import base64
import os

app = Flask(__name__)

# Load cascades
FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
EYE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
SMILE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Face Redactor</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #f9fafb; min-height: 100vh; }
    #app { max-width: 860px; margin: 0 auto; padding: 40px 24px; }
    h1 { font-size: 24px; font-weight: 700; margin: 0 0 4px; color: #111; }
    .sub { font-size: 14px; color: #6b7280; margin: 0 0 32px; }
    #upload-area {
      border: 2px dashed #d1d5db; border-radius: 14px; padding: 60px 20px;
      text-align: center; cursor: pointer; background: #fff; transition: border-color 0.15s;
    }
    #upload-area:hover, #upload-area.drag-over { border-color: #111; }
    .icon { font-size: 40px; margin-bottom: 12px; }
    .label { font-size: 16px; font-weight: 600; color: #111; margin-bottom: 4px; }
    .hint { font-size: 13px; color: #9ca3af; }
    #images-row { display: none; gap: 20px; margin-bottom: 20px; }
    .img-col { flex: 1; min-width: 0; }
    .img-label { font-size: 11px; font-weight: 700; color: #6b7280; text-transform: uppercase; letter-spacing: .07em; margin-bottom: 8px; }
    .img-col img { width: 100%; border-radius: 10px; border: 1px solid #e5e7eb; display: block; }
    #btn-row { display: none; gap: 10px; flex-wrap: wrap; margin-bottom: 16px; align-items: center; }
    .btn-primary { padding: 12px 28px; background: #111; color: #fff; border: none; border-radius: 9px; font-size: 15px; font-weight: 600; cursor: pointer; transition: opacity 0.15s; }
    .btn-primary:disabled { opacity: 0.45; cursor: not-allowed; }
    .btn-secondary { padding: 12px 22px; background: #fff; color: #111; border: 2px solid #111; border-radius: 9px; font-size: 15px; font-weight: 600; cursor: pointer; display: none; }
    .btn-ghost { padding: 12px 18px; background: none; color: #6b7280; border: 1px solid #e5e7eb; border-radius: 9px; font-size: 14px; cursor: pointer; }
    #status { display: none; font-size: 14px; padding: 12px 16px; border-radius: 9px; margin-bottom: 4px; }
    .loading { background: #f3f4f6; color: #374151; }
    .success { background: #f0fdf4; color: #15803d; border: 1px solid #bbf7d0; }
    .error   { background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; }
    .spinner { display: inline-block; width: 14px; height: 14px; border: 2px solid #9ca3af; border-top-color: #374151; border-radius: 50%; animation: spin .7s linear infinite; margin-right: 8px; vertical-align: -2px; }
    @keyframes spin { to { transform: rotate(360deg); } }
  </style>
</head>
<body>
<div id="app">
  <h1>Face Redactor</h1>
  <p class="sub">Upload a portrait photo — eyes and mouth are automatically blacked out. No API key needed.</p>

  <div id="upload-area"
    onclick="document.getElementById('file-input').click()"
    ondragover="event.preventDefault(); this.classList.add('drag-over')"
    ondragleave="this.classList.remove('drag-over')"
    ondrop="handleDrop(event)">
    <div class="icon">🖼️</div>
    <div class="label">Drop image here or click to upload</div>
    <div class="hint">JPG or PNG · Frontal portraits work best</div>
    <input id="file-input" type="file" accept="image/jpeg,image/png" style="display:none" onchange="loadFile(event.target.files[0])">
  </div>

  <div id="images-row">
    <div class="img-col">
      <div class="img-label">Original</div>
      <img id="original-img" alt="Original">
    </div>
    <div class="img-col" id="result-col" style="display:none">
      <div class="img-label">Redacted</div>
      <img id="result-img" alt="Redacted">
    </div>
  </div>

  <div id="btn-row">
    <button class="btn-primary" id="redact-btn" onclick="runRedact()">Redact Face</button>
    <button class="btn-secondary" id="download-btn" onclick="downloadResult()">↓ Download</button>
    <button class="btn-ghost" onclick="resetTool()">↺ New Image</button>
  </div>

  <div id="status"></div>
</div>

<script>
let currentFile = null, resultDataUrl = null;

function handleDrop(e) {
  e.preventDefault();
  document.getElementById('upload-area').classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file && (file.type === 'image/jpeg' || file.type === 'image/png')) loadFile(file);
}

function loadFile(file) {
  currentFile = file;
  const url = URL.createObjectURL(file);
  document.getElementById('original-img').src = url;
  document.getElementById('upload-area').style.display = 'none';
  document.getElementById('images-row').style.display = 'flex';
  document.getElementById('btn-row').style.display = 'flex';
  document.getElementById('result-col').style.display = 'none';
  document.getElementById('download-btn').style.display = 'none';
  document.getElementById('status').style.display = 'none';
  resultDataUrl = null;
}

async function runRedact() {
  if (!currentFile) return;
  const btn = document.getElementById('redact-btn');
  btn.disabled = true; btn.textContent = 'Processing…';
  setStatus('loading', '<span class="spinner"></span>Detecting face landmarks…');

  try {
    const form = new FormData();
    form.append('image', currentFile);
    const res = await fetch('/redact', { method: 'POST', body: form });
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || 'Server error');

    resultDataUrl = 'data:image/png;base64,' + data.image;
    document.getElementById('result-img').src = resultDataUrl;
    document.getElementById('result-col').style.display = 'block';
    document.getElementById('download-btn').style.display = 'inline-block';
    setStatus('success', '✓ ' + data.message);
    btn.textContent = 'Re-redact'; btn.disabled = false;
  } catch(err) {
    setStatus('error', '⚠ ' + err.message);
    btn.textContent = 'Redact Face'; btn.disabled = false;
  }
}

function setStatus(type, html) {
  const el = document.getElementById('status');
  el.className = type; el.innerHTML = html; el.style.display = 'block';
}

function downloadResult() {
  if (!resultDataUrl) return;
  const a = document.createElement('a');
  a.href = resultDataUrl; a.download = 'redacted.png'; a.click();
}

function resetTool() {
  currentFile = null; resultDataUrl = null;
  document.getElementById('upload-area').style.display = 'block';
  document.getElementById('images-row').style.display = 'none';
  document.getElementById('btn-row').style.display = 'none';
  document.getElementById('status').style.display = 'none';
  document.getElementById('file-input').value = '';
  document.getElementById('redact-btn').textContent = 'Redact Face';
  document.getElementById('redact-btn').disabled = false;
}
</script>
</body>
</html>
"""

def redact_image(img_array):
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    h, w = img_array.shape[:2]

    # Detect faces
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    if len(faces) == 0:
        # Try more lenient detection
        faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(40, 40))

    if len(faces) == 0:
        return None, "No face detected. Try a clear frontal portrait photo."

    result = img_array.copy()
    redacted_count = 0

    for (fx, fy, fw, fh) in faces:
        face_gray = gray[fy:fy+fh, fx:fx+fw]
        face_region = result[fy:fy+fh, fx:fx+fw]

        # --- EYES ---
        # Detect eyes in top 55% of face
        eye_region_gray = face_gray[0:int(fh*0.55), :]
        eyes = EYE_CASCADE.detectMultiScale(eye_region_gray, scaleFactor=1.1, minNeighbors=4, minSize=(20, 20))

        if len(eyes) >= 2:
            # Use actual detected eye positions
            eyes = sorted(eyes, key=lambda e: e[0])  # sort left to right
            leftmost = eyes[0]
            rightmost = eyes[-1]
            # Build a bar covering all eyes with padding
            ex = max(0, leftmost[0] - int(fw * 0.06))
            ey = max(0, min(e[1] for e in eyes) - int(fh * 0.04))
            ew = min(fw - ex, rightmost[0] + rightmost[2] - ex + int(fw * 0.06))
            eh = max(e[3] for e in eyes) + int(fh * 0.06)
            cv2.rectangle(result, (fx + ex, fy + ey), (fx + ex + ew, fy + ey + eh), (0, 0, 0), -1)
        else:
            # Fallback: draw eye bar based on face proportions
            # Eyes are roughly 25-50% down the face
            ey = int(fh * 0.22)
            eh = int(fh * 0.20)
            ex = int(fw * 0.05)
            ew = int(fw * 0.90)
            cv2.rectangle(result, (fx + ex, fy + ey), (fx + ex + ew, fy + ey + eh), (0, 0, 0), -1)

        # --- MOUTH ---
        # Detect smile/mouth in bottom 45% of face
        mouth_region_y = int(fh * 0.55)
        mouth_region_gray = face_gray[mouth_region_y:, :]
        smiles = SMILE_CASCADE.detectMultiScale(mouth_region_gray, scaleFactor=1.1, minNeighbors=20, minSize=(25, 15))

        if len(smiles) > 0:
            # Pick the most central smile detection
            best = sorted(smiles, key=lambda s: abs(s[0] + s[2]//2 - fw//2))[0]
            mx = max(0, fx + best[0] - int(fw * 0.05))
            my = fy + mouth_region_y + best[1]
            mw = min(w - mx, best[2] + int(fw * 0.10))
            mh = best[3] + int(fh * 0.03)
            cv2.rectangle(result, (mx, my), (mx + mw, my + mh), (0, 0, 0), -1)
        else:
            # Fallback: mouth is roughly 68-82% down the face
            mx = fx + int(fw * 0.10)
            my = fy + int(fh * 0.67)
            mw = int(fw * 0.80)
            mh = int(fh * 0.16)
            cv2.rectangle(result, (mx, my), (mx + mw, my + mh), (0, 0, 0), -1)

        redacted_count += 1

    return result, f"{redacted_count} face(s) redacted successfully"


@app.route('/')
def index():
    return render_template_string(HTML)


@app.route('/redact', methods=['POST'])
def redact():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    if not file.filename:
        return jsonify({'error': 'Empty file'}), 400

    try:
        # Read image
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({'error': 'Could not read image. Try JPG or PNG.'}), 400

        # Redact
        result, message = redact_image(img)
        if result is None:
            return jsonify({'error': message}), 422

        # Encode result as PNG base64
        _, buffer = cv2.imencode('.png', result)
        img_base64 = base64.b64encode(buffer).decode('utf-8')

        return jsonify({'image': img_base64, 'message': message})

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
