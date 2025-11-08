# app.py (merged & optimized for Render)
# - Keeps your original distance & guidance logic
# - Loads the YOLO model once at startup
# - Limits torch threads and environment vars
# - Resizes inputs and uses torch.no_grad() and non-streaming predict

import os
import base64
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
from PIL import Image
import io
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

app = Flask(__name__, template_folder=TEMPLATES_DIR)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
CORS(app, resources={r"/*": {"origins": "*"}})

# ---------------- Configuration ----------------
# Focal length and known widths (meters)
FOCAL_LENGTH = float(os.environ.get("FOCAL_LENGTH", 700))
KNOWN_WIDTHS_METERS = {
    "person": 0.5,
    "car": 1.8,
    "chair": 0.6,
    "laptop": 0.35,
    "cell phone": 0.08,
    "stop sign": 0.76,
    "bicycle": 1.0,
    "refrigerator": 0.7,
    "bottle": 0.08,
    "tv": 1.1,
    "dog": 0.5,
    "cat": 0.4
}
SAFE_DISTANCES = {
    "person": 1.5,
    "bicycle": 2.0,
    "car": 5.0,
    "chair": 1.0,
    "laptop": 0.8,
    "cell phone": 0.5,
    "stop sign": 2.0,
    "refrigerator": 1.5,
    "bottle": 0.6,
    "tv": 2.0,
    "dog": 1.2,
    "cat": 1.0
}

# Inference tuning
MAX_DIM = int(os.environ.get("MAX_DIM", 640))
CONF_THRESH = float(os.environ.get("CONF_THRESH", 0.30))
MODEL_PATH = os.environ.get("MODEL_PATH", "yolov8n.pt")  # default to nano model for CPU
USE_CUDA = os.environ.get("USE_CUDA", "0") == "1"
DEVICE = "cuda" if USE_CUDA and torch.cuda.is_available() else "cpu"

# ---------------- Environment tuning ----------------
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
try:
    torch.set_num_threads(1)
except Exception:
    pass

# ---------------- Load model once ----------------
print(f"Loading model {MODEL_PATH} on device {DEVICE}...")
model = YOLO(MODEL_PATH)
try:
    model.to(DEVICE)
except Exception as e:
    print("Warning moving model to device:", e)
# attempt a one-time fuse to reduce per-request overhead
try:
    if hasattr(model, "fuse"):
        model.fuse(verbose=False)
except Exception:
    pass
# build CLASSES_TO_DETECT: only classes we have known widths for
CLASSES_TO_DETECT = []
try:
    for class_id, name in model.names.items():
        if name in KNOWN_WIDTHS_METERS:
            CLASSES_TO_DETECT.append(class_id)
except Exception:
    CLASSES_TO_DETECT = None

print("Model ready. Classes to detect:", CLASSES_TO_DETECT)

# ---------------- Utility functions ----------------

def estimate_distance(pixel_width, class_name):
    try:
        if class_name in KNOWN_WIDTHS_METERS and pixel_width > 0:
            return (KNOWN_WIDTHS_METERS[class_name] * FOCAL_LENGTH) / pixel_width
    except Exception:
        pass
    return None


def get_guidance(results, frame_width):
    detections = []
    try:
        if not results or len(results) == 0:
            return "No hazards detected.", "No hazards detected."
        r = results[0]
        boxes = getattr(r, 'boxes', None)
        if boxes is None:
            return "No hazards detected.", "No hazards detected."
        # boxes.xyxy, boxes.conf, boxes.cls are tensors/lists
        xyxy = getattr(boxes, 'xyxy', None)
        confs = getattr(boxes, 'conf', None)
        clss = getattr(boxes, 'cls', None)
        if xyxy is None:
            return "No hazards detected.", "No hazards detected."
        # convert to python lists safely
        try:
            xyxy_list = xyxy.tolist()
        except Exception:
            # fallback: iterate
            xyxy_list = [list(map(float, coords)) for coords in xyxy]
        try:
            confs_list = confs.tolist()
        except Exception:
            confs_list = [float(c) for c in confs]
        try:
            cls_list = clss.tolist()
        except Exception:
            cls_list = [int(c) for c in clss]

        for coords, conf, class_id in zip(xyxy_list, confs_list, cls_list):
            try:
                if conf < CONF_THRESH:
                    continue
                class_name = model.names.get(int(class_id), None)
                if class_name not in KNOWN_WIDTHS_METERS:
                    continue
                x1, y1, x2, y2 = float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])
                pixel_width = x2 - x1
                distance = estimate_distance(pixel_width, class_name)
                if distance is None:
                    continue
                center_x = (x1 + x2) / 2.0
                if center_x < frame_width * 0.35:
                    direction = "to your left"
                elif center_x > frame_width * 0.65:
                    direction = "to your right"
                else:
                    direction = "in front of you"
                detections.append({
                    "distance": distance,
                    "conf": float(conf),
                    "text": f"{class_name} {distance:.1f} meters {direction}",
                    "direction": direction,
                    "class_name": class_name,
                })
            except Exception:
                continue
    except Exception:
        return "No hazards detected.", "No hazards detected."

    if not detections:
        return "No hazards detected.", "No hazards detected."

    closest = min(detections, key=lambda x: x['distance'])
    base_text = closest['text']
    class_name = closest['class_name']
    direction = closest['direction']
    distance = closest['distance']

    DEFAULT_CLOSE = 1.5
    safe_close = SAFE_DISTANCES.get(class_name, DEFAULT_CLOSE)
    alert_distance = safe_close * 2.0

    actionable = ""
    if direction == "to your left":
        if distance <= safe_close:
            actionable = f". {class_name.capitalize()} very close on your left — please move right."
        elif distance <= alert_distance:
            actionable = f". {class_name.capitalize()} on your left, move slightly right."
        else:
            actionable = f". {class_name.capitalize()} on your left."
    elif direction == "to your right":
        if distance <= safe_close:
            actionable = f". {class_name.capitalize()} very close on your right — please move left."
        elif distance <= alert_distance:
            actionable = f". {class_name.capitalize()} on your right, move slightly left."
        else:
            actionable = f". {class_name.capitalize()} on your right."
    else:
        if distance <= safe_close:
            actionable = f". {class_name.capitalize()} very close in front — stop or move around."
        elif distance <= alert_distance:
            actionable = f". {class_name.capitalize()} ahead, slow down and move around if possible."
        else:
            actionable = f". {class_name.capitalize()} in front."

    if class_name == "person":
        if direction == "in front of you" and distance <= alert_distance:
            actionable = ". Person ahead — please stop or move around."

    guidance_text = base_text
    actionable_text = base_text + actionable
    return guidance_text, actionable_text

# ---------------- Routes ----------------
@app.route('/')
def index():
    return render_template('index.html')


def decode_base64_image(image_b64):
    try:
        if ',' in image_b64:
            image_b64 = image_b64.split(',', 1)[1]
        image_bytes = base64.b64decode(image_b64)
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return frame
    except Exception:
        return None


def file_to_frame(file_storage):
    try:
        img = Image.open(file_storage.stream).convert('RGB')
        buf = io.BytesIO()
        img.save(buf, format='JPEG')
        buf.seek(0)
        nparr = np.frombuffer(buf.read(), np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return frame
    except Exception:
        return None

@app.route('/detect', methods=['POST'])
def detect():
    try:
        # Accept JSON with base64 image OR multipart form with 'frame' file OR form field 'image'
        if request.is_json:
            data = request.get_json(silent=True)
            image_b64 = data.get('image') if data else None
            if not image_b64:
                return jsonify({'error': 'No image data provided'}), 400
            frame = decode_base64_image(image_b64)
        else:
            if 'frame' in request.files:
                frame = file_to_frame(request.files['frame'])
            else:
                image_b64 = request.form.get('image') or request.values.get('image')
                if image_b64:
                    frame = decode_base64_image(image_b64)
                else:
                    return jsonify({'error': 'No image provided'}), 400

        if frame is None:
            return jsonify({'error': 'Could not decode image'}), 400

        # Resize to reduce compute/memory
        frame_height, frame_width = frame.shape[:2]
        if max(frame_height, frame_width) > MAX_DIM:
            scale = MAX_DIM / float(max(frame_height, frame_width))
            frame = cv2.resize(frame, (int(frame_width * scale), int(frame_height * scale)))
            frame_height, frame_width = frame.shape[:2]

        # Convert BGR->RGB (Ultralytics accepts both in many versions but RGB is safe)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Run inference (non-streaming) within no_grad
        try:
            with torch.no_grad():
                results = model.predict(source=rgb, conf=CONF_THRESH, device=DEVICE, stream=False, classes=CLASSES_TO_DETECT)
        except Exception as e:
            print("Inference error:", e)
            return jsonify({'error': 'inference_failed', 'details': str(e)}), 500

        guidance_text, actionable_text = get_guidance(results, frame_width)
        return jsonify({
            'guidance': guidance_text,
            'actionable_guidance': actionable_text
        })
    except Exception as e:
        print("Detect handler error:", e)
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # For local testing only. In production use gunicorn with --preload and an appropriate Procfile.
    app.run(debug=False, host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))

# Example Procfile for Render (place in repo root):
# web: gunicorn --preload -w 1 --worker-class gthread --threads 2 --timeout 120 app:app
