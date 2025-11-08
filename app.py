import os
import base64
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
from PIL import Image
import io

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

app = Flask(__name__, template_folder=TEMPLATES_DIR)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
CORS(app, resources={r"/*": {"origins": "*"}})

FOCAL_LENGTH = 700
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

model = YOLO('yolov8n.pt')

CLASSES_TO_DETECT = []
for class_id, name in model.names.items():
    if name in KNOWN_WIDTHS_METERS:
        CLASSES_TO_DETECT.append(class_id)

def estimate_distance(pixel_width, class_name):
    if class_name in KNOWN_WIDTHS_METERS and pixel_width > 0:
        return (KNOWN_WIDTHS_METERS[class_name] * FOCAL_LENGTH) / pixel_width
    return None

def get_guidance(results, frame_width):
    detections = []
    if not results or not results[0].boxes:
        return "No hazards detected.", "No hazards detected."
    CONF_THRESH = 0.30
    for box in results[0].boxes:
        try:
            conf = float(box.conf[0]) if hasattr(box, "conf") else 1.0
            if conf < CONF_THRESH:
                continue
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            if class_name not in KNOWN_WIDTHS_METERS:
                continue
            coords = box.xyxy[0]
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
                "conf": conf,
                "text": f"{class_name} {distance:.1f} meters {direction}",
                "direction": direction,
                "class_name": class_name,
            })
        except Exception as e:
            continue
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

@app.route('/')
def index():
    return render_template('index.html')

def decode_base64_image(image_b64):
    if ',' in image_b64:
        image_b64 = image_b64.split(',', 1)[1]
    image_bytes = base64.b64decode(image_b64)
    nparr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return frame

def file_to_frame(file_storage):
    img = Image.open(file_storage.stream).convert('RGB')
    buf = io.BytesIO()
    img.save(buf, format='JPEG')
    buf.seek(0)
    nparr = np.frombuffer(buf.read(), np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return frame

@app.route('/detect', methods=['POST'])
def detect():
    try:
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
        frame_height, frame_width = frame.shape[:2]
        results = model(frame, verbose=False, classes=CLASSES_TO_DETECT)
        guidance_text, actionable_text = get_guidance(results, frame_width)
        return jsonify({
            'guidance': guidance_text,
            'actionable_guidance': actionable_text
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
