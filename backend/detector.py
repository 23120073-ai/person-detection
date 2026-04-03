import os
from ultralytics import YOLO

# ==============================
# PATH SETUP
# ==============================
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "yolov8l.pt")

print(f"📦 Loading YOLO model: {MODEL_PATH}")
model = YOLO(MODEL_PATH)
print("✅ YOLO ready")


def detect_people(frame, conf_threshold=0.25):
    results = model(frame, conf=conf_threshold, verbose=False)
    persons = []
    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) == 0:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(frame.shape[1], x2)
                y2 = min(frame.shape[0], y2)
                persons.append((x1, y1, x2, y2, conf))
    return persons