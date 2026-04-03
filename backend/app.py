import cv2
import face_recognition
import os
import time
import threading
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

from detector  import detect_people
from recognizer import (load_database, recognize_combined,
                         create_database, get_dominant_colors, bgr_to_color_name)

# ==============================
# PATH SETUP
# ==============================
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH    = os.path.join(BASE_DIR, "backend", "database", "embeddings.pkl")
OUTPUT_DIR = os.path.join(BASE_DIR, "backend", "outputs", "detections")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================
# DATABASE
# ==============================
if not os.path.exists(DB_PATH):
    print("⚡ Building database...")
    create_database()

database = load_database()
print(f"\n📋 Database: {len(database)} person(s)")
for name, d in database.items():
    print(f"   {name}: {len(d.get('face_encodings',[]))} face(s), "
          f"{len(d.get('color_histograms',[]))} color sample(s)")

# ==============================
# VIDEO
# ==============================
VIDEO_SOURCE = os.path.join(BASE_DIR, "data", "videos", "video.mp4")
print(f"\n📁 Opening: {VIDEO_SOURCE}")

cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    print(f"❌ Cannot open video: {VIDEO_SOURCE}")
    exit()

fps          = cap.get(cv2.CAP_PROP_FPS) or 25
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
frame_delay  = max(1, int(1000 / fps))
print(f"✅ FPS: {fps:.1f} | Frames: {total_frames} | Delay: {frame_delay}ms")
print("🚀 Running — Q = Quit\n")

# ==============================
# SHARED STATE
# ==============================
latest_results  = []
results_lock    = threading.Lock()
detection_frame = None
detection_lock  = threading.Lock()
new_frame_event = threading.Event()
last_saved_time = 0


# ==============================
# DETECTION THREAD
# ==============================
def detection_worker():
    global latest_results, last_saved_time

    while True:
        new_frame_event.wait()
        new_frame_event.clear()

        with detection_lock:
            if detection_frame is None:
                continue
            frame = detection_frame.copy()

        # YOLO
        persons = detect_people(frame, conf_threshold=0.25)
        print(f"   [Thread] {len(persons)} person(s) detected")

        if not persons:
            with results_lock:
                latest_results = []
            continue

        # Face locations on full frame
        rgb            = frame[:, :, ::-1]
        face_locations = face_recognition.face_locations(
            rgb, number_of_times_to_upsample=1, model="hog")
        face_encodings = []
        if face_locations:
            try:
                face_encodings = face_recognition.face_encodings(rgb, face_locations)
            except Exception as e:
                print(f"   ⚠️ {e}")

        print(f"   [Thread] {len(face_locations)} face(s) found")

        frame_results = []
        for (x1, y1, x2, y2, conf) in persons:
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            # Find face inside this person box
            face_enc = None
            margin   = 20
            for (ft, fr, fb, fl), enc in zip(face_locations, face_encodings):
                cx = (fl + fr) // 2
                cy = (ft + fb) // 2
                if (x1-margin) <= cx <= (x2+margin) and \
                   (y1-margin) <= cy <= (y2+margin):
                    face_enc = enc
                    break

            # Dual recognition
            name, method, score = recognize_combined(
                face_enc, crop, database,
                face_tolerance=0.58, color_threshold=0.62)

            dom_colors = get_dominant_colors(crop, n=3)

            frame_results.append({
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "conf": conf, "name": name,
                "method": method, "score": score,
                "colors": dom_colors
            })

            # Save screenshot
            if name != "Unknown":
                now = time.time()
                if now - last_saved_time > 2:
                    ts       = int(now)
                    filename = f"{name}_{method}_{ts}.jpg"
                    cv2.imwrite(os.path.join(OUTPUT_DIR, filename), crop)
                    print(f"\n🚨 ALERT: {name} [{method}] {score:.0%} → {filename}\n")
                    last_saved_time = now

        with results_lock:
            latest_results = frame_results


threading.Thread(target=detection_worker, daemon=True).start()

# ==============================
# DISPLAY LOOP  (same as working version)
# ==============================
frame_count  = 0
DETECT_EVERY = 5   # run detection every 5th frame

while True:
    ret, frame = cap.read()

    if not ret:
        print("📽️  End of video — replaying...")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_count = 0
        continue

    frame_count += 1

    # Resize for display
    h, w = frame.shape[:2]
    if w > 1280:
        frame = cv2.resize(frame, (1280, int(h * (1280 / w))))

    # Send to detection thread every N frames
    if frame_count % DETECT_EVERY == 0:
        with detection_lock:
            detection_frame = frame.copy()
        new_frame_event.set()

    # Read latest results (non-blocking — never freezes display)
    with results_lock:
        results = list(latest_results)

    # ── Draw boxes ────────────────────────────────────────────────────────
    alert_name   = None
    alert_method = None

    for r in results:
        x1, y1, x2, y2 = r["x1"], r["y1"], r["x2"], r["y2"]
        name   = r["name"]
        method = r["method"]
        score  = r["score"]
        conf   = r["conf"]
        colors = r["colors"]

        if name != "Unknown":
            alert_name   = name
            alert_method = method
            # Color of box depends on match method
            if method == "face+color":
                box_color = (0, 255, 0)      # bright green
                prefix    = "[F+C]"
            elif method == "face":
                box_color = (0, 230, 0)      # green
                prefix    = "[F]"
            else:
                box_color = (0, 200, 150)    # teal = color only
                prefix    = "[C]"
            label     = f"{prefix} {name} {score:.0%}"
            thickness = 3
        else:
            box_color = (0, 0, 220)          # red
            label     = f"Person {conf:.0%}"
            thickness = 2

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, thickness)

        # Label with filled background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        ly = max(y1 - 5, th + 8)
        cv2.rectangle(frame, (x1, ly-th-7), (x1+tw+10, ly+3), box_color, -1)
        cv2.putText(frame, label, (x1+5, ly-2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # Clothing color swatches below box
        if colors and (y2 + 20) < frame.shape[0]:
            sw = 14
            for i, bgr in enumerate(colors[:3]):
                sx = x1 + i * (sw + 3)
                cv2.rectangle(frame, (sx, y2+4), (sx+sw, y2+4+sw), bgr, -1)
                cv2.rectangle(frame, (sx, y2+4), (sx+sw, y2+4+sw), (255,255,255), 1)
            cnames = " / ".join(bgr_to_color_name(c) for c in colors[:2])
            cv2.putText(frame, cnames, (x1+52, y2+15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1)

    # Alert banner
    if alert_name:
        method_str = {"face+color":"FACE+CLOTHING","face":"FACE","color":"CLOTHING"}.get(alert_method,"")
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 58), (0,0,0), -1)
        cv2.putText(frame, f"  ALERT: {alert_name} DETECTED  [{method_str}]",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,255), 3)

    # Bottom HUD
    hf, wf = frame.shape[:2]
    cv2.rectangle(frame, (0, hf-26), (wf, hf), (20,20,20), -1)
    cv2.putText(frame,
        f"Persons:{len(results)}  Frame:{frame_count}/{total_frames}  "
        f"Green=Face  Teal=Clothing  Red=Unknown  Q=Quit",
        (8, hf-8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180,180,180), 1)

    cv2.imshow("Missing Person Detection", frame)

    # This one line controls playback speed — DO NOT change to waitKey(1)
    if cv2.waitKey(frame_delay) & 0xFF == ord('q'):
        print("🛑 Quit.")
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Done.")