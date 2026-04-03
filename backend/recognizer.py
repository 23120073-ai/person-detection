import face_recognition
import pickle
import os
import cv2
import numpy as np

# ==============================
# PATH SETUP
# ==============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH  = os.path.join(BASE_DIR, "backend", "database", "embeddings.pkl")


# ============================================================
# CLOTHING COLOR HELPERS
# ============================================================

def extract_color_histogram(image_bgr):
    """Extract HSV histogram from torso region of person crop."""
    h, w = image_bgr.shape[:2]
    if h < 20 or w < 20:
        return None
    # Torso = middle vertical strip
    y1, y2 = int(h * 0.25), int(h * 0.75)
    x1, x2 = int(w * 0.20), int(w * 0.80)
    region  = image_bgr[y1:y2, x1:x2]
    if region.size == 0:
        return None
    hsv  = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [18, 8, 4],
                        [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist.flatten()


def get_dominant_colors(image_bgr, n=3):
    """Return top-N dominant BGR colors from torso region."""
    h, w = image_bgr.shape[:2]
    if h < 20 or w < 20:
        return []
    y1, y2 = int(h * 0.25), int(h * 0.75)
    x1, x2 = int(w * 0.20), int(w * 0.80)
    region  = image_bgr[y1:y2, x1:x2]
    if region.size == 0:
        return []
    data = region.reshape(-1, 3).astype(np.float32)
    _, labels, centers = cv2.kmeans(
        data, n, None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0),
        3, cv2.KMEANS_RANDOM_CENTERS
    )
    counts  = np.bincount(labels.flatten())
    ordered = centers[np.argsort(-counts)]
    return [tuple(map(int, c)) for c in ordered]


def bgr_to_color_name(bgr):
    """Convert BGR tuple to a readable color name."""
    b, g, r = bgr
    hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0][0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
    if v < 50:                  return "Black"
    if s < 40:
        return "White" if v > 200 else "Gray"
    if h < 10 or h >= 170:     return "Red"
    if 10  <= h < 25:           return "Orange"
    if 25  <= h < 35:           return "Yellow"
    if 35  <= h < 85:           return "Green"
    if 85  <= h < 125:          return "Blue"
    if 125 <= h < 150:          return "Purple"
    if 150 <= h < 170:          return "Pink"
    return "Colored"


def color_similarity(h1, h2):
    """Bhattacharyya similarity: 1.0 = identical, 0.0 = different."""
    if h1 is None or h2 is None:
        return 0.0
    d = cv2.compareHist(h1.astype(np.float32),
                        h2.astype(np.float32),
                        cv2.HISTCMP_BHATTACHARYYA)
    return max(0.0, 1.0 - d)


# ============================================================
# DATABASE
# ============================================================

def create_database():
    """
    Build database with face encodings + clothing color histograms.
    Stored as: { name: { face_encodings: [...], color_histograms: [...] } }
    """
    database = {}
    folder   = os.path.join(BASE_DIR, "data", "missing_persons")

    if not os.path.exists(folder):
        print(f"❌ Folder not found: {folder}")
        return

    print("📂 Building database (face + clothing)...\n")
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}

    for file in sorted(os.listdir(folder)):
        if os.path.splitext(file)[1].lower() not in valid_exts:
            continue
        path = os.path.join(folder, file)
        try:
            img_rgb = face_recognition.load_image_file(path)
            img_bgr = cv2.imread(path)

            # Face encoding
            locs  = face_recognition.face_locations(
                        img_rgb, number_of_times_to_upsample=2, model="hog")
            encs  = face_recognition.face_encodings(img_rgb, locs)

            # Clothing color
            chist = extract_color_histogram(img_bgr)

            # Name from filename  e.g. person1_3.jpeg → person1
            raw   = os.path.splitext(file)[0]
            parts = raw.rsplit("_", 1)
            name  = parts[0] if (len(parts) == 2 and parts[1].isdigit()) else raw

            if name not in database:
                database[name] = {"face_encodings": [], "color_histograms": []}

            if encs:
                database[name]["face_encodings"].append(encs[0])
                print(f"  ✅ Face   : {file} → {name}")
            else:
                print(f"  ⚠️  No face: {file}")

            if chist is not None:
                database[name]["color_histograms"].append(chist)
                cols = get_dominant_colors(img_bgr)
                print(f"     Color : {' / '.join(bgr_to_color_name(c) for c in cols)}")

        except Exception as e:
            print(f"  ❌ {file}: {e}")

    if not database:
        print("❌ No data loaded.")
        return

    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with open(DB_PATH, "wb") as f:
        pickle.dump(database, f)

    print(f"\n✅ Saved → {DB_PATH}")
    for name, d in database.items():
        print(f"   {name}: {len(d['face_encodings'])} face(s), "
              f"{len(d['color_histograms'])} color(s)")


def load_database():
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"No database at {DB_PATH}")
    with open(DB_PATH, "rb") as f:
        return pickle.load(f)


# ============================================================
# RECOGNITION
# ============================================================

def recognize_face(face_encoding, database, tolerance=0.58):
    """Face-only match. Returns (name, confidence)."""
    best_name = "Unknown"
    best_dist = tolerance
    for name, d in database.items():
        encs = d.get("face_encodings", [])
        if not encs:
            continue
        dists = face_recognition.face_distance(encs, face_encoding)
        md    = float(np.min(dists))
        if md < best_dist:
            best_dist = md
            best_name = name
    conf = max(0.0, 1.0 - best_dist) if best_name != "Unknown" else 0.0
    return best_name, conf


def recognize_by_color(crop_bgr, database, threshold=0.62):
    """Color-only match. Returns (name, score)."""
    qhist = extract_color_histogram(crop_bgr)
    if qhist is None:
        return "Unknown", 0.0
    best_name  = "Unknown"
    best_score = threshold
    for name, d in database.items():
        hists = d.get("color_histograms", [])
        if not hists:
            continue
        scores = [color_similarity(qhist, h) for h in hists]
        ms     = max(scores)
        if ms > best_score:
            best_score = ms
            best_name  = name
    return best_name, best_score


def recognize_combined(face_enc, crop_bgr, database,
                        face_tolerance=0.58, color_threshold=0.62):
    """
    Dual recognition: face first, color as fallback.
    Returns (name, method, confidence).
    method = 'face+color' | 'face' | 'color' | 'unknown'
    """
    fn, fc = recognize_face(face_enc, database, face_tolerance) \
             if face_enc is not None else ("Unknown", 0.0)
    cn, cc = recognize_by_color(crop_bgr, database, color_threshold)

    if fn != "Unknown" and fn == cn:
        return fn, "face+color", max(fc, cc)
    if fn != "Unknown":
        return fn, "face", fc
    if cn != "Unknown":
        return cn, "color", cc
    return "Unknown", "unknown", 0.0